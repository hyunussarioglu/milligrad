"""Statistics must observe the training state without changing it."""

import math
from dataclasses import FrozenInstanceError

import pytest

from stdgrad import BatchNorm2d, Linear, ReLU, Sequential, Tensor
from stdgrad.diagnostics import (
    TensorStats,
    check_gradients,
    gradient_stats,
    parameter_stats,
    tensor_stats,
)


def test_stats_follow_slice_offsets_and_logical_repetitions():
    x = Tensor([[100, 1, 2], [100, 3, 4]], requires_grad=True)
    view = x[::-1, 1:].transpose(0, 1)
    stats = tensor_stats(view)
    assert stats.shape == (2, 2) and stats.count == 4
    assert (stats.min, stats.max, stats.mean) == (1, 4, 2.5)
    assert stats.std == pytest.approx(math.sqrt(1.25))
    assert stats.norm == pytest.approx(math.sqrt(30))
    repeated = Tensor(x.storage, (4,), strides=(0,), offset=2)
    assert tensor_stats(repeated) == TensorStats((4,), 4, 2, 2, 2, 0, 4, 0)
    assert tensor_stats(x[1, 2]) == TensorStats((), 1, 4, 4, 4, 0, 4, 0)


def test_extreme_values_keep_representable_statistics():
    for scale in (1e-300, 1e308):
        stats = tensor_stats(Tensor([-scale, scale]))
        assert stats.mean == 0 and stats.std == scale
        assert math.isclose(stats.norm, math.sqrt(2) * scale)
    large = tensor_stats(Tensor([1e308, 1e308]))
    assert large.mean == 1e308 and large.std == 0
    assert math.isclose(tensor_stats(Tensor([1e308, 1e308, 0])).mean, 1e308 * (2 / 3))
    assert tensor_stats(Tensor([1e16, -1e16 + 2])).mean == 1
    tiny = math.ulp(0.0)
    assert tensor_stats(Tensor([tiny] * 4)).norm == 2 * tiny
    low = 1e300
    high = math.nextafter(low, math.inf)
    assert tensor_stats(Tensor([low, high])).std == (high - low) / 2


def test_stats_keep_finite_summary_and_report_nonfinite_elements():
    stats = tensor_stats(Tensor([math.nan, -2, math.inf, 4, -math.inf]))
    assert stats.count == 5 and stats.nonfinite == 3
    assert (stats.min, stats.max, stats.mean, stats.std) == (-2, 4, 1, 3)
    assert not math.isfinite(stats.norm)
    for values in ([], [math.nan], [math.inf, -math.inf]):
        stats = tensor_stats(Tensor(values))
        assert stats.count == stats.nonfinite == len(values)
        assert all(math.isnan(x) for x in (stats.min, stats.max, stats.mean, stats.std))
        if values:
            assert not math.isfinite(stats.norm)
        else:
            assert stats.norm == 0


def test_shared_weights_and_gradients_are_counted_once_and_left_untouched():
    layer = Linear(2, 2)
    layer.w = Tensor([[1, 0], [0, 1]], requires_grad=True)
    model = Sequential(layer, layer).eval()
    loss = model(Tensor([[3, 4]])).sum()
    assert gradient_stats(model) == {"0.w": None, "0.b": None}
    assert check_gradients(model) == {"0.w": "missing", "0.b": "missing"}
    loss.backward()
    grad = layer.b.grad
    version = grad.storage.version
    weights = parameter_stats(model)
    assert list(weights) == ["0.w", "0.b"]
    assert weights["0.w"].mean == 0.5
    assert weights["0.b"].norm == 0
    recorded = gradient_stats(model)
    assert recorded["0.b"].mean == 2
    assert check_gradients(model) == {"0.w": "ok", "0.b": "ok"}
    assert not model.training and not layer.training
    assert layer.b.grad is grad and grad.storage.version == version
    loss.backward()
    assert gradient_stats(model)["0.b"].mean == 4
    assert recorded["0.b"].mean == 2
    with pytest.raises(FrozenInstanceError):
        weights["0.b"].mean = 1


def test_frozen_parameters_are_distinct_from_missing_and_buffers():
    model = BatchNorm2d(2)
    model.weight.requires_grad = False
    assert set(parameter_stats(model)) == {"weight", "bias"}
    assert gradient_stats(model) == {"weight": None, "bias": None}
    assert check_gradients(model) == {"weight": "frozen", "bias": "missing"}
    model.weight.grad = Tensor([1, 2])
    assert gradient_stats(model)["weight"].mean == 1.5
    assert check_gradients(model)["weight"] == "frozen"
    assert check_gradients(ReLU()) == {}


def test_norm_thresholds_apply_to_each_parameter_including_boundaries():
    layer = Linear(2, 1)
    layer.w.grad = Tensor([[3], [-4]])
    layer.b.grad = Tensor([-0.1])
    assert check_gradients(layer) == {"w": "ok", "b": "ok"}
    assert check_gradients(layer, vanishing=0.1, exploding=5) == {"w": "exploding", "b": "vanishing"}
    layer.w.grad = Tensor([[1e-300], [0]])
    layer.b.grad = Tensor([0])
    assert check_gradients(layer) == {"w": "vanishing", "b": "zero"}
    assert check_gradients(layer, vanishing=0)["w"] == "ok"


def test_empty_nonfinite_and_extreme_finite_gradients():
    layer = Linear(1, 0)
    layer.w.grad = Tensor.zeros((1, 0))
    assert check_gradients(layer) == {"w": "empty", "b": "missing"}
    layer = Linear(2, 1)
    layer.w.grad = Tensor([[1.5e308], [1.5e308]])
    for value in (math.inf, -math.inf, math.nan):
        layer.b.grad = Tensor([value])
        assert check_gradients(layer) == {"w": "exploding", "b": "nonfinite"}


@pytest.mark.parametrize("bad", [-1, math.inf, math.nan, True, "large"])
def test_thresholds_must_be_ordered_finite_nonnegative_numbers(bad):
    with pytest.raises(ValueError, match="exploding"):
        check_gradients(ReLU(), exploding=bad)
    with pytest.raises(ValueError, match="vanishing"):
        check_gradients(ReLU(), vanishing=bad)


def test_reversed_or_equal_thresholds_are_ambiguous():
    for upper in (1, 2):
        with pytest.raises(ValueError, match="greater"):
            check_gradients(ReLU(), vanishing=2, exploding=upper)


@pytest.mark.parametrize("inspect", [check_gradients, gradient_stats])
def test_malformed_gradients_include_parameter_path(inspect):
    model = Sequential(Linear(1, 1))
    model.layers[0].w.grad = Tensor([3])
    with pytest.raises(ValueError, match=r"shape \(1, 1\) for 0\.w, got \(1,\)"):
        inspect(model)
    model.layers[0].w.grad = 3.0
    with pytest.raises(TypeError, match=r"Tensor gradient for 0\.w, got float"):
        inspect(model)
