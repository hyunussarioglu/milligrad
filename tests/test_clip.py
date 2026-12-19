"""Clipping must preserve gradient references and touch each shared slot once."""

import math

import pytest

from milligrad.clip import clip_grad_norm_, clip_grad_value_
from milligrad.engine import Tensor


def parameter(grad):
    p = Tensor.zeros(grad.shape)
    p.grad = grad
    return p


@pytest.mark.parametrize("order, norm", [
    (0.5, (math.sqrt(3) + 2) ** 2), (1, 7), (2, 5), (3, 91 ** (1 / 3)), (math.inf, 4),
])
def test_global_norm_returns_original_value_and_scales_once(order, norm):
    x = Tensor([3], requires_grad=True)
    y = Tensor(-4, requires_grad=True)
    ((x ** 2 + y ** 2).sum() / 2).backward()
    gx = x.grad
    params = iter([x, Tensor(2), x, y])
    assert clip_grad_norm_(params, 2, order) == pytest.approx(norm)
    scale = 2 / (norm + 1e-6)
    assert x.grad is gx and not gx.requires_grad and not gx._prev
    assert [gx.item(), y.grad.item()] == pytest.approx([3 * scale, -4 * scale])
    assert x.item() == 3 and y.item() == -4


def test_shared_views_contribute_once_and_unrelated_slots_stay_untouched():
    base = Tensor([100, 3, -4, 12, 200])
    repeated = Tensor(base.storage, (3,), strides=(0,), offset=2)
    params = [parameter(view) for view in (base[1:3], base[3:1:-1], repeated)]
    assert clip_grad_norm_(params, 1) == pytest.approx(13)
    scale = 1 / (13 + 1e-6)
    assert base.to_list() == pytest.approx([100, 3 * scale, -4 * scale, 12 * scale, 200])
    assert base.storage.version == 3


def test_value_clipping_of_strided_view_invalidates_saved_values():
    base = Tensor([[100, -8, 200, 1], [300, 7, 400, -3]], requires_grad=True)
    saved = (base ** 2).sum()
    view = base[:, 1::2].transpose(0, 1)
    p = parameter(view)
    assert clip_grad_value_(p, 2) is None
    assert p.grad is view
    assert base.to_list() == [[100, -2, 200, 1], [300, 2, 400, -2]]
    with pytest.raises(RuntimeError, match="modified"):
        saved.backward()


def test_large_finite_norm_does_not_overflow_when_squaring():
    a, b = parameter(Tensor(3e200)), parameter(Tensor(-4e200))
    assert clip_grad_norm_([a, b], 1) == pytest.approx(5e200)
    assert [a.grad.item(), b.grad.item()] == pytest.approx([0.6, -0.8])


def test_tiny_clip_factor_preserves_representable_result():
    p = parameter(Tensor(-1e308))
    assert clip_grad_norm_(p, 1e-30) == 1e308
    assert p.grad.item() == pytest.approx(-1e-30, abs=0)


def test_fractional_norm_avoids_overflow_in_intermediate_root():
    p = parameter(Tensor([2 ** -1000, 2 ** -1000]))
    assert clip_grad_norm_(p, 2 ** 201, 1 / 1200) == pytest.approx(2 ** 200)


def test_zero_limits_and_empty_or_missing_gradients():
    unused = Tensor(1)
    assert clip_grad_norm_([], 1) == 0
    assert clip_grad_norm_([unused, parameter(Tensor([]))], 1) == 0
    assert clip_grad_value_(unused, 0) is None and unused.grad is None
    p = parameter(Tensor([1, -2]))
    assert clip_grad_norm_(p, 10) == pytest.approx(math.sqrt(5))
    assert p.grad.to_list() == [1, -2]
    clip_grad_norm_(p, 0)
    assert p.grad.to_list() == [0, 0]


@pytest.mark.parametrize("clip", [clip_grad_norm_, clip_grad_value_])
@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan])
def test_nonfinite_gradients_fail_before_any_write(clip, bad):
    a, b = parameter(Tensor(10)), parameter(Tensor([1, bad]))
    with pytest.raises(RuntimeError, match="non-finite"):
        clip([a, b], 1)
    assert a.grad.item() == 10
    assert a.grad.storage.version == b.grad.storage.version == 0


def test_nonfinite_norm_can_be_allowed_explicitly():
    p = parameter(Tensor([2, math.inf]))
    assert clip_grad_norm_(p, 1, error_if_nonfinite=False) == math.inf
    assert p.grad[0].item() == 0 and math.isnan(p.grad[1].item())


@pytest.mark.parametrize("limit", [-1, True, math.inf, math.nan])
def test_invalid_limits(limit):
    with pytest.raises(ValueError):
        clip_grad_norm_([], limit)
    with pytest.raises(ValueError):
        clip_grad_value_([], limit)


@pytest.mark.parametrize("order", [0, -2, True, math.nan, -math.inf])
def test_invalid_norm_type(order):
    with pytest.raises(ValueError, match="norm_type"):
        clip_grad_norm_([], 1, order)


def test_invalid_arguments_fail_before_writes():
    p = parameter(Tensor(7))
    with pytest.raises(TypeError):
        clip_grad_norm_(p, 1, error_if_nonfinite=1)
    with pytest.raises(TypeError):
        clip_grad_value_([p, 42], 1)
    wrong = Tensor.zeros((3,))
    wrong.grad = Tensor([1])
    with pytest.raises(ValueError, match="shape"):
        clip_grad_norm_([p, wrong], 1)
    assert p.grad.item() == 7
