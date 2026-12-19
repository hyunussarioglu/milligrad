"""Extrema, logical indices and unary derivatives on tensor views."""

import math

import pytest

from milligrad import Tensor, no_grad


@pytest.mark.parametrize("op, divisor", [(Tensor.sum, 1), (Tensor.mean, 4)])
def test_multi_axis_reduction_with_reversed_strides(op, divisor):
    x = Tensor(list(range(12)), (2, 3, 2), requires_grad=True)
    y = op(x[::-1, ::-1], axis=(-1, 0), keepdim=True)
    assert y.shape == (1, 3, 1)
    assert y.to_list() == [[[30 / divisor], [22 / divisor], [14 / divisor]]]
    (y * Tensor([4, 8, 12], y.shape)).sum().backward()
    assert x.grad.to_list() == [[[w / divisor] * 2 for w in (12, 8, 4)]] * 2


@pytest.mark.parametrize("op", [Tensor.sum, Tensor.mean])
def test_scalar_and_invalid_reduction_axes(op):
    x = Tensor([1, 2, 3])
    assert op(x).shape == () and op(x, keepdim=True).shape == (1,)
    assert op(Tensor(2), axis=-1).shape == ()
    for axes in (1, -2, (0, -1)):
        with pytest.raises(ValueError):
            op(x, axis=axes)


def test_empty_reduction_sums_to_zero_and_mean_is_undefined():
    x = Tensor([], (2, 0, 3), requires_grad=True)
    assert x.sum(axis=1).to_list() == [[0] * 3] * 2
    means = x.mean(axis=1)
    assert means.shape == (2, 3)
    assert all(math.isnan(v) for row in means.to_list() for v in row)
    means.sum().backward()
    assert x.grad.shape == x.shape


def test_first_gradient_does_not_alias_siblings_or_upstream_views():
    a = Tensor([[1, 2]], requires_grad=True)
    b = Tensor([[3, 4]], requires_grad=True)
    combined = a + b
    loss = combined.sum()
    loss.backward()
    a.grad.storage[1] = 10
    assert combined.grad.to_list() == b.grad.to_list() == [[1, 1]]
    loss.backward()
    assert a.grad.to_list() == [[2, 11]]
    assert b.grad.to_list() == [[2, 2]]
    assert combined.grad.to_list() == [[1, 1]]


def test_min_splits_ties_over_multiple_axes_of_a_transpose():
    x = Tensor([[[2, -1], [5, 3]], [[-1, -1], [0, 0]]], requires_grad=True)
    y = x.transpose(1, 2).min(axis=(0, -2), keepdim=True)
    assert y.to_list() == [[[-1, 0]]]
    (y * Tensor([9, -4])).sum().backward()
    assert x.grad.to_list() == [[[0, 3], [0, 0]], [[3, 3], [-2, -2]]]


def test_argmax_uses_first_logical_index_and_has_no_graph():
    x = Tensor([[2, 7, 7], [5, 1, 7]], requires_grad=True).transpose(0, 1)
    index = x.argmax()
    assert index.shape == () and index.item() == 2
    assert not index.requires_grad and not index._prev
    assert x.argmax(keepdim=True).to_list() == [[2]]
    assert x.argmax(axis=0).to_list() == [1, 2]
    assert x.argmax(axis=-1, keepdim=True).to_list() == [[1], [0], [0]]


@pytest.mark.parametrize("op", [Tensor.min, Tensor.max])
def test_nan_propagates_only_within_its_reduction_group(op):
    x = Tensor([[1, math.nan, 4, math.nan], [2, 2, 2, 2]], requires_grad=True)
    y = op(x, axis=1)
    assert math.isnan(y[0].item()) and y[1].item() == 2
    assert x.argmax(axis=1).to_list() == [1, 0]
    y.sum().backward()
    assert all(math.isnan(g) for g in x.grad[0].to_list())
    assert x.grad[1].to_list() == [0.25] * 4


@pytest.mark.parametrize("op", [Tensor.min, Tensor.max, Tensor.argmax])
def test_extreme_axes_and_empty_dimensions(op):
    scalar = Tensor(-2)
    for axis in (None, 0, -1):
        assert op(scalar, axis, keepdim=True).to_list() == (0 if op is Tensor.argmax else -2)
    x = Tensor.zeros((2, 0))
    assert op(x, axis=0).shape == (0,)
    for axis in (None, -1, -3, 2):
        with pytest.raises(ValueError):
            op(x, axis=axis)
    with pytest.raises(TypeError):
        op(x, axis=1.5)


def test_extrema_reject_duplicate_axes_and_argmax_requires_single_axis():
    x = Tensor.ones((2, 3))
    with pytest.raises(ValueError):
        x.min(axis=(-1, 1))
    with pytest.raises(TypeError):
        x.argmax(axis=(0, 1))


def test_softmax_on_empty_axis_still_propagates_gradients():
    x = Tensor([], (2, 0, 3), requires_grad=True)
    y = x.softmax(axis=1)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad.shape == x.shape


def test_abs_and_sqrt_on_a_reversed_view():
    x = Tensor([[0, -4, 9], [100, 16, -25]], requires_grad=True)
    y = abs(x[:, 2:0:-1]).sqrt()
    assert y.to_list() == [[3, 2], [5, 4]]
    (y * Tensor([[6, 4], [10, 8]])).sum().backward()
    assert x.grad.to_list() == [[0, -1, 1], [0, 1, -1]]


def test_abs_and_sqrt_boundary_values():
    x = Tensor([-1, 0, -0.0, math.inf, math.nan], requires_grad=True)
    x.abs().sum().backward()
    assert x.grad.to_list() == [-1, 0, 0, 1, 0]
    x.grad = None
    roots = x.sqrt()
    assert math.isnan(roots[0].item()) and math.isnan(roots[-1].item())
    roots.sum().backward()
    assert x.grad[1:4].to_list() == [math.inf, -math.inf, 0]
    assert math.isnan(x.grad[0].item()) and math.isnan(x.grad[-1].item())


@pytest.mark.parametrize("op, edit_output", [(Tensor.abs, False), (Tensor.sqrt, True), (Tensor.min, False)])
def test_untracked_results_and_saved_versions(op, edit_output):
    x = Tensor([1, 4], requires_grad=True)
    with no_grad():
        assert not op(x).requires_grad
    y = op(x)
    (y if edit_output else x).detach().storage[0] = 7
    with pytest.raises(RuntimeError, match="modified"):
        y.sum().backward()
    assert x.grad is None
