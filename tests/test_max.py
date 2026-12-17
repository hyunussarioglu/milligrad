"""Gradients of max reductions with shared maxima."""

import pytest

from milligrad import Tensor


def test_max_over_broadcast_copies_preserves_scalar_gradient():
    x = Tensor(2.0, requires_grad=True)
    (x * Tensor.ones((2,))).max().backward()
    assert x.grad.item() == 1


@pytest.mark.parametrize("keepdim", [False, True])
def test_max_splits_each_rows_gradient_between_its_maxima(keepdim):
    x = Tensor([[1, 1, 4, 4], [0, -2, 5, 1], [2, 2, 2, 1]], requires_grad=True)
    y = x.max(axis=-1, keepdim=keepdim)
    assert y.shape == ((3, 1) if keepdim else (3,))
    assert y.reshape((3,)).to_list() == [4, 5, 2]
    (y * Tensor([6, 3, -6], y.shape)).sum().backward()
    assert x.grad.to_list() == [[0, 0, 3, 3], [0, 0, 3, 0], [-2, -2, -2, 0]]


def test_max_over_multiple_axes_of_a_strided_view():
    x = Tensor([[[1, 4], [5, 3]], [[4, 4], [0, 5]]], requires_grad=True)
    y = x.transpose(1, 2).max(axis=(0, 1))
    assert y.to_list() == [4, 5]
    (y * Tensor([9, -4])).sum().backward()
    assert x.grad.to_list() == [[[0, 3], [-2, 0]], [[3, 3], [0, -2]]]
