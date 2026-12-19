"""Vector promotion, batch broadcasting and gradients for @."""

import pytest

from milligrad import Tensor


@pytest.mark.parametrize("left, right, result, grad_left, grad_right", [
    ([2, 3], [4, 5], 23, [4, 5], [2, 3]),
    ([[1, 2], [3, 4]], [2, 3], [8, 18], [[2, 3], [2, 3]], [4, 6]),
    ([2, 3], [[1, 2], [3, 4]], [11, 16], [3, 7], [[2, 2], [3, 3]]),
    ([[[1, 2]], [[3, 4]]], [2, 3], [[8], [18]], [[[2, 3]], [[2, 3]]], [4, 6]),
    ([2, 3], [[[1], [2]], [[3], [4]]], [[8], [18]], [4, 6], [[[2], [3]], [[2], [3]]]),
], ids=["dot", "matrix-vector", "vector-matrix", "batch-vector", "vector-batch"])
def test_vector_matmul(left, right, result, grad_left, grad_right):
    a = Tensor(left, requires_grad=True)
    b = Tensor(right, requires_grad=True)
    out = a @ b
    assert out.to_list() == result
    (out if out.ndim == 0 else out.sum()).backward()
    assert a.grad.to_list() == grad_left
    assert b.grad.to_list() == grad_right


@pytest.mark.parametrize("left, right", [
    ([1, 2], [3]), ([[1, 2]], [3]), ([1, 2], [[3]]), (1, [2]), ([2], 1),
])
def test_invalid_matmul_operands(left, right):
    with pytest.raises(ValueError):
        Tensor(left) @ Tensor(right)


def test_dot_products_accumulate_left_to_right():
    # Python 3.12's compensated sum would produce 1 instead of 0 here.
    a = Tensor([[1e16, 1, -1e16], [1, 2, 3]])
    assert (a @ Tensor.ones((3, 2))).to_list() == [[0, 0], [6, 6]]
    assert (a @ Tensor.ones((3,))).to_list() == [0, 6]


def test_reversed_offset_views_and_transposed_columns():
    a = Tensor([[9, 1, 2, 3], [9, 4, 5, 6]], requires_grad=True)
    b = Tensor([[7, 8, 9, 20], [10, 11, 12, 20]], requires_grad=True)
    out = a[::-1, :0:-1] @ b[:, 2::-1].transpose(0, 1)
    assert out.to_list() == [[122, 167], [50, 68]]

    (out * Tensor([[1, 2], [3, 4]])).sum().backward()
    assert a.grad.to_list() == [[0, 61, 68, 75], [0, 27, 30, 33]]
    assert b.grad.to_list() == [[7, 11, 15, 0], [12, 18, 24, 0]]


def test_broadcast_batches_with_zero_inner_strides():
    a = Tensor([2, 3], (2, 1, 2, 3), strides=(-1, 0, 0, 0), offset=1, requires_grad=True)
    b = Tensor([5, 7], (1, 2, 3, 2), strides=(0, 1, 0, 0), requires_grad=True)
    out = a @ b
    assert out.shape == (2, 2, 2, 2)
    assert out.reshape((4, 4)).to_list() == [[v] * 4 for v in [45, 63, 30, 42]]
    out.sum().backward()
    assert a.grad.shape == a.shape and a.grad.reshape((a.size,)).to_list() == [24] * a.size
    assert b.grad.shape == b.shape and b.grad.reshape((b.size,)).to_list() == [10] * b.size


@pytest.mark.parametrize("left, right, result", [
    ((2, 0), (0, 3), (2, 3)),
    ((0, 2), (2, 3), (0, 3)),
    ((2, 3), (3, 0), (2, 0)),
    ((0, 2, 3), (1, 3, 4), (0, 2, 4)),
])
def test_empty_dimensions(left, right, result):
    a, b = Tensor.ones(left), Tensor.ones(right)
    a.requires_grad = b.requires_grad = True
    out = a @ b
    assert out.shape == result and out.to_list() == Tensor.zeros(result).to_list()
    out.sum().backward()
    assert a.grad.shape == left and a.grad.to_list() == Tensor.zeros(left).to_list()
    assert b.grad.shape == right and b.grad.to_list() == Tensor.zeros(right).to_list()
