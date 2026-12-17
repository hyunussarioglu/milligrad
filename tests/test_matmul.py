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
