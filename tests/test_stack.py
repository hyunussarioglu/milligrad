"""Batch equally shaped tensors and route gradients back to each input."""

import pytest

from milligrad import Tensor, no_grad


def test_stack_strided_views_in_logical_order():
    x = Tensor([[1, 2, 3], [4, 5, 6]], requires_grad=True)
    views = [x.transpose(0, 1)[1:], x[:, 2:0:-1]]
    batch = Tensor.stack(iter(views))
    assert batch.shape == (2, 2, 2)
    assert batch.is_contiguous()
    assert batch.to_list() == [[[2, 5], [3, 6]], [[3, 2], [6, 5]]]
    (batch * Tensor(list(range(1, 9)), batch.shape)).sum().backward()
    assert x.grad.to_list() == [[0, 7, 8], [0, 10, 11]]


def test_stack_repeated_scalar_and_constant():
    x = Tensor(2, requires_grad=True)
    square, constant = x * x, Tensor(5)
    batch = Tensor.stack([square, constant, square])
    assert batch.to_list() == [4, 5, 4]
    (batch * Tensor([1, 2, 3])).sum().backward()
    assert square.grad.shape == () and square.grad.item() == 4
    assert x.grad.item() == 16
    assert constant.grad is None


def test_stack_one_empty_tensor_preserves_trailing_dimensions():
    x = Tensor([], (2, 0, 3), requires_grad=True)
    batch = Tensor.stack([x])
    assert batch.shape == (1, 2, 0, 3)
    batch.sum().backward()
    assert x.grad.shape == x.shape


def test_stack_under_no_grad_creates_an_independent_copy():
    x = Tensor([1, 2, 3], requires_grad=True)
    with no_grad():
        batch = Tensor.stack([x, x])
    assert not batch.requires_grad and not batch._prev
    batch.storage[0] = 7
    assert x.to_list() == [1, 2, 3]
    assert batch.to_list() == [[7, 2, 3], [1, 2, 3]]


def test_stack_rejects_invalid_batches():
    with pytest.raises(ValueError, match="at least one"):
        Tensor.stack(iter([]))
    with pytest.raises(TypeError, match="Tensor"):
        Tensor.stack([Tensor(1), 2])
    with pytest.raises(ValueError, match="shape"):
        Tensor.stack([Tensor([1, 2]), Tensor([[1, 2]])])
