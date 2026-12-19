"""Flatten uses logical order and reuses storage when possible."""

import pytest

from milligrad import Flatten, Tensor


def test_default_flatten_keeps_batch_and_offset():
    x = Tensor(list(range(12)), (3, 2, 2), requires_grad=True)
    flat = Flatten()(x[1:])
    assert flat.shape == (2, 4) and flat.storage is x.storage
    assert flat.to_list() == [[4, 5, 6, 7], [8, 9, 10, 11]]
    assert flat.flatten().shape == (8,)
    flat[0, 2].backward()
    assert x.grad.flatten().to_list() == [0] * 6 + [1] + [0] * 5


def test_partial_flatten_of_reversed_transposed_view():
    x = Tensor(list(range(12)), (1, 2, 3, 2), requires_grad=True)
    y = Flatten(-3, -2)(x[:, ::-1].transpose(1, 2))
    assert y.shape == (1, 6, 2)
    assert y[0, :, 0].to_list() == [6, 0, 8, 2, 10, 4]
    y[0, 2, 1].backward()
    assert x.grad[0, 1, 1, 1].item() == x.grad.sum().item() == 1


def test_flatten_scalar_empty_and_one_dimension():
    x = Tensor(3, requires_grad=True)
    assert x.flatten().shape == (1,)
    x.flatten().backward()
    assert x.grad.item() == 1
    empty = Tensor([], (4, 0, 3), requires_grad=True)
    assert empty.flatten(1).shape == (4, 0)
    assert empty.flatten(0, 0) is empty
    empty.flatten().sum().backward()
    assert empty.grad.shape == empty.shape


@pytest.mark.parametrize("dims", [(2, 1), (-4, 0), (1, 3)])
def test_flatten_checks_axes(dims):
    with pytest.raises(ValueError):
        Flatten(*dims)(Tensor.ones((2, 3, 4)))


def test_flatten_rejects_boolean_axes():
    with pytest.raises(TypeError):
        Flatten(True)
