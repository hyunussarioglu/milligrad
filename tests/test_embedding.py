"""Embedding lookups, discrete inputs, and gradients for repeated rows."""

import math

import pytest

from milligrad import Tensor, no_grad
from milligrad.nn import Embedding


def test_strided_indices_gather_rows_and_accumulate_repeated_gradients():
    layer = Embedding(4, 2)
    assert layer.parameters() == [layer.weight]
    assert layer.weight.requires_grad
    for i in range(layer.weight.size):
        layer.weight.storage[i] = float(i)

    ids = Tensor([[2, 0, 1], [1, 2, 3]], requires_grad=True)
    out = layer(ids[:, ::-2])  # [[1, 2], [3, 1]]
    assert out.shape == (2, 2, 2)
    assert out.to_list() == [[[2, 3], [4, 5]], [[6, 7], [2, 3]]]
    assert out._prev == (layer.weight,)
    (out * Tensor(list(range(1, 9)), out.shape)).sum().backward()
    assert ids.grad is None
    assert layer.weight.grad.to_list() == [[0, 0], [8, 10], [3, 4], [5, 6]]


@pytest.mark.parametrize("padding_idx", [0, -1])
def test_padding_is_zero_initialized_and_receives_no_gradient(padding_idx):
    layer = Embedding(3, 2, padding_idx=padding_idx)
    pad = padding_idx % 3
    assert layer.weight[pad].to_list() == [0, 0]
    layer(Tensor([pad, 1, pad])).sum().backward()
    assert layer.weight.grad.to_list() == [[0, 0], [1, 1], [0, 0]]


def test_scalar_index_and_inference():
    layer = Embedding(3, 2)
    index = Tensor(1)
    with no_grad():
        out = layer(index)
    assert out.shape == (2,)
    assert out.to_list() == layer.weight[1].to_list()
    assert not out.requires_grad and not out._prev
    layer(index).sum().backward()
    assert layer.weight.grad.to_list() == [[0, 0], [1, 1], [0, 0]]


def test_backward_uses_the_row_ids_from_the_forward_pass():
    layer = Embedding(2, 1)
    ids = Tensor([1, 1])
    loss = layer(ids).sum()
    ids.storage[0] = 0
    loss.backward()
    assert layer.weight.grad.to_list() == [[0], [2]]


def test_empty_indices_preserve_all_dimensions():
    layer = Embedding(2, 3)
    out = layer(Tensor.zeros((2, 0, 4)))
    assert out.shape == (2, 0, 4, 3)
    out.sum().backward()
    assert layer.weight.grad.to_list() == [[0, 0, 0], [0, 0, 0]]


@pytest.mark.parametrize("index", [-1, 3, 1.5, math.inf, math.nan])
def test_invalid_id(index):
    with pytest.raises(ValueError, match="index"):
        Embedding(3, 2)(Tensor([0, index]))


@pytest.mark.parametrize("args", [(0, 2), (3, -1), (3, 1.5), (3, 2, -4), (3, 2, 3), (3, 2, 0.5)])
def test_invalid_configuration(args):
    with pytest.raises(ValueError):
        Embedding(*args)
