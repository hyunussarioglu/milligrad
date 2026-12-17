"""Regression tests for slicing strided tensor views."""

import pytest

from milligrad.engine import Tensor


@pytest.mark.parametrize("index", [slice(None, None, -1), slice(5, 0, -2), slice(1, 4, -1)])
def test_negative_step_matches_python(index):
    values = list(range(7))
    view = Tensor(values)[index]
    assert view.shape == (len(values[index]),)
    assert view.to_list() == values[index]


def test_nested_integer_index_uses_parent_coordinates():
    x = Tensor([1, 2, 3], requires_grad=True)
    x[1:][0].backward()
    assert x.grad.to_list() == [0, 1, 0]


def test_nested_slices_with_offset_and_step():
    x = Tensor(list(range(7)), requires_grad=True)
    view = x[1::2]
    (view[1:] * Tensor([2, 3])).sum().backward()
    assert view.grad.to_list() == [0, 2, 3]
    assert x.grad.to_list() == [0, 0, 0, 2, 0, 3, 0]


def test_slice_of_transpose_with_integer_axis():
    x = Tensor([[1, 2, 3], [4, 5, 6]], requires_grad=True)
    y = x.transpose(0, 1)[1:, -1]
    assert y.to_list() == [5, 6]
    (y * Tensor([2, 3])).sum().backward()
    assert x.grad.to_list() == [[0, 0, 0], [0, 2, 3]]


def test_reversed_rows_with_implicit_trailing_axis():
    x = Tensor([[1, 2], [3, 4], [5, 6]], requires_grad=True)
    y = x[::-1][::2]
    assert y.to_list() == [[5, 6], [1, 2]]
    (y * Tensor([[1, 2], [3, 4]])).sum().backward()
    assert x.grad.to_list() == [[3, 4], [0, 0], [1, 2]]
