"""Regression tests for views and backward graph traversal."""

import math
import sys

import pytest

from milligrad import Tensor


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


@pytest.mark.parametrize("view, rows", [
    (lambda x: x.transpose(0, 1), [[1, 4], [2, 5], [3, 6]]),
    (lambda x: x[1:], [[4, 5, 6]]),
    (lambda x: x[:, ::2], [[1, 3], [4, 6]]),
], ids=["transpose", "offset", "step"])
@pytest.mark.parametrize("operation, value, derivative", [
    (Tensor.exp, math.exp, math.exp),
    (Tensor.log, math.log, lambda x: 1 / x),
    (lambda t: t ** 2, lambda x: x ** 2, lambda x: 2 * x),
    (Tensor.tanh, math.tanh, lambda x: 1 - math.tanh(x) ** 2),
    (Tensor.sigmoid, sigmoid, lambda x: sigmoid(x) * (1 - sigmoid(x))),
], ids=["exp", "log", "pow", "tanh", "sigmoid"])
def test_unary_view_values_and_gradients(view, rows, operation, value, derivative):
    x = Tensor([[1, 2, 3], [4, 5, 6]], requires_grad=True)
    y = operation(view(x))
    assert y.shape == (len(rows), len(rows[0]))
    for actual, row in zip(y.to_list(), rows):
        assert actual == pytest.approx([value(v) for v in row])

    # Each input value also identifies its position in the original tensor.
    (y * Tensor(rows)).sum().backward()
    expected = [0.0] * x.size
    for row in rows:
        for v in row:
            expected[v - 1] = v * derivative(v)
    assert x.grad.reshape((x.size,)).to_list() == pytest.approx(expected)


def test_sigmoid_of_extreme_values():
    x = Tensor([-1000, 0, 1000], requires_grad=True)
    out = x[::-1].sigmoid()
    assert out.to_list() == [1, 0.5, 0]
    out.sum().backward()
    assert x.grad.to_list() == [0, 0.25, 0]


def test_zero_power_is_constant_even_at_zero():
    x = Tensor([0, 1, -1], requires_grad=True)
    out = x ** 0
    assert out.to_list() == [1, 1, 1]
    out.sum().backward()
    assert x.grad.to_list() == [0, 0, 0]


def test_broadcast_over_empty_batch_gives_zero_gradient():
    row = Tensor([[1, 2]], requires_grad=True)
    empty_batch = Tensor.zeros((0, 2))
    (row * empty_batch).sum().backward()
    assert row.grad.shape == row.shape
    assert row.grad.to_list() == [[0, 0]]


def test_repeated_backward_accumulates_only_at_leaves():
    x = Tensor(2.0, requires_grad=True)
    square = x * x
    loss = 3 * square
    loss.backward()
    assert x.grad.item() == 12
    loss.backward()
    assert x.grad.item() == 24
    assert square.grad.item() == 3

    x.grad = None
    (square + square * 2).backward()
    assert x.grad.item() == 12


def test_backward_on_leaf_preserves_shape_and_accumulates():
    x = Tensor([[2.0]], requires_grad=True)
    x.backward()
    x.backward()
    assert x.grad.to_list() == [[2.0]]


def test_gradient_tracking_can_start_on_a_view():
    data = Tensor([2, 4])
    x = data[0]
    x.requires_grad = True
    loss = 3 * (x * x)
    loss.backward()
    loss.backward()
    assert x.grad.item() == 24
    assert data.grad is None


def test_backward_on_deep_graph():
    x = Tensor(1.0, requires_grad=True)
    y = x
    for _ in range(sys.getrecursionlimit() + 10):
        y = y + 1
    y.backward()
    assert x.grad.item() == 1
