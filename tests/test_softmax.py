"""Probability normalization and its gradient along different axes."""

import math

import pytest

from milligrad import Softmax, Tensor, no_grad


def test_softmax_stays_finite_for_large_logits():
    x = Tensor([[1e16, 1e16], [-1000, 1000]])
    assert Softmax()(x).to_list() == [[0.5, 0.5], [0, 1]]


@pytest.mark.parametrize("axis", [0, -2])
def test_softmax_on_transpose_and_weighted_gradient(axis):
    x = Tensor([[0, math.log(3)], [0, 0]], requires_grad=True)
    p = Softmax(dim=axis)(x.transpose(0, 1))
    assert p.to_list()[0] == pytest.approx([0.25, 0.5])
    assert p.to_list()[1] == pytest.approx([0.75, 0.5])
    (p * Tensor([[4, 2], [0, 6]])).sum().backward()
    assert x.grad.to_list()[0] == pytest.approx([0.75, -0.75])
    assert x.grad.to_list()[1] == pytest.approx([-1, 1])


def test_softmax_preserves_scalar_and_empty_shapes():
    scalar = Tensor(2, requires_grad=True)
    p = scalar.softmax()
    assert p.shape == () and p.item() == 1
    p.backward()
    assert scalar.grad.item() == 0
    x = Tensor([], (2, 0), requires_grad=True)
    out = x.softmax()
    assert out.shape == x.shape
    out.sum().backward()
    assert x.grad.shape == x.shape


def test_softmax_backward_detects_edits_to_saved_probabilities():
    x = Tensor([1, 2], requires_grad=True)
    p = x.softmax()
    loss = p[0]
    p.detach().storage[0] = 0.5
    with pytest.raises(RuntimeError, match="modified"):
        loss.backward()
    assert x.grad is None


def test_softmax_respects_no_grad():
    x = Tensor([1, 2], requires_grad=True)
    with no_grad():
        y = x.softmax()
    assert not y.requires_grad and not y._prev
    assert sum(y.to_list()) == pytest.approx(1)


@pytest.mark.parametrize("axis, error", [(-3, ValueError), (2, ValueError), (1.5, TypeError)])
def test_softmax_rejects_invalid_axis(axis, error):
    with pytest.raises(error):
        Tensor.ones((2, 3)).softmax(axis=axis)
