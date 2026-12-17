"""Regression tests for loss values, gradients, and input validation."""

import math

import pytest

from milligrad import CrossEntropyLoss, MSELoss, Tensor


def test_mse_requires_matching_shapes():
    with pytest.raises(ValueError, match="shape"):
        MSELoss()(Tensor([[1], [3]]), Tensor([1, 3]))


def test_mse_mean_and_gradient():
    pred = Tensor([[1], [3]], requires_grad=True)
    loss = MSELoss()(pred, Tensor([[2], [1]]))
    loss.backward()
    assert loss.item() == pytest.approx(2.5)
    assert pred.grad.to_list() == [[-1], [2]]


@pytest.mark.parametrize("shape", [(2,), (2, 2, 2), (0, 2), (2, 0)])
def test_cross_entropy_requires_nonempty_batched_logits(shape):
    with pytest.raises(ValueError, match="shape"):
        CrossEntropyLoss()(Tensor.zeros(shape), Tensor.zeros((shape[0],)))


@pytest.mark.parametrize("targets", [0, [0], [0, 1, 0], [[0, 1]], [[0, 1], [1, 0]]])
def test_cross_entropy_requires_one_label_per_row(targets):
    with pytest.raises(ValueError, match="shape"):
        CrossEntropyLoss()(Tensor.zeros((2, 2)), Tensor(targets))


@pytest.mark.parametrize("label", [-1, 2, 0.5, math.inf, math.nan])
def test_cross_entropy_rejects_invalid_indices(label):
    with pytest.raises(ValueError, match="class"):
        CrossEntropyLoss()(Tensor.zeros((1, 2)), Tensor([label]))


@pytest.mark.parametrize("labels", [1, [1], [[1]]])
def test_cross_entropy_preserves_small_loss_with_large_offset(labels):
    logits = Tensor([[1e16, 1e16]], requires_grad=True)
    loss = CrossEntropyLoss()(logits, Tensor(labels))
    loss.backward()
    assert loss.item() == pytest.approx(math.log(2))
    assert logits.grad.to_list() == [[0.5, -0.5]]


def test_cross_entropy_extreme_finite_logits():
    logits = Tensor([[1e308, -1e308]], requires_grad=True)
    loss = CrossEntropyLoss()(logits, Tensor([0]))
    loss.backward()
    assert loss.item() == 0.0
    assert logits.grad.to_list() == [[0, 0]]


def test_cross_entropy_strided_inputs():
    scores = Tensor([[math.log(3), 1], [0, 1]], requires_grad=True)
    labels = Tensor([[9, 0], [9, 1]])[:, 1:2]
    loss = CrossEntropyLoss()(scores.transpose(0, 1), labels)
    loss.backward()
    assert loss.item() == pytest.approx((math.log(4 / 3) + math.log(2)) / 2)
    assert scores.grad.to_list()[0] == pytest.approx([-0.125, 0.25])
    assert scores.grad.to_list()[1] == pytest.approx([0.125, -0.25])


def test_cross_entropy_large_batch_backward():
    batch_size = 1024
    logits = Tensor.zeros((batch_size, 2))
    logits.requires_grad = True
    loss = CrossEntropyLoss()(logits, Tensor.zeros((batch_size,)))
    loss.backward()
    assert loss.item() == pytest.approx(math.log(2))
    assert logits.grad.to_list() == [[-0.5 / batch_size, 0.5 / batch_size]] * batch_size
