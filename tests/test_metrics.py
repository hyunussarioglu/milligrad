"""Classification scores, aggregation across batches and input validation."""

import math
import weakref

import pytest

from milligrad.engine import Tensor
from milligrad.metrics import (
    ClassificationMetrics, accuracy, confusion_matrix, f1_score, precision, recall,
)


def test_confusion_matrix_has_actual_rows_and_predicted_columns():
    predictions = Tensor([0, 0, 1, 1, 1, 2, 1])
    targets = Tensor([0, 0, 0, 1, 1, 1, 2])
    assert confusion_matrix(predictions, targets).to_list() == [
        [2, 1, 0], [0, 2, 1], [0, 1, 0],
    ]
    assert accuracy(predictions, targets) == 4 / 7


@pytest.mark.parametrize("metric, scores", [
    (precision, [1, 1 / 2, 0]),
    (recall, [2 / 3, 2 / 3, 0]),
    (f1_score, [4 / 5, 4 / 7, 0]),
])
def test_averaging_uses_per_class_scores_and_target_support(metric, scores):
    predictions = Tensor([0, 0, 1, 1, 1, 2, 1])
    targets = Tensor([0, 0, 0, 1, 1, 1, 2])
    assert metric(predictions, targets, average=None) == pytest.approx(scores)
    assert metric(predictions, targets) == pytest.approx(sum(scores) / 3)
    assert metric(predictions, targets, average="micro") == 4 / 7
    weighted = sum(s * n for s, n in zip(scores, [3, 3, 1])) / 7
    assert metric(predictions, targets, average="weighted") == pytest.approx(weighted)


def test_absent_classes_and_zero_denominators_contribute_zero():
    predictions, targets = Tensor([0, 2]), Tensor([0, 1])
    for metric in (precision, recall, f1_score):
        assert metric(predictions, targets, num_classes=4, average=None) == [1, 0, 0, 0]
        assert metric(predictions, targets, num_classes=4) == 0.25
    assert recall(Tensor([0]), Tensor([1])) == 0.0
    assert f1_score(Tensor([0]), Tensor([0]), num_classes=100_000) == 1 / 100_000


def test_strided_logits_first_tie_and_column_targets_leave_no_graph():
    metrics = ClassificationMetrics()
    scores = Tensor([[5, 1], [5, 3], [0, 2]], requires_grad=True).transpose(0, 1)
    targets = Tensor([[9, 0], [9, 1]], requires_grad=True)[:, 1:]
    refs = weakref.ref(scores), weakref.ref(targets)
    metrics.update(scores, targets)
    del scores, targets
    assert all(ref() is None for ref in refs)
    matrix = metrics.confusion_matrix()
    assert not matrix.requires_grad and not matrix._prev
    assert matrix.to_list() == [[1, 0, 0], [0, 1, 0], [0, 0, 0]]
    assert metrics.compute() == dict(accuracy=1, precision=2 / 3, recall=2 / 3, f1_score=2 / 3)


def test_streaming_uses_global_counts_as_new_classes_appear():
    metrics = ClassificationMetrics()
    metrics.update(Tensor([0, 0, 0]), Tensor([0, 0, 0]))
    assert metrics.compute()["recall"] == 1
    metrics.update(Tensor([2]), Tensor(0))
    assert metrics.confusion_matrix().to_list() == [[3, 0, 1], [0, 0, 0], [0, 0, 0]]
    assert metrics.compute() == pytest.approx(dict(
        accuracy=3 / 4, precision=1 / 3, recall=1 / 4, f1_score=2 / 7,
    ))
    metrics.reset()
    with pytest.raises(ValueError, match="samples"):
        metrics.compute()
    with pytest.raises(ValueError, match="samples"):
        metrics.confusion_matrix()
    metrics.update(Tensor([[0, 1]]), Tensor(1))
    assert metrics.confusion_matrix().shape == (2, 2)


def test_mixed_batches_validate_class_range_before_updating():
    metrics = ClassificationMetrics()
    metrics.update(Tensor([2]), Tensor(1))
    with pytest.raises(ValueError, match="classes"):
        metrics.update(Tensor([[0, 1]]), Tensor(1))
    metrics.update(Tensor([[1, 0, 0]]), Tensor(0))
    with pytest.raises(ValueError, match="classes"):
        metrics.update(Tensor.zeros((1, 4)), Tensor(0))
    with pytest.raises(ValueError, match="outside"):
        metrics.update(Tensor([1, 3]), Tensor([1, 1]))
    assert metrics.confusion_matrix().to_list() == [[1, 0, 0], [0, 0, 1], [0, 0, 0]]


@pytest.mark.parametrize("label", [-1, 0.5, math.inf, math.nan, 2])
def test_invalid_class_ids(label):
    with pytest.raises(ValueError, match="Class ID"):
        accuracy(Tensor([[0, 1]]), Tensor(label))
    with pytest.raises(ValueError, match="Class ID"):
        confusion_matrix(Tensor([label]), Tensor(0), 2)


@pytest.mark.parametrize("predictions, targets", [
    ([], []), ([[]], [0]), ([[[1]]], [0]), ([1, 2], 1), ([1, 2], [1]),
    ([1, 2], [[1, 2]]), ([[math.nan, 0]], 1), ([[0, math.inf]], 0),
])
def test_invalid_metric_inputs(predictions, targets):
    with pytest.raises(ValueError):
        accuracy(Tensor(predictions), Tensor(targets))


@pytest.mark.parametrize("bad", [-1, 0, True, 1.5])
def test_invalid_class_count(bad):
    with pytest.raises(ValueError, match="num_classes"):
        ClassificationMetrics(bad)


def test_invalid_metric_options_and_types():
    with pytest.raises(ValueError, match="average"):
        precision(Tensor([0]), Tensor([0]), average="invalid")
    with pytest.raises(TypeError, match="tensors"):
        accuracy([1], Tensor(1))
    with pytest.raises(ValueError, match="classes"):
        confusion_matrix(Tensor([[0, 1]]), Tensor(1), 3)
