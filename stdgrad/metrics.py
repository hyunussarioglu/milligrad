"""Single-label classification metrics computed without building an autograd graph."""

import math
from collections import Counter
from typing import Literal, TypedDict, overload

from stdgrad.engine import Tensor


_Average = Literal["macro", "micro", "weighted"]


class _ClassScores(TypedDict):
    accuracy: float
    precision: list[float]
    recall: list[float]
    f1_score: list[float]


def _class_id(value: float, limit: int | None) -> int:
    if not math.isfinite(value) or value < 0 or value != int(value):
        raise ValueError("Class IDs must be finite nonnegative integers")
    if limit is not None and value >= limit:
        raise ValueError(f"Class ID {value} is outside [0, {limit})")
    return int(value)


class ClassificationMetrics:
    """Accumulate counts across batches, retaining neither tensors nor gradients.

    Class IDs infer the range from zero through the largest observed ID. Supply
    num_classes to include absent classes. Logits also fix the number of classes.
    """

    def __init__(self, num_classes: int | None = None) -> None:
        if num_classes is not None and (type(num_classes) is not int or num_classes < 1):
            raise ValueError("num_classes must be a positive integer or None")
        self._configured = num_classes
        self.reset()

    def reset(self) -> None:
        """Forget all counts and any inferred class range."""
        self._counts: Counter[tuple[int, int]] = Counter()
        self._limit = self._configured
        self._size = self._configured or 0

    def update(self, predictions: Tensor, targets: Tensor) -> None:
        """Count (N,) predicted IDs or (N, C) logits against one target ID per row."""
        if not isinstance(predictions, Tensor) or not isinstance(targets, Tensor):
            raise TypeError("predictions and targets must be tensors")
        if predictions.ndim not in (1, 2) or not predictions.size:
            raise ValueError("Expected nonempty predictions of shape (N,) or (N, C), "
                             f"got {predictions.shape}")
        n = predictions.shape[0]
        if targets.shape not in ((n,), (n, 1)) and not (n == 1 and targets.ndim == 0):
            raise ValueError(f"Expected one target per prediction, with shape ({n},) or ({n}, 1), "
                             f"got {targets.shape}")

        limit = self._limit
        if predictions.ndim == 2:
            width = predictions.shape[1]
            if (limit is not None and width != limit) or width < self._size:
                expected = str(limit) if limit is not None else f"at least {self._size}"
                raise ValueError(f"Expected logits for {expected} classes, got {width}")
            if not all(map(math.isfinite, predictions._values())):
                raise ValueError("Logits must be finite")
            limit = width
            predictions = predictions.argmax(axis=1)

        # Validate the whole batch before changing the accumulated counts.
        batch: Counter[tuple[int, int]] = Counter()
        size = limit or self._size
        for target, prediction in zip(targets._values(), predictions._values()):
            actual = _class_id(target, limit)
            predicted = _class_id(prediction, limit)
            batch[actual, predicted] += 1
            size = max(size, actual + 1, predicted + 1)
        self._counts.update(batch)
        self._limit = limit
        self._size = size

    def confusion_matrix(self) -> Tensor:
        """Return a fresh count matrix with actual rows and predicted columns."""
        if not self._counts:
            raise ValueError("No samples to score")
        result = Tensor.zeros((self._size, self._size))
        for (actual, predicted), count in self._counts.items():
            result.storage[actual * self._size + predicted] = float(count)
        return result

    @overload
    def compute(self, *, average: _Average = "macro") -> dict[str, float]: ...

    @overload
    def compute(self, *, average: None) -> _ClassScores: ...

    def compute(self, *, average: _Average | None = "macro") -> dict[str, float] | _ClassScores:
        """Return accuracy and precision, recall and F1 over all samples.

        Use 'macro' for equal class weights, 'weighted' for target frequencies,
        'micro' for global counts or None for scores in class ID order. Accuracy
        is always global. Undefined per-class scores are zero.
        """
        if average not in ("macro", "weighted", "micro", None):
            raise ValueError("average must be 'macro', 'weighted', 'micro' or None")
        if not self._counts:
            raise ValueError("No samples to score")
        support: Counter[int] = Counter()
        predicted: Counter[int] = Counter()
        hits: Counter[int] = Counter()
        for (i, j), count in self._counts.items():
            support[i] += count
            predicted[j] += count
            if i == j:
                hits[i] += count
        total = sum(support.values())
        accuracy = sum(hits.values()) / total

        def score(denominator, factor=1):
            # Each example contributes exactly one prediction and one target.
            if average == "micro":
                return accuracy
            # Only classes with hits can have nonzero scores or need division.
            scores = {i: factor * count / denominator[i] for i, count in hits.items()}
            if average is None:
                return [scores.get(i, 0.0) for i in range(self._size)]
            if average == "weighted":
                return sum(value * support[i] for i, value in scores.items()) / total
            return sum(scores.values()) / self._size

        return {
            "accuracy": accuracy,
            "precision": score(predicted),
            "recall": score(support),
            "f1_score": score(predicted + support, 2),
        }


def _batch(predictions: Tensor, targets: Tensor, num_classes: int | None = None) -> ClassificationMetrics:
    metrics = ClassificationMetrics(num_classes)
    metrics.update(predictions, targets)
    return metrics


def accuracy(predictions: Tensor, targets: Tensor) -> float:
    """Return the fraction of correct predictions."""
    return _batch(predictions, targets).compute()["accuracy"]


@overload
def precision(predictions: Tensor, targets: Tensor, *, num_classes: int | None = None,
              average: _Average = "macro") -> float: ...


@overload
def precision(predictions: Tensor, targets: Tensor, *, num_classes: int | None = None,
              average: None) -> list[float]: ...


def precision(predictions: Tensor, targets: Tensor, *, num_classes: int | None = None,
              average: _Average | None = "macro") -> float | list[float]:
    """Return true positives divided by predicted positives for each class, then average."""
    return _batch(predictions, targets, num_classes).compute(average=average)["precision"]


@overload
def recall(predictions: Tensor, targets: Tensor, *, num_classes: int | None = None,
           average: _Average = "macro") -> float: ...


@overload
def recall(predictions: Tensor, targets: Tensor, *, num_classes: int | None = None,
           average: None) -> list[float]: ...


def recall(predictions: Tensor, targets: Tensor, *, num_classes: int | None = None,
           average: _Average | None = "macro") -> float | list[float]:
    """Return true positives divided by actual positives for each class, then average."""
    return _batch(predictions, targets, num_classes).compute(average=average)["recall"]


@overload
def f1_score(predictions: Tensor, targets: Tensor, *, num_classes: int | None = None,
             average: _Average = "macro") -> float: ...


@overload
def f1_score(predictions: Tensor, targets: Tensor, *, num_classes: int | None = None,
             average: None) -> list[float]: ...


def f1_score(predictions: Tensor, targets: Tensor, *, num_classes: int | None = None,
             average: _Average | None = "macro") -> float | list[float]:
    """Return the harmonic mean of precision and recall for each class, then average."""
    return _batch(predictions, targets, num_classes).compute(average=average)["f1_score"]


def confusion_matrix(predictions: Tensor, targets: Tensor, num_classes: int | None = None) -> Tensor:
    """Return counts indexed by actual class first, then predicted class."""
    return _batch(predictions, targets, num_classes).confusion_matrix()
