"""Read parameter values and gradients without modifying a training run."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from stdgrad._state import nonnegative
from stdgrad.engine import Tensor
from stdgrad.nn import Module


@dataclass(frozen=True)
class TensorStats:
    """A snapshot of logical elements, including repeated values in a view.

    count includes all elements. min, max, mean and population standard
    deviation describe the finite elements and are NaN if there are none.
    norm is the L2 norm of the entire tensor, zero for an empty tensor.
    nonfinite counts NaNs and infinities.
    """

    shape: tuple[int, ...]
    count: int
    min: float
    max: float
    mean: float
    std: float
    norm: float
    nonfinite: int


def tensor_stats(tensor: Tensor) -> TensorStats:
    """Summarize a tensor in logical order without building an autograd graph."""
    if not isinstance(tensor, Tensor):
        raise TypeError("tensor_stats expects a Tensor")

    low, high = math.inf, -math.inf
    nonfinite = 0
    norm = 0.0
    for value in tensor._values():
        if math.isfinite(value):
            low = min(low, value)
            high = max(high, value)
        else:
            nonfinite += 1
            norm += abs(value)

    count = tensor.size
    finite = count - nonfinite
    if count and not nonfinite:
        # Divide before squaring, even for tiny subnormal gradients.
        scale = max(abs(low), abs(high))
        if scale:
            norm = scale * math.sqrt(math.fsum((v / scale) ** 2 for v in tensor._values()))

    if not finite:
        low = high = mean = std = math.nan
    elif low == high:
        mean, std = low, 0.0
    else:
        # Center same-sign values first to preserve small differences. Sum
        # before scaling whenever possible so opposite signs cancel exactly.
        origin = low if low > 0 else high if high < 0 else 0.0
        scale = max(high - origin, origin - low)

        def centered() -> Iterable[float]:
            return (v - origin for v in tensor._values() if math.isfinite(v))

        try:
            delta = math.fsum(centered()) / finite
        except OverflowError:
            delta = scale * (math.fsum(v / scale for v in centered()) / finite)
        mean = origin + delta
        avg = delta / scale
        std = scale * math.sqrt(math.fsum((v / scale - avg) ** 2 for v in centered()) / finite)
    return TensorStats(tensor.shape, count, low, high, mean, std, norm, nonfinite)


def _parameters(model: Module) -> Iterable[tuple[str, Tensor]]:
    if not isinstance(model, Module):
        raise TypeError("model must be a Module")
    return model.named_parameters()


def parameter_stats(model: Module) -> dict[str, TensorStats]:
    """Summarize each unique parameter, including frozen ones, under its first name."""
    return {name: tensor_stats(param) for name, param in _parameters(model)}


def _gradient(name: str, param: Tensor) -> Tensor | None:
    grad = param.grad
    if grad is not None:
        if not isinstance(grad, Tensor):
            raise TypeError(f"Expected a Tensor gradient for {name}, got {type(grad).__name__}")
        if grad.shape != param.shape:
            raise ValueError(f"Expected gradient shape {param.shape} for {name}, got {grad.shape}")
    return grad


def gradient_stats(model: Module) -> dict[str, TensorStats | None]:
    """Summarize stored gradients, keeping None for each missing gradient."""
    result = {}
    for name, param in _parameters(model):
        grad = _gradient(name, param)
        result[name] = None if grad is None else tensor_stats(grad)
    return result


_Status = Literal["frozen", "missing", "empty", "nonfinite", "zero", "vanishing", "exploding", "ok"]


def check_gradients(model: Module, *, vanishing: float = 1e-7,
                    exploding: float = 1e3) -> dict[str, _Status]:
    """Classify each unique parameter's current gradient by its L2 norm.

    Inspect after backward and before clipping or zero_grad(). A positive
    norm at or below vanishing, or at or above exploding, is flagged.
    These thresholds are heuristics that depend on the model and loss.
    Frozen parameters and missing, empty, nonfinite or zero gradients have
    separate labels. All other gradients receive "ok".
    """
    vanishing = nonnegative(vanishing, "vanishing")
    exploding = nonnegative(exploding, "exploding")
    if exploding <= vanishing:
        raise ValueError("exploding must be greater than vanishing")

    result: dict[str, _Status] = {}
    for name, param in _parameters(model):
        if not param.requires_grad:
            result[name] = "frozen"
            continue
        grad = _gradient(name, param)
        if grad is None:
            result[name] = "missing"
            continue
        stats = tensor_stats(grad)
        if not stats.count:
            result[name] = "empty"
        elif stats.nonfinite:
            result[name] = "nonfinite"
        elif stats.norm == 0:
            result[name] = "zero"
        elif stats.norm <= vanishing:
            result[name] = "vanishing"
        elif stats.norm >= exploding:
            result[name] = "exploding"
        else:
            result[name] = "ok"
    return result
