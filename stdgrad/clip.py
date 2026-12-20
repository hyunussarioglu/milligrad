"""In-place gradient clipping without recording any autograd operations."""

import math
import sys
from itertools import product
from typing import Iterable

from stdgrad._state import finite_number, nonnegative
from stdgrad.engine import Storage, Tensor
from stdgrad.optim import _parameters_with_grad


_Slots = dict[Storage, range | set[int]]


def _gradient_slots(parameters: Tensor | Iterable[Tensor]) -> _Slots:
    """Group physical positions by storage so overlapping gradients count once."""
    if isinstance(parameters, Tensor):
        parameters = (parameters,)
    groups: dict[Storage, set[Tensor]] = {}
    for param in _parameters_with_grad(parameters):
        grad = param.grad
        assert grad is not None
        if grad.size:
            groups.setdefault(grad.storage, set()).add(grad)

    slots: _Slots = {}
    for storage, views in groups.items():
        first = next(iter(views))
        if len(views) == 1 and first.is_contiguous():
            slots[storage] = range(first.offset, first.offset + first.size)
        else:
            slots[storage] = {
                view._get_physical_index(index) for view in views
                for index in product(*(range(d) for d in view.shape))
            }
    return slots


def _norm(slots: _Slots, p: float) -> float:
    def magnitudes() -> Iterable[float]:
        return (abs(storage[i]) for storage, indices in slots.items() for i in indices)

    scale = 0.0
    for value in magnitudes():
        if math.isnan(value):
            return math.nan
        scale = max(scale, value)
    if p == math.inf or scale == 0 or math.isinf(scale):
        return scale

    # Taking powers of ratios in [0, 1] avoids squaring large gradients.
    if p >= 1:
        total = math.fsum((v / scale) ** p for v in magnitudes())
        return scale * total ** (1 / p)

    # For tiny p, taking a large root before restoring scale can overflow.
    log_scale = math.log(scale)
    total = math.fsum(math.exp(p * (math.log(v) - log_scale)) for v in magnitudes() if v)
    try:
        return math.exp(log_scale + math.log(total) / p)
    except OverflowError:
        return math.inf


def clip_grad_norm_(parameters: Tensor | Iterable[Tensor], max_norm: float,
                    norm_type: float = 2.0, *, error_if_nonfinite: bool = True) -> float:
    """Rescale all gradients together and return their original global p-norm.

    Use a positive p or math.inf. Missing gradients are skipped and each
    shared storage position contributes once. A nonfinite norm raises before
    any writes unless error_if_nonfinite=False.
    """
    max_norm = nonnegative(max_norm, "max_norm")
    if norm_type != math.inf:
        norm_type = finite_number(norm_type, "norm_type")
        if norm_type <= 0:
            raise ValueError("norm_type must be positive")
    if not isinstance(error_if_nonfinite, bool):
        raise TypeError("error_if_nonfinite must be a boolean")

    slots = _gradient_slots(parameters)
    norm = _norm(slots, norm_type)
    if error_if_nonfinite and not math.isfinite(norm):
        raise RuntimeError("Gradient norm is non-finite")
    factor = min(max_norm / (norm + 1e-6), 1.0)
    if factor != 1:
        # A tiny ratio may round to zero while the clipped gradient still fits.
        tiny = factor < sys.float_info.min and math.isfinite(norm)
        for storage, indices in slots.items():
            for i in indices:
                if tiny:
                    storage[i] = storage[i] / (norm + 1e-6) * max_norm
                else:
                    storage[i] *= factor
    return norm


def clip_grad_value_(parameters: Tensor | Iterable[Tensor], clip_value: float) -> None:
    """Clamp gradients to [-clip_value, clip_value], rejecting nonfinite gradients."""
    limit = nonnegative(clip_value, "clip_value")
    slots = _gradient_slots(parameters)
    if not math.isfinite(_norm(slots, math.inf)):
        raise RuntimeError("Gradient contains a non-finite value")
    for storage, indices in slots.items():
        for i in indices:
            if abs(storage[i]) > limit:
                storage[i] = math.copysign(limit, storage[i])
