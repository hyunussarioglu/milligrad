"""Opt-in checks for invalid values in tensor operations and their gradients."""

from __future__ import annotations

import inspect
import math
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from stdgrad.engine import Tensor


_enabled = ContextVar("stdgrad_detect_anomaly", default=False)


def is_anomaly_enabled() -> bool:
    """Return whether anomaly checks are active in this thread or task."""
    return _enabled.get()


@contextmanager
def detect_anomaly(enabled: bool = True) -> Iterator[None]:
    """Report non-finite forward results and backward gradients in this block.

    Include the forward pass to record the caller's location for backward
    errors. Gradient arithmetic and other operations inside no_grad are not
    checked as forward operations. Use detect_anomaly(False) to suspend checks.
    """
    if not isinstance(enabled, bool):
        raise TypeError("enabled must be a boolean")
    token = _enabled.set(enabled)
    try:
        yield
    finally:
        _enabled.reset(token)


def _forward_site() -> str:
    """Keep only a location string so an error report can't retain the graph."""
    frame = inspect.currentframe()
    while frame is not None:
        if not frame.f_globals.get("__name__", "").startswith("stdgrad."):
            code = frame.f_code
            return f" (forward at {code.co_filename}:{frame.f_lineno} in {code.co_name})"
        frame = frame.f_back
    return ""


def _check_finite(tensor: Tensor, operation: str, site: str = "") -> None:
    for flat, value in enumerate(tensor._values()):
        if isinstance(value, complex) or not math.isfinite(value):
            index = []
            for dim in reversed(tensor.shape):
                flat, coord = divmod(flat, dim)
                index.append(coord)
            kind = "complex" if isinstance(value, complex) else "non-finite"
            raise RuntimeError(
                f"{operation} produced a {kind} value {value} at index "
                f"{tuple(reversed(index))} of shape {tensor.shape}{site}"
            )
