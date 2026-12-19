"""Shared validation for tensor snapshots and training settings."""

import math

from milligrad.engine import Tensor


def require_keys(mapping, expected_keys, name: str) -> None:
    """Validate a complete record before a loader changes any live state."""
    if not isinstance(mapping, dict) or not all(isinstance(k, str) for k in mapping):
        raise ValueError(f"{name} must be a dictionary with string keys")
    expected = set(expected_keys)
    missing = expected - mapping.keys()
    extra = mapping.keys() - expected
    if missing or extra:
        raise ValueError(f"{name} has missing keys {sorted(missing)} and unexpected keys {sorted(extra)}")


def finite_number(value, name: str) -> float:
    """Accept finite JSON numbers that fit in a tensor, excluding booleans."""
    if type(value) in (int, float):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError(f"{name} must be a finite number")


def nonnegative(value, name: str) -> float:
    value = finite_number(value, name)
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def pack_tensor(tensor: Tensor) -> dict:
    """Snapshot logical values only, excluding history and unrelated view storage."""
    values = tensor.detach().reshape((tensor.size,)).to_list()
    for value in values:
        finite_number(value, "tensor data")
    return {"shape": list(tensor.shape), "data": values}


def unpack_tensor(record, expected_shape, name: str) -> Tensor:
    """Decode an independent, contiguous tensor of exactly the expected shape."""
    require_keys(record, ("shape", "data"), name)
    shape, data = record["shape"], record["data"]
    if (not isinstance(shape, list) or any(type(n) is not int for n in shape)
            or tuple(shape) != expected_shape):
        raise ValueError(f"{name} expected shape {expected_shape}, got {shape!r}")
    if not isinstance(data, list) or len(data) != math.prod(expected_shape):
        raise ValueError(f"{name} has the wrong data length for shape {expected_shape}")
    return Tensor([finite_number(value, name) for value in data], expected_shape)
