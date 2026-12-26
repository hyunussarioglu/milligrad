"""Check backward rules against finite differences of the forward pass."""

import math
import random
from collections.abc import Callable, Iterator, Sequence
from itertools import product

from stdgrad._state import finite_number, nonnegative
from stdgrad.engine import Tensor
from stdgrad.grad_mode import is_grad_enabled


class _Mismatch(RuntimeError):
    """A failed numerical check, distinct from exceptions raised by the caller."""


def _indices(tensor: Tensor) -> Iterator[tuple[int, ...]]:
    return product(*(range(d) for d in tensor.shape))


def _leaves(inputs: Tensor | Sequence[Tensor]) -> list[Tensor]:
    """Copy inputs with their layout intact, but without their graphs."""
    if isinstance(inputs, Tensor):
        inputs = (inputs,)
    if not isinstance(inputs, Sequence) or not all(isinstance(x, Tensor) for x in inputs):
        raise TypeError("inputs must be a Tensor or a sequence of tensors")
    if not inputs:
        raise ValueError("gradcheck requires at least one input")

    check_all = not any(x.requires_grad for x in inputs)
    xs = [Tensor(x, requires_grad=check_all or x.requires_grad) for x in inputs]
    for i, x in enumerate(xs):
        if x.requires_grad and not x.size:
            raise ValueError(f"Input {i} has no elements to perturb")
        if (x.requires_grad and not x.is_contiguous() and (
            x.size > len(x.storage) or len({x._get_physical_index(k) for k in _indices(x)}) != x.size
        )):
            raise ValueError(f"Input {i} has overlapping elements. Call contiguous() first.")
        if not all(map(math.isfinite, x._values())):
            raise ValueError(f"Input {i} must contain finite values")
    return xs


def _jacobian(output: Tensor, inputs: list[Tensor]) -> dict[tuple[int, ...], list[Tensor | None]]:
    # A function can close over parameters and intermediate tensors. Clear
    # their gradients before each pass, then restore the original objects.
    saved: dict[Tensor, Tensor | None] = {}
    pending = [output]
    while pending:
        node = pending.pop()
        if node not in saved:
            saved[node] = node.grad
            pending.extend(node._prev)

    rows = {}
    try:
        for index in _indices(output):
            for node in saved:
                node.grad = None
            # Each output has its own derivative. Summing could hide errors
            # that cancel between outputs.
            scalar = output[index] if index else output
            scalar.backward()
            for i, x in enumerate(inputs):
                if x.grad is not None and x.grad.shape != x.shape:
                    raise _Mismatch(f"Input {i} gradient has shape {x.grad.shape}, expected {x.shape}")
            rows[index] = [x.grad for x in inputs]
    finally:
        for node, grad in saved.items():
            node.grad = grad
    return rows


def gradcheck(fn: Callable[..., Tensor], inputs: Tensor | Sequence[Tensor], *,
              eps: float = 1e-6, atol: float = 1e-5, rtol: float = 1e-3,
              raise_on_error: bool = True) -> bool:
    """Compare each derivative of a small, smooth Tensor function with a central difference.

    Pass one input or a sequence of positional inputs. If any require gradients,
    only those are checked. Otherwise all are checked. Each argument is copied
    independently. Overlapping views must be made contiguous before checking.

    A coordinate v is perturbed by eps * max(1, abs(v)). The permitted absolute
    error is atol + rtol * abs(numerical). A mismatch raises RuntimeError, or
    returns False with raise_on_error=False. Invalid arguments and exceptions
    from fn always propagate.

    Expect two extra forward passes per checked input element and one backward
    pass per output element. Use a pure function and put stateful models in
    evaluation mode. Python's random state is replayed and restored, but other
    side effects (including changes to model buffers) cannot be undone.
    """
    if not callable(fn):
        raise TypeError("fn must be callable")
    if not isinstance(raise_on_error, bool):
        raise TypeError("raise_on_error must be a boolean")
    eps = finite_number(eps, "eps")
    if eps <= 0:
        raise ValueError("eps must be positive")
    atol = nonnegative(atol, "atol")
    rtol = nonnegative(rtol, "rtol")
    if not is_grad_enabled():
        raise RuntimeError("gradcheck requires gradients. Leave the no_grad context first.")

    xs = _leaves(inputs)
    state = random.getstate()

    def evaluate(args: list[Tensor], where: str) -> Tensor:
        random.setstate(state)
        y = fn(*args)
        if not isinstance(y, Tensor):
            raise TypeError("gradcheck requires fn to return a Tensor")
        if not y.size:
            raise ValueError("gradcheck requires a nonempty output")
        for target, value in zip(_indices(y), y._values()):
            if not math.isfinite(value):
                raise _Mismatch(f"Non-finite output at {target} {where}: {value}")
        return y

    try:
        output = evaluate(xs, "before perturbation")
        rows = _jacobian(output, xs)
        for i, x in enumerate(xs):
            if not x.requires_grad:
                continue
            for index in _indices(x):
                offset = x._get_physical_index(index)
                value = x.storage[offset]
                step = eps * max(1.0, abs(value))
                high, low = value + step, value - step
                if not math.isfinite(high - low) or not low < value < high:
                    raise _Mismatch(f"Cannot perturb input {i} at {index} with eps={eps}. Try another eps.")

                # Perturb copies so even a returned view keeps its own values.
                samples = []
                for point in (high, low):
                    args = xs.copy()
                    args[i] = Tensor(x, requires_grad=True)
                    args[i].storage[offset] = point
                    where = f"when perturbing input {i} at {index} to {point}"
                    y = evaluate(args, where)
                    if y.shape != output.shape:
                        raise _Mismatch(f"Output shape changed from {output.shape} to {y.shape} {where}")
                    samples.append(list(y._values()))

                for (target, grads), plus, minus in zip(rows.items(), *samples, strict=True):
                    grad = grads[i]
                    analytical = 0.0 if grad is None else grad.storage[grad._get_physical_index(index)]
                    numerical = (plus - minus) / (high - low)
                    if (not math.isfinite(analytical) or not math.isfinite(numerical)
                            or abs(analytical - numerical) > atol + rtol * abs(numerical)):
                        raise _Mismatch(f"Gradient mismatch for input {i} at {index}, output {target}: "
                                        f"analytical={analytical}, numerical={numerical} "
                                        f"(atol={atol}, rtol={rtol})")
        return True
    except _Mismatch:
        if raise_on_error:
            raise
        return False
    finally:
        random.setstate(state)
