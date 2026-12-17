"""Control graph recording locally to the current thread or async task."""

from contextlib import ContextDecorator
from contextvars import ContextVar
from functools import wraps
from inspect import iscoroutinefunction


_no_grad_depth = ContextVar("milligrad_no_grad_depth", default=0)


def is_grad_enabled() -> bool:
    """Return whether new operations can record gradients."""
    return _no_grad_depth.get() == 0


class no_grad(ContextDecorator):
    """Suspend recording for a block or decorated function, leaving inputs alone."""

    def __enter__(self):
        _no_grad_depth.set(_no_grad_depth.get() + 1)

    def __exit__(self, exc_type, exc, traceback):
        _no_grad_depth.set(_no_grad_depth.get() - 1)

    def __call__(self, fn):
        if not iscoroutinefunction(fn):
            return super().__call__(fn)

        # The context must cover the execution of the coroutine, including awaits.
        @wraps(fn)
        async def wrapped(*args, **kwargs):
            with self:
                return await fn(*args, **kwargs)

        return wrapped
