"""Module observers. Each hooked call owns its own gradient boundaries."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from types import TracebackType
from typing import TYPE_CHECKING, Any, final
from weakref import ref

from stdgrad.engine import Tensor

if TYPE_CHECKING:
    from stdgrad.nn import Module


ForwardHook = Callable[["Module", tuple[Any, ...], Tensor], None]
BackwardHook = Callable[["Module", tuple[Tensor | None, ...], tuple[Tensor]], None]


@final
class HookHandle:
    """Remove a single registration explicitly or on leaving a with block."""

    def __init__(self, hooks: OrderedDict[object, Any], hook: Callable[..., None]) -> None:
        if not callable(hook):
            raise TypeError("hook must be callable")
        self._key = object()
        # A lingering handle must not keep a layer or its other hooks alive.
        self._hooks = ref(hooks)
        hooks[self._key] = hook

    def remove(self) -> None:
        """Stop observing calls. Repeated removal is harmless."""
        hooks = self._hooks()
        if hooks is not None:
            hooks.pop(self._key, None)

    def __enter__(self) -> HookHandle:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        self.remove()


def _input_view(x: Tensor) -> Tensor:
    # A separate view for each argument keeps its contribution isolated
    # even when the same tensor also feeds another branch or argument.
    def backward(view: Tensor) -> None:
        assert view.grad is not None
        x._accumulate_grad(view.grad)

    return x.detach()._record("HookInput", (x,), backward)


def observe_backward(module: Module, args: tuple[Any, ...], kwargs: dict[str, Any],
                     hooks: dict[object, BackwardHook]) -> Tensor:
    keys = tuple(hooks)
    inputs = tuple(_input_view(x) if isinstance(x, Tensor) and x.requires_grad else x for x in args)
    result = module.forward(*inputs, **kwargs)
    if not result.requires_grad:
        return result

    def backward(view: Tensor) -> Callable[[], None]:
        assert view.grad is not None
        result._accumulate_grad(view.grad)

        def notify() -> None:
            # Copy the gradients for each observer. A logger can keep or edit
            # the snapshots without affecting a later hook or optimizer step.
            for key in keys:
                hook = hooks.get(key)
                if hook is not None:
                    grads = tuple(Tensor(x.grad) if isinstance(x, Tensor) and x.requires_grad
                                  and x.grad is not None else None for x in inputs)
                    assert view.grad is not None
                    hook(module, grads, (Tensor(view.grad),))

        return notify

    return result.detach()._record(type(module).__name__, (result,), backward)
