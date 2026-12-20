"""Learning rates for a single optimizer, indexed by completed scheduler steps."""

import math
from copy import copy
from typing import Callable

from stdgrad._state import finite_number, nonnegative, require_keys
from stdgrad.optim import Optimizer


def _steps(value: int, name: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


class LRScheduler:
    """Set the initial rate immediately, then call step() after optimizer.step().

    The unit is one call to scheduler.step(), usually once per batch or once
    per epoch. Warmup finishes at the base rate before the main schedule starts.
    """

    _fields: tuple[str, ...] = ("base_lr", "last_epoch", "warmup_steps", "start_factor")

    def __init__(self, optimizer: Optimizer, warmup_steps: int = 0, start_factor: float = 0.1) -> None:
        if not isinstance(optimizer, Optimizer):
            raise TypeError("Expected a StdGrad optimizer")
        self.optimizer = optimizer
        self.base_lr = optimizer.lr
        self.last_epoch = 0
        self.warmup_steps = warmup_steps
        self.start_factor = start_factor
        self._validate()
        self.optimizer.lr = self._rate(0)

    def _validate(self) -> None:
        nonnegative(self.base_lr, "base_lr")
        _steps(self.last_epoch, "last_epoch")
        _steps(self.warmup_steps, "warmup_steps")
        if not 0 <= finite_number(self.start_factor, "start_factor") <= 1:
            raise ValueError("start_factor must be between 0 and 1")

    def _after_warmup(self, step: int) -> float:
        return self.base_lr

    def _rate(self, completed: int) -> float:
        if completed < self.warmup_steps:
            progress = completed / self.warmup_steps
            return self.base_lr * (self.start_factor + (1 - self.start_factor) * progress)
        try:
            rate = self._after_warmup(completed - self.warmup_steps)
        except OverflowError as exc:
            raise ValueError("Scheduled learning rate overflowed") from exc
        return nonnegative(rate, "scheduled learning rate")

    def step(self) -> None:
        """Advance the schedule and set the rate for the next optimizer update."""
        self.optimizer.lr = self._rate(self.last_epoch + 1)
        self.last_epoch += 1

    def get_last_lr(self) -> list[float]:
        """Return the most recently scheduled rate for the single parameter group."""
        return [self._rate(self.last_epoch)]

    def _check_optimizer_lr(self, lr: float) -> None:
        # Allow for rounding differences in cosine evaluation across platforms.
        if not math.isclose(self.get_last_lr()[0], lr, rel_tol=1e-14):
            raise ValueError("Optimizer learning rate does not match the scheduler")

    def state_dict(self) -> dict[str, str | float]:
        """Return the schedule settings and position without the optimizer."""
        self._validate()
        return {"type": type(self).__name__, **{k: getattr(self, k) for k in self._fields}}

    def _prepare_state(self, state: dict, *, optimizer_lr: float | None = None) -> Callable[[], None]:
        """Check the schedule and its saved optimizer rate before changing either."""
        require_keys(state, ("type", *self._fields), "scheduler state")
        if state["type"] != type(self).__name__:
            raise ValueError(f"Expected scheduler type {type(self).__name__}")
        staged = copy(self)
        for field in self._fields:
            setattr(staged, field, state[field])
        staged._validate()
        if optimizer_lr is None:
            optimizer_lr = staged.get_last_lr()[0]
        else:
            staged._check_optimizer_lr(optimizer_lr)

        def commit():
            for field in self._fields:
                setattr(self, field, getattr(staged, field))
            self.optimizer.lr = optimizer_lr

        return commit

    def load_state_dict(self, state: dict[str, str | float]) -> None:
        """Restore the schedule and set the associated optimizer's learning rate."""
        apply = self._prepare_state(state)
        apply()


class LinearWarmup(LRScheduler):
    """Increase the rate linearly from base_lr * start_factor, then hold it fixed."""

    def __init__(self, optimizer: Optimizer, warmup_steps: int, start_factor: float = 0.1) -> None:
        super().__init__(optimizer, warmup_steps, start_factor)

    def _validate(self) -> None:
        super()._validate()
        _steps(self.warmup_steps, "warmup_steps", 1)


class StepLR(LRScheduler):
    """Multiply the base rate by gamma every step_size calls after warmup."""

    _fields = LRScheduler._fields + ("step_size", "gamma")

    def __init__(self, optimizer: Optimizer, step_size: int, gamma: float = 0.1, *,
                 warmup_steps: int = 0, start_factor: float = 0.1) -> None:
        self.step_size = step_size
        self.gamma = gamma
        super().__init__(optimizer, warmup_steps, start_factor)

    def _validate(self) -> None:
        super()._validate()
        _steps(self.step_size, "step_size", 1)
        nonnegative(self.gamma, "gamma")

    def _after_warmup(self, step: int) -> float:
        return self.base_lr * float(self.gamma) ** (step // self.step_size)


class CosineAnnealingLR(LRScheduler):
    """Follow a cosine from the base rate to eta_min over T_max calls after warmup.

    Continuing past T_max follows the rising half of the same cosine.
    """

    _fields = LRScheduler._fields + ("T_max", "eta_min")

    def __init__(self, optimizer: Optimizer, T_max: int, eta_min: float = 0.0, *,
                 warmup_steps: int = 0, start_factor: float = 0.1) -> None:
        self.T_max = T_max
        self.eta_min = eta_min
        super().__init__(optimizer, warmup_steps, start_factor)

    def _validate(self) -> None:
        super()._validate()
        _steps(self.T_max, "T_max", 1)
        nonnegative(self.eta_min, "eta_min")

    def _after_warmup(self, step: int) -> float:
        phase = (step % (2 * self.T_max)) / self.T_max
        factor = (1 + math.cos(math.pi * phase)) / 2
        return factor * self.base_lr + (1 - factor) * self.eta_min
