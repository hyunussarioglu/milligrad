"""
Optimizers for StdGrad.

Implements common optimization algorithms:
- SGD: Stochastic Gradient Descent with optional momentum
- Adam: Adaptive Moment Estimation
- AdamW: Adam with decoupled weight decay
"""

import math
from itertools import product
from typing import Callable, Iterable, Tuple

from stdgrad._state import finite_number, nonnegative, pack_tensor, require_keys, unpack_tensor
from stdgrad.engine import Tensor
from stdgrad.nn import _unique_parameters


def _check_state(state, kind: str, fields: set[str]) -> None:
    if isinstance(state, dict) and "type" in state and state["type"] != kind:
        raise ValueError(f"Expected optimizer type {kind}, got {state['type']!r}")
    require_keys(state, {"type", "lr"} | fields, f"{kind} optimizer state")


def _parameters_with_grad(params: Iterable[Tensor]) -> list[Tensor]:
    """Check all gradient shapes before writing any weights, counters or buffers."""
    active: list[Tensor] = []
    for index, p in enumerate(params):
        if not isinstance(p, Tensor):
            raise TypeError("Expected a Tensor or an iterable of Tensors")
        if p.grad is None:
            continue
        if not isinstance(p.grad, Tensor):
            raise TypeError(f"Expected a Tensor gradient for parameter {index}, got {type(p.grad).__name__}")
        if p.grad.shape != p.shape:
            raise ValueError(f"Expected gradient shape {p.shape} for parameter {index}, got {p.grad.shape}")
        active.append(p)
    return active


def _step_indices(p: Tensor, grad: Tensor) -> Iterable[tuple[int, int, int]]:
    """Map each dense optimizer slot to the parameter and gradient storage indices."""
    if p.is_contiguous() and grad.is_contiguous():
        n = p.size
        yield from zip(range(n), range(p.offset, p.offset + n), range(grad.offset, grad.offset + n))
        return
    for i, index in enumerate(product(*(range(d) for d in p.shape))):
        yield i, p._get_physical_index(index), grad._get_physical_index(index)


class Optimizer:
    """Base class for all optimizers."""
    
    def __init__(self, params: Iterable[Tensor], lr: float) -> None:
        """
        Initialize optimizer.
        
        Args:
            params: Iterable of tensors to optimize, updated once per distinct tensor
            lr: Learning rate
        """
        self.params = _unique_parameters(params)
        self.lr = lr
    
    def zero_grad(self) -> None:
        """Set all parameter gradients to None."""
        for p in self.params: 
            p.grad = None

    def step(self) -> None:
        """Update parameters with gradients using the optimizer's rule."""
        raise NotImplementedError

    def state_dict(self) -> dict[str, object]:
        """Return an independent snapshot in parameter order, without model weights."""
        raise NotImplementedError

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Restore a snapshot for parameters in the same order as at save time."""
        apply = self._prepare_state(state)
        apply()

    def _prepare_state(self, state: dict) -> Callable[[], None]:
        """Validate and stage everything before changing the live optimizer."""
        raise NotImplementedError

    def _pack_buffers(self, buffers: dict[int, Tensor], name: str) -> list[dict]:
        # Object IDs identify parameters only within this process.
        if len(buffers) != len(self.params):
            raise ValueError(f"{name} must contain one tensor per parameter")
        records = []
        for i, p in enumerate(self.params):
            buf = buffers.get(id(p))
            if not isinstance(buf, Tensor) or buf.shape != p.shape:
                raise ValueError(f"{name}[{i}] expected a tensor of shape {p.shape}")
            records.append(pack_tensor(buf))
        return records

    def _unpack_buffers(self, records, name: str) -> dict[int, Tensor]:
        if not isinstance(records, list) or len(records) != len(self.params):
            raise ValueError(f"{name} must contain one tensor per parameter ({len(self.params)})")
        return {
            id(p): unpack_tensor(records[i], p.shape, f"{name}[{i}]")
            for i, p in enumerate(self.params)
        }


class SGD(Optimizer):
    """
    Stochastic Gradient Descent with optional momentum.
    
    Update rule without momentum:
        p = p - lr * grad
    
    Update rule with momentum:
        v = momentum * v + grad
        p = p - lr * v
    """
    
    def __init__(self, params: Iterable[Tensor], lr: float = 0.01, momentum: float = 0.0) -> None:
        """
        Initialize SGD optimizer.
        
        Args:
            params: Iterable of tensors to optimize
            lr: Learning rate (default: 0.01)
            momentum: Momentum coefficient (default: 0.0)
        """
        super().__init__(params, lr)
        self.momentum = momentum
        self.velocities = {id(p): Tensor.zeros(p.shape) for p in self.params}

    def state_dict(self) -> dict[str, object]:
        return {
            "type": "SGD",
            "lr": nonnegative(self.lr, "lr"),
            "momentum": nonnegative(self.momentum, "momentum"),
            "velocities": self._pack_buffers(self.velocities, "velocities"),
        }

    def _prepare_state(self, state: dict) -> Callable[[], None]:
        _check_state(state, "SGD", {"momentum", "velocities"})
        lr = nonnegative(state["lr"], "lr")
        momentum = nonnegative(state["momentum"], "momentum")
        velocities = self._unpack_buffers(state["velocities"], "velocities")

        def commit():
            self.lr, self.momentum, self.velocities = lr, momentum, velocities

        return commit

    def step(self) -> None:
        """Perform one optimization step."""
        for p in _parameters_with_grad(self.params):
            v = self.velocities[id(p)]
            grad = p.grad
            assert grad is not None
            
            # Update velocity: v = momentum * v + grad
            for i, p_idx, grad_idx in _step_indices(p, grad):
                v.storage[i] = self.momentum * v.storage[i] + grad.storage[grad_idx]
                # Update parameter: p = p - lr * v
                p.storage[p_idx] -= self.lr * v.storage[i]


class Adam(Optimizer):
    """
    Adaptive Moment Estimation optimizer.
    
    Combines momentum (1st moment) with adaptive learning rates (2nd moment).
    
    Update rule:
        m_t = beta1 * m_{t-1} + (1 - beta1) * grad     (1st moment estimate)
        v_t = beta2 * v_{t-1} + (1 - beta2) * grad^2   (2nd moment estimate)
        m_hat = m_t / (1 - beta1^t)                      (bias-corrected 1st moment)
        v_hat = v_t / (1 - beta2^t)                      (bias-corrected 2nd moment)
        p = p - lr * m_hat / (sqrt(v_hat) + eps)        (parameter update)
    
    References:
    - Kingma & Ba, "Adam: A Method for Stochastic Optimization" (2014)
    """
    
    _fields = {"betas", "eps", "t", "m", "v"}

    def __init__(self, params: Iterable[Tensor], lr: float = 0.001, betas: Tuple[float, float] = (0.9, 0.999), eps: float = 1e-8) -> None:
        """
        Initialize Adam optimizer.
        
        Args:
            params: Iterable of tensors to optimize
            lr: Learning rate (default: 0.001)
            betas: Exponential decay rates for 1st and 2nd moments (default: (0.9, 0.999))
            eps: Small constant for numerical stability (default: 1e-8)
        """
        super().__init__(params, nonnegative(lr, "lr"))
        self.betas, self.eps, self.t = self._settings(betas, eps, 0)
        # t counts step() calls. Bias correction counts updates to each parameter.
        self.steps = {id(p): 0 for p in self.params}
        # Initialize 1st moment (mean) estimates
        self.m = {id(p): Tensor.zeros(p.shape) for p in self.params}
        # Initialize 2nd moment (variance) estimates
        self.v = {id(p): Tensor.zeros(p.shape) for p in self.params}

    @staticmethod
    def _settings(betas, eps, t) -> tuple[tuple[float, float], float, int]:
        if not isinstance(betas, (tuple, list)) or len(betas) != 2:
            raise ValueError("betas must contain two numbers")
        b1, b2 = (finite_number(b, "betas") for b in betas)
        if not (0 <= b1 < 1 and 0 <= b2 < 1):
            raise ValueError("betas must be in [0, 1)")
        eps = finite_number(eps, "eps")
        if eps <= 0:
            raise ValueError("eps must be positive")
        if type(t) is not int or finite_number(t, "t") < 0:
            raise ValueError("Adam step t must be a nonnegative integer")
        return (b1, b2), eps, t

    @staticmethod
    def _check_variance(records: list[dict]) -> None:
        if any(min(record["data"], default=0) < 0 for record in records):
            raise ValueError("Adam second moments (v) must be nonnegative")

    def _check_steps(self, steps, t: int) -> None:
        if not isinstance(steps, list) or len(steps) != len(self.params):
            raise ValueError("steps must contain one update count per parameter")
        if any(type(n) is not int or not 0 <= n <= t for n in steps):
            raise ValueError("steps must be integers between 0 and t")

    def _adam_state(self) -> dict:
        betas, eps, t = self._settings(self.betas, self.eps, self.t)
        lr = nonnegative(self.lr, "lr")
        steps = [self.steps.get(id(p)) for p in self.params]
        self._check_steps(steps, t)
        v = self._pack_buffers(self.v, "v")
        self._check_variance(v)
        return {
            "lr": lr,
            "betas": list(betas),
            "eps": eps,
            "t": t,
            "steps": steps,
            "m": self._pack_buffers(self.m, "m"),
            "v": v,
        }

    def state_dict(self) -> dict[str, object]:
        state = self._adam_state()
        # Preserve the original Adam format when every parameter updated each time.
        if all(n == self.t for n in state["steps"]):
            del state["steps"]
        return {"type": "Adam", **state}

    def _prepare_state(self, state: dict) -> Callable[[], None]:
        extra = {"steps"} if isinstance(state, dict) and "steps" in state else set()
        _check_state(state, "Adam", self._fields | extra)
        return self._prepare_adam(state)

    def _prepare_adam(self, state: dict) -> Callable[[], None]:
        lr = nonnegative(state["lr"], "lr")
        if not isinstance(state["betas"], list):
            raise ValueError("betas must be a list")
        betas, eps, t = self._settings(state["betas"], state["eps"], state["t"])
        counts = state.get("steps", [t] * len(self.params))
        self._check_steps(counts, t)
        steps = {id(p): n for p, n in zip(self.params, counts)}
        m = self._unpack_buffers(state["m"], "m")
        v = self._unpack_buffers(state["v"], "v")
        self._check_variance(state["v"])

        def commit():
            self.lr, self.betas, self.eps, self.t = lr, betas, eps, t
            self.steps, self.m, self.v = steps, m, v

        return commit

    def step(self) -> None:
        """Perform one optimization step."""
        self._step(weight_decay=0.0)

    def _step(self, weight_decay: float) -> None:
        active = _parameters_with_grad(self.params)
        self.t += 1
        b1, b2 = self.betas
        decay = 1 - self.lr * weight_decay

        for p in active:
            key = id(p)
            self.steps[key] += 1
            step = self.steps[key]
            correction1, correction2 = 1 - b1 ** step, 1 - b2 ** step
            m, v = self.m[key], self.v[key]
            grad = p.grad
            assert grad is not None

            for i, p_idx, grad_idx in _step_indices(p, grad):
                g = grad.storage[grad_idx]
                m.storage[i] = b1 * m.storage[i] + (1 - b1) * g
                # The weighted square can fit even when g * g overflows.
                square = g * g
                weighted = (1 - b2) * g * g if math.isinf(square) else (1 - b2) * square
                v.storage[i] = b2 * v.storage[i] + weighted
                m_hat = m.storage[i] / correction1
                v_hat = v.storage[i] / correction2
                # Take the root before bias correction if the quotient overflowed.
                rms = (math.sqrt(v.storage[i]) / math.sqrt(correction2)
                       if math.isinf(v_hat) else math.sqrt(v_hat))
                # AdamW shrinks the weight independently of the gradient moments.
                update = self.lr * m_hat / (rms + self.eps)
                p.storage[p_idx] = p.storage[p_idx] * decay - update


class AdamW(Adam):
    """Adam with decoupled weight decay on parameters that received gradients."""

    def __init__(self, params: Iterable[Tensor], lr: float = 0.001,
                 betas: Tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.01) -> None:
        super().__init__(params, lr, betas, eps)
        self.weight_decay = nonnegative(weight_decay, "weight_decay")

    def step(self) -> None:
        self._step(self.weight_decay)

    def state_dict(self) -> dict[str, object]:
        decay = nonnegative(self.weight_decay, "weight_decay")
        return {"type": "AdamW", **self._adam_state(), "weight_decay": decay}

    def _prepare_state(self, state: dict) -> Callable[[], None]:
        _check_state(state, "AdamW", self._fields | {"steps", "weight_decay"})
        decay = nonnegative(state["weight_decay"], "weight_decay")
        apply_adam = self._prepare_adam(state)

        def commit():
            apply_adam()
            self.weight_decay = decay

        return commit
