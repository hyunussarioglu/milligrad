"""
Optimizers for Milligrad.

Implements common optimization algorithms:
- SGD: Stochastic Gradient Descent with optional momentum
- Adam: Adaptive Moment Estimation
"""

import math
from itertools import product
from typing import Callable, Iterable, Tuple

from milligrad._state import finite_number, pack_tensor, require_keys, unpack_tensor
from milligrad.engine import Tensor
from milligrad.nn import _unique_parameters


def _nonnegative(value, name: str) -> float:
    value = finite_number(value, name)
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _check_state(state, kind: str, fields: set[str]) -> None:
    if isinstance(state, dict) and "type" in state and state["type"] != kind:
        raise ValueError(f"Expected optimizer type {kind}, got {state['type']!r}")
    require_keys(state, {"type", "lr"} | fields, f"{kind} optimizer state")


def _step_indices(p: Tensor) -> Iterable[tuple[int, int, int]]:
    """Map each dense optimizer slot to the parameter and gradient storage indices."""
    grad = p.grad
    if grad.shape != p.shape:
        raise ValueError(f"Expected gradient shape {p.shape}, got {grad.shape}")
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

    def state_dict(self) -> dict:
        """Return an independent snapshot in parameter order, without model weights."""
        raise NotImplementedError

    def load_state_dict(self, state: dict) -> None:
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

    def state_dict(self) -> dict:
        return {
            "type": "SGD",
            "lr": _nonnegative(self.lr, "lr"),
            "momentum": _nonnegative(self.momentum, "momentum"),
            "velocities": self._pack_buffers(self.velocities, "velocities"),
        }

    def _prepare_state(self, state: dict) -> Callable[[], None]:
        _check_state(state, "SGD", {"momentum", "velocities"})
        lr = _nonnegative(state["lr"], "lr")
        momentum = _nonnegative(state["momentum"], "momentum")
        velocities = self._unpack_buffers(state["velocities"], "velocities")

        def commit():
            self.lr, self.momentum, self.velocities = lr, momentum, velocities

        return commit

    def step(self) -> None:
        """Perform one optimization step."""
        for p in self.params:
            if p.grad is None: 
                continue

            v = self.velocities[id(p)]
            
            # Update velocity: v = momentum * v + grad
            for i, p_idx, grad_idx in _step_indices(p):
                v.storage[i] = self.momentum * v.storage[i] + p.grad.storage[grad_idx]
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
    
    def __init__(self, params: Iterable[Tensor], lr: float = 0.001, betas: Tuple[float, float] = (0.9, 0.999), eps: float = 1e-8) -> None:
        """
        Initialize Adam optimizer.
        
        Args:
            params: Iterable of tensors to optimize
            lr: Learning rate (default: 0.001)
            betas: Exponential decay rates for 1st and 2nd moments (default: (0.9, 0.999))
            eps: Small constant for numerical stability (default: 1e-8)
        """
        super().__init__(params, lr)
        self.betas = betas
        self.eps = eps
        self.t = 0  # Time step
        # Initialize 1st moment (mean) estimates
        self.m = {id(p): Tensor.zeros(p.shape) for p in self.params}
        # Initialize 2nd moment (variance) estimates
        self.v = {id(p): Tensor.zeros(p.shape) for p in self.params}

    @staticmethod
    def _settings(betas, eps, t):
        if not isinstance(betas, (tuple, list)) or len(betas) != 2:
            raise ValueError("betas must contain two numbers")
        betas = tuple(finite_number(b, "betas") for b in betas)
        if not all(0 <= b < 1 for b in betas):
            raise ValueError("betas must be in [0, 1)")
        eps = finite_number(eps, "eps")
        if eps <= 0:
            raise ValueError("eps must be positive")
        if type(t) is not int or finite_number(t, "t") < 0:
            raise ValueError("Adam step t must be a nonnegative integer")
        return betas, eps, t

    @staticmethod
    def _check_variance(records: list[dict]) -> None:
        if any(min(record["data"], default=0) < 0 for record in records):
            raise ValueError("Adam second moments (v) must be nonnegative")

    def state_dict(self) -> dict:
        betas, eps, t = self._settings(self.betas, self.eps, self.t)
        lr = _nonnegative(self.lr, "lr")
        v = self._pack_buffers(self.v, "v")
        self._check_variance(v)
        return {
            "type": "Adam",
            "lr": lr,
            "betas": list(betas),
            "eps": eps,
            "t": t,
            "m": self._pack_buffers(self.m, "m"),
            "v": v,
        }

    def _prepare_state(self, state: dict) -> Callable[[], None]:
        _check_state(state, "Adam", {"betas", "eps", "t", "m", "v"})
        lr = _nonnegative(state["lr"], "lr")
        if not isinstance(state["betas"], list):
            raise ValueError("betas must be a list")
        betas, eps, t = self._settings(state["betas"], state["eps"], state["t"])
        m = self._unpack_buffers(state["m"], "m")
        v = self._unpack_buffers(state["v"], "v")
        self._check_variance(state["v"])

        def commit():
            self.lr, self.betas, self.eps, self.t = lr, betas, eps, t
            self.m, self.v = m, v

        return commit

    def step(self) -> None:
        """Perform one optimization step."""
        self.t += 1
        b1, b2 = self.betas
        
        for p in self.params:
            if p.grad is None: 
                continue

            m = self.m[id(p)]
            v = self.v[id(p)]

            # Update each element
            for i, p_idx, grad_idx in _step_indices(p):
                g = p.grad.storage[grad_idx]

                # Update biased 1st moment estimate
                m.storage[i] = b1 * m.storage[i] + (1 - b1) * g

                # Update biased 2nd moment estimate
                v.storage[i] = b2 * v.storage[i] + (1 - b2) * (g * g)

                # Compute bias-corrected 1st moment estimate
                m_hat = m.storage[i] / (1 - b1 ** self.t)
                
                # Compute bias-corrected 2nd moment estimate
                v_hat = v.storage[i] / (1 - b2 ** self.t)

                # Update parameter
                p.storage[p_idx] -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)
