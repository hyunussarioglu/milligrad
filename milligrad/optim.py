"""
Optimizers for Milligrad.

Implements common optimization algorithms:
- SGD: Stochastic Gradient Descent with optional momentum
- Adam: Adaptive Moment Estimation
"""

import math
from milligrad.engine import Tensor
from milligrad.nn import _unique_parameters
from typing import Iterable, Tuple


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

    def step(self) -> None:
        """Perform one optimization step."""
        for p in self.params:
            if p.grad is None: 
                continue

            v = self.velocities[id(p)]
            
            # Update velocity: v = momentum * v + grad
            for i in range(len(v.storage)):
                v.storage[i] = self.momentum * v.storage[i] + p.grad.storage[i]
                # Update parameter: p = p - lr * v
                p.storage[i] -= self.lr * v.storage[i]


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
            for i in range(len(p.storage)):
                g = p.grad.storage[i]

                # Update biased 1st moment estimate
                m.storage[i] = b1 * m.storage[i] + (1 - b1) * g

                # Update biased 2nd moment estimate
                v.storage[i] = b2 * v.storage[i] + (1 - b2) * (g * g)

                # Compute bias-corrected 1st moment estimate
                m_hat = m.storage[i] / (1 - b1 ** self.t)
                
                # Compute bias-corrected 2nd moment estimate
                v_hat = v.storage[i] / (1 - b2 ** self.t)

                # Update parameter
                p.storage[i] -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)
