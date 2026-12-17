"""
Neural Network modules for Milligrad.

Provides high-level components for building neural networks:
- Module: Base class for all layers
- Linear: Fully connected layer
- Sequential: Container for stacking layers
- Activation layers: ReLU, Tanh, Sigmoid
"""

import math
from milligrad.engine import Tensor
from typing import Any, Iterable, List


def _unique_parameters(params: Iterable[Tensor]) -> List[Tensor]:
    """Keep each tensor once by identity, in first-seen order."""
    return list({id(p): p for p in params}.values())


class Module:
    """Base class for all neural network modules."""
    
    def zero_grad(self) -> None:
        """Set all parameter gradients to None."""
        for p in self.parameters(): 
            p.grad = None
    
    def parameters(self) -> List[Tensor]:
        """Return list of all learnable parameters."""
        return []
    
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Allow module to be called like a function."""
        return self.forward(*args, **kwargs)


class Linear(Module):
    """
    Fully connected (dense) layer: y = xW + b
    
    Initialized with small random weights following:
    w ~ U(-1/sqrt(in_features), 1/sqrt(in_features))
    b = 0
    """
    def __init__(self, in_features: int, out_features: int) -> None:
        std = 1.0 / math.sqrt(in_features)
        self.w = Tensor.uniform((in_features, out_features), -std, std)
        self.w.requires_grad = True
        self.b = Tensor.zeros((out_features,))
        self.b.requires_grad = True
    
    def forward(self, x: Tensor) -> Tensor:
        """Apply linear transformation: y = x @ w + b"""
        return x @ self.w + self.b
    
    def parameters(self) -> List[Tensor]:
        """Return [weights, bias]."""
        return [self.w, self.b]


class Sequential(Module):
    """
    Container module that applies layers in sequence.
    
    Output of layer i becomes input to layer i+1.
    """
    def __init__(self, *layers: Any) -> None:
        self.layers = layers
    
    def forward(self, x: Tensor) -> Tensor:
        """Apply all layers sequentially."""
        for layer in self.layers: 
            x = layer(x)
        return x
    
    def parameters(self) -> List[Tensor]:
        """Collect parameters from all child layers, counting shared tensors once."""
        return _unique_parameters(p for layer in self.layers for p in layer.parameters())


class ReLU(Module):
    """Rectified Linear Unit: max(0, x)"""
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()


class Tanh(Module):
    """Tanh activation function."""
    def forward(self, x: Tensor) -> Tensor:
        return x.tanh()


class Sigmoid(Module):
    """Sigmoid activation function: 1 / (1 + e^-x)"""
    def forward(self, x: Tensor) -> Tensor:
        return x.sigmoid()
