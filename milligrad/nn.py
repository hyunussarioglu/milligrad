"""
Neural Network modules for Milligrad.

Provides high-level components for building neural networks:
- Module: Base class for all layers
- Linear: Fully connected layer
- Sequential: Container for stacking layers
- Embedding, LayerNorm and Dropout for sequence models
- Activation layers: ReLU, Tanh, Sigmoid, Softmax
"""

import math
import random
from typing import Any, Iterable, List

from milligrad.engine import Tensor


def _unique_parameters(params: Iterable[Tensor]) -> List[Tensor]:
    """Keep each tensor once by identity, in first-seen order."""
    return list({id(p): p for p in params}.values())


class Module:
    """Base class for all neural network modules."""

    def __init__(self) -> None:
        self.training = True

    def children(self) -> Iterable['Module']:
        """Yield submodules assigned directly to this module."""
        return (v for v in vars(self).values() if isinstance(v, Module))

    def train(self, mode: bool = True) -> 'Module':
        """Set the mode of this module and its children without changing autograd."""
        if not isinstance(mode, bool):
            raise TypeError("training mode must be a boolean")
        self.training = mode
        for child in self.children():
            child.train(mode)
        return self

    def eval(self) -> 'Module':
        """Use evaluation behavior, including disabling dropout."""
        return self.train(False)

    def zero_grad(self) -> None:
        """Set all parameter gradients to None."""
        for p in self.parameters(): 
            p.grad = None
    
    def parameters(self) -> List[Tensor]:
        """Collect child parameters, counting shared tensors only once."""
        return _unique_parameters(p for child in self.children() for p in child.parameters())
    
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Allow module to be called like a function."""
        return self.forward(*args, **kwargs)


class Embedding(Module):
    """Look up one trainable vector per integer ID, appending embedding_dim to the shape.

    The optional padding row starts at zero and receives no lookup gradients.
    A negative padding_idx counts from the end, but input IDs must be nonnegative.
    """
    def __init__(self, num_embeddings: int, embedding_dim: int, padding_idx: int | None = None) -> None:
        super().__init__()
        if any(type(n) is not int or n <= 0 for n in (num_embeddings, embedding_dim)):
            raise ValueError("num_embeddings and embedding_dim must be positive integers")
        if padding_idx is not None:
            if type(padding_idx) is not int or not -num_embeddings <= padding_idx < num_embeddings:
                raise ValueError("padding_idx must identify a row of the embedding table")
            padding_idx %= num_embeddings

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.weight = Tensor.randn((num_embeddings, embedding_dim))
        if padding_idx is not None:
            for j in range(embedding_dim):
                self.weight.storage[padding_idx * embedding_dim + j] = 0.0
        self.weight.requires_grad = True

    def parameters(self) -> List[Tensor]:
        return [self.weight]

    def forward(self, indices: Tensor) -> Tensor:
        weight, dim, padding_idx = self.weight, self.embedding_dim, self.padding_idx
        # Save only the discrete row numbers, in logical order even for a view.
        rows = []
        for value in indices.detach().reshape((indices.size,)).to_list():
            if not 0 <= value < self.num_embeddings or value != int(value):
                raise ValueError(f"Expected an integer index in [0, {self.num_embeddings}), got {value}")
            rows.append(int(value))

        values = [weight.storage[weight._get_physical_index((row, j))]
                  for row in rows for j in range(dim)]
        out = Tensor(values, indices.shape + (dim,))

        def _backward(out):
            if not weight.requires_grad: return
            if weight.grad is None: weight.grad = Tensor.zeros(weight.shape)
            # Every occurrence contributes to the same row of the table.
            grad = out.grad.reshape((len(rows), dim))
            for i, row in enumerate(rows):
                if row == padding_idx: continue
                for j in range(dim):
                    dst = weight.grad._get_physical_index((row, j))
                    src = grad._get_physical_index((i, j))
                    weight.grad.storage[dst] += grad.storage[src]

        return out._record('Embedding', (weight,), _backward)


class Linear(Module):
    """
    Fully connected (dense) layer: y = xW + b
    
    Initialized with small random weights following:
    w ~ U(-1/sqrt(in_features), 1/sqrt(in_features))
    b = 0
    """
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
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
        super().__init__()
        self.layers = layers
    
    def forward(self, x: Tensor) -> Tensor:
        """Apply all layers sequentially."""
        for layer in self.layers: 
            x = layer(x)
        return x
    
    def children(self) -> Iterable[Module]:
        return (layer for layer in self.layers if isinstance(layer, Module))

    def parameters(self) -> List[Tensor]:
        """Include callable layers that provide parameters without inheriting Module."""
        return _unique_parameters(
            p for layer in self.layers if hasattr(layer, 'parameters') for p in layer.parameters()
        )


class Dropout(Module):
    """Drop elements independently during training and scale survivors by 1/(1-p)."""

    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        if not 0.0 <= p <= 1.0:
            raise ValueError("Dropout probability must be between 0 and 1")
        self.p = p

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0:
            return x
        if self.p == 1:
            return x * 0.0
        scale = 1.0 / (1.0 - self.p)
        # Multiplication reuses the same mask during the backward pass.
        mask = [0.0 if random.random() < self.p else scale for _ in range(x.size)]
        return x * Tensor(mask, x.shape)


class LayerNorm(Module):
    """Normalize the trailing dimensions using their mean and population variance.

    An integer normalizes the last dimension. A tuple normalizes those dimensions
    together. Optional scale and bias parameters have that same shape.
    A positive eps keeps normalization defined for constant inputs.
    """
    def __init__(self, normalized_shape: int | tuple[int, ...], eps: float = 1e-5,
                 elementwise_affine: bool = True, bias: bool = True) -> None:
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        if not isinstance(normalized_shape, tuple) or not normalized_shape or any(
            type(d) is not int or d <= 0 for d in normalized_shape
        ):
            raise ValueError("normalized_shape must be a positive integer or a tuple of positive integers")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")

        self.normalized_shape = normalized_shape
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.weight = self.bias = None
        if elementwise_affine:
            self.weight = Tensor.ones(normalized_shape)
            self.weight.requires_grad = True
            if bias:
                self.bias = Tensor.zeros(normalized_shape)
                self.bias.requires_grad = True

    def forward(self, x: Tensor) -> Tensor:
        n = len(self.normalized_shape)
        if x.shape[-n:] != self.normalized_shape:
            raise ValueError(f"Expected trailing shape {self.normalized_shape}, got input shape {x.shape}")
        axes = tuple(range(x.ndim - n, x.ndim))
        # Subtract a common offset before averaging to preserve small differences
        # between large values. This offset cancels out when we subtract the mean.
        first = (slice(None),) * (x.ndim - n) + (slice(0, 1),) * n
        shifted = x - x.detach()[first]
        centered = shifted - shifted.mean(axis=axes, keepdim=True)
        variance = (centered ** 2).mean(axis=axes, keepdim=True)
        out = centered / (variance + self.eps) ** 0.5
        if self.weight is not None:
            out = out * self.weight
        if self.bias is not None:
            out = out + self.bias
        return out

    def parameters(self) -> List[Tensor]:
        return [p for p in (self.weight, self.bias) if p is not None]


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


class Softmax(Module):
    """Turn logits into probabilities along dim (the last dimension by default)."""

    def __init__(self, dim: int = -1) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        return x.softmax(axis=self.dim)
