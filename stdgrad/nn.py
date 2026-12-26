"""
Neural Network modules for StdGrad.

Provides high-level components for building neural networks:
- Module: Base class for all layers
- Linear: Fully connected layer
- Conv2d, MaxPool2d, AvgPool2d, BatchNorm2d and Flatten for images
- Sequential: Container for stacking layers
- Embedding, LayerNorm and Dropout for sequence models
- MultiHeadAttention and TransformerEncoderBlock for processing token sequences
- Activation layers: ReLU, Tanh, Sigmoid, Softmax
"""

import math
import operator
import random
from collections import Counter, OrderedDict
from itertools import product
from textwrap import indent
from typing import Any, Callable, Iterable, List, TypeVar

from stdgrad._convolution import _conv2d
from stdgrad._hooks import BackwardHook, ForwardHook, HookHandle, observe_backward
from stdgrad._pooling import _pool2d, _pool_settings
from stdgrad._spatial import _pair
from stdgrad._state import finite_number, pack_tensor, require_keys, unpack_tensor
from stdgrad.anomaly import detect_anomaly
from stdgrad.engine import Storage, Tensor, _DEFAULT_AXIS, _softmax_axis
from stdgrad.grad_mode import is_grad_enabled


_ModuleT = TypeVar("_ModuleT", bound="Module")


def _unique_parameters(params: Iterable[Tensor]) -> List[Tensor]:
    """Keep each tensor once by identity, in first-seen order."""
    return list({id(p): p for p in params}.values())


class Module:
    """Base class for all neural network modules."""

    # Only explicitly declared tensors persist alongside the parameters.
    _buffer_names: tuple[str, ...] = ()
    _forward_hooks: OrderedDict[object, ForwardHook] | None = None
    _backward_hooks: OrderedDict[object, BackwardHook] | None = None

    def __init__(self) -> None:
        self.training = True

    def _extra_repr(self) -> str:
        """Describe this layer's settings without printing its tensors."""
        return ""

    def __repr__(self) -> str:
        """Describe a module tree, referring to shared layers by their first path."""
        seen: dict[int, str] = {}

        def describe(layer: object, path: str) -> str:
            if id(layer) in seen:
                return f"<shared with {seen[id(layer)]}>"
            seen[id(layer)] = path or "<root>"
            name = type(layer).__name__
            if not isinstance(layer, Module):
                return getattr(layer, "__name__", f"{name}()")

            settings = layer._extra_repr()
            children = []
            for key, child in _fields(layer):
                if isinstance(layer, Sequential) or isinstance(child, Module):
                    child_path = f"{path}.{key}" if path else str(key)
                    children.append(f"({key}): {describe(child, child_path)}")
            if not children:
                return f"{name}({settings})"
            if settings:
                children.insert(0, settings)
            contents = indent("\n".join(children), "  ")
            return f"{name}(\n{contents}\n)"

        return describe(self, "")

    def summary(self) -> str:
        """Return the module tree and unique parameter and buffer sizes without a forward pass."""
        total = trainable = buffers = 0
        rows = [("Name", "Shape", "Count", "Kind")]
        for name, param in self.named_parameters():
            total += param.size
            if param.requires_grad:
                trainable += param.size
            kind = "trainable" if param.requires_grad else "frozen"
            rows.append((name, str(param.shape), str(param.size), kind))
        for name, buffer in self.named_buffers():
            buffers += buffer.size
            rows.append((name, str(buffer.shape), str(buffer.size), "buffer"))

        lines = [repr(self), ""]
        if len(rows) > 1:
            widths = [max(len(row[i]) for row in rows) for i in range(3)]
            for name, shape, count, kind in rows:
                lines.append(f"{name:<{widths[0]}}  {shape:<{widths[1]}}  {count:>{widths[2]}}  {kind}")
            lines.append("")
        lines.extend((f"Total parameters: {total}", f"Trainable parameters: {trainable}",
                      f"Buffer elements: {buffers}"))
        return "\n".join(lines)

    def children(self) -> Iterable['Module']:
        """Yield submodules assigned directly to this module."""
        return (v for v in vars(self).values() if isinstance(v, Module))

    def train(self: _ModuleT, mode: bool = True) -> _ModuleT:
        """Set the mode of this module and its children without changing autograd."""
        if not isinstance(mode, bool):
            raise TypeError("training mode must be a boolean")
        self.training = mode
        for child in self.children():
            child.train(mode)
        return self

    def eval(self: _ModuleT) -> _ModuleT:
        """Use evaluation behavior, including disabling dropout."""
        return self.train(False)

    def zero_grad(self) -> None:
        """Set all parameter gradients to None."""
        for p in self.parameters(): 
            p.grad = None
    
    def parameters(self) -> List[Tensor]:
        """Collect child parameters, counting shared tensors only once."""
        return _unique_parameters(p for child in self.children() for p in child.parameters())

    def _tensor_fields(self):
        """Walk tensor attributes once, including nested and shared modules."""
        visited = set()

        def visit(layer, prefix):
            if id(layer) in visited:
                return
            visited.add(id(layer))
            for key, value in _fields(layer):
                path = f"{prefix}{key}"
                if isinstance(value, Tensor):
                    yield path, layer, key, value
                elif hasattr(value, "parameters"):
                    yield from visit(value, path + ".")

        yield from visit(self, "")

    def named_parameters(self) -> Iterable[tuple[str, Tensor]]:
        """Yield each parameter once, using its first path through the model."""
        paths: dict[int, str] = {}
        for path, _, _, tensor in self._tensor_fields():
            paths.setdefault(id(tensor), path)
        # Only parameters() decides membership and order. Unnamed parameters
        # supplied by custom layers get a stable index instead of a memory ID.
        used = set()
        for i, param in enumerate(_unique_parameters(self.parameters())):
            name = paths.get(id(param), str(i))
            if name in used:
                raise ValueError(f"Duplicate parameter name {name!r}")
            used.add(name)
            yield name, param

    def _buffer_fields(self):
        seen = set()
        for path, layer, key, tensor in self._tensor_fields():
            if key in getattr(layer, "_buffer_names", ()) and id(tensor) not in seen:
                seen.add(id(tensor))
                yield path, layer, key, tensor

    def named_buffers(self) -> Iterable[tuple[str, Tensor]]:
        """Yield persistent non-parameter tensors such as running statistics."""
        for path, _, _, tensor in self._buffer_fields():
            yield path, tensor

    def buffers(self) -> List[Tensor]:
        return [tensor for _, tensor in self.named_buffers()]

    def _state_tensors(self) -> dict[str, Tensor]:
        tensors = dict(self.named_parameters())
        for name, tensor in self.named_buffers():
            if name in tensors:
                raise ValueError(f"Duplicate state name {name!r}")
            tensors[name] = tensor
        return tensors

    def _validate_buffers(self, tensors: dict[str, Tensor]) -> None:
        for path, layer, key, _ in self._buffer_fields():
            layer._validate_buffer(key, tensors[path])

    def _validate_buffer(self, name: str, value: Tensor) -> None:
        """Subclasses may impose additional constraints on persistent buffers."""

    def state_dict(self) -> dict[str, dict[str, list]]:
        """Snapshot parameters and persistent buffers as independent JSON records."""
        tensors = self._state_tensors()
        self._validate_buffers(tensors)
        return {name: pack_tensor(t) for name, t in tensors.items()}

    def _prepare_state(self, state: dict) -> Callable[[], None]:
        """Validate now so a checkpoint can commit model and optimizer together."""
        tensors = self._state_tensors()
        require_keys(state, tensors, "model state")
        sources = {name: unpack_tensor(state[name], t.shape, name) for name, t in tensors.items()}
        self._validate_buffers(sources)
        uses = Counter(t.storage for t in tensors.values())
        dense = []
        views: dict[tuple[Storage, int], float] = {}
        for name, param in tensors.items():
            source = sources[name]
            if param.is_contiguous() and uses[param.storage] == 1:
                dense.append((param, source))
                continue

            # Views can overlap. Every write to the same location must agree.
            indices = product(*(range(n) for n in param.shape))
            for i, index in enumerate(indices):
                slot = (param.storage, param._get_physical_index(index))
                value = source.storage[i]
                if views.setdefault(slot, value) != value:
                    raise ValueError(f"{name} conflicts with an overlapping parameter")

        def commit():
            for param, source in dense:
                for i in range(source.size):
                    param.storage[param.offset + i] = source.storage[i]
            for (storage, i), value in views.items():
                storage[i] = value
            for param in tensors.values():
                param.grad = None

        return commit

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore a complete snapshot in place and clear stale gradients."""
        apply = self._prepare_state(state)
        apply()

    def forward(self, *args: Any, **kwargs: Any) -> Tensor:
        """Override this method to specify the computation performed by the module."""
        raise NotImplementedError(f"Implement forward() in {type(self).__name__} before calling it")

    def register_forward_hook(self, hook: ForwardHook) -> HookHandle:
        """Observe (module, positional inputs, output) after each successful call.

        Treat the tensors as read-only. The hook's return value is ignored.
        """
        if self._forward_hooks is None:
            self._forward_hooks = OrderedDict()
        return HookHandle(self._forward_hooks, hook)

    def register_backward_hook(self, hook: BackwardHook) -> HookHandle:
        """Observe (module, input gradients, output gradients) after backward.

        Receive a tuple per side, with None for any positional input without
        a gradient. Register before the forward pass and keep the handle active
        through backward. The hook's return value is ignored.
        """
        if self._backward_hooks is None:
            self._backward_hooks = OrderedDict()
        return HookHandle(self._backward_hooks, hook)

    def __call__(self, *args: Any, **kwargs: Any) -> Tensor:
        """Run the layer and its registered observers."""
        if self._backward_hooks and is_grad_enabled():
            output = observe_backward(self, args, kwargs, self._backward_hooks)
        else:
            output = self.forward(*args, **kwargs)
        if self._forward_hooks:
            for hook in tuple(self._forward_hooks.values()):
                hook(self, args, output)
        return output


def _fields(layer: object) -> Iterable[tuple[str | int, object]]:
    """Use the same paths for snapshot keys and model inspection."""
    if isinstance(layer, Sequential):
        return enumerate(layer.layers)
    return getattr(layer, "__dict__", {}).items()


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

    def _extra_repr(self) -> str:
        return (f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}, "
                f"padding_idx={self.padding_idx}")

    def parameters(self) -> List[Tensor]:
        return [self.weight]

    def forward(self, indices: Tensor) -> Tensor:
        weight, dim, padding_idx = self.weight, self.embedding_dim, self.padding_idx
        # Save only the discrete row numbers, in logical order even for a view.
        rows: list[int] = []
        for value in indices._values():
            if not 0 <= value < self.num_embeddings or value != int(value):
                raise ValueError(f"Expected an integer index in [0, {self.num_embeddings}) for Embedding, "
                                 f"got {value} at position {len(rows)} in the flattened input")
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


class Conv2d(Module):
    """Apply learned 2D filters to CHW or NCHW images, with optional zero padding.

    Weights have shape (out_channels, in_channels // groups, kernel_h, kernel_w).
    Each group maps its own block of input channels to a block of output channels.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int | tuple[int, int],
                 stride: int | tuple[int, int] = 1, padding: int | tuple[int, int] = 0,
                 dilation: int | tuple[int, int] = 1, groups: int = 1, bias: bool = True) -> None:
        super().__init__()
        if any(type(n) is not int or n <= 0 for n in (in_channels, out_channels, groups)):
            raise ValueError("in_channels, out_channels and groups must be positive integers")
        if in_channels % groups or out_channels % groups:
            raise ValueError("groups must divide in_channels and out_channels")
        if not isinstance(bias, bool):
            raise TypeError("bias must be a boolean")
        self.in_channels, self.out_channels, self.groups = in_channels, out_channels, groups
        self.kernel_size = _pair(kernel_size, "kernel_size")
        self.stride = _pair(stride, "stride")
        self.padding = _pair(padding, "padding", allow_zero=True)
        self.dilation = _pair(dilation, "dilation")

        shape = (out_channels, in_channels // groups, *self.kernel_size)
        bound = 1.0 / math.sqrt(math.prod(shape[1:]))
        self.weight = Tensor.uniform(shape, -bound, bound)
        self.weight.requires_grad = True
        self.bias = None
        if bias:
            self.bias = Tensor.zeros((out_channels,))
            self.bias.requires_grad = True

    def _extra_repr(self) -> str:
        return (f"in_channels={self.in_channels}, out_channels={self.out_channels}, "
                f"kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}, "
                f"dilation={self.dilation}, groups={self.groups}, bias={self.bias is not None}")

    def parameters(self) -> List[Tensor]:
        return [self.weight] if self.bias is None else [self.weight, self.bias]

    def forward(self, x: Tensor) -> Tensor:
        out = _conv2d(x, self.weight, self.stride, self.padding, self.dilation, self.groups)
        if self.bias is not None:
            out = out + self.bias.reshape((self.out_channels, 1, 1))
        return out


def _feature_count(value: int, name: str, minimum: int) -> int:
    """Accept integer indices, including integer subclasses, just like tensor shapes."""
    try:
        count = operator.index(value)
    except TypeError:
        count = -1
    if isinstance(value, bool) or count < minimum:
        kind = "positive" if minimum else "nonnegative"
        raise ValueError(f"Linear requires a {kind} integer {name}, got {value!r}")
    return count


class Linear(Module):
    """
    Fully connected (dense) layer: y = xW + b
    
    Initialized with small random weights following:
    w ~ U(-1/sqrt(in_features), 1/sqrt(in_features))
    b = 0
    """
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        in_features = _feature_count(in_features, "in_features", 1)
        out_features = _feature_count(out_features, "out_features", 0)
        std = 1.0 / math.sqrt(in_features)
        self.w = Tensor.uniform((in_features, out_features), -std, std)
        self.w.requires_grad = True
        self.b = Tensor.zeros((out_features,))
        self.b.requires_grad = True

    def _extra_repr(self) -> str:
        return f"in_features={self.w.shape[0]}, out_features={self.w.shape[1]}"

    def forward(self, x: Tensor) -> Tensor:
        """Apply linear transformation: y = x @ w + b"""
        if not isinstance(x, Tensor):
            raise TypeError(f"Linear expected a Tensor, got {type(x).__name__}. Wrap input data in Tensor(...).")
        if not x.ndim or x.shape[-1] != self.w.shape[0]:
            raise ValueError(f"Linear expected {self.w.shape[0]} features in the last dimension, "
                             f"got input shape {x.shape}. Check the input shape and in_features.")
        return x @ self.w + self.b
    
    def parameters(self) -> List[Tensor]:
        """Return [weights, bias]."""
        return [self.w, self.b]


class Sequential(Module):
    """
    Container module that applies layers in sequence.
    
    Output of layer i becomes input to layer i+1.
    """
    def __init__(self, *layers: Callable[[Tensor], Tensor]) -> None:
        super().__init__()
        for i, layer in enumerate(layers):
            if not callable(layer):
                raise TypeError(f"Sequential layer {i} must be callable, got {type(layer).__name__}. "
                                "Pass separate layers or unpack a list with Sequential(*layers).")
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


class MaxPool2d(Module):
    """Pool each image channel by its first maximum, ignoring padded positions."""

    def __init__(self, kernel_size: int | tuple[int, int], stride: int | tuple[int, int] | None = None,
                 padding: int | tuple[int, int] = 0, dilation: int | tuple[int, int] = 1) -> None:
        super().__init__()
        self.kernel_size, self.stride, self.padding = _pool_settings(kernel_size, stride, padding)
        self.dilation = _pair(dilation, "dilation")

    def _extra_repr(self) -> str:
        return (f"kernel_size={self.kernel_size}, stride={self.stride}, "
                f"padding={self.padding}, dilation={self.dilation}")

    def forward(self, x: Tensor) -> Tensor:
        return _pool2d(x, self.kernel_size, self.stride, self.padding,
                       maximum=True, dilation=self.dilation)


class AvgPool2d(Module):
    """Average each channel over spatial windows, counting padded zeros by default."""

    def __init__(self, kernel_size: int | tuple[int, int], stride: int | tuple[int, int] | None = None,
                 padding: int | tuple[int, int] = 0, count_include_pad: bool = True) -> None:
        super().__init__()
        self.kernel_size, self.stride, self.padding = _pool_settings(kernel_size, stride, padding)
        if not isinstance(count_include_pad, bool):
            raise TypeError("count_include_pad must be a boolean")
        self.count_include_pad = count_include_pad

    def _extra_repr(self) -> str:
        return (f"kernel_size={self.kernel_size}, stride={self.stride}, "
                f"padding={self.padding}, count_include_pad={self.count_include_pad}")

    def forward(self, x: Tensor) -> Tensor:
        return _pool2d(x, self.kernel_size, self.stride, self.padding,
                       maximum=False, count_include_pad=self.count_include_pad)


class Dropout(Module):
    """Drop elements independently during training and scale survivors by 1/(1-p)."""

    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        if not 0.0 <= p <= 1.0:
            raise ValueError("Dropout probability must be between 0 and 1")
        self.p = p

    def _extra_repr(self) -> str:
        return f"p={self.p}"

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

    def _extra_repr(self) -> str:
        return (f"normalized_shape={self.normalized_shape}, eps={self.eps}, "
                f"elementwise_affine={self.elementwise_affine}, bias={self.bias is not None}")

    def forward(self, x: Tensor) -> Tensor:
        n = len(self.normalized_shape)
        if x.shape[-n:] != self.normalized_shape:
            raise ValueError(f"Expected trailing shape {self.normalized_shape} for LayerNorm, "
                             f"got input shape {x.shape}")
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


class Flatten(Module):
    """Merge dimensions start_dim through end_dim, keeping the batch by default."""

    def __init__(self, start_dim: int = 1, end_dim: int = -1) -> None:
        super().__init__()
        if type(start_dim) is not int or type(end_dim) is not int:
            raise TypeError("Flatten dimensions must be integers")
        self.start_dim = start_dim
        self.end_dim = end_dim

    def _extra_repr(self) -> str:
        return f"start_dim={self.start_dim}, end_dim={self.end_dim}"

    def forward(self, x: Tensor) -> Tensor:
        return x.flatten(self.start_dim, self.end_dim)


class BatchNorm2d(Module):
    """Normalize each NCHW channel across the batch and spatial dimensions.

    Training normalizes with the population variance. The running estimate
    uses the unbiased sample variance and is used during evaluation.
    Set momentum=None to average the statistics of all batches equally.
    """

    _buffer_names = ("running_mean", "running_var", "num_batches_tracked")

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float | None = 0.1,
                 affine: bool = True, track_running_stats: bool = True) -> None:
        super().__init__()
        if type(num_features) is not int or num_features <= 0:
            raise ValueError("num_features must be a positive integer")
        if finite_number(eps, "eps") <= 0:
            raise ValueError("eps must be positive")
        if momentum is not None and not 0 <= finite_number(momentum, "momentum") <= 1:
            raise ValueError("momentum must be between 0 and 1 or None")
        if type(affine) is not bool or type(track_running_stats) is not bool:
            raise TypeError("affine and track_running_stats must be booleans")
        self.num_features, self.eps, self.momentum = num_features, eps, momentum
        self.affine, self.track_running_stats = affine, track_running_stats
        shape = (num_features,)
        self.weight = self.bias = None
        if affine:
            self.weight = Tensor.ones(shape)
            self.bias = Tensor.zeros(shape)
            self.weight.requires_grad = self.bias.requires_grad = True
        self.running_mean = Tensor.zeros(shape) if track_running_stats else None
        self.running_var = Tensor.ones(shape) if track_running_stats else None
        self.num_batches_tracked = Tensor(0) if track_running_stats else None

    def _extra_repr(self) -> str:
        return (f"num_features={self.num_features}, eps={self.eps}, momentum={self.momentum}, "
                f"affine={self.affine}, track_running_stats={self.track_running_stats}")

    def parameters(self) -> List[Tensor]:
        if not self.affine:
            return []
        assert self.weight is not None and self.bias is not None
        return [self.weight, self.bias]

    def _validate_buffer(self, name: str, value: Tensor) -> None:
        if name == "running_var" and any(v < 0 for v in value._values()):
            raise ValueError("BatchNorm2d running_var must be nonnegative")
        if name == "num_batches_tracked":
            count = value.item()
            if count < 0 or not float(count).is_integer():
                raise ValueError("num_batches_tracked must be a nonnegative integer")

    def _update_stats(self, mean: Tensor, variance: Tensor, count: int) -> None:
        # Only floats enter the running buffers, keeping earlier graphs collectible.
        assert self.num_batches_tracked is not None
        rate = self.momentum if self.momentum is not None else 1.0 / self.num_batches_tracked.item()

        def update(buffer, channel, value):
            index = buffer._get_physical_index((channel,))
            buffer.storage[index] = (1 - rate) * buffer.storage[index] + rate * value

        for c, (m, v) in enumerate(zip(mean._values(), variance._values())):
            update(self.running_mean, c, m)
            update(self.running_var, c, v * (count / (count - 1)))

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != self.num_features:
            raise ValueError(f"Expected shape (N, {self.num_features}, H, W) for BatchNorm2d, got {x.shape}")
        count = x.size // self.num_features
        shape = (1, self.num_features, 1, 1)
        use_batch = self.training or not self.track_running_stats
        if use_batch and count == 1:
            raise ValueError("BatchNorm2d needs more than one value per channel for batch statistics")
        stats = None
        if count == 0:
            out = x * 1.0
        elif use_batch:
            # Shift first to preserve small differences around a large common offset.
            axes = (0, 2, 3)
            origin = x.detach()[:1, :, :1, :1]
            shifted = x - origin
            mean = shifted.mean(axis=axes, keepdim=True)
            centered = shifted - mean
            variance = (centered ** 2).mean(axis=axes, keepdim=True)
            out = centered / (variance + self.eps).sqrt()
            if self.track_running_stats:
                stats = (origin + mean.detach(), variance, count)
        else:
            assert self.running_mean is not None and self.running_var is not None
            centered = x - self.running_mean.reshape(shape)
            out = centered / (self.running_var.reshape(shape) + self.eps).sqrt()
        if self.affine:
            assert self.weight is not None and self.bias is not None
            out = out * self.weight.reshape(shape) + self.bias.reshape(shape)
        # Count successful training calls, including empty batches with no observations.
        if self.training and self.track_running_stats:
            counter = self.num_batches_tracked
            assert counter is not None
            counter.storage[counter.offset] += 1
            if stats is not None:
                self._update_stats(*stats)
        return out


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

    def __init__(self, dim: int = _DEFAULT_AXIS, *, axis: int | None = None) -> None:
        super().__init__()
        self.dim = _softmax_axis(dim, axis)

    def _extra_repr(self) -> str:
        return f"dim={self.dim}"

    def forward(self, x: Tensor) -> Tensor:
        return x.softmax(axis=self.dim)


def scaled_dot_product_attention(query: Tensor, key: Tensor, value: Tensor, *,
                                 causal: bool = False, dropout_p: float = 0.0) -> Tensor:
    """Mix values according to the similarity between queries and keys.

    Inputs have shapes (..., L, D), (..., S, D) and (..., S, V). Leading
    dimensions broadcast and the result has shape (..., L, V). In causal
    mode, query i can only see keys j <= i, even when L and S differ.
    This function always applies the given dropout probability to the
    attention weights. Use zero for evaluation.
    """
    return _attention(query, key, value, causal, Dropout(dropout_p))


def _attention(query: Tensor, key: Tensor, value: Tensor, causal: bool, dropout: Dropout) -> Tensor:
    if not isinstance(causal, bool):
        raise TypeError("causal must be a boolean")
    if min(query.ndim, key.ndim, value.ndim) < 2:
        raise ValueError("Attention inputs must have sequence and feature dimensions, "
                         f"got shapes {query.shape}, {key.shape}, {value.shape}")
    depth = query.shape[-1]
    if depth == 0 or key.shape[-1] != depth:
        raise ValueError("Query and key must have the same positive feature dimension, "
                         f"got shapes {query.shape} and {key.shape}")
    if key.shape[-2] != value.shape[-2]:
        raise ValueError("Key and value must have the same sequence length, "
                         f"got shapes {key.shape} and {value.shape}")

    # Scale first so the unscaled dot product cannot overflow before division.
    scores = (query / math.sqrt(depth)) @ key.transpose(-2, -1)
    if causal:
        # One mask broadcasts over all batches and heads. Masking before
        # softmax gives future tokens exactly zero probability and gradient.
        rows, cols = scores.shape[-2:]
        mask = [0.0 if j <= i else -math.inf for i in range(rows) for j in range(cols)]
        # The mask intentionally produces -inf. Check the unmasked scores
        # and the softmax result, and still check the addition's backward rule.
        with detect_anomaly(False):
            scores = scores + Tensor(mask, (rows, cols))
    weights = scores.softmax(axis=-1)
    return dropout(weights) @ value


class MultiHeadAttention(Module):
    """Batch-first attention with independent query, key and value projections.

    Call layer(x) for self-attention or layer(query, key, value) for
    cross-attention. Inputs have shape (batch, time, embed_dim) or
    (time, embed_dim). The result has the same shape as the query.
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, *,
                 causal: bool = False) -> None:
        super().__init__()
        if any(type(n) is not int or n <= 0 for n in (embed_dim, num_heads)):
            raise ValueError("embed_dim and num_heads must be positive integers")
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        if not isinstance(causal, bool):
            raise TypeError("causal must be a boolean")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.causal = causal
        self.dropout = Dropout(dropout)
        self.q_proj = Linear(embed_dim, embed_dim)
        self.k_proj = Linear(embed_dim, embed_dim)
        self.v_proj = Linear(embed_dim, embed_dim)
        self.out_proj = Linear(embed_dim, embed_dim)

    def _extra_repr(self) -> str:
        return f"embed_dim={self.embed_dim}, num_heads={self.num_heads}, causal={self.causal}"

    def _split_heads(self, x: Tensor) -> Tensor:
        # (..., time, channels) -> (..., heads, time, head_dim)
        shape = x.shape[:-1] + (self.num_heads, self.head_dim)
        return x.reshape(shape).transpose(-3, -2)

    def forward(self, query: Tensor, key: Tensor | None = None, value: Tensor | None = None) -> Tensor:
        if key is None and value is None:
            key = value = query
        elif key is None or value is None:
            raise ValueError("Provide both key and value for cross-attention")
        for name, x in (("query", query), ("key", key), ("value", value)):
            if x.ndim not in (2, 3) or x.shape[-1] != self.embed_dim:
                raise ValueError(f"Expected {name} shape (time, {self.embed_dim}) "
                                 f"or (batch, time, {self.embed_dim}) for MultiHeadAttention, got {x.shape}")
            if x.shape[:-2] != query.shape[:-2]:
                raise ValueError("Query, key and value must have matching batch dimensions, "
                                 f"got query shape {query.shape} and {name} shape {x.shape}")

        q = self._split_heads(self.q_proj(query))
        k = self._split_heads(self.k_proj(key))
        v = self._split_heads(self.v_proj(value))
        heads = _attention(q, k, v, self.causal, self.dropout)
        merged = heads.transpose(-3, -2).reshape(query.shape)
        return self.out_proj(merged)


class TransformerEncoderBlock(Module):
    """Pre-norm self-attention and a ReLU feed-forward network, each with a residual.

    The hidden width defaults to four times embed_dim. Set causal=True
    for autoregressive prediction. Input and output shapes are identical.
    """

    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int | None = None,
                 dropout: float = 0.0, *, causal: bool = False) -> None:
        super().__init__()
        if ff_dim is not None and (type(ff_dim) is not int or ff_dim <= 0):
            raise ValueError("ff_dim must be a positive integer")
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout, causal=causal)
        self.norm1 = LayerNorm(embed_dim)
        self.norm2 = LayerNorm(embed_dim)
        hidden = 4 * embed_dim if ff_dim is None else ff_dim
        self.linear1 = Linear(embed_dim, hidden)
        self.linear2 = Linear(hidden, embed_dim)
        self.dropout = Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.dropout(self.attn(self.norm1(x)))
        hidden = self.linear1(self.norm2(x)).relu()
        return x + self.dropout(self.linear2(self.dropout(hidden)))
