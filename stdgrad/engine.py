"""
StdGrad: A tensor-based autograd engine
Extends Micrograd with n-dimensional tensor support, broadcasting, and optimizers.

References:
- Micrograd: https://github.com/karpathy/micrograd
- PyTorch Internals: http://blog.ezyang.com/2019/05/pytorch-internals/
"""

import math
import random
import sys
from collections.abc import Sequence
from itertools import product, repeat
from functools import reduce
import operator
from typing import Any, Callable, Iterable, List, Optional, Tuple, TypeAlias, Union

from stdgrad.anomaly import _check_finite, _forward_site, is_anomaly_enabled
from stdgrad.grad_mode import is_grad_enabled, no_grad


# --- 1. Core Utilities ---


_Axes: TypeAlias = int | tuple[int, ...] | list[int] | None
_Backward: TypeAlias = Callable[["Tensor"], Optional[Callable[[], None]]]


class _DefaultAxis(int):
    """Distinguish the softmax default from an explicitly supplied -1."""


_DEFAULT_AXIS = _DefaultAxis(-1)


def _softmax_axis(axis: int, dim: int | None) -> int:
    if axis is _DEFAULT_AXIS:
        return -1 if dim is None else dim
    if dim is not None:
        raise TypeError("Specify either axis or dim, not both")
    return axis


def _axes_arg(axis: _Axes, dim: _Axes) -> _Axes:
    if axis is not None and dim is not None:
        raise TypeError("Specify either axis or dim, not both")
    return axis if dim is None else dim


def get_strides(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    """
    Compute strides for a given shape in row-major (C-style) order.
    
    Strides tell us how many elements to skip in storage to move one step
    along each dimension.
    
    Example:
        shape (2, 3) -> strides (3, 1)
        To access element [i, j], we use storage[offset + i*3 + j*1]
    """
    if not shape: return ()
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


def broadcast_shapes(s1: Tuple[int, ...], s2: Tuple[int, ...]) -> Tuple[int, ...]:
    """
    Compute the broadcasted shape of two shapes following NumPy rules.
    
    Rules:
    1. If shapes have different lengths, prepend 1s to the shorter shape
    2. For each dimension, they must match or one must be 1
    3. A size of 1 takes the other dimension's size, including 0
    
    References: https://numpy.org/doc/stable/user/basics.broadcasting.html
    """
    if s1 == s2: return s1
    left, right = s1, s2
    diff = len(s1) - len(s2)
    if diff > 0: s2 = (1,) * diff + s2
    elif diff < 0: s1 = (1,) * -diff + s1
    out_shape = []
    for axis, (d1, d2) in enumerate(zip(s1, s2), start=-len(s1)):
        if d1 == d2: out_shape.append(d1)
        elif d1 == 1: out_shape.append(d2)
        elif d2 == 1: out_shape.append(d1)
        else:
            raise ValueError(
                f"Shape mismatch: cannot broadcast {left} and {right}. "
                f"Axis {axis} has lengths {d1} and {d2}. They must match or one must be 1."
            )
    return tuple(out_shape)


def _broadcast_strides(shape: tuple, strides: tuple, out_shape: tuple) -> tuple:
    """Align an input with a compatible result. Repeated dimensions never advance."""
    leading = (0,) * (len(out_shape) - len(shape))
    return leading + tuple(0 if d == 1 else s for d, s in zip(shape, strides))


def _offsets(shape: tuple, strides: tuple, start: int = 0) -> Iterable[int]:
    """Visit storage indices in logical order, including reversed and repeated rows."""
    if not shape:
        yield start
        return
    if 0 in shape:
        return
    # Walk a whole row at a time. Keep a single index for the outer axes.
    width, step = shape[-1], strides[-1]
    index = [0] * (len(shape) - 1)
    base = start
    for _ in range(math.prod(shape[:-1])):
        if step == 0:
            yield from repeat(base, width)
        else:
            yield from range(base, base + width * step, step)
        for axis in reversed(range(len(index))):
            index[axis] += 1
            base += strides[axis]
            if index[axis] < shape[axis]:
                break
            base -= shape[axis] * strides[axis]
            index[axis] = 0


def _divide(a: float, b: float) -> float:
    """Use IEEE signs for division by zero, including a denominator of -0.0."""
    if b != 0:
        return a / b
    if a == 0 or math.isnan(a):
        return math.nan
    return math.copysign(math.inf, a) * math.copysign(1.0, b)


def _divisor_grad(a: float, b: float) -> float:
    """Evaluate -a / b² without losing a representable slope to the square."""
    square = b * b
    if square < sys.float_info.min or math.isinf(square):
        return _divide(_divide(-a, b), b)
    return -a / square


def _checked_shape(shape: Iterable[int]) -> tuple[int, ...]:
    """Validate dimensions before allocating storage, consuming iterators once."""
    try:
        shape = tuple(map(operator.index, shape))
    except TypeError:
        raise ValueError("Tensor shape must use integers in an iterable. For a vector, pass (length,).") from None
    if any(d < 0 for d in shape):
        raise ValueError(f"Expected nonnegative dimensions, got shape {shape}")
    return shape


def unbroadcast(grad: 'Tensor', target_shape: Tuple[int, ...]) -> 'Tensor':
    """
    Reduce a gradient tensor to match the target shape during backpropagation.
    
    When forward broadcasting happens, the gradient must be reduced to match
    the original (smaller) shape by summing over extra dimensions and
    dimensions that were size 1.
    """
    if grad.shape == target_shape: return grad
    ndim_grad, ndim_target = len(grad.shape), len(target_shape)
    # Remove leading dimensions
    for _ in range(ndim_grad - ndim_target):
        grad = grad.sum(axis=0)
    # Sum over dimensions that were broadcasted (size 1 in target)
    axes_to_sum = []
    for i, (g_dim, t_dim) in enumerate(zip(grad.shape, target_shape)):
        if t_dim == 1 and g_dim != 1: axes_to_sum.append(i)
    for axis in reversed(axes_to_sum):
        grad = grad.sum(axis=axis, keepdim=True)
    if grad.shape != target_shape:
        grad = grad.reshape(target_shape)
    return grad


# --- 2. Storage & Tensor ---


class Storage:
    """
    Simple wrapper around a flat list for tensor data.
    
    All tensor data is stored contiguously in this flat list.
    Strides are used to compute indices into this storage.
    """
    def __init__(self, data: Iterable[float]) -> None:
        self.data: list[float] = data if isinstance(data, list) else list(data)
        self.version = 0
    def __getitem__(self, idx: int) -> float:
        return self.data[idx]
    def __setitem__(self, idx: int, val: float) -> None:
        self.data[idx] = val
        self.version += 1
    def __len__(self) -> int:
        return len(self.data)
    def clone(self) -> 'Storage':
        return Storage(self.data[:])


_Nested: TypeAlias = Union[float, Sequence["_Nested"]]
_Operand: TypeAlias = Union["Tensor", _Nested]
_Values: TypeAlias = Union[float, list["_Values"]]


class Tensor:
    """
    N-dimensional tensor with support for autograd (automatic differentiation).
    
    Key concepts:
    - storage: flat list of all data
    - shape: tuple describing dimensions
    - strides: tuple describing step size in storage for each dimension
    - offset: starting position in storage (for sliced tensors)
    - grad: gradient tensor (computed during backpropagation)
    - _prev: operation inputs in argument order, including repeated inputs
    - _backward: rule that propagates this tensor's gradient to its inputs
    
    References:
    - PyTorch Internals: http://blog.ezyang.com/2019/05/pytorch-internals/
    """
    storage: Storage
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    offset: int
    requires_grad: bool
    grad: Optional['Tensor']

    def __init__(self, data: Union[Storage, _Operand], shape: Iterable[int] | None = None,
                 strides: Iterable[int] | None = None, offset: int = 0,
                 requires_grad: bool = False) -> None:
        # Accept integer indices without silently truncating floats.
        if shape is not None:
            shape = _checked_shape(shape)
        try:
            if strides is not None:
                strides = tuple(map(operator.index, strides))
            offset = operator.index(offset)
        except TypeError:
            raise ValueError("Tensor shape, strides and offset must use integers") from None

        if isinstance(data, Storage):
            self.storage = data
            if shape is None: raise ValueError("Shape required when creating from Storage")
        elif isinstance(data, Tensor):
            if strides is not None or offset != 0:
                raise ValueError("Use the tensor's storage to specify new strides or offset")
            if shape is not None and shape != data.shape:
                data = data.reshape(shape)
            self.storage = data.storage.clone()
            shape, strides, offset = data.shape, data.strides, data.offset
        else:
            flat_data, inferred_shape = self._flatten(data)
            self.storage = Storage(flat_data)
            shape = shape if shape is not None else inferred_shape
            # A dense input owns exactly the values described by its shape.
            if strides is None and offset == 0 and math.prod(shape) != len(flat_data):
                raise ValueError(
                    f"Cannot fit {len(flat_data)} values into shape {shape}. "
                    f"Expected {math.prod(shape)} values."
                )

        self.shape = shape
        self.strides = strides if strides is not None else get_strides(self.shape)
        self.offset = offset
        if isinstance(data, Storage) or strides is not None or offset != 0:
            self._validate_view()
        self.grad = None
        self.requires_grad = requires_grad
        self._backward: Optional[_Backward] = None
        self._prev: Tuple['Tensor', ...] = ()
        self._op = ''
        self._saved_versions: Tuple[Tuple[Storage, int], ...] = ()


    def _record(self, op: str, inputs: Tuple['Tensor', ...],
                backward: _Backward, *, save: Tuple['Tensor', ...] = ()) -> 'Tensor':
        """Attach history to a new result only when differentiation needs it."""
        if not is_grad_enabled():
            return self
        if is_anomaly_enabled():
            self._forward_site = _forward_site()
            _check_finite(self, f"Forward {op}", self._forward_site)
        if any(t.requires_grad for t in inputs):
            self.requires_grad = True
            self._op = op
            self._prev = inputs
            # Pass the result to the rule at call time. Capturing it in the
            # closure would create a cycle between the result and its rule.
            self._backward = backward
            # Views, including detach(), share a storage version. Check saved
            # values for in-place edits without copying their data.
            self._saved_versions = tuple((t.storage, t.storage.version) for t in save)
        return self


    def detach(self) -> 'Tensor':
        """Share this tensor's storage and layout without its graph or gradient."""
        return Tensor(self.storage, self.shape, self.strides, self.offset)


    def _accumulate_grad(self, grad: 'Tensor') -> None:
        """Store the first contribution directly, then add subsequent ones."""
        if self.grad is None:
            # A contribution may be a view or shared with another input. Copy its
            # logical values once, broadcasting reduced gradients as necessary.
            data = list(grad._values(self.shape))
            self.grad = Tensor(Storage(data), self.shape)
        else:
            self.grad += grad


    def _validate_view(self) -> None:
        """A view may use part of storage, but every reachable index must fit."""
        if len(self.strides) != self.ndim:
            raise ValueError("Expected one stride per dimension")
        if self.size == 0:
            return  # Empty slices never access storage.
        first = last = self.offset
        for dim, stride in zip(self.shape, self.strides):
            span = (dim - 1) * stride
            first += min(0, span)
            last += max(0, span)
        if first < 0 or last >= len(self.storage):
            raise ValueError("Tensor view extends outside its storage")


    @staticmethod
    def _flatten(data: Any) -> Tuple[List[float], Tuple[int, ...]]:
        """Recursively flatten nested numeric sequences and infer their shape."""
        if isinstance(data, (int, float, str, bytes, bytearray)) or not isinstance(data, Sequence):
            return [float(data)], ()
        if len(data) == 0: return [], (0,)
        items = iter(data)
        flat_data, first_shape = Tensor._flatten(next(items))
        for i, item in enumerate(items, start=1):
            values, shape = Tensor._flatten(item)
            if shape != first_shape:
                raise ValueError(
                    f"Inconsistent shapes in data list: item {i} has shape {shape}, "
                    f"expected {first_shape} to match item 0. Use equally sized rows."
                )
            flat_data.extend(values)
        return flat_data, (len(data),) + first_shape


    @property
    def size(self) -> int:
        return reduce(operator.mul, self.shape, 1)


    @property
    def ndim(self) -> int:
        return len(self.shape)


    def item(self) -> float:
        """Extract scalar value from single-element tensor."""
        if self.size != 1:
            raise ValueError(
                f"item() expects one element, got {self.size} with shape {self.shape}. "
                "Use to_list() for multiple values."
            )
        return self.storage[self.offset]


    def is_contiguous(self) -> bool:
        """Check if tensor data is laid out contiguously in memory."""
        return self.strides == get_strides(self.shape)


    def _values(self, shape: Optional[tuple] = None) -> Iterable[float]:
        """Read a tensor in logical order, optionally broadcasting to a compatible shape."""
        data = self.storage.data
        indices: Iterable[int]
        if shape is None or shape == self.shape:
            if self.is_contiguous():
                # A contiguous slice can still cover only part of its storage.
                if self.offset == 0 and self.size == len(data):
                    return data
                indices = range(self.offset, self.offset + self.size)
            else:
                indices = _offsets(self.shape, self.strides, self.offset)
        else:
            if self.size == 1:
                return repeat(data[self.offset], math.prod(shape))
            strides = _broadcast_strides(self.shape, self.strides, shape)
            indices = _offsets(shape, strides, self.offset)
        return map(data.__getitem__, indices)


    def contiguous(self) -> 'Tensor':
        """Return a contiguous copy of the tensor. If already contiguous, return self."""
        if self.is_contiguous():
            return self
        out = Tensor(Storage(list(self._values())), self.shape)

        def _backward(out):
            if not self.requires_grad: return
            self._accumulate_grad(out.grad)

        return out._record('Contiguous', (self,), _backward)


    def __repr__(self) -> str:
        """Show logical values without expanding a large or deeply nested view."""
        size = self.size
        if size == 0:
            values = "[]"
        elif size <= 10 and self.ndim <= 4:
            values = repr(self.to_list())
        else:
            # A flat preview only needs a handful of storage reads. Even a view
            # with trillions of repeated elements has a cheap last element.
            def value_at(index: int) -> str:
                offset = self.offset
                for width, stride in zip(reversed(self.shape), reversed(self.strides)):
                    index, coordinate = divmod(index, width)
                    offset += coordinate * stride
                return repr(self.storage[offset])

            if size <= 10:
                preview = [value_at(i) for i in range(size)]
            else:
                preview = [value_at(i) for i in range(3)] + ["..."]
                preview.extend(value_at(i) for i in range(size - 3, size))
            values = "[" + ", ".join(preview) + "]"

        if self.ndim <= 8:
            shape = str(self.shape)
        else:
            first = ", ".join(map(str, self.shape[:3]))
            last = ", ".join(map(str, self.shape[-3:]))
            shape = f"({first}, ..., {last})"
        op = f", op={self._op!r}" if self._op else ""
        return f"Tensor({values}, shape={shape}, requires_grad={self.requires_grad}{op})"


    # --- Creation ---
    @staticmethod
    def zeros(shape: Iterable[int]) -> 'Tensor':
        """Create tensor filled with zeros."""
        shape = _checked_shape(shape)
        return Tensor(Storage([0.0] * math.prod(shape)), shape)
    
    @staticmethod
    def ones(shape: Iterable[int]) -> 'Tensor':
        """Create tensor filled with ones."""
        shape = _checked_shape(shape)
        return Tensor(Storage([1.0] * math.prod(shape)), shape)
    
    @staticmethod
    def randn(shape: Iterable[int]) -> 'Tensor':
        """Create tensor with standard normal distribution."""
        shape = _checked_shape(shape)
        data = [random.gauss(0, 1) for _ in range(math.prod(shape))]
        return Tensor(Storage(data), shape)
    
    @staticmethod
    def uniform(shape: Iterable[int], low: float = -1.0, high: float = 1.0) -> 'Tensor':
        """Create tensor with uniform distribution."""
        shape = _checked_shape(shape)
        data = [random.uniform(low, high) for _ in range(math.prod(shape))]
        return Tensor(Storage(data), shape)

    @staticmethod
    def stack(tensors: Iterable['Tensor']) -> 'Tensor':
        """Copy equally shaped tensors into a batch with a new leading dimension."""
        inputs = tuple(tensors)
        if not inputs:
            raise ValueError("Tensor.stack requires at least one tensor")
        if not all(isinstance(t, Tensor) for t in inputs):
            raise TypeError("Tensor.stack expects an iterable of Tensor objects")
        shape = inputs[0].shape
        for i, tensor in enumerate(inputs):
            if tensor.shape != shape:
                raise ValueError(
                    "Tensor.stack requires all tensors to have the same shape. "
                    f"Item {i} has shape {tensor.shape}, expected {shape}."
                )

        data = [value for t in inputs for value in t._values()]
        out = Tensor(Storage(data), (len(inputs),) + shape)

        def _backward(out):
            # A repeated input receives a contribution from each batch position.
            for i, t in enumerate(inputs):
                if not t.requires_grad: continue
                t._accumulate_grad(out.grad[i])

        return out._record('Stack', inputs, _backward)


    def _get_physical_index(self, logical_indices: Iterable[int]) -> int:
        """Convert logical indices to physical storage index using strides."""
        idx = self.offset
        for k, stride in zip(logical_indices, self.strides):
            idx += k * stride
        return idx


    def to_list(self) -> _Values:
        """Convert tensor to nested Python list."""
        if self.ndim == 0: return self.storage[self.offset]
        if self.ndim == 1:
            return [self.storage[self.offset + i*self.strides[0]] for i in range(self.shape[0])]
        res = []
        for i in range(self.shape[0]):
            sub_shape = self.shape[1:]
            sub_strides = self.strides[1:]
            sub_offset = self.offset + i * self.strides[0]
            sub_tensor = Tensor(self.storage, sub_shape, sub_strides, sub_offset)
            res.append(sub_tensor.to_list())
        return res


    # --- Slicing ---
    def __getitem__(self, idx: int | slice | tuple[int | slice, ...]) -> 'Tensor':
        """
        Slice a tensor, supporting integer indexing and slice objects.
        
        Examples:
            t[0]           -> first row
            t[1:3]         -> rows 1-2
            t[1:3, 2:4]    -> specific subregion
        """
        if not isinstance(idx, tuple): idx = (idx,)

        new_shape = []
        new_strides = []
        new_offset = self.offset

        if len(idx) > self.ndim: raise IndexError("Too many indices for tensor")

        for i, val in enumerate(idx):
            dim_len = self.shape[i]
            stride = self.strides[i]

            if isinstance(val, int):
                if val < 0: val += dim_len
                if val < 0 or val >= dim_len: raise IndexError("Index out of bounds")
                new_offset += val * stride
            elif isinstance(val, slice):
                start, stop, step = val.indices(dim_len)
                new_shape.append(len(range(start, stop, step)))
                new_strides.append(stride * step)
                new_offset += start * stride
            else:
                raise TypeError("Advanced indexing not supported in StdGrad")

        # Append remaining dimensions
        for i in range(len(idx), self.ndim):
            new_shape.append(self.shape[i])
            new_strides.append(self.strides[i])

        out = Tensor(self.storage, tuple(new_shape), tuple(new_strides), new_offset)

        def _backward(out):
            if not self.requires_grad: return
            if self.grad is None: self.grad = Tensor.zeros(self.shape)
            # The parent gradient can have different strides and offset from the
            # parent view. Apply the same logical slice to its own storage.
            grad_view = self.grad[idx]
            ranges = [range(d) for d in out.shape]
            for indices in product(*ranges):
                p_self = grad_view._get_physical_index(indices)
                p_out_grad = out.grad._get_physical_index(indices)
                self.grad.storage[p_self] += out.grad.storage[p_out_grad]

        return out._record('Slice', (self,), _backward)


    # --- Operations ---

    def reshape(self, new_shape: Iterable[int]) -> 'Tensor':
        """Reshape tensor to new shape. Copies data if tensor is non-contiguous."""
        new_shape = _checked_shape(new_shape)
        current_size, new_size = self.size, math.prod(new_shape)
        if current_size != new_size:
            raise ValueError(
                f"Shape mismatch: cannot reshape {self.shape} ({current_size} elements) "
                f"to {new_shape} ({new_size} elements). "
                "The element counts must match."
            )
        if not self.is_contiguous():
            return self.contiguous().reshape(new_shape)
        out = Tensor(self.storage, new_shape, offset=self.offset)

        def _backward(out):
            if not self.requires_grad: return
            self._accumulate_grad(out.grad.reshape(self.shape))

        return out._record('Reshape', (self,), _backward)


    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> 'Tensor':
        """Merge an inclusive range of dimensions in logical row-major order."""
        rank = max(1, self.ndim)
        if type(start_dim) is not int or type(end_dim) is not int:
            raise TypeError("Flatten dimensions must be integers")
        if not (-rank <= start_dim < rank and -rank <= end_dim < rank):
            raise ValueError(f"Flatten dimensions are out of range for shape {self.shape}")
        start, end = start_dim % rank, end_dim % rank
        if start > end:
            raise ValueError("start_dim must precede or equal end_dim")
        if self.ndim and start == end:
            return self
        size = math.prod(self.shape[start:end + 1])
        return self.reshape(self.shape[:start] + (size,) + self.shape[end + 1:])


    def permute(self, dims: Sequence[int]) -> 'Tensor':
        """Permute tensor dimensions (reorder axes)."""
        new_shape = tuple(self.shape[i] for i in dims)
        new_strides = tuple(self.strides[i] for i in dims)
        out = Tensor(self.storage, new_shape, strides=new_strides, offset=self.offset)

        def _backward(out):
            if not self.requires_grad: return
            inv_dims = [0] * len(dims)
            for i, d in enumerate(dims): inv_dims[d] = i
            self._accumulate_grad(out.grad.permute(tuple(inv_dims)))

        return out._record('Permute', (self,), _backward)


    def transpose(self, dim0: int, dim1: int) -> 'Tensor':
        """Swap two dimensions."""
        dims = list(range(self.ndim))
        dims[dim0], dims[dim1] = dims[dim1], dims[dim0]
        return self.permute(dims)


    def _binary(self, other: 'Tensor', fn: Callable[[float, float], float]) -> 'Tensor':
        """Map pairs of values directly into a fresh dense output."""
        shape = broadcast_shapes(self.shape, other.shape)
        data = map(fn, self._values(shape), other._values(shape))
        return Tensor(Storage(data), shape)


    def add(self, other: _Operand) -> 'Tensor':
        """Element-wise addition with broadcasting."""
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = self._binary(other, operator.add)

        def _backward(out):
            if self.requires_grad:
                self._accumulate_grad(unbroadcast(out.grad, self.shape))
            if other.requires_grad:
                other._accumulate_grad(unbroadcast(out.grad, other.shape))

        return out._record('+', (self, other), _backward)


    def sub(self, other: _Operand) -> 'Tensor':
        """Subtract in one pass without materializing a negated operand."""
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = self._binary(other, operator.sub)

        def _backward(out):
            if self.requires_grad:
                self._accumulate_grad(unbroadcast(out.grad, self.shape))
            if other.requires_grad:
                other._accumulate_grad(-unbroadcast(out.grad, other.shape))

        return out._record('-', (self, other), _backward)


    def mul(self, other: _Operand) -> 'Tensor':
        """Element-wise multiplication with broadcasting."""
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = self._binary(other, operator.mul)

        def _backward(out):
            if self.requires_grad:
                self._accumulate_grad(unbroadcast(out.grad * other, self.shape))
            if other.requires_grad:
                other._accumulate_grad(unbroadcast(out.grad * self, other.shape))

        return out._record('*', (self, other), _backward, save=(self, other))


    def div(self, other: _Operand) -> 'Tensor':
        """Element-wise division with broadcasting. Handles division by zero like NumPy."""
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = self._binary(other, _divide)

        def _backward(out):
            if self.requires_grad:
                self._accumulate_grad(unbroadcast(out.grad / other, self.shape))
            if other.requires_grad:
                other._accumulate_grad(unbroadcast(out.grad * self._binary(other, _divisor_grad), other.shape))

        return out._record('/', (self, other), _backward, save=(self, other))


    def matmul(self, other: _Operand) -> 'Tensor':
        """Multiply vectors or matrices, broadcasting any batch dimensions."""
        other = other if isinstance(other, Tensor) else Tensor(other)

        if self.ndim == 0 or other.ndim == 0:
            raise ValueError(
                f"matmul: inputs must have at least 1 dimension, got shapes {self.shape} and {other.shape}. "
                "Use * for scalar multiplication."
            )
        inner = other.shape[0] if other.ndim == 1 else other.shape[-2]
        if self.shape[-1] != inner:
            raise ValueError(
                f"matmul: input shapes {self.shape} and {other.shape} are not compatible. "
                f"The inner dimensions must match, got {self.shape[-1]} and {inner}."
            )
        if self.ndim == 1 or other.ndim == 1:
            # Promote vectors to a row or column, then undo just those axes.
            # Reshape also routes gradients through the existing matrix rules.
            left = self.reshape((1, self.size)) if self.ndim == 1 else self
            right = other.reshape((other.size, 1)) if other.ndim == 1 else other
            matrix = left @ right
            shape = list(matrix.shape)
            if self.ndim == 1:
                del shape[-2]
            if other.ndim == 1:
                del shape[-1]
            return matrix.reshape(tuple(shape))

        try:
            batch_shape = broadcast_shapes(self.shape[:-2], other.shape[:-2])
        except ValueError as error:
            raise ValueError(
                f"matmul: batch dimensions of {self.shape} and {other.shape} are incompatible. {error}"
            ) from None
        M, N, P = self.shape[-2], self.shape[-1], other.shape[-1]
        out_shape = batch_shape + (M, P)
        if N == 0 or 0 in out_shape:
            out = Tensor.zeros(out_shape)
        else:
            a, b = self.storage.data, other.storage.data
            row_step, a_step = self.strides[-2:]
            b_step, col_step = other.strides[-2:]
            a_batch = _broadcast_strides(self.shape[:-2], self.strides[:-2], batch_shape)
            b_batch = _broadcast_strides(other.shape[:-2], other.strides[:-2], batch_shape)
            a_starts = _offsets(batch_shape, a_batch, self.offset)
            b_starts = _offsets(batch_shape, b_batch, other.offset)
            result = []
            for start_a, start_b in zip(a_starts, b_starts):
                for i in range(M):
                    # Gather one row and reuse it for every output column.
                    # A negative slice stop would wrap around from the end.
                    first = start_a + i * row_step
                    if a_step == 0:
                        row = [a[first]] * N
                    else:
                        stop = first + N * a_step
                        row = a[first:stop if stop >= 0 else None:a_step]
                    for j in range(P):
                        index = start_b + j * col_step
                        acc = 0.0
                        for value in row:
                            acc += value * b[index]
                            index += b_step
                        result.append(acc)
            out = Tensor(Storage(result), out_shape)

        def _backward(out):
            if self.requires_grad:
                self._accumulate_grad(unbroadcast(out.grad.matmul(other.transpose(-2, -1)), self.shape))
            if other.requires_grad:
                other._accumulate_grad(unbroadcast(self.transpose(-2, -1).matmul(out.grad), other.shape))

        return out._record('@', (self, other), _backward, save=(self, other))


    def sum(self, axis: _Axes = None, keepdim: bool = False, *, dim: _Axes = None) -> 'Tensor':
        """Sum tensor along specified axes."""
        axes = self._reduction_axes(_axes_arg(axis, dim))
        shape, expanded, strides = self._reduction_layout(axes, keepdim)
        totals = [0.0] * math.prod(shape)
        for slot, value in zip(_offsets(self.shape, strides), self._values()):
            totals[slot] += value
        out = Tensor(Storage(totals), shape)

        def _backward(out):
            if not self.requires_grad: return
            self._accumulate_grad(out.grad if shape == expanded else out.grad.reshape(expanded))

        return out._record('Sum', (self,), _backward)


    def _reduction_axes(self, axis: _Axes) -> Tuple[int, ...]:
        """Normalize negative axes and accept 0 or -1 for a scalar."""
        if axis is None:
            return tuple(range(self.ndim))
        if not isinstance(axis, (tuple, list)):
            axis = (axis,)
        rank = max(1, self.ndim)
        axes = []
        for d in axis:
            if isinstance(d, bool):
                raise TypeError("Reduction axes must be integers")
            d = operator.index(d)
            if not -rank <= d < rank:
                raise ValueError(f"Reduction axis {d} is out of range for shape {self.shape}")
            if d % rank in axes:
                raise ValueError(f"Duplicate reduction axis {d}")
            axes.append(d % rank)
        return tuple(axes) if self.ndim else ()


    def _reduction_layout(self, axes: tuple, keepdim: bool) -> tuple:
        """Map input positions to result slots by giving reduced axes zero stride."""
        expanded = tuple(1 if i in axes else d for i, d in enumerate(self.shape))
        shape = expanded if keepdim else tuple(d for i, d in enumerate(self.shape) if i not in axes)
        strides = _broadcast_strides(expanded, get_strides(expanded), self.shape)
        return shape, expanded, strides


    def max(self, axis: _Axes = None, keepdim: bool = False, *, dim: _Axes = None) -> 'Tensor':
        """Reduce along the given axes, sharing gradients equally among tied maxima."""
        return self._extreme("Max", _axes_arg(axis, dim), keepdim)


    def min(self, axis: _Axes = None, keepdim: bool = False, *, dim: _Axes = None) -> 'Tensor':
        """Reduce along the given axes, sharing gradients equally among tied minima."""
        return self._extreme("Min", _axes_arg(axis, dim), keepdim)


    def argmax(self, axis: int | None = None, keepdim: bool = False, *, dim: int | None = None) -> 'Tensor':
        """Return the first maximum index along one axis or in logical row-major order."""
        selected = _axes_arg(axis, dim)
        if isinstance(selected, (tuple, list)):
            raise TypeError("argmax expects one integer axis or None")
        return self._extreme("Argmax", selected, keepdim)


    def _extreme(self, op: str, axis: _Axes, keepdim: bool) -> 'Tensor':
        axes = self._reduction_axes(axis)
        if any(self.shape[d] == 0 for d in axes):
            raise ValueError(f"{op} cannot reduce an empty axis")
        shape, _, strides = self._reduction_layout(axes, keepdim)
        size = math.prod(shape)
        values = [0.0] * size
        counts = [0] * size
        positions = [0.0] * size if op == "Argmax" else None
        # Index the requested logical axis even for transposed or reversed inputs.
        if axis is None or not axes:
            width, inner = self.size, 1
        else:
            width = self.shape[axes[0]]
            inner = math.prod(self.shape[axes[0] + 1:])
        better = operator.lt if op == "Min" else operator.gt
        slots = _offsets(self.shape, strides)
        for flat, (slot, value) in enumerate(zip(slots, self._values())):
            best = values[slot]
            # The first NaN wins, as does the first occurrence of a tied value.
            if not counts[slot] or better(value, best) or (math.isnan(value) and not math.isnan(best)):
                values[slot] = value
                counts[slot] = 1
                if positions is not None:
                    positions[slot] = float(flat // inner % width)
            elif value == best:
                counts[slot] += 1

        if positions is not None:
            return Tensor(Storage(positions), shape)
        out = Tensor(Storage(values), shape)

        def _backward(out):
            if not self.requires_grad: return
            if self.grad is None: self.grad = Tensor.zeros(self.shape)
            upstream = out.grad.contiguous()
            dest = _offsets(self.shape, self.grad.strides, self.grad.offset)
            slots = _offsets(self.shape, strides)
            for index, slot, value in zip(dest, slots, self._values()):
                best = out.storage[slot]
                if math.isnan(best):
                    self.grad.storage[index] = math.nan
                elif value == best:
                    grad = upstream.storage[upstream.offset + slot]
                    self.grad.storage[index] += grad / counts[slot]

        return out._record(op, (self,), _backward, save=(self, out))


    def mean(self, axis: _Axes = None, keepdim: bool = False, *, dim: _Axes = None) -> 'Tensor':
        """Mean of tensor along specified axes."""
        axes = self._reduction_axes(_axes_arg(axis, dim))
        count = math.prod(self.shape[d] for d in axes)
        return self.sum(axis=axes, keepdim=keepdim) / count


    def _unary(self, fn: Callable[[float], float], op: str = "") -> 'Tensor':
        """Read elements in logical order and write a new contiguous result."""
        try:
            return Tensor(Storage(map(fn, self._values())), self.shape)
        except ArithmeticError as error:
            if not op or not is_grad_enabled() or not is_anomaly_enabled():
                raise
            raise RuntimeError(f"Forward {op} failed for shape {self.shape}: {error}{_forward_site()}") from error


    def exp(self) -> 'Tensor':
        """Exponential function."""
        out = self._unary(math.exp, "Exp")

        def _backward(out):
            if not self.requires_grad: return
            self._accumulate_grad(out * out.grad)

        return out._record('Exp', (self,), _backward, save=(out,))


    def log(self) -> 'Tensor':
        """Natural logarithm. Handles zero and negative values like NumPy."""
        def safe_log(x):
            if x == 0:
                return -math.inf
            return math.log(x) if x > 0 else math.nan

        out = self._unary(safe_log)

        def _backward(out):
            if not self.requires_grad: return
            # Derivative of log(x) is 1/x
            self._accumulate_grad(out.grad.div(self))

        return out._record('Log', (self,), _backward, save=(self,))


    def abs(self) -> 'Tensor':
        """Element-wise absolute value with zero derivative at the origin."""
        out = self._unary(abs)

        def _backward(out):
            if not self.requires_grad: return
            sign = self._unary(lambda x: float((x > 0) - (x < 0)))
            self._accumulate_grad(sign * out.grad)

        return out._record('Abs', (self,), _backward, save=(self,))


    def __abs__(self) -> 'Tensor':
        return self.abs()


    def sqrt(self) -> 'Tensor':
        """Element-wise square root, returning NaN for negative inputs."""
        out = self._unary(lambda x: math.sqrt(x) if x >= 0 else math.nan)

        def _backward(out):
            if not self.requires_grad: return
            self._accumulate_grad(out.grad / (2 * out))

        return out._record('Sqrt', (self,), _backward, save=(out,))


    def pow(self, exponent: float) -> 'Tensor':
        """Power function."""
        out = self._unary(lambda x: x ** exponent, f'^{exponent}')

        def _backward(out):
            if not self.requires_grad: return
            # x**0 is constant. Evaluating x**(-1) would fail at x = 0.
            if exponent == 0:
                if self.grad is None: self.grad = Tensor.zeros(self.shape)
                return
            self._accumulate_grad((self.pow(exponent - 1) * exponent) * out.grad)

        return out._record(f'^{exponent}', (self,), _backward, save=(self,))


    def relu(self) -> 'Tensor':
        """ReLU activation: max(0, x)."""
        out = self._unary(lambda x: x if x > 0 else 0.0)

        def _backward(out):
            if not self.requires_grad: return
            if self.grad is None: self.grad = Tensor.zeros(self.shape)
            ranges = [range(d) for d in self.shape]
            for indices in product(*ranges):
                if self.storage[self._get_physical_index(indices)] > 0:
                    p_gs = self.grad._get_physical_index(indices)
                    p_go = out.grad._get_physical_index(indices)
                    self.grad.storage[p_gs] += out.grad.storage[p_go]

        return out._record('ReLU', (self,), _backward, save=(self,))


    def tanh(self) -> 'Tensor':
        """Tanh activation: (e^x - e^-x) / (e^x + e^-x)."""
        out = self._unary(math.tanh)

        def _backward(out):
            if not self.requires_grad: return
            # 1 - tanh^2
            grad_local = Tensor.ones(self.shape) - (out.pow(2))
            self._accumulate_grad(grad_local * out.grad)

        return out._record('Tanh', (self,), _backward, save=(out,))


    def sigmoid(self) -> 'Tensor':
        """Sigmoid activation: 1 / (1 + e^-x)."""
        def stable_sigmoid(x):
            # Use a nonpositive exponent on both sides of zero.
            z = math.exp(-abs(x))
            return 1.0 / (1.0 + z) if x >= 0 else z / (1.0 + z)

        out = self._unary(stable_sigmoid)

        def _backward(out):
            if not self.requires_grad: return
            # y * (1 - y)
            grad_local = out * (Tensor.ones(self.shape) - out)
            self._accumulate_grad(grad_local * out.grad)

        return out._record('Sigmoid', (self,), _backward, save=(out,))


    def softmax(self, axis: int = _DEFAULT_AXIS, *, dim: int | None = None) -> 'Tensor':
        """Normalize logits along one axis, subtracting the maximum for stability."""
        axis = operator.index(_softmax_axis(axis, dim))
        rank = max(1, self.ndim)
        if not -rank <= axis < rank:
            raise ValueError(f"Softmax axis {axis} is out of range for shape {self.shape}")
        # A scalar represents a single class.
        axes = (axis % rank,) if self.ndim else ()
        with no_grad():
            shifted = self - self.max(axis=axes, keepdim=True) if self.size else self
            exp = shifted.exp()
            out = exp / exp.sum(axis=axes, keepdim=True)

        def _backward(out):
            if not self.requires_grad: return
            # Multiply by the softmax Jacobian without building a class-by-class matrix.
            dot = (out.grad * out).sum(axis=axes, keepdim=True)
            self._accumulate_grad(out * (out.grad - dot))

        return out._record('Softmax', (self,), _backward, save=(out,))


    @no_grad()
    def backward(self, *, retain_graph: bool = True) -> None:
        """
        Backpropagate gradients through the computation graph.

        Each pass recomputes intermediate gradients and accumulates into
        leaves. Only single-element outputs have an implicit seed gradient.
        Gradient arithmetic itself runs without recording another graph.
        Use retain_graph=False on the last pass to release saved inputs and
        rules, including any shared with other outputs.
        """
        if self.size != 1:
            raise RuntimeError(
                f"backward() needs a single value, got {self.size} elements with shape {self.shape}. "
                "Use sum().backward() or mean().backward() to reduce the output first."
            )
        if not self.requires_grad:
            return

        # Iterative postorder visits every input before its consumers, even
        # when several branches share it or the graph exceeds Python's stack.
        topo = []
        visited = set()
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                topo.append(node)
            elif node not in visited:
                visited.add(node)
                # Only a released result has an operation but no backward rule.
                if node._op and node._backward is None:
                    raise RuntimeError("Graph was released. Run a new forward pass or keep retain_graph=True.")
                for storage, version in node._saved_versions:
                    if storage.version != version:
                        raise RuntimeError(f"Tensor saved for {node._op} was modified after the forward pass")
                stack.append((node, True))
                stack.extend((p, False) for p in node._prev if p.requires_grad)

        # Check the entire graph before touching gradients, since another loss
        # might already have released a shared intermediate.
        visited.clear()
        for node in topo:
            if node._prev:
                node.grad = None
        seed = Tensor.ones(self.shape)
        self.grad = seed if self.grad is None else self.grad + seed
        checking = is_anomaly_enabled()
        if checking:
            _check_finite(self.grad, "Backward seed")
        # Module observers run after all branches have contributed to the
        # input gradients. Keep pending callbacks local to this pass.
        observers = []
        while topo:
            node = topo.pop()
            if node._backward is not None:
                try:
                    observe = node._backward(node)
                except ArithmeticError as error:
                    if not checking:
                        raise
                    site = getattr(node, "_forward_site", "")
                    raise RuntimeError(f"Backward {node._op} failed: {error}{site}") from error
                if observe is not None:
                    observers.append(observe)
                if checking:
                    for i, parent in enumerate(node._prev):
                        if parent.requires_grad and parent.grad is not None:
                            _check_finite(parent.grad, f"Backward {node._op} input {i}",
                                          getattr(node, "_forward_site", ""))
                if not retain_graph:
                    node._prev = ()
                    node._backward = None
                    node._saved_versions = ()
        for observer in observers:
            observer()


    # --- Operator Overloads ---
    def __add__(self, other: _Operand) -> 'Tensor': return self.add(other)
    def __mul__(self, other: _Operand) -> 'Tensor': return self.mul(other)
    def __pow__(self, other: float) -> 'Tensor': return self.pow(other)
    def __sub__(self, other: _Operand) -> 'Tensor': return self.sub(other)
    def __neg__(self) -> 'Tensor': return self * -1
    def __truediv__(self, other: _Operand) -> 'Tensor': return self.div(other)
    def __matmul__(self, other: _Operand) -> 'Tensor': return self.matmul(other)
    def __radd__(self, other: _Operand) -> 'Tensor': return Tensor(other) + self
    def __rmul__(self, other: _Operand) -> 'Tensor': return Tensor(other) * self
    def __rsub__(self, other: _Operand) -> 'Tensor': return Tensor(other) - self
    def __rtruediv__(self, other: _Operand) -> 'Tensor': return Tensor(other).div(self)
