"""
Milligrad: A tensor-based autograd engine
Extends Micrograd with n-dimensional tensor support, broadcasting, and optimizers.

References:
- Micrograd: https://github.com/karpathy/micrograd
- PyTorch Internals: http://blog.ezyang.com/2019/05/pytorch-internals/
"""

import math
import random
from itertools import product
from functools import reduce
import operator
from typing import Any, Tuple, Optional, Callable, Iterable, List, Union

from milligrad.grad_mode import is_grad_enabled, no_grad


# --- 1. Core Utilities ---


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
    diff = len(s1) - len(s2)
    if diff > 0: s2 = (1,) * diff + s2
    elif diff < 0: s1 = (1,) * -diff + s1
    out_shape = []
    for d1, d2 in zip(s1, s2):
        if d1 == d2: out_shape.append(d1)
        elif d1 == 1: out_shape.append(d2)
        elif d2 == 1: out_shape.append(d1)
        else: raise ValueError(f"Shape mismatch: {s1} vs {s2}")
    return tuple(out_shape)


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
    def __init__(self, data: Union[List[float], Any]) -> None:
        self.data = data if isinstance(data, list) else list(data)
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
    def __init__(self, data: Any, shape: Optional[Tuple[int, ...]] = None,
                 strides: Optional[Tuple[int, ...]] = None, offset: int = 0,
                 requires_grad: bool = False) -> None:
        # Accept integer indices without silently truncating floats.
        try:
            if shape is not None:
                shape = tuple(map(operator.index, shape))
            if strides is not None:
                strides = tuple(map(operator.index, strides))
            offset = operator.index(offset)
        except TypeError:
            raise ValueError("Tensor shape, strides and offset must use integers") from None
        if shape is not None and any(d < 0 for d in shape):
            raise ValueError(f"Expected nonnegative dimensions, got shape {shape}")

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
                raise ValueError(f"Cannot fit {len(flat_data)} values into shape {shape}")

        self.shape = shape
        self.strides = strides if strides is not None else get_strides(self.shape)
        self.offset = offset
        if isinstance(data, Storage) or strides is not None or offset != 0:
            self._validate_view()
        self.grad = None
        self.requires_grad = requires_grad
        self._backward: Optional[Callable[['Tensor'], None]] = None
        self._prev: Tuple['Tensor', ...] = ()
        self._op = ''
        self._saved_versions: Tuple[Tuple[Storage, int], ...] = ()


    def _record(self, op: str, inputs: Tuple['Tensor', ...],
                backward: Callable[['Tensor'], None], *, save: Tuple['Tensor', ...] = ()) -> 'Tensor':
        """Attach history to a new result only when differentiation needs it."""
        if is_grad_enabled() and any(t.requires_grad for t in inputs):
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
        """Recursively flatten nested lists/tuples into a 1D list and infer shape."""
        if not isinstance(data, (list, tuple)): return [float(data)], ()
        if len(data) == 0: return [], (0,)
        flat_data = []
        first_shape = None
        for item in data:
            f, s = Tensor._flatten(item)
            flat_data.extend(f)
            if first_shape is None: first_shape = s
            elif s != first_shape: raise ValueError("Inconsistent shapes in data list")
        return flat_data, (len(data),) + first_shape


    @property
    def size(self) -> int:
        return reduce(operator.mul, self.shape, 1)


    @property
    def ndim(self) -> int:
        return len(self.shape)


    def item(self) -> float:
        """Extract scalar value from single-element tensor."""
        if self.size != 1: raise ValueError("Only one-element tensors can be converted to scalars")
        return self.storage[self.offset]


    def is_contiguous(self) -> bool:
        """Check if tensor data is laid out contiguously in memory."""
        return self.strides == get_strides(self.shape)


    def contiguous(self) -> 'Tensor':
        """Return a contiguous copy of the tensor. If already contiguous, return self."""
        if self.is_contiguous():
            return self
        new_data = []
        ranges = [range(d) for d in self.shape]
        for indices in product(*ranges):
            new_data.append(self.storage[self._get_physical_index(list(indices))])
        out = Tensor(new_data, self.shape)

        def _backward(out):
            if not self.requires_grad: return
            if self.grad is None: self.grad = Tensor.zeros(self.shape)
            for indices in product(*[range(d) for d in self.shape]):
                p_self = self.grad._get_physical_index(list(indices))
                p_out = out.grad._get_physical_index(list(indices))
                self.grad.storage[p_self] += out.grad.storage[p_out]

        return out._record('Contiguous', (self,), _backward)


    def __repr__(self) -> str:
        if self.size <= 10:
            return f"Tensor({self.to_list()}, shape={self.shape})"
        return f"Tensor(shape={self.shape}, op='{self._op}')"


    # --- Creation ---
    @staticmethod
    def zeros(shape: Tuple[int, ...]) -> 'Tensor': 
        """Create tensor filled with zeros."""
        return Tensor([0.0]*reduce(operator.mul, shape, 1), shape)
    
    @staticmethod
    def ones(shape: Tuple[int, ...]) -> 'Tensor': 
        """Create tensor filled with ones."""
        return Tensor([1.0]*reduce(operator.mul, shape, 1), shape)
    
    @staticmethod
    def randn(shape: Tuple[int, ...]) -> 'Tensor':
        """Create tensor with standard normal distribution."""
        size = reduce(operator.mul, shape, 1)
        return Tensor([random.gauss(0, 1) for _ in range(size)], shape)
    
    @staticmethod
    def uniform(shape: Tuple[int, ...], low: float = -1.0, high: float = 1.0) -> 'Tensor':
        """Create tensor with uniform distribution."""
        size = reduce(operator.mul, shape, 1)
        return Tensor([random.uniform(low, high) for _ in range(size)], shape)

    @staticmethod
    def stack(tensors: Iterable['Tensor']) -> 'Tensor':
        """Copy equally shaped tensors into a batch with a new leading dimension."""
        inputs = tuple(tensors)
        if not inputs:
            raise ValueError("Tensor.stack requires at least one tensor")
        if not all(isinstance(t, Tensor) for t in inputs):
            raise TypeError("Tensor.stack expects an iterable of Tensor objects")
        shape = inputs[0].shape
        if any(t.shape != shape for t in inputs):
            raise ValueError("Tensor.stack requires all tensors to have the same shape")

        ranges = [range(d) for d in shape]
        data = [t.storage[t._get_physical_index(idx)] for t in inputs for idx in product(*ranges)]
        out = Tensor(Storage(data), (len(inputs),) + shape)

        def _backward(out):
            # A repeated input receives a contribution from each batch position.
            for i, t in enumerate(inputs):
                if not t.requires_grad: continue
                if t.grad is None: t.grad = Tensor.zeros(shape)
                t.grad += out.grad[i]

        return out._record('Stack', inputs, _backward)


    def _get_physical_index(self, logical_indices: List[int]) -> int:
        """Convert logical indices to physical storage index using strides."""
        idx = self.offset
        for k, stride in zip(logical_indices, self.strides):
            idx += k * stride
        return idx


    def to_list(self) -> Any:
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
    def __getitem__(self, idx: Any) -> 'Tensor':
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
                raise TypeError("Advanced indexing not supported in Milligrad")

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

    def reshape(self, new_shape: Tuple[int, ...]) -> 'Tensor':
        """Reshape tensor to new shape. Copies data if tensor is non-contiguous."""
        if self.strides != get_strides(self.shape):
            return self.contiguous().reshape(new_shape)
        current_size = self.size
        new_size = reduce(operator.mul, new_shape, 1)
        if current_size != new_size: raise ValueError(f"Shape mismatch: {self.shape} vs {new_shape}")
        out = Tensor(self.storage, new_shape, offset=self.offset)

        def _backward(out):
            if not self.requires_grad: return
            if self.grad is None: self.grad = Tensor.zeros(self.shape)
            self.grad += out.grad.reshape(self.shape)

        return out._record('Reshape', (self,), _backward)


    def permute(self, dims: Tuple[int, ...]) -> 'Tensor':
        """Permute tensor dimensions (reorder axes)."""
        new_shape = tuple(self.shape[i] for i in dims)
        new_strides = tuple(self.strides[i] for i in dims)
        out = Tensor(self.storage, new_shape, strides=new_strides, offset=self.offset)

        def _backward(out):
            if not self.requires_grad: return
            if self.grad is None: self.grad = Tensor.zeros(self.shape)
            inv_dims = [0] * len(dims)
            for i, d in enumerate(dims): inv_dims[d] = i
            self.grad += out.grad.permute(tuple(inv_dims))

        return out._record('Permute', (self,), _backward)


    def transpose(self, dim0: int, dim1: int) -> 'Tensor':
        """Swap two dimensions."""
        dims = list(range(self.ndim))
        dims[dim0], dims[dim1] = dims[dim1], dims[dim0]
        return self.permute(dims)


    def add(self, other: Any) -> 'Tensor':
        """Element-wise addition with broadcasting."""
        other = other if isinstance(other, Tensor) else Tensor(other)
        out_shape = broadcast_shapes(self.shape, other.shape)
        out = Tensor.zeros(out_shape)
        ranges = [range(d) for d in out_shape]
        for indices in product(*ranges):
            idx_self, idx_other = [], []
            diff_s, diff_o = len(out_shape) - len(self.shape), len(out_shape) - len(other.shape)
            for dim, i in enumerate(indices):
                if dim >= diff_s: idx_self.append(0 if self.shape[dim-diff_s] == 1 else i)
                if dim >= diff_o: idx_other.append(0 if other.shape[dim-diff_o] == 1 else i)
            p_out = out._get_physical_index(indices)
            p_self = self._get_physical_index(idx_self)
            p_other = other._get_physical_index(idx_other)
            out.storage[p_out] = self.storage[p_self] + other.storage[p_other]

        def _backward(out):
            if self.requires_grad:
                if self.grad is None: self.grad = Tensor.zeros(self.shape)
                self.grad += unbroadcast(out.grad, self.shape)
            if other.requires_grad:
                if other.grad is None: other.grad = Tensor.zeros(other.shape)
                other.grad += unbroadcast(out.grad, other.shape)

        return out._record('+', (self, other), _backward)


    def mul(self, other: Any) -> 'Tensor':
        """Element-wise multiplication with broadcasting."""
        other = other if isinstance(other, Tensor) else Tensor(other)
        out_shape = broadcast_shapes(self.shape, other.shape)
        out = Tensor.zeros(out_shape)
        ranges = [range(d) for d in out_shape]
        for indices in product(*ranges):
            idx_self = [0 if self.shape[d-(len(out_shape)-len(self.shape))]==1 else i for d,i in enumerate(indices) if d >= len(out_shape)-len(self.shape)]
            idx_other = [0 if other.shape[d-(len(out_shape)-len(other.shape))]==1 else i for d,i in enumerate(indices) if d >= len(out_shape)-len(other.shape)]
            p_out = out._get_physical_index(indices)
            val_self = self.storage[self._get_physical_index(idx_self)]
            val_other = other.storage[other._get_physical_index(idx_other)]
            out.storage[p_out] = val_self * val_other

        def _backward(out):
            if self.requires_grad:
                if self.grad is None: self.grad = Tensor.zeros(self.shape)
                self.grad += unbroadcast(out.grad * other, self.shape)
            if other.requires_grad:
                if other.grad is None: other.grad = Tensor.zeros(other.shape)
                other.grad += unbroadcast(out.grad * self, other.shape)

        return out._record('*', (self, other), _backward, save=(self, other))


    def div(self, other: Any) -> 'Tensor':
        """Element-wise division with broadcasting. Handles division by zero like NumPy."""
        other = other if isinstance(other, Tensor) else Tensor(other)
        out_shape = broadcast_shapes(self.shape, other.shape)
        out = Tensor.zeros(out_shape)
        ranges = [range(d) for d in out_shape]
        for indices in product(*ranges):
            idx_self = [0 if self.shape[d-(len(out_shape)-len(self.shape))]==1 else i for d,i in enumerate(indices) if d >= len(out_shape)-len(self.shape)]
            idx_other = [0 if other.shape[d-(len(out_shape)-len(other.shape))]==1 else i for d,i in enumerate(indices) if d >= len(out_shape)-len(other.shape)]
            p_out = out._get_physical_index(indices)
            val_self = self.storage[self._get_physical_index(idx_self)]
            val_other = other.storage[other._get_physical_index(idx_other)]

            if val_other == 0.0:
                if val_self == 0.0:
                    out.storage[p_out] = float('nan')
                elif val_self > 0.0:
                    out.storage[p_out] = float('inf')
                else:
                    out.storage[p_out] = float('-inf')
            else:
                out.storage[p_out] = val_self / val_other

        def _backward(out):
            if self.requires_grad:
                if self.grad is None: self.grad = Tensor.zeros(self.shape)
                self.grad += unbroadcast(out.grad / other, self.shape)
            if other.requires_grad:
                if other.grad is None: other.grad = Tensor.zeros(other.shape)
                other.grad += unbroadcast(out.grad * (-self / (other * other)), other.shape)

        return out._record('/', (self, other), _backward, save=(self, other))


    def matmul(self, other: Any) -> 'Tensor':
        """Multiply vectors or matrices, broadcasting any batch dimensions."""
        other = other if isinstance(other, Tensor) else Tensor(other)

        if self.ndim == 0 or other.ndim == 0:
            raise ValueError(f"matmul: inputs must have at least 1 dimension, got shapes {self.shape} and {other.shape}")
        if self.ndim == 1 or other.ndim == 1:
            # Promote vectors to a row or column, then undo just those axes.
            # Reshape also routes gradients through the existing matrix rules.
            left = self.reshape((1, self.size)) if self.ndim == 1 else self
            right = other.reshape((other.size, 1)) if other.ndim == 1 else other
            result = left @ right
            shape = list(result.shape)
            if self.ndim == 1:
                del shape[-2]
            if other.ndim == 1:
                del shape[-1]
            return result.reshape(tuple(shape))

        if self.shape[-1] != other.shape[-2]:
            raise ValueError(f"matmul: input shapes {self.shape} and {other.shape} are not compatible for matrix multiplication")

        batch_shape = broadcast_shapes(self.shape[:-2], other.shape[:-2])
        M, N, P = self.shape[-2], self.shape[-1], other.shape[-1]
        out_shape = batch_shape + (M, P)
        out = Tensor.zeros(out_shape)
        ranges = [range(d) for d in batch_shape]
        for b_idx in product(*ranges):
            def get_offset(tensor, b_indices):
                off, diff = tensor.offset, len(batch_shape) - (len(tensor.shape) - 2)
                for i, idx in enumerate(b_indices):
                    if i >= diff:
                        real_dim = i - diff
                        off += (0 if tensor.shape[real_dim] == 1 else idx) * tensor.strides[real_dim]
                return off
            base_s, base_o, base_out = get_offset(self, b_idx), get_offset(other, b_idx), out._get_physical_index(b_idx+(0,0))
            for i in range(M):
                for j in range(P):
                    acc = 0.0
                    for k in range(N):
                        acc += self.storage[base_s + i*self.strides[-2] + k*self.strides[-1]] * other.storage[base_o + k*other.strides[-2] + j*other.strides[-1]]
                    out.storage[base_out + i*out.strides[-2] + j*out.strides[-1]] = acc

        def _backward(out):
            if self.requires_grad:
                if self.grad is None: self.grad = Tensor.zeros(self.shape)
                self.grad += unbroadcast(out.grad.matmul(other.transpose(-2, -1)), self.shape)
            if other.requires_grad:
                if other.grad is None: other.grad = Tensor.zeros(other.shape)
                other.grad += unbroadcast(self.transpose(-2, -1).matmul(out.grad), other.shape)

        return out._record('@', (self, other), _backward, save=(self, other))


    def sum(self, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdim: bool = False) -> 'Tensor':
        """Sum tensor along specified axes."""
        if axis is None: axis = tuple(range(self.ndim))
        if isinstance(axis, int): axis = (axis,)
        axis = tuple(d if d >= 0 else d + self.ndim for d in axis)
        out_shape = tuple(1 if i in axis and keepdim else d for i, d in enumerate(self.shape) if keepdim or i not in axis)
        out = Tensor.zeros(out_shape)
        ranges = [range(d) for d in self.shape]
        for indices in product(*ranges):
            p_self = self._get_physical_index(indices)
            out_indices = tuple(0 if i in axis and keepdim else idx for i, idx in enumerate(indices) if keepdim or i not in axis)
            p_out = out._get_physical_index(out_indices)
            out.storage[p_out] += self.storage[p_self]

        def _backward(out):
            if not self.requires_grad: return
            if self.grad is None: self.grad = Tensor.zeros(self.shape)
            grad_out = out.grad
            if not keepdim:
                reshape_shape = list(out.shape)
                for ax in sorted(axis): reshape_shape.insert(ax, 1)
                grad_out = grad_out.reshape(tuple(reshape_shape))
            self.grad += grad_out

        return out._record('Sum', (self,), _backward)


    def max(self, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdim: bool = False) -> 'Tensor':
        """Reduce along the given axes, sharing gradients equally among tied maxima."""
        if axis is None: axis = tuple(range(self.ndim))
        if isinstance(axis, int): axis = (axis,)
        axis = tuple(d if d >= 0 else d + self.ndim for d in axis)
        out_shape = tuple(1 if i in axis and keepdim else d for i, d in enumerate(self.shape) if keepdim or i not in axis)
        out = Tensor([-float('inf')]*reduce(operator.mul, out_shape, 1), out_shape)
        max_counts = [0] * out.size

        ranges = [range(d) for d in self.shape]
        for indices in product(*ranges):
            p_self = self._get_physical_index(indices)
            val = self.storage[p_self]
            out_indices = tuple(0 if i in axis and keepdim else idx for i, idx in enumerate(indices) if keepdim or i not in axis)
            p_out = out._get_physical_index(out_indices)
            if val > out.storage[p_out]:
                out.storage[p_out] = val
                max_counts[p_out] = 1
            elif val == out.storage[p_out]:
                max_counts[p_out] += 1

        def _backward(out):
            if not self.requires_grad: return
            if self.grad is None: self.grad = Tensor.zeros(self.shape)
            ranges = [range(d) for d in self.shape]
            for indices in product(*ranges):
                p_self = self._get_physical_index(indices)
                out_indices = tuple(0 if i in axis and keepdim else idx for i, idx in enumerate(indices) if keepdim or i not in axis)
                p_out = out._get_physical_index(out_indices)
                if self.storage[p_self] == out.storage[p_out]:
                    p_grad_out = out.grad._get_physical_index(out_indices)
                    p_grad_self = self.grad._get_physical_index(indices)
                    self.grad.storage[p_grad_self] += out.grad.storage[p_grad_out] / max_counts[p_out]

        return out._record('Max', (self,), _backward, save=(self, out))


    def mean(self, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdim: bool = False) -> 'Tensor':
        """Mean of tensor along specified axes."""
        s = self.sum(axis=axis, keepdim=keepdim)
        if axis is None:
            count = self.size
        else:
            axes = (axis,) if isinstance(axis, int) else axis
            axes = tuple(d if d >= 0 else d + self.ndim for d in axes)
            count = reduce(operator.mul, [self.shape[d] for d in axes], 1)
        return s / Tensor([float(count)], (1,))


    def _unary(self, fn: Callable[[float], float]) -> 'Tensor':
        """Read elements in logical order and write a new contiguous result."""
        ranges = [range(d) for d in self.shape]
        data = [fn(self.storage[self._get_physical_index(idx)]) for idx in product(*ranges)]
        return Tensor(Storage(data), self.shape)


    def exp(self) -> 'Tensor':
        """Exponential function."""
        out = self._unary(math.exp)

        def _backward(out):
            if not self.requires_grad: return
            if self.grad is None: self.grad = Tensor.zeros(self.shape)
            self.grad += out * out.grad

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
            if self.grad is None: self.grad = Tensor.zeros(self.shape)
            # Derivative of log(x) is 1/x
            self.grad += out.grad.div(self)

        return out._record('Log', (self,), _backward, save=(self,))


    def pow(self, exponent: float) -> 'Tensor':
        """Power function."""
        out = self._unary(lambda x: x ** exponent)

        def _backward(out):
            if not self.requires_grad: return
            if self.grad is None: self.grad = Tensor.zeros(self.shape)
            # x**0 is constant. Evaluating x**(-1) would fail at x = 0.
            if exponent == 0: return
            self.grad += (self.pow(exponent - 1) * exponent) * out.grad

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
            if self.grad is None: self.grad = Tensor.zeros(self.shape)
            # 1 - tanh^2
            grad_local = Tensor.ones(self.shape) - (out.pow(2))
            self.grad += grad_local * out.grad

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
            if self.grad is None: self.grad = Tensor.zeros(self.shape)
            # y * (1 - y)
            grad_local = out * (Tensor.ones(self.shape) - out)
            self.grad += grad_local * out.grad

        return out._record('Sigmoid', (self,), _backward, save=(out,))


    def softmax(self, axis: int = -1) -> 'Tensor':
        """Normalize logits along one axis, subtracting the maximum for stability."""
        axis = operator.index(axis)
        rank = max(1, self.ndim)
        if not -rank <= axis < rank:
            raise ValueError(f"Softmax axis {axis} is out of range for shape {self.shape}")
        # A scalar represents a single class.
        axes = (axis % rank,) if self.ndim else ()
        with no_grad():
            shifted = self - self.max(axis=axes, keepdim=True)
            exp = shifted.exp()
            out = exp / exp.sum(axis=axes, keepdim=True)

        def _backward(out):
            if not self.requires_grad: return
            if self.grad is None: self.grad = Tensor.zeros(self.shape)
            # Multiply by the softmax Jacobian without building a class-by-class matrix.
            dot = (out.grad * out).sum(axis=axes, keepdim=True)
            self.grad += out * (out.grad - dot)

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
        if self.size != 1: raise RuntimeError("grad can be implicitly created only for scalar outputs")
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
        while topo:
            node = topo.pop()
            if node._backward is not None:
                node._backward(node)
                if not retain_graph:
                    node._prev = ()
                    node._backward = None
                    node._saved_versions = ()


    # --- Operator Overloads ---
    def __add__(self, other: Any) -> 'Tensor': return self.add(other)
    def __mul__(self, other: Any) -> 'Tensor': return self.mul(other)
    def __pow__(self, other: float) -> 'Tensor': return self.pow(other)
    def __sub__(self, other: Any) -> 'Tensor': return self.add(other * -1)
    def __neg__(self) -> 'Tensor': return self * -1
    def __truediv__(self, other: Any) -> 'Tensor': return self.div(other)
    def __matmul__(self, other: Any) -> 'Tensor': return self.matmul(other)
    def __radd__(self, other: Any) -> 'Tensor': return Tensor(other) + self
    def __rmul__(self, other: Any) -> 'Tensor': return Tensor(other) * self
    def __rsub__(self, other: Any) -> 'Tensor': return Tensor(other) - self
    def __rtruediv__(self, other: Any) -> 'Tensor': return Tensor(other) * (self ** -1)
