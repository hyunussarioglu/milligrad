# Tensors and autograd

[API index](api.md)

Use `import stdgrad as sg` throughout this reference. A tensor holds numbers
arranged along zero or more axes. Autograd records how a result depends on
its inputs so you can differentiate it later.

## Tensor

`sg.Tensor(data, shape=None, strides=None, offset=0, requires_grad=False)`

Pass a number for a scalar, a numeric sequence such as a list, tuple or
`range` for a vector, or nested sequences with matching lengths at each
level for higher ranks. StdGrad converts numbers to floats. Passing
another tensor makes an independent
copy without its gradient or computation history.

An explicit shape uses nonnegative integers. For dense input, the product
of its dimensions must equal the number of values. The shape `()` describes
a scalar, `(1,)` a one-element vector and `(0,)` an empty vector.

```pycon
>>> import stdgrad as sg
>>> x = sg.Tensor([1, 2, 3, 4, 5, 6], shape=(2, 3))
>>> x.shape, x.ndim, x.size, x.strides
((2, 3), 2, 6, (3, 1))
>>> x[-1, 0].item()
4.0
>>> x[:, ::-1].to_list()
[[3.0, 2.0, 1.0], [6.0, 5.0, 4.0]]

```

| Attribute or call | Meaning |
| --- | --- |
| `x.shape`, `x.ndim`, `x.size` | Axis lengths, number of axes and total element count. |
| `x.storage`, `x.offset`, `x.strides` | Flat backing storage, starting index and step in elements along each axis. |
| `x.requires_grad`, `x.grad` | Whether to track derivatives and the gradient tensor, initially `None`. |
| `x.item()` | Extract a Python number from any tensor of size one. |
| `x.to_list()` | Read values in logical order as nested lists, or a number for a scalar. |

### Inspecting values

Printing a tensor shows its logical values, shape and gradient tracking
flag. A recorded operation also has an `op` label. For more than ten
elements, the preview shows the first and last three values in logical
order, even after transposing or reversing a view. Empty tensors display
`[]`, and deeply nested shapes are abbreviated. Use `to_list()` or `shape`
to get the full data or shape.

```pycon
>>> x.transpose(0, 1)
Tensor([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], shape=(3, 2), requires_grad=False)
>>> sg.Tensor(list(range(12)), requires_grad=True)[::-1]
Tensor([11.0, 10.0, 9.0, ..., 2.0, 1.0, 0.0], shape=(12,), requires_grad=True, op='Slice')

```

### Creation and batching

| Call | Result |
| --- | --- |
| `sg.Tensor.zeros(shape)`, `sg.Tensor.ones(shape)` | A tensor filled with zeros or ones. |
| `sg.Tensor.randn(shape)` | Samples from a standard normal distribution. |
| `sg.Tensor.uniform(shape, low=-1.0, high=1.0)` | Uniform samples between the bounds. |
| `sg.Tensor.stack(tensors)` | Copy a nonempty iterable of equally shaped tensors along a new leading axis. |

The random factories use Python's `random` module. Call `random.seed(seed)`
before construction for a repeatable sequence. Stacking preserves gradient
paths, including a contribution for every occurrence of a repeated input.

### Views and shape changes

An integer index removes one axis. A slice preserves the axis and can
reverse it with a negative step. Omitted trailing axes stay intact. Index
with integers and slices only. Use `reshape` to insert a length-one axis.

| Call | Effect |
| --- | --- |
| `x[i]`, `x[start:stop:step, j]` | Select a view sharing storage. Negative indices count from the end. |
| `x.permute(dims)` | Reorder axes in a view. Supply each axis exactly once. |
| `x.transpose(dim0, dim1)` | Swap two axes in a view. |
| `x.is_contiguous()` | Test whether the strides match row-major order. |
| `x.contiguous()` | Return `x` if contiguous, otherwise copy its values in logical order. |
| `x.reshape(new_shape)` | Keep the element count. Specify every dimension. A noncontiguous input is copied first. |
| `x.flatten(start_dim=0, end_dim=-1)` | Merge an inclusive range of axes. Negative axes count from the end. A scalar becomes a vector of length one. |

```pycon
>>> batch = sg.Tensor.stack([x, x])
>>> batch.shape, batch.flatten(start_dim=1).shape
((2, 2, 3), (2, 6))
>>> view = x.transpose(0, 1)
>>> view.shape, view.is_contiguous(), view.storage is x.storage
((3, 2), False, True)
>>> view.reshape((6,)).to_list()
[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]

```

For a custom layout, pass `x.storage` to `sg.Tensor` with a shape, one
integer stride per axis and an offset. Every reachable index must fit in
storage. Use the view operations above to keep a gradient path back to `x`.

### Arithmetic and activations

For elementwise arithmetic, align shapes from the right. Each pair of axis
lengths must match or include a one. Missing leading axes count as ones.
For example, adding a bias of shape `(3,)` to a batch of shape `(2, 3)`
produces shape `(2, 3)`. Backward sums the two rows' contributions to the bias.

| Call | Operation |
| --- | --- |
| `x.add(other)`, `x.sub(other)`, `x.mul(other)`, `x.div(other)` | Elementwise `+`, `-`, `*` and `/`. Scalars work on either side. Division by zero yields signed infinity or NaN. |
| `-x`, `x.pow(exponent)` | Negation and elementwise `x ** exponent` with a scalar exponent. |
| `x.matmul(other)` | Matrix product `x @ other`, with broadcasting over batch axes. |
| `x.abs()`, `abs(x)`, `x.sqrt()` | Absolute value with derivative zero at zero, and square root with NaN for negative inputs. |
| `x.exp()`, `x.log()` | Exponential and natural logarithm. The logarithm yields negative infinity at zero and NaN below zero. |
| `x.relu()`, `x.tanh()`, `x.sigmoid()` | Elementwise activations. ReLU has derivative zero at zero. |
| `x.softmax(axis=-1)` | Convert finite logits to probabilities along one axis while preserving shape. |

In `(..., M, K) @ (..., K, N)`, the inner lengths `K` must match. The
result ends in `(M, N)` after broadcasting the leading axes. A vector on
the left acts as one row and a vector on the right as one column. The
result drops these added axes, so two vectors produce a scalar. Both
operands need at least one axis.

```pycon
>>> weights = sg.Tensor([1, 0, -1])
>>> (batch @ weights).shape
(2, 2)
>>> (weights @ weights).item()
2.0

```

### Reductions

`axis=None` reduces all axes. Pass an integer for one axis, or a tuple
or list of distinct axes for several. Negative indices count from the end.
`keepdim=True` retains each reduced axis with length one, which lets the
result broadcast back to the input shape.

These reductions and `softmax` also accept the keyword `dim` in place of
`axis`. For example, `x.sum(dim=1)` and `x.sum(axis=1)` produce the same
result. Pass only one of the two keywords for a given axis.

| Call | Behavior |
| --- | --- |
| `x.sum(axis=None, keepdim=False)` | Sum each group. An empty group sums to zero. |
| `x.mean(axis=None, keepdim=False)` | Average each group. An empty group yields NaN. |
| `x.min(axis=None, keepdim=False)`, `x.max(axis=None, keepdim=False)` | Return extreme values and split gradients equally among ties. |
| `x.argmax(axis=None, keepdim=False)` | Return the first maximum index as an untracked tensor. Supply one axis or use `None` for a flat index in logical order. |

The last three operations reject reduction over an empty axis. A NaN in
a group propagates to its minimum and maximum. `argmax` selects the first NaN.

```pycon
>>> scores = sg.Tensor([[2, 2, 1], [1, 3, 4]], requires_grad=True)
>>> scores.argmax(dim=-1).to_list()
[0.0, 2.0]
>>> scores.max(axis=1, keepdim=True).shape
(2, 1)
>>> scores.max(axis=1).sum().backward()
>>> scores.grad.to_list()
[[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]

```

### Resolving shape errors

| If the error mentions | What to check |
| --- | --- |
| Broadcasting | Start from the rightmost axis (`-1`). For a batch of shape `(2, 3)`, a per-row offset should have shape `(2, 1)`. A vector of shape `(2,)` aligns with the three columns. |
| Matrix multiplication | Check the inner lengths first. For `(2, 3) @ (4, 3)`, transpose the right matrix if its rows represent output features. Batch axes must also broadcast. |
| Reshape | Multiply the dimensions. A `(2, 3)` input has six elements and can become `(3, 2)` or `(6,)`. |
| `item()` or `backward()` | Select one element or reduce the output with `sum()` or `mean()` first. Use `to_list()` to read all values. |

## Backward and detach

`x.backward(*, retain_graph=True)` starts a backward pass at a one-element
tensor with derivative one. Reduce a vector or matrix to one value first.
Calling it on an untracked one-element tensor has no effect.

Set `requires_grad=True` when creating an input to track it as a **leaf**.
Each backward pass adds to leaf gradients and recomputes intermediate
gradients. Clear a leaf with `x.grad = None` or call `optimizer.zero_grad()`
before a new update. Gradient calculations themselves record no graph.

`x.detach()` shares the storage and layout of `x` and starts with no history
or gradient. Here only the first factor contributes a derivative.

```pycon
>>> a = sg.Tensor(3, requires_grad=True)
>>> loss = a * a.detach()
>>> loss.backward()
>>> a.grad.item()
3.0
>>> loss.backward(retain_graph=False)
>>> a.grad.item()
6.0

```

Pass `retain_graph=False` on the last backward pass to release the saved
inputs and rules. If several outputs share a computation, finish using it
before releasing it. Reusing a released operation raises `RuntimeError`.
Run the forward computation again to build a new graph.

Leave saved values unchanged between forward and backward. Writes through
`storage[i]` on any view can invalidate the graph, including writes through
a detached tensor. Editing the raw `storage.data` list bypasses this check.

## no_grad

`sg.no_grad()` pauses recording for new operations in a context manager or
as a decorator, including on async functions. Nested blocks restore the
previous mode on exit. Explicitly constructed leaves keep their requested
`requires_grad` value. For inference, also use `model.eval()` to switch
layers such as dropout and batch normalization to evaluation behavior.

## is_grad_enabled

`sg.is_grad_enabled()` reports whether recording is enabled in the current
thread or async task. A differentiable operation records a graph only when
recording is enabled and at least one input requires gradients.

```pycon
>>> with sg.no_grad():
...     y = a * a
...     print(sg.is_grad_enabled(), y.requires_grad)
False False
>>> sg.is_grad_enabled(), a.requires_grad
(True, True)

```

## to_dot

`sg.to_dot(output, *, names=None, show_stats=False, max_nodes=None)`
returns Graphviz DOT text. Pass a mapping
from tensors to display names to label nodes. Shared tensors appear once
with one edge per use. For tensors with up to four elements the graph
includes values and available gradients. Call after `backward()` while the
graph is retained. Only rendering the text requires Graphviz.

In 0.3.0, `show_stats=True` adds finite minimum, maximum, mean and available
gradient norms to tensors of any size. Red nodes show counts of nonfinite
values or gradients. Set `max_nodes` to a positive integer to keep only the
tensors nearest the output, breaking ties in input order. The label
`inputs omitted` counts hidden input slots. See the
[debugging example](debugging.md#inspect-a-graph) for a complete workflow.

```pycon
>>> z = sg.Tensor(4, requires_grad=True)
>>> square = z * z
>>> square.backward()
>>> dot = sg.to_dot(square, names={z: "input", square: "square"})
>>> "grad=8" in dot, dot.count(" -> ")
(True, 2)

```
