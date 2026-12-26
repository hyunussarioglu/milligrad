# Neural networks and losses

[API index](api.md)

Use `import stdgrad as sg`. Construct each layer once, then call it with
a [tensor](tensors.md). In the shapes below, `N` is the batch size and
`...` stands for zero or more leading dimensions.

## Module and Sequential

The base constructor `sg.Module()` takes no arguments. In a subclass,
call `super().__init__()` and implement `forward`.
Calling `model(*args, **kwargs)` passes those arguments to `forward`.
Assign child modules directly to attributes so that the base class finds
their parameters. If a custom module owns trainable tensors directly,
override `parameters()` to include them alongside `super().parameters()`.

`sg.Sequential(*layers)` calls each layer with the previous layer's output.
Its `layers` tuple can also contain ordinary functions. A callable with a
`parameters()` method contributes parameters, and child modules receive
mode changes.

| Method | Effect |
| --- | --- |
| `children()` | Iterate over direct submodules. |
| `summary()` | Return the layer tree, named tensor shapes, element counts and training status as a string. |
| `register_forward_hook(hook)` | [Observe a layer](debugging.md#observe-a-layer) after each call. Returns a removable handle. |
| `register_backward_hook(hook)` | [Inspect local gradients](debugging.md#observe-a-layer) after each backward pass. Returns a removable handle. |
| `train(mode=True)` | Set the boolean `training` flag recursively and return the module. New modules start in training mode. |
| `eval()` | Call `train(False)`. This disables dropout and selects running statistics where available. |
| `parameters()`, `named_parameters()` | Return a list of parameter tensors or iterate over `(name, tensor)` pairs. A shared parameter appears once, under its first path. |
| `zero_grad()` | Set each parameter's `grad` to `None`. |
| `buffers()`, `named_buffers()` | List persistent tensors such as batch normalization statistics or iterate over their named pairs. Buffers stay outside the optimizer. |
| `state_dict()` | Snapshot parameters and persistent buffers as independent, JSON-compatible records containing `shape` and `data`. |
| `load_state_dict(state)` | Validate the complete snapshot, copy values into existing tensors and clear old gradients. Names and shapes must match and values must be finite. |

Evaluation mode and gradient recording are independent. For inference,
combine `eval()` with `sg.no_grad()`. Loading a snapshot preserves the mode.
Run a new forward pass after restoring weights before calling `backward()`.

```pycon
>>> import stdgrad as sg
>>> model = sg.Sequential(sg.Linear(4, 8), sg.ReLU(), sg.Dropout(0.2), sg.Linear(8, 3))
>>> [name for name, _ in model.named_parameters()]
['0.w', '0.b', '3.w', '3.b']
>>> saved = model.state_dict()
>>> model.load_state_dict(saved)
>>> with sg.no_grad():
...     logits = model.eval()(sg.Tensor.ones((2, 4)))
>>> logits.shape, logits.requires_grad
((2, 3), False)

```

### Inspect a model

`print(model)` lists the layer settings and paths. Use `print(model.summary())`
to include the shapes and sizes of the model's parameters and persistent
buffers. Neither command runs a forward pass, so inspection needs no sample
batch and leaves dropout and batch normalization untouched.

```python
import stdgrad as sg

model = sg.Sequential(sg.Linear(2, 3), sg.ReLU(), sg.Linear(3, 1))
print(model.summary())
```

```text
Sequential(
  (0): Linear(in_features=2, out_features=3)
  (1): ReLU()
  (2): Linear(in_features=3, out_features=1)
)

Name  Shape   Count  Kind
0.w   (2, 3)      6  trainable
0.b   (3,)        3  trainable
2.w   (3, 1)      3  trainable
2.b   (1,)        1  trainable

Total parameters: 13
Trainable parameters: 13
Buffer elements: 0
```

The first layer has six weights and three biases. The last layer adds three
weights and one bias. Freezing a parameter by setting `requires_grad=False`
reduces the trainable count while preserving the total. Shared tensors count
once under their first path, just as in `named_parameters()`. Buffer elements
such as running statistics are counted separately.

## Linear and activations

`sg.Linear(in_features, out_features)` applies `x @ w + b` along the last
dimension. Input shape `(..., in_features)` becomes `(..., out_features)`.
The weight `w` has shape `(in_features, out_features)`. The bias `b` starts
at zero and has shape `(out_features,)`. For a batch shaped `(32, 4)`, use
`in_features=4`. The first dimension counts examples.

The following activations preserve shape.

| Layer | Operation |
| --- | --- |
| `sg.ReLU()` | Take `max(0, x)` elementwise. The gradient at zero is zero. |
| `sg.Tanh()` | Apply the hyperbolic tangent elementwise. |
| `sg.Sigmoid()` | Map each value to `1 / (1 + exp(-x))`. |
| `sg.Softmax(dim=-1)` | Convert logits to probabilities along one axis. Use either `dim` or its keyword alias `axis`. Subtract the maximum before exponentiation for stability. |

## Embedding, normalization and dropout

`sg.Embedding(num_embeddings, embedding_dim, padding_idx=None)` looks up
rows of `weight` and appends `embedding_dim` to the input shape. Both table
dimensions must be positive integers. Input IDs must be integers from zero
through `num_embeddings - 1`. A negative `padding_idx` counts from the end
of the table. Its row starts at zero and receives no lookup gradient.
Repeated IDs add their gradients to the same row. IDs are discrete inputs.

```pycon
>>> import stdgrad as sg
>>> table = sg.Embedding(3, 2, padding_idx=0)
>>> vectors = table(sg.Tensor([[0, 2, 2]]))
>>> vectors.shape
(1, 3, 2)
>>> vectors.sum().backward()
>>> table.weight.grad.to_list()
[[0.0, 0.0], [0.0, 0.0], [2.0, 2.0]]

```

`sg.LayerNorm(normalized_shape, eps=1e-05, elementwise_affine=True, bias=True)`
normalizes the matching trailing dimensions together using their mean and
population variance. For example, `LayerNorm(8)` normalizes each length-eight
vector independently, while `LayerNorm((3, 8))` normalizes all 24 values in
each block. Use positive sizes and finite positive `eps`, which is added to
the variance before taking its square root. The learned scale and bias have
the normalized shape. Set `bias=False` to learn only the scale or
`elementwise_affine=False` to omit both parameters.

`sg.Dropout(p=0.5)` independently drops each element with probability `p`
during training and scales survivors by `1 / (1 - p)`. It uses Python's
`random` generator and reuses the same mask in the backward pass.
`p=1` drops every element. Evaluation mode and `p=0` both return the input
unchanged. Probabilities outside `[0, 1]` raise `ValueError`.

## Images

Convolution and pooling accept a single image `(C, H, W)` or a batch
`(N, C, H, W)` with positive channel, height and width dimensions. They
preserve the batch dimension when present. Spatial options accept one
integer or a pair in `(height, width)` order. Padding is nonnegative on
each side. Kernel sizes, strides and dilations must be positive.

For each spatial axis with input size `s`, kernel size `k` and padding `p`,
the output size is `(s + 2*p - dilation*(k - 1) - 1) // stride + 1`.
A nonpositive output size raises `ValueError`.

- `sg.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True)`
  applies learned filters by cross-correlation with zero padding. Each group
  operates on a separate block of channels. The positive group count must
  divide both channel counts. The shape of `weight` is
  `(out_channels, in_channels // groups, kernel_h, kernel_w)`.
  The optional `bias` has one entry per output channel.
- `sg.MaxPool2d(kernel_size, stride=None, padding=0, dilation=1)`
  selects the first maximum in each window, ignoring padding. A window
  containing only padding yields negative infinity and passes no gradient.
- `sg.AvgPool2d(kernel_size, stride=None, padding=0, count_include_pad=True)`
  averages each window with dilation one. Set `count_include_pad=False` to
  divide by the count of real pixels. Both pooling layers preserve channels,
  default their stride to the kernel size and limit padding to half the
  kernel size along each axis.
- `sg.Flatten(start_dim=1, end_dim=-1)` merges an inclusive range of axes
  in logical row-major order. The default keeps the first dimension.
  Use `Flatten(0)` to turn one unbatched image into a single vector.

`sg.BatchNorm2d(num_features, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)`
requires `(N, num_features, H, W)`. Training normalizes each channel over
`N, H, W` using the population variance and finite positive `eps`.
Set `affine=False` to omit the per-channel `weight` and `bias`.

By default, training updates `running_mean`, `running_var` and
`num_batches_tracked`. The running variance uses the unbiased sample
variance. Momentum in `[0, 1]` gives the current batch's weight in the
running estimate. Use `momentum=None` for a cumulative average.
Evaluation uses the stored estimates. With `track_running_stats=False`,
both modes use batch statistics. A single value per channel raises
`ValueError` whenever batch statistics are needed.

```pycon
>>> import stdgrad as sg
>>> cnn = sg.Sequential(
...     sg.Conv2d(1, 6, 3, padding=1, bias=False), sg.BatchNorm2d(6),
...     sg.ReLU(), sg.MaxPool2d(2), sg.Flatten(), sg.Linear(6 * 4 * 4, 10))
>>> cnn(sg.Tensor.zeros((2, 1, 8, 8))).shape
(2, 10)
>>> [name for name, _ in cnn.named_buffers()]
['1.running_mean', '1.running_var', '1.num_batches_tracked']

```

## Attention and Transformers

`sg.scaled_dot_product_attention(query, key, value, *, causal=False, dropout_p=0.0)`
uses shapes `(..., L, D)`, `(..., S, D)` and `(..., S, V)` respectively.
Leading dimensions broadcast. Query and key must share a positive width
`D`, and key and value must share the same sequence length `S`.
The function scales dot products by `1 / sqrt(D)`, applies softmax over keys,
then mixes the values to produce `(..., L, V)`. It applies `dropout_p` to
the attention weights on every call. Use zero for inference.

With `causal=True`, query `i` can see only keys `j <= i`, even for unequal
sequence lengths. Here the two queries have equal scores for every key.
The first query sees just the first value, and the second averages both.

```pycon
>>> import stdgrad as sg
>>> q = k = sg.Tensor.zeros((2, 1))
>>> v = sg.Tensor([[2], [8]])
>>> sg.scaled_dot_product_attention(q, k, v, causal=True).to_list()
[[2.0], [5.0]]

```

`sg.MultiHeadAttention(embed_dim, num_heads, dropout=0.0, *, causal=False)`
learns query, key, value and output projections. The positive integer
`num_heads` must divide the positive `embed_dim`. Call `layer(query)` for
self-attention or `layer(query, key, value)` for cross-attention. Supply
both key and value together. Inputs must all be unbatched `(time, embed_dim)`
or batch-first `(N, time, embed_dim)` with matching batch sizes. Key and
value lengths must agree. The layer returns a tensor shaped like the query.

`sg.TransformerEncoderBlock(embed_dim, num_heads, ff_dim=None, dropout=0.0, *, causal=False)`
uses the same input shape and head constraints. It applies layer
normalization before each of two residual branches, self-attention and a
ReLU feed-forward network. The hidden width defaults to `4 * embed_dim`.
Pass a positive integer `ff_dim` to override it. Both attention modules
disable dropout in evaluation mode.

## Losses

Both losses return a scalar tensor. Pass the constructed loss object to
`sg.fit`, or call it directly on predictions and targets.

| Loss and call | Inputs and reduction |
| --- | --- |
| `sg.MSELoss()(pred, target)` | Average the squared differences over all elements. Shapes must be identical. |
| `sg.CrossEntropyLoss()(logits, targets)` | Average the negative log probability of the target class over a nonempty batch. Pass raw logits of shape `(N, C)` and integer class IDs in `[0, C)` of shape `(N,)` or `(N, 1)`. A scalar target also works for one example. |

Cross entropy performs its own stable log-sum-exp calculation. Use softmax
separately when you want probabilities for display.

```pycon
>>> import stdgrad as sg
>>> scores = sg.Tensor([[0, 0]], requires_grad=True)
>>> loss = sg.CrossEntropyLoss()(scores, sg.Tensor(1))
>>> round(loss.item(), 4)
0.6931
>>> loss.backward()
>>> scores.grad.to_list()
[[0.5, -0.5]]

```
