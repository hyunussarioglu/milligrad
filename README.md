# StdGrad

Learn how automatic differentiation works by training a small neural network
and following the gradient through the Python code. StdGrad runs on the CPU
with **Python 3.10 or newer** and has **no required third-party dependencies**.
It extends the ideas in [Micrograd](https://github.com/karpathy/micrograd)
to multidimensional tensors, broadcasting and batched neural networks.

[Documentation](https://hyunussarioglu.github.io/stdgrad/) · [API reference](docs/api.md) · [Interactive tutorial](examples/notebook_tutorial.ipynb) · [Examples](#examples) · [Changelog](CHANGELOG.md) · [Release guide](docs/releasing.md)

## Installation

Install or upgrade to the [latest release on PyPI](https://pypi.org/project/stdgrad/)
in a virtual environment and check the installed version.

```bash
python -m pip install --upgrade stdgrad
python -c "import stdgrad as sg; print(sg.__version__)"
```

The five-minute example works with 0.1.0 and later. Model summaries,
seed helpers and progress callbacks require 0.2.0 or later. To try the
[debugging tools](docs/debugging.md) in the unreleased 0.3.0,
[install from source](#install-from-source). Existing 0.1.0 and 0.2.0
checkpoints work without conversion.

### Train your first model in five minutes

A linear layer learns a weight and a bias. Give it five examples of
`y = 2x + 1`, then ask it to predict a value it never saw during training.
Each row of `x` contains one feature. The targets have the same shape,
`(5, 1)`. Copy this into a Python file and run it with the installed package.

```python
import stdgrad as sg

x = sg.Tensor([[-2], [-1], [0], [1], [2]])
y = 2 * x + 1
batches = sg.DataLoader(sg.TensorDataset(x, y), batch_size=5)
model = sg.Linear(1, 1)
optimizer = sg.SGD(model.parameters(), lr=0.2)
history = sg.fit(model, batches, optimizer, sg.MSELoss(), epochs=20)
with sg.no_grad():
    prediction = model(sg.Tensor([[3]])).item()
print(round(prediction, 2))
```

The model prints `7.0` for `x = 3`. Add `verbose=True` to `fit` to watch the
loss fall. To see how one update works, [follow a gradient](docs/index.md#follow-a-gradient)
or [step through the optimizer](docs/api.md#follow-one-update).

### Install from source

The checkout includes the example scripts, notebook and datasets.

```bash
git clone https://github.com/hyunussarioglu/stdgrad.git
cd stdgrad
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m examples.iris
```

In Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.
The bundled [Iris example](examples/iris.py) trains for six epochs on 120 flowers.
With its default seed it correctly classifies 27 of the 30 held-out flowers.
The data is included in the checkout, so training works offline.

### Inspect a training run

Run `python -m examples.typed_training` to see the layer's two parameters
and the loss at selected epochs. The [example](examples/typed_training.py)
uses three new features in 0.2.0.

- Set [`sg.manual_seed(7)`](docs/reproducibility.md) before creating the
  model to repeat its initialization. Use `with sg.seeded(7):` to restore
  the previous random state on exit.
- Print [`model.summary()`](docs/modules.md#inspect-a-model) to check layer
  settings, tensor shapes and trainable parameter counts.
- Pass [`on_epoch_end=report`](docs/training.md#fit-and-history) to `fit` to
  receive a copy of each new epoch's metrics.

### Debug a training run

Run `python -m examples.debug_training` from the checkout. The
[example](examples/debug_training.py) checks derivatives, prints layer and
parameter gradients, and writes `build/debug/batch.dot` and `build/debug/loss.svg`.
Open the SVG in a browser to compare training and validation loss.

![Training and validation loss both fall over 20 epochs.](docs/assets/training_history.svg)

For a loss that becomes NaN, wrap one forward and backward pass in
`with sg.detect_anomaly():`. If the loss stays flat, call
`sg.check_gradients(model)` after `backward()` and before clipping.
The [debugging guide](docs/debugging.md) shows how to interpret each result.

### Try the notebook

The [tutorial](examples/notebook_tutorial.ipynb) starts with the derivative
of a rectangle's area. Train a classifier to distinguish portrait from
landscape, inspect its mistake on a nearly square rectangle and restart
training from a checkpoint. Run these commands in the checkout with the
editable install.

```bash
python -m pip install -e ".[notebook]"
jupyter lab examples/notebook_tutorial.ipynb
```

### Explore the library

| Goal | Worked example | API |
| --- | --- | --- |
| Differentiate a tensor | [Inspect a computation graph](#6-inspect-and-release-the-graph) | [Tensors and autograd](docs/tensors.md) |
| Build a network | [Predict the next season](#building-a-neural-network) | [Layers and losses](docs/modules.md) |
| Train on mini-batches | [Fit and evaluate a classifier](#train-and-evaluate-a-model) | [Data, training and metrics](docs/training.md) |
| Control updates | [Clip gradients and schedule the learning rate](#training-stability-and-learning-rates) | [Optimization](docs/optimization.md) |
| Process images | [Recognize digits](#convolutional-networks-and-computer-vision) | [Image layers](docs/modules.md#images) |
| Model a sequence | [Train a character model](#train-a-tiny-character-model) | [Attention](docs/modules.md#attention-and-transformers) |
| Resume a run | [Save weights and restore training](#save-weights-and-resume-training) | [Checkpoints](docs/training.md#checkpoints) |

## Quick Start

### Basic Tensor Operations

Here the two rows share a bias. The derivative of each squared term is twice
its shifted input. The bias receives both contributions.

```pycon
>>> import stdgrad as sg
>>> x = sg.Tensor([[1], [2]], requires_grad=True)
>>> bias = sg.Tensor(0.5, requires_grad=True)
>>> loss = ((x + bias) ** 2).sum()
>>> loss.backward()
>>> x.grad.to_list()
[[3.0], [5.0]]
>>> bias.grad.item()
8.0

```

### Reductions and element-wise math

Tensor reductions and softmax accept `axis=`. Starting in 0.2.0, you can
also use `dim=`, for example `scores.argmax(dim=-1)`.

Pick the class with the highest score in each row with `argmax(axis=-1)`.
Ties go to the first index. Omitting `axis` gives the first maximum's flat
index in logical row-major order, including for transposed and reversed views.
Indices are stored in a tensor without gradient history. StdGrad stores
numbers as floats, so use `int(index.item())` to index a Python list.

```pycon
>>> from stdgrad import Tensor
>>> scores = Tensor([[1, 4, 4], [3, -1, -1]], requires_grad=True)
>>> scores.argmax(axis=-1).to_list()
[1.0, 0.0]
>>> scores.min(axis=1, keepdim=True).to_list()
[[1.0], [-1.0]]
>>> scores.min(axis=1).sum().backward()
>>> scores.grad.to_list()
[[1.0, 0.0, 0.0], [0.0, 0.5, 0.5]]
>>> abs(Tensor([-4, 0, 9])).sqrt().to_list()
[2.0, 0.0, 3.0]

```

- `sum`, `mean`, `min`, and `max` accept a single axis or a tuple of axes.
  Use `keepdim=True` to preserve each reduced dimension at size one.
  A full reduction produces a scalar with shape `()`. Use `.item()` for its value.
- Reducing an empty axis gives zero for `sum` and NaN for `mean`.
  `min`, `max`, and `argmax` require a nonempty reduction axis.
- `x.abs()` and `abs(x)` have derivative zero at zero.
  `x.sqrt()` returns NaN for negative inputs and has an infinite slope at zero.

### Building a Neural Network

Predict the next season from the current one. The IDs 0 through 3 stand for
spring, summer, autumn, and winter. Each ID selects an eight-element vector.
The model normalizes that vector and produces four scores, one per season.

```pycon
>>> import random
>>> import stdgrad as sg
>>> random.seed(42)
>>> current = sg.Tensor([0, 1, 2, 3])
>>> following = sg.Tensor([1, 2, 3, 0])
>>> model = sg.Sequential(
...     sg.Embedding(4, 8), sg.LayerNorm(8), sg.Dropout(0.2), sg.Linear(8, 4)
... )
>>> optimizer = sg.Adam(model.parameters(), lr=0.04)
>>> criterion = sg.CrossEntropyLoss()
>>> for step in range(20):
...     optimizer.zero_grad()
...     loss = criterion(model(current), following)
...     loss.backward(retain_graph=False)
...     optimizer.step()

```

Pass raw scores to `CrossEntropyLoss`, which handles normalization internally.
For predictions, use `Softmax(dim=-1)` or `logits.softmax(axis=-1)` to convert
the scores into probabilities.

```pycon
>>> model.eval().training
False
>>> with sg.no_grad():
...     probabilities = sg.Softmax()(model(current))
>>> [row.index(max(row)) for row in probabilities.to_list()]
[1, 2, 3, 0]

```

Modules start in training mode. During training, `Dropout(p)` independently
zeros each element with probability `p` and scales survivors by `1 / (1 - p)`.
With `p=1`, all elements become zero. Calling `model.eval()` disables dropout
throughout the model and leaves gradient recording unchanged. Use `no_grad()`
to pause recording. Call `model.train()` to resume training.

`Embedding` adds a final dimension to the input shape. Repeated IDs accumulate
gradients in the same row. An optional `padding_idx` selects a row that starts
at zero and receives no lookup gradients. `LayerNorm` accepts a size or tuple
of trailing dimensions and uses a positive `eps` (default `1e-5`) to handle
constant inputs.

Run the [full example](examples/next_token.py) to see the loss before and
after training and the probability assigned to each prediction.

```bash
python -m examples.next_token
```

### Train with mini-batches

`TensorDataset` pairs tensors along their first dimension. Each sample is a
tuple, even when the dataset contains just one tensor. `DataLoader` fetches
samples on demand and stacks each field along a new batch dimension.

```pycon
>>> import stdgrad as sg
>>> x = sg.Tensor([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]])
>>> y = sg.Tensor([0, 1, 0, 1, 0])
>>> data = sg.TensorDataset(x, y)
>>> batches = sg.DataLoader(data, batch_size=2)
>>> [(features.shape, labels.shape) for features, labels in batches]
[((2, 2), (2,)), ((2, 2), (2,)), ((1, 2), (1,))]
>>> train, valid = sg.random_split(data, [3, 2], seed=42)
>>> len(train), len(valid)
(3, 2)

```

`random_split` returns disjoint `Subset` objects without copying the samples.
Supply one nonnegative count per split, adding up to the dataset size. To
shuffle training batches, use `sg.DataLoader(train, batch_size=2, shuffle=True, seed=7)`.
The same seed reproduces the sequence of epoch orders independently of dropout.

- Each pass keeps the final short batch unless you set `drop_last=True`.
  `len(loader)` counts batches in a full epoch.
- A loader has one cursor. If you break early, iterating again continues with
  the next batch. After the last batch, the next pass starts a new epoch.
- For custom data, implement `__len__` and `__getitem__` on a `Dataset` subclass.
  The loader batches tensors, numbers, and tuples of these. For other formats,
  pass a `collate_fn` that combines a list of samples into one batch.
  `Tensor.stack` keeps gradients connected to the input tensors.

### Train and evaluate a model

`fit` takes a model, a training loader, an optimizer and a mean loss function.
Here a linear classifier learns which side of zero each input falls on. The
last training batch contains just one sample.

```pycon
>>> import random
>>> import stdgrad as sg
>>> random.seed(42)
>>> train = sg.TensorDataset(sg.Tensor([[-2], [-1], [1], [2]]), sg.Tensor([0, 0, 1, 1]))
>>> valid = sg.TensorDataset(sg.Tensor([[-1.5], [1.5]]), sg.Tensor([0, 1]))
>>> batches = sg.DataLoader(train, batch_size=3, shuffle=True, seed=7)
>>> validation = sg.DataLoader(valid, batch_size=2)
>>> model = sg.Linear(1, 2)
>>> opt = sg.SGD(model.parameters(), lr=0.5)
>>> loss = sg.CrossEntropyLoss()
>>> history = sg.fit(model, batches, opt, loss, epochs=4, val_loader=validation)
>>> history.step, history.epochs[-1]["val_accuracy"]
(8, 1.0)
>>> sg.evaluate(model, validation, loss)["f1_score"]
1.0

```

Each row of `history.epochs` records the one-based `epoch`, cumulative optimizer
`step`, starting `lr` and scores prefixed with `train_` or `val_`. Pass
`verbose=True` to print progress each epoch. Start `fit` with separate
`DataLoader` instances at epoch boundaries.

For direct control, call `sg.train_epoch(model, batches, opt, loss)` and
`sg.evaluate(model, validation, loss)`. Both consume the remaining batches of
one epoch. They accept iterables of `(*inputs, targets)` and return `samples`,
`batches` and mean `loss` weighted by sample count. Training scores use the
predictions from before each update. Evaluation disables gradient recording
and restores each layer's previous training mode, including on failure.

Both `train_epoch` and `fit` accept `max_grad_norm` for clipping before each
update and `scheduler` for adjusting the learning rate afterwards. Set
`scheduler_interval="epoch"` to advance the schedule once per epoch.

#### Classification metrics

`CrossEntropyLoss` enables `accuracy` and macro-averaged `precision`, `recall`
and `f1_score` from counts across the entire epoch. Use `classification=True`
for a custom classification loss or `False` to skip scoring. Regression with
`MSELoss` skips classification metrics by default.

The metric functions accept predicted class IDs of shape `(N,)` or scores of
shape `(N, C)` and one target ID per example. Confusion matrix rows represent
actual classes and columns represent predictions.

```pycon
>>> predictions, targets = sg.Tensor([0, 1, 1]), sg.Tensor([0, 0, 1])
>>> sg.confusion_matrix(predictions, targets).to_list()
[[1.0, 1.0], [0.0, 1.0]]
>>> sg.recall(predictions, targets, average=None)
[0.5, 1.0]

```

Precision, recall and F1 support `average="macro"` (equal class weights),
`"weighted"` (by target frequency), `"micro"` (global counts) and `None`
(one value per class). Undefined scores are zero. With class IDs, the range
starts at zero and includes the largest ID observed. Pass `num_classes` to
include unseen classes. For streaming metrics, call `update(predictions, targets)`
on a `sg.ClassificationMetrics()` instance for each batch, then `compute()` or
`confusion_matrix()`. Call `reset()` before the next epoch.

#### Early stopping and resuming a run

Use validation loss to select weights. Reserve the test set for final evaluation.
With the objects from the example above, the following runs up to ten more
epochs, saving the best and latest states in separate files.

```python
options = dict(val_loader=validation, patience=3, min_delta=0.001,
               best_path="best.json", checkpoint_path="latest.json")
history = sg.fit(model, batches, opt, loss, epochs=10, verbose=True, **options)
print(history.best_epoch, history.best_loss, history.stopped_early)

# Continue the same run for up to five additional epochs.
history = sg.fit(model, batches, opt, loss, epochs=5, resume_from="latest.json", **options)

# Load the best weights for inference without changing the training model.
best = sg.Linear(1, 2).eval()
sg.load_checkpoint("best.json", best)
```

`best_path` saves every strictly lower validation loss. The model keeps its
latest weights. Patience resets when validation loss falls by more than
`min_delta` since the last reset. Three consecutive epochs without that
improvement stop this run. Resuming a stopped run returns its history
without further updates.

`checkpoint_path` saves each completed epoch. To resume in a new process,
recreate the same model, criterion, optimizer and optional scheduler types,
data splits, batching and fit settings. Pass `resume_from` a file written
by `fit`. Both shuffle seeds, the full history and the stopping decision
carry over. Use `save_checkpoint` and `load_checkpoint` for a manual
training loop that needs to resume mid-epoch.

#### Classify Iris flowers

The [Iris example](examples/iris.py) runs offline with the [bundled UCI dataset](examples/data/README.md).
It fits feature scaling on just the 120 training flowers and measures accuracy
on 30 held-out flowers. Each epoch has seven batches of 16 and one of eight.
It uses `fit` to record loss and accuracy on every epoch.
AdamW warms up for the first epoch and follows a cosine schedule for the
remaining five. The example clips the gradient norm before each update.

```bash
python -m examples.iris
```

### Training stability and learning rates

`AdamW` multiplies each weight by `1 - lr * weight_decay` before applying
the Adam update. Weight decay stays out of the gradient moments. Both Adam
and AdamW skip a parameter with `grad is None`, including its bias-correction
counter. An explicit zero gradient still counts as an update.

Clip gradients after `backward()` and before `optimizer.step()`. The scheduler
sets the initial rate when constructed. Call `scheduler.step()` after the
optimizer update to set the **next** rate.

```pycon
>>> import stdgrad as sg
>>> w = sg.Tensor([3, 4], requires_grad=True)
>>> optimizer = sg.AdamW([w], lr=0.04, weight_decay=0.01)
>>> scheduler = sg.StepLR(optimizer, step_size=3, gamma=0.5, warmup_steps=2, start_factor=0.25)
>>> scheduler.get_last_lr()
[0.01]
>>> optimizer.zero_grad()
>>> (w ** 2).sum().backward()
>>> sg.clip_grad_norm_([w], max_norm=1.0)
10.0
>>> optimizer.step()
>>> scheduler.step()
>>> optimizer.lr
0.025

```

- `clip_grad_norm_` returns the global norm **before** scaling. It defaults to
  the L2 norm and accepts any positive `norm_type` or `math.inf`. To clamp
  each gradient component separately, use `sg.clip_grad_value_([w], 0.5)`.
  Both skip missing gradients, count shared storage once, and reject nonfinite
  gradients before writing by default.
- Use one scheduler step per batch or per epoch. All durations use that unit.
  Warmup starts at `lr * start_factor` and reaches `lr` after `warmup_steps`
  calls. `sg.LinearWarmup(optimizer, warmup_steps=5)` holds that rate afterward.
- `StepLR` multiplies the rate by `gamma` every `step_size` calls after warmup.
  `sg.CosineAnnealingLR(optimizer, T_max=40, eta_min=0.004, warmup_steps=8)`
  reaches its minimum on call 48 and starts rising again on call 49.
  Both schedules default to zero warmup steps.

### Convolutional networks and computer vision

Run the [handwritten digit classifier](examples/digits.py) from the repository
root. The [bundled UCI images](examples/data/digits.md) work offline.

```bash
python -m examples.digits
```

The example trains on 400 images and evaluates on 200 images from different
writers. Each image has one channel and 8×8 pixels. The model learns six
filters, pools each feature map down to 4×4, then predicts one of ten digits.

```pycon
>>> import stdgrad as sg
>>> model = sg.Sequential(
...     sg.Conv2d(1, 6, kernel_size=3, padding=1, bias=False),
...     sg.BatchNorm2d(6),
...     sg.ReLU(),
...     sg.MaxPool2d(2),
...     sg.Flatten(),
...     sg.Linear(6 * 4 * 4, 10),
... )
>>> images = sg.Tensor.randn((4, 1, 8, 8))
>>> logits = model(images)
>>> logits.shape
(4, 10)
>>> loss = sg.CrossEntropyLoss()(logits, sg.Tensor([3, 8, 0, 6]))
>>> loss.backward(retain_graph=False)
>>> model.layers[0].weight.grad.shape
(6, 1, 3, 3)

```

Image batches use `(batch, channels, height, width)` order. Convolution and
pooling also accept one image with shape `(channels, height, width)`.
Spatial settings accept an integer or a `(height, width)` pair.

- `Conv2d` slides each filter over the image using zero padding. `stride`
  moves the filter between outputs and `dilation` spaces the samples within
  each filter. `groups` splits input and output channels into independent
  blocks and must divide both channel counts.
- `MaxPool2d` sends the gradient to the first maximum in a window and
  ignores padding. `AvgPool2d` includes padded zeros in the divisor by
  default. Set `count_include_pad=False` to average only valid pixels.
  Both use the kernel size as the default stride.
- `BatchNorm2d` normalizes each channel over the batch and spatial axes.
  Use `model.train()` to update running statistics and `model.eval()`
  to use them for prediction. With `track_running_stats=False`, both modes
  use current batch statistics. This requires more than one value per
  channel for nonempty inputs.
- `sg.Flatten()` preserves the batch dimension. `x.flatten()` merges
  all dimensions by default. Both accept inclusive `start_dim` and
  `end_dim` arguments and preserve logical order on sliced inputs.

### Attention and Transformers

Attention divides each query by the square root of the key width, then takes
its dot product with each key. Softmax turns these scores into weights for the values.
With equal scores, each query receives the average of all visible values.
Setting `causal=True` hides future keys, turning that average into a running mean.

```pycon
>>> import stdgrad as sg
>>> q = k = sg.Tensor.zeros((3, 2))
>>> v = sg.Tensor([[2], [4], [12]])
>>> sg.scaled_dot_product_attention(q, k, v).to_list()
[[6.0], [6.0], [6.0]]
>>> sg.scaled_dot_product_attention(q, k, v, causal=True).to_list()
[[2.0], [3.0], [6.0]]

```

`MultiHeadAttention` learns separate query, key, and value projections.
Each head attends independently. With `layer = sg.MultiHeadAttention(8, 2)`,
call `layer(x)` for self-attention or
`layer(query, key, value)` for cross-attention. The embedding width must be
divisible by the number of heads. Inputs can be a single sequence
`(time, embed_dim)` or a batch `(batch, time, embed_dim)`.

`TransformerEncoderBlock` applies layer normalization before each of its
two stages, self-attention and a feed-forward network with ReLU. Each stage
adds its output back to its input, so you can stack blocks with `Sequential`.

```pycon
>>> block = sg.TransformerEncoderBlock(8, num_heads=2, ff_dim=16, causal=True)
>>> tokens = sg.Tensor([[0, 1, 2], [2, 1, 0]])
>>> x = sg.Embedding(3, 8)(tokens)
>>> block(x).shape
(2, 3, 8)

```

Both modules accept `dropout` and disable it in evaluation mode. The standalone
function always applies its `dropout_p` argument, which defaults to zero.

#### Train a tiny character model

Run the [character example](examples/char_lm.py) from the repository root.
It trains on `one two one` with learned token and position embeddings, a
two-head causal block, and a three-character context window.

```bash
python -m examples.char_lm
```

```text
Training loss 1.7099 -> 0.1846
'one ' -> 'one two one two'
'two ' -> 'two one two one'
```

Both prompts end in a space. The model uses the preceding characters to
choose a different next letter for each prompt. This demonstrates learning
a repeating pattern on the training data.

### Save weights and resume training

Run the character example in three separate Python processes. The first run
saves after six steps. The second restores the model and Adam, trains for six
more steps, and updates the same file. The third generates text from the saved
weights without training.

```bash
python -m examples.char_lm --steps 6 --save char.json
python -m examples.char_lm --resume char.json --steps 6 --save char.json
python -m examples.char_lm --load char.json
```

For an in-memory snapshot, call `model.state_dict()`. Each parameter and
persistent buffer has a shape and a flat list of values. These are independent
copies in logical order, even for slices. `model.named_parameters()` and
`model.named_buffers()` yield the live tensors under those same names.
BatchNorm saves its running mean, variance, and batch count as buffers.
They stay out of the optimizer. Shared parameters appear once, under their
first name. In custom modules, include any standalone trainable tensors in
`parameters()` alongside the parameters of child modules.

```pycon
>>> import stdgrad as sg
>>> model = sg.Sequential(sg.Linear(2, 3), sg.ReLU(), sg.Linear(3, 1))
>>> weights = model.state_dict()
>>> list(weights)
['0.w', '0.b', '2.w', '2.b']
>>> weights['0.w']['shape']
[2, 3]
>>> model.load_state_dict(weights)

```

For a file you can use across sessions, call `save_checkpoint` after advancing
the optimizer and any scheduler. Pass `loader=` to save the next batch position
and `scheduler=` to save the next learning rate and schedule. Recreate the same
architecture, optimizer type and parameter order before loading.

```python
import stdgrad as sg

data = sg.TensorDataset(sg.Tensor([[1, 2], [2, 3], [3, 4]]), sg.Tensor([0, 1, 0]))
batches = sg.DataLoader(data, batch_size=2, shuffle=True, seed=7)
model = sg.Linear(2, 2)
optimizer = sg.AdamW(model.parameters(), lr=0.01)
schedule = sg.StepLR(optimizer, step_size=1, gamma=0.5)
x, y = next(iter(batches))
loss = sg.CrossEntropyLoss()(model(x), y)
loss.backward(retain_graph=False)
optimizer.step()
schedule.step()
sg.save_checkpoint("training.json", model, optimizer, step=1, loader=batches, scheduler=schedule)

restored = sg.Linear(2, 2)
opt = sg.AdamW(restored.parameters())
resumed = sg.StepLR(opt, step_size=1)
remaining = sg.DataLoader(data, batch_size=2, shuffle=True)
completed = sg.load_checkpoint("training.json", restored, opt, loader=remaining, scheduler=resumed)
assert completed == 1 and opt.lr == 0.005
x, y = next(iter(remaining))
assert x.shape == (1, 2)  # The final sample in the saved epoch
```

- For inference, pass just the path and model when loading. Use
  `restored.eval()` and `sg.no_grad()` for prediction. To save just the
  weights, use `sg.save_checkpoint("weights.json", model)`.
- A training checkpoint includes the optimizer settings, buffers, update
  counters, and Python's global random state. This lets dropout
  continue with the same draws. Pass `restore_rng=False` to keep your current
  random state. Optimizers also support `state_dict()` and `load_state_dict()`.
- Pass a scheduler of the saved type attached to the optimizer you pass to
  `load_checkpoint`. This restores its settings and position. Its `last_epoch`
  counts scheduler calls independently of the `step` value returned by
  `load_checkpoint`. Schedulers also support `state_dict()` and `load_state_dict()`.
- `fit` writes version 4 with the epoch history, validation loader and fit settings.
  `load_checkpoint` can read these files directly for inference.
- Saving a scheduler with `save_checkpoint` uses version 3. Earlier files remain readable
  without `scheduler=`. For old Adam snapshots with only a global update
  count, StdGrad initializes each parameter's counter from that count.
- Loader state contains the shuffle seed, epoch, next batch and batching
  settings. Recreate the same dataset, sample order, split and collation
  function. StdGrad checks dataset length and batching options, but the
  checkpoint contains no samples. You can also use `loader.state_dict()`
  and `loader.load_state_dict()` independently.
- Loading validates the requested state before changing live objects. It
  updates parameters in place, clears old gradients, and keeps the current
  training mode. Checkpoints omit the computation graph and model code.

## Key Differences from Micrograd

| Feature | Micrograd | StdGrad |
|---------|-----------|-----------|
| **Tensor Type** | Scalars only | N-dimensional tensors |
| **Broadcasting** | Not supported | Full NumPy-style broadcasting |
| **Slicing** | Not supported | Efficient strided slicing |
| **Matrix Ops** | Manual via loops | Native `@` operator with matmul |
| **Reductions** | Manual via loops | Built-in sum, max, mean |
| **Gradient Control** | All values tracked | Selective via `requires_grad` flag |
| **Contiguity** | N/A (scalar) | Safe reshape with contiguous copies |
| **Optimizers** | Not included | SGD (with momentum), Adam, AdamW |
| **Loss Functions** | Not included | MSE, CrossEntropy (numerically stable) |
| **Gradient Storage** | Implicit | Explicit strided layout |

## How It Works

<details>
<summary>Source map</summary>

```
stdgrad/
├── __init__.py        # Package initialization and exports
├── _convolution.py    # Grouped image filters and gradients
├── _hooks.py          # Forward and backward observers
├── _pooling.py        # Spatial max and average pooling
├── _spatial.py        # Shared window geometry
├── _state.py          # Validation for snapshots and training settings
├── anomaly.py         # Report invalid values and gradients
├── checkpoint.py      # Save and restore training checkpoints
├── clip.py            # In-place gradient clipping by norm or value
├── data.py            # Datasets, subsets, splits and mini-batches
├── diagnostics.py     # Parameter and gradient statistics
├── engine.py          # Core Tensor class with autograd and utilities
├── grad_mode.py       # Gradient recording contexts
├── gradcheck.py       # Check derivatives with finite differences
├── graph.py           # Graphviz DOT export
├── losses.py          # Loss functions
├── lr_scheduler.py    # Warmup, step decay and cosine annealing
├── metrics.py         # Classification scores over one or many batches
├── nn.py              # Neural network modules
├── optim.py           # Optimizers (SGD, Adam, AdamW)
├── plot.py            # Training history as standalone SVG
├── randomness.py      # Global and temporary random seeds
└── training.py        # Train, evaluate, record history and resume a run
examples/
├── autograd_graph.py  # Visualize the gradient of a shared bias
├── basic_usage.py     # Basic usage examples
├── broadcasting_edge_cases.py # Broadcasting demonstrations
├── char_lm.py         # Train a causal Transformer to predict characters
├── debug_training.py  # Inspect a batch and plot learning curves
├── digits.py          # Recognize handwritten digits with a small CNN
├── iris.py            # Classify flowers using shuffled mini-batches
├── next_token.py      # Learn the cycle of the four seasons
├── notebook_tutorial.ipynb    # Interactive tutorial notebook
└── typed_training.py  # Model summary and progress callback
benchmarks/
└── tensor_ops.py      # Timings and peak memory for tensor operations and training
tests/
└── test_*.py          # Unit, gradient, parity and integration tests
demo.py                # PyTorch comparison script
docs/                  # API reference and release guide
pyproject.toml         # Build metadata and optional dependencies
CHANGELOG.md           # Release notes
README.md              # Installation and worked examples
```

</details>

### 1. Storage and Strides

Tensors store values in a flat array and locate elements using strides.

```python
from stdgrad import Tensor

# 2x3 tensor with standard row-major layout
t = Tensor([[1, 2, 3], [4, 5, 6]])
# storage: [1, 2, 3, 4, 5, 6]
# shape: (2, 3)
# strides: (3, 1)
```

When you supply a shape for dense data, the element counts must match.
For example, `Tensor([1, 2, 3], (2,))` raises `ValueError`. A slice can use a
subset of its parent's storage, including elements in reverse order.

### 2. Broadcasting

Shapes broadcast along matching trailing dimensions or dimensions of size one.

```python
from stdgrad import Tensor

a = Tensor([[1, 2, 3]])           # shape (1, 3)
b = Tensor([[1], [2], [3]])       # shape (3, 1)
c = a + b                          # broadcasts to shape (3, 3)
```

### 3. Backpropagation

The backward pass visits operations in reverse topological order. Gradients flow to tensors with `requires_grad=True`.

```python
from stdgrad import Tensor

a = Tensor([[1.0, 2.0]])
a.requires_grad = True  # Opt in to gradient tracking
b = Tensor([[3.0, 4.0]])
b.requires_grad = True

# Build computation graph
c = a + b
d = c * a
loss = d.sum()

# Backpropagate
loss.backward()  # Computes gradients for a, b, c, d
print(a.grad)    # Gradient of loss w.r.t. a
```

Both `Tensor.min()` and `Tensor.max()` divide the incoming gradient equally
among tied values within each reduction group. For example, the gradient
of `max([4, 4, 1])` is `[0.5, 0.5, 0.0]`.

### 4. Gradient Unbroadcasting

Adding a row of shape `(1, 2)` to a column of shape `(3, 1)` uses each
row element three times and each column element twice. The backward pass
sums those contributions into each input's original shape.

```pycon
>>> from stdgrad import Tensor
>>> a = Tensor([[1, 2]], requires_grad=True)
>>> b = Tensor([[1], [2], [3]], requires_grad=True)
>>> c = a + b
>>> c.shape
(3, 2)
>>> c.sum().backward()
>>> a.grad.to_list()
[[3.0, 3.0]]
>>> b.grad.to_list()
[[2.0], [2.0], [2.0]]

```

### 5. Control gradient recording

Use `no_grad()` for inference. New results have no history, and the original
parameters are still ready for training when the block ends.

```pycon
>>> from stdgrad import Tensor, is_grad_enabled, no_grad
>>> x = Tensor(3.0, requires_grad=True)
>>> with no_grad():
...     prediction = x * x
>>> prediction.item(), prediction.requires_grad
(9.0, False)
>>> is_grad_enabled(), x.requires_grad
(True, True)

```

You can also decorate a function with `@no_grad()`. Nested blocks restore
the previous mode, even on exceptions. A tensor explicitly created with
`requires_grad=True` keeps that setting.

Use `detach()` to stop gradients on just one path. In this example only
the first factor contributes a derivative, so the gradient is 3.

```pycon
>>> x = Tensor(3.0, requires_grad=True)
>>> loss = x * x.detach()
>>> loss.backward()
>>> x.grad.item()
3.0

```

A detached tensor shares storage, shape, strides, and offset with the original.
Use `Tensor(x)` for an independent copy. Avoid editing shared data between
forward and backward passes. StdGrad checks writes through `storage[i]`
for saved values, but direct edits to the raw `storage.data` list bypass the check.

### 6. Inspect and release the graph

In the [graph example](examples/autograd_graph.py), `shifted = x + bias`
feeds both inputs of a multiplication. The numbered arrows show those
two uses. The scalar bias receives the sum of the two elementwise
gradients, `3 + 5 = 8`.

![The bias gradient is 8 and the two input gradients are 3 and 5.](examples/autograd_graph.svg)

Import `to_dot` from `stdgrad` and call `to_dot(loss, names={x: "x", loss: "loss"})`
to get Graphviz DOT text. Call it after `backward()` to see gradients for tensors with up to four
elements. In 0.3.0, [`show_stats=True` and `max_nodes=20`](docs/tensors.md#to_dot)
add statistics for larger tensors and limit the graph to the 20 nodes
nearest the loss. You can generate the text with Python alone. To render an SVG,
install [Graphviz](https://graphviz.org/download/) and run the example
from the repository root.

```bash
python -m examples.autograd_graph | dot -Tsvg -o graph.svg
```

By default, `backward()` keeps the graph so you can inspect it or run it
again. Repeated calls accumulate gradients on leaves and recompute
intermediate gradients. Gradient calculations themselves record no history.

Use `loss.backward(retain_graph=False)` on the final pass to release saved
inputs and backward rules. If two losses share an intermediate, keep the
graph until both have used it. A later backward pass through a released
operation raises `RuntimeError` and requires a fresh forward pass.

## Performance and benchmarks

StdGrad uses pure Python. Contiguous operations read flat storage directly.
Broadcasting uses a zero stride along repeated dimensions, so adding a row
of biases to a batch needs no expanded copy. Matrix multiplication reuses a
single row across the columns of the right operand and accumulates each dot
product from left to right.

Run the [benchmark](benchmarks/tensor_ops.py) from the repository root.
The first command times individual operations. The second also trains the
Iris classifier and the character Transformer and measures peak memory.

```bash
python -m benchmarks.tensor_ops
python -m benchmarks.tensor_ops --examples --memory --repeat 7
```

Each case uses fixed inputs, one warmup run, and the median time per call
across the requested samples. The example timings include data and model
setup. `--memory` runs each case once more under `tracemalloc` to measure
peak Python allocations separately from timing. Compare revisions with the
same benchmark, Python version, and machine. Timings vary with system load.

## Testing

Run the core suite from the repository root. The `test` extra installs pytest.

```bash
python -m pip install -e ".[test]"
python -m pytest tests/
```

The [gradient checks](tests/test_gradcheck.py) compare `backward()` with
central differences. They perturb each input element by a small amount
in both directions and estimate the derivative from the change in loss.
This works for smooth functions. At a tie, the [max tests](tests/test_max.py)
check the chosen gradient rule directly.

```bash
python -m pytest tests/test_gradcheck.py -q
```

The optional `dev` extra includes pytest and PyTorch. Install it with
`python -m pip install -e ".[dev]"` for the comparison tests and demo. The [Transformer comparisons](tests/test_transformer_parity.py)
use PyTorch 2.0 or later to check attention outputs, input gradients, and
every parameter gradient in a causal encoder block. The [image layer
comparisons](tests/test_vision_parity.py) cover grouped convolution, pooling,
flattening, BatchNorm statistics, and gradients. The [optimization
comparisons](tests/test_optimization_parity.py) check Adam and AdamW updates,
clipped gradients, and learning rates through warmup and decay.

The [resume tests](tests/test_fit_resume.py) compare an uninterrupted run
with a restart using dropout, shuffled loaders, a scheduler and early stopping.

### Type checking and documentation

The package includes a `py.typed` marker so editors and type checkers can
use the public annotations directly. To check the library and work on
the [documentation](docs/index.md) locally, run these commands in the checkout.

```bash
python -m pip install -e ".[typing,docs]"
python -m mypy --python-version 3.10 --check-untyped-defs stdgrad examples
python -m mkdocs build --strict
python -m mkdocs serve
```

Open the address printed by MkDocs. Pull requests build the site and
check internal links. The [Documentation workflow](https://github.com/hyunussarioglu/stdgrad/blob/main/.github/workflows/docs.yml)
deploys to GitHub Pages from `main`.

## Compare StdGrad with PyTorch

Run the same two-layer network in StdGrad and PyTorch after copying
the initial weights and biases. The script reports both losses and their
absolute difference at each step. Small differences are expected from
floating-point arithmetic.

```bash
python demo.py
```

## Examples

Run these commands from the checkout root. Example scripts and data are
included in the source archive. The wheel installs just the library.

| Command | What to try |
| --- | --- |
| `python -m examples.typed_training` | Inspect a linear model and report selected epochs. |
| `python -m examples.debug_training` | Check gradients, inspect a batch and save a loss chart. |
| `python -m examples.basic_usage` | Compare model predictions before and after training. |
| `python -m examples.autograd_graph` | Print the DOT graph for a shared bias. |
| `python -m examples.broadcasting_edge_cases` | Inspect broadcasting rules and shape errors. |
| `python -m examples.char_lm` | Generate characters with a causal Transformer. |
| `python -m examples.digits` | Classify 8×8 digits from unseen writers. |
| `python -m examples.iris` | Track held-out accuracy on shuffled mini-batches. |
| `python -m examples.next_token` | Predict the next season from the current one. |

See [Testing](#testing) for PyTorch comparisons and [the release guide](docs/releasing.md)
for building and checking both distribution formats.

## References

- **Micrograd**: [github.com/karpathy/micrograd](https://github.com/karpathy/micrograd)
  - Andrej Karpathy's minimal autograd engine for educational purposes
  
- **PyTorch Internals**: [blog.ezyang.com/2019/05/pytorch-internals/](http://blog.ezyang.com/2019/05/pytorch-internals/)
  - Edward Z. Yang's comprehensive guide to PyTorch's tensor implementation and autograd design
  
- **NumPy Broadcasting**: [numpy.org/doc/stable/user/basics.broadcasting.html](https://numpy.org/doc/stable/user/basics.broadcasting.html)
  - Official NumPy documentation on broadcasting semantics

## Educational Resources

### Understanding the Code

1. **Start with `engine.py`**: Learn about strides, broadcasting, and the Tensor class
2. **Study the backward passes**: Each operation has a `_backward` function showing the gradient computation
3. **Explore `nn.py`**: See how neural network modules compose tensors
4. **Examine `optim.py`**: Learn how gradient updates work
5. **Review `losses.py`**: Understand loss functions and numerical stability

### Building Intuition

- **Strides**: Think of them as "steps" to move between adjacent elements along each dimension
- **Broadcasting**: Prepend dimensions of size 1 to smaller shapes, then expand to match
- **Backward Pass**: Every forward operation has a corresponding gradient rule (chain rule)
- **Topological Sort**: Ensures gradients flow in the correct order during backpropagation

## License

StdGrad code is available under the MIT License. The [Iris dataset](examples/data/README.md)
and [handwritten digit subsets](examples/data/digits.md) are distributed under CC BY 4.0.
