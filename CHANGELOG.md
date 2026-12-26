# Changelog

This file tracks user-visible changes. See the [release guide](docs/releasing.md)
for versioning and the steps to build and verify a distribution.

## 0.3.0 (unreleased)

Follow the [debugging guide](docs/debugging.md) or run
[`python -m examples.debug_training`](examples/debug_training.py) to inspect
one batch and compare learning curves.

### Added

- `gradcheck` compares individual output derivatives with central differences.
- `detect_anomaly` reports invalid operation results and gradients, including
  the forward call site when available.
- `tensor_stats`, `parameter_stats` and `gradient_stats` return `TensorStats`
  snapshots. `check_gradients` flags vanishing and exploding gradients and
  distinguishes missing, frozen, empty, zero and nonfinite cases.
- Removable forward and backward hooks on `Module` observe individual calls,
  including repeated uses of a shared layer.
- `plot_history` exports training and validation metrics as standalone SVG.
  `to_dot` can show statistics, highlight nonfinite entries and limit graph size.

### Compatibility

All diagnostics are opt-in. The Python minimum remains 3.10, with no new
runtime dependencies. Existing 0.1.0 and 0.2.0 checkpoints load unchanged.

## 0.2.0 (2026-12-26)

StdGrad 0.2.0 makes it easier to inspect a model, repeat an experiment
and track training progress. Try the [interactive gradient example](https://hyunussarioglu.github.io/stdgrad/#follow-a-gradient)
or run [the training example](examples/typed_training.py) to see all three features together.

### Added

- Public type annotations and a `py.typed` marker in the installed library.
- [`model.summary()`](docs/modules.md#inspect-a-model) shows layer settings,
  parameter shapes, total and trainable parameter counts, and persistent
  buffers without running a forward pass.
- [`fit(..., on_epoch_end=...)`](docs/training.md#report-progress) passes a
  copy of each new epoch's metrics to a callback after checkpointing.
  Resuming a run skips epochs already in the checkpoint.
- [`manual_seed` and `seeded`](docs/reproducibility.md) for reproducible
  initialization and dropout.
- [Searchable documentation](https://hyunussarioglu.github.io/stdgrad/)
  with a five-minute training example and a guide to the public API.

### Changed

- Tensor previews now limit the number of values shown. Printing a model
  displays its layer hierarchy. Shape, gradient, data and training errors
  give more context about the inputs and how to fix them.
- Tensor reductions, tensor softmax and `Softmax` accept both `axis=` and
  `dim=`. Existing positional arguments and defaults still work.
- Tensor inputs accept numeric sequences such as `range` alongside lists and tuples.

### Upgrading from 0.1.0

- Existing checkpoints need no conversion. Python 3.10 or later is still
  required, with no third-party runtime dependencies.
- Pass integer feature counts to `Linear`. Boolean values now raise
  `ValueError`. `Sequential` checks that each layer is callable when you
  construct it. If your layers are in a list, use `sg.Sequential(*layers)`.

## 0.1.0 (2026-12-20)

[PyPI](https://pypi.org/project/stdgrad/0.1.0/) · [GitHub Release](https://github.com/hyunussarioglu/stdgrad/releases/tag/v0.1.0)

StdGrad's first release brings tensor operations, reverse-mode automatic
differentiation and neural network training together in pure Python.
It runs on the CPU with Python 3.10 or later and has no required
third-party runtime dependencies.

Start with the [tutorial](examples/notebook_tutorial.ipynb) to train a
classifier and resume it from a checkpoint, or follow a single gradient
update in the [API reference](docs/api.md#follow-one-update).

### Added

- N-dimensional tensors, strided views, broadcasting, batched matrix
  multiplication, reductions and reverse-mode automatic differentiation.
- Gradient recording controls, graph inspection with Graphviz DOT, and
  optional graph release after backpropagation.
- Dense, convolutional and pooling layers, embeddings, normalization, dropout,
  multi-head attention and Transformer encoder blocks.
- SGD, Adam, AdamW, gradient clipping, warmup, step decay and cosine scheduling.
- Data loaders with reproducible shuffling, validation metrics, training
  history, early stopping and resumable JSON checkpoints.
- Offline examples for [flowers](examples/iris.py), [digits](examples/digits.py)
  and [character prediction](examples/char_lm.py).

### Packaging and compatibility

- The distribution and Python package are both named `stdgrad`. If you used
  an earlier checkout, reinstall in a fresh virtual environment and update
  imports to `import stdgrad as sg` or `from stdgrad import Tensor`.
  Existing JSON checkpoints need no conversion.
- Package metadata lives in `pyproject.toml`. The wheel includes the Python
  library. The source archive also includes the tutorial, examples, datasets,
  tests and API reference.
- `load_checkpoint` reads checkpoint formats 1 through 4. Use `fit` with
  `resume_from` for a version 4 training run with history and early stopping.
