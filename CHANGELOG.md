# Changelog

This file tracks user-visible changes. See the [release guide](docs/releasing.md)
for versioning and the steps to build and verify a distribution.

## 0.1.0 (2026-12-20)

This date marks preparation of the 0.1.0 candidate for the TestPyPI rehearsal.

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
