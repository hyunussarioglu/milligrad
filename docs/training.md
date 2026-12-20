# Data, training and evaluation

[API index](api.md)

Use `import milligrad as mg` and run the examples in order. The model learns
to predict whether a number is positive.

## Datasets and loaders

| Call | Result |
| --- | --- |
| `mg.Dataset()` | Base class for custom datasets. Implement `__len__` and integer `__getitem__` to fetch one sample. |
| `mg.TensorDataset(*tensors)` | Align one or more tensors by their common first dimension. Indexing returns a tuple of slices, even with one tensor. |
| `mg.Subset(dataset, indices)` | Store the indices and fetch samples on demand. Order and repetitions are preserved. |
| `mg.random_split(dataset, lengths, *, seed=None)` | Shuffle indices once and return a list of disjoint `Subset` objects. Supply nonnegative integer counts summing to `len(dataset)`. |

```python
mg.DataLoader(dataset, batch_size=1, *, shuffle=False, drop_last=False,
              seed=None, collate_fn=None)
```

A loader fetches up to `batch_size` samples at a time. Use a positive integer.
By default it stacks tensors along a new first axis, turns numbers into a
tensor, and batches matching tuples field by field. Stacking preserves
gradient connections. A custom `collate_fn(samples)` takes a list of samples
and returns the batch.

- `drop_last=True` skips a short final batch. `len(loader)` always counts the
  batches in a **full** epoch.
- `shuffle=True` shuffles indices each epoch. Integer seeds make shuffling and
  splitting reproducible independently of model initialization and dropout.
- Each loader has one cursor. Iterating again continues a partial epoch.
  Yielding the final batch increments `loader.epoch` and resets the cursor.
- `loader.state_dict()` records the seed, epoch, next batch, dataset size and
  batching settings. `loader.load_state_dict(state)` restores the cursor and
  seed after checking size, batch size, shuffle and drop settings. Recreate
  the same samples in the same order and supply the same collation function.

```pycon
>>> import milligrad as mg
>>> train = mg.TensorDataset(mg.Tensor([[-2], [-1], [1], [2]]), mg.Tensor([0, 0, 1, 1]))
>>> valid = mg.TensorDataset(mg.Tensor([[-1.5], [1.5]]), mg.Tensor([0, 1]))
>>> batches = mg.DataLoader(train, batch_size=3)
>>> validation = mg.DataLoader(valid, batch_size=2)
>>> x, y = next(iter(batches))
>>> x.shape, y.shape, len(batches)
((3, 1), (3,), 2)
>>> [labels.to_list() for features, labels in batches]
[[1.0]]
>>> batches.epoch
1

```

## train_epoch and evaluate

```python
mg.train_epoch(model, loader, optimizer, criterion, *, scheduler=None,
               scheduler_interval="batch", max_grad_norm=None, classification=None)
mg.evaluate(model, loader, criterion, *, classification=None)
```

Both functions consume any nonempty iterable of batches. Supply a tuple or
list `(*inputs, targets)` per batch. Milligrad calls `model(*inputs)`, then
`criterion(predictions, targets)`. The criterion must return a finite
single-element tensor containing the batch **mean** loss.

Both return a dictionary with `loss`, `samples` and `batches`. The epoch mean
weights each batch by the first dimension of its target tensor. A scalar
target counts as one sample. With `classification=None`, `CrossEntropyLoss`
also enables `accuracy`, `precision`, `recall` and `f1_score`. These come from
counts across all batches, with macro averaging for the last three. Set
`classification=True` for a custom classification loss or `False` to skip scoring.

- `train_epoch` puts the model in training mode and scores predictions before
  each update. It clears optimizer gradients, backpropagates, releases the
  graph and updates parameters. Training requires enabled gradients and a
  loss connected to at least one parameter in the optimizer.
- Set `max_grad_norm` to a finite nonnegative bound for clipping before each
  update. Bind the [scheduler](optimization.md) to the same optimizer. It
  advances after each update by default or after the entire epoch with
  `scheduler_interval="epoch"`.
- `evaluate` uses evaluation mode with gradient recording disabled. It
  preserves existing gradients and restores each layer's prior mode even
  if the criterion raises an exception.

```pycon
>>> import random
>>> random.seed(42)
>>> model = mg.Linear(1, 2)
>>> optimizer = mg.SGD(model.parameters(), lr=0.5)
>>> loss = mg.CrossEntropyLoss()
>>> stats = mg.train_epoch(model, batches, optimizer, loss)
>>> stats["samples"], stats["batches"]
(4, 2)
>>> mg.evaluate(model, validation, loss)["accuracy"]
1.0

```

## fit and History

```python
mg.fit(model, train_loader, optimizer, criterion, epochs, *, val_loader=None,
       scheduler=None, scheduler_interval="batch", max_grad_norm=None,
       classification=None, patience=None, min_delta=0.0, best_path=None,
       checkpoint_path=None, resume_from=None, verbose=False)
```

Run up to `epochs` additional epochs (a positive integer). Use separate,
nonempty `DataLoader` instances for training and optional validation. Start
a fresh run at epoch boundaries. Scheduling, clipping and classification
work as in `train_epoch`. Set `verbose=True` for a progress line each epoch.

The returned `mg.History` collects plain Python values. `mg.History()` starts
empty.

| Attribute | Meaning |
| --- | --- |
| `epochs` | List of dictionaries with one-based `epoch`, cumulative `step`, starting learning rate `lr` and epoch statistics prefixed with `train_` or `val_`. |
| `step` | Optimizer updates in this run, including restored epochs. |
| `best_loss`, `best_epoch` | Lowest validation loss and the first epoch that reached it. Both are `None` without validation. |
| `stopped_early` | Whether the run exhausted its patience. |

**Early stopping.** With validation, set `patience` to a positive integer.
The first validation loss sets the reference. A decrease **greater than**
`min_delta` since the last reset sets a new reference and resets the wait.
Training stops after `patience` consecutive epochs without such a decrease.
Use a nonnegative `min_delta`.

**Saving and resuming.** `checkpoint_path` saves every completed epoch.
`best_path` requires validation and saves each strictly lower loss, even
when the improvement is too small to reset patience. Use different files.
The live model retains the latest weights. Use `load_checkpoint` to retrieve
the best weights.

Pass either file as `resume_from` to continue the history and stopping
decision. Recreate the model, criterion, data splits, optimizer and optional
scheduler. Match the loader settings, validation and scheduler presence,
scheduler interval, clipping bound, classification mode, patience and
`min_delta`. A stopped run returns its history without training further.

```pycon
>>> from pathlib import Path
>>> from tempfile import TemporaryDirectory
>>> with TemporaryDirectory() as folder:
...     path = Path(folder) / "latest.json"
...     first = mg.fit(model, batches, optimizer, loss, epochs=2,
...                    val_loader=validation, checkpoint_path=path)
...     restored = mg.Linear(1, 2)
...     opt = mg.SGD(restored.parameters())
...     continued = mg.fit(restored, batches, opt, loss, epochs=1,
...                        val_loader=validation, resume_from=path)
>>> first.step, continued.step, continued.epochs[-1]["epoch"]
(4, 6, 3)

```

## Classification metrics

```python
mg.accuracy(predictions, targets)
mg.precision(predictions, targets, *, num_classes=None, average="macro")
mg.recall(predictions, targets, *, num_classes=None, average="macro")
mg.f1_score(predictions, targets, *, num_classes=None, average="macro")
mg.confusion_matrix(predictions, targets, num_classes=None)
```

Pass nonempty tensors with one class per sample. Predictions can be IDs
of shape `(N,)` or finite scores of shape `(N, C)`. Ties go to the first
maximum. Targets contain IDs with shape `(N,)` or `(N, 1)`, or a scalar
for one sample. Use integer IDs from zero through `C - 1`. Score columns
fix `C`. With IDs alone, `C` defaults to the largest observed ID plus one.
Supply a positive `num_classes` to include additional absent classes.

- `accuracy` returns the fraction correct. `confusion_matrix` returns a fresh
  `(C, C)` count tensor with **actual rows** and **predicted columns**.
- Precision divides correct predictions for a class by its predicted count.
  Recall divides by its actual count. F1 takes their harmonic mean. Undefined
  scores count as zero.
- Choose `average="macro"` for equal class weights, `"weighted"` for weights
  proportional to actual class counts or `"micro"` to pool counts first.
  Each returns a float. `average=None` returns a list in class ID order.

`mg.ClassificationMetrics(num_classes=None)` accumulates counts without
retaining input tensors. Call `update(predictions, targets)` for each batch.
After at least one update, `compute(*, average="macro")` returns a dictionary
of all four scores and `confusion_matrix()` returns the counts. Accuracy
always stays scalar. Call `reset()` to clear counts and inferred class range.

```pycon
>>> scores = mg.ClassificationMetrics()
>>> scores.update(mg.Tensor([0, 1]), mg.Tensor([0, 1]))
>>> scores.update(mg.Tensor([1, 1]), mg.Tensor([0, 1]))
>>> scores.compute()["accuracy"], scores.compute(average=None)["recall"]
(0.75, [0.5, 1.0])
>>> scores.confusion_matrix().to_list()
[[1.0, 1.0], [0.0, 2.0]]

```

## Checkpoints

```python
mg.save_checkpoint(path, model, optimizer=None, *, step=0, loader=None, scheduler=None)
mg.load_checkpoint(path, model, optimizer=None, *, restore_rng=None,
                   loader=None, scheduler=None)
```

`save_checkpoint` atomically replaces a JSON file and returns `None`. Pass a
string or path in an existing directory and a nonnegative integer `step`.
`load_checkpoint` validates the requested state before applying it and
returns the saved step. It restores parameters and persistent buffers in
place, clears gradients and preserves the current training mode.

| To restore | Pass when saving and loading |
| --- | --- |
| Weights for inference | A model with matching parameter and buffer names and shapes. Call `eval()` and use `mg.no_grad()` for prediction. |
| Training state | An optimizer of the same type with the same model parameters in the same order. This includes hyperparameters, buffers and Python's global random state. |
| The next batch | A matching `loader`. Save after the update to resume even partway through an epoch. |
| The next rate | A matching `scheduler` bound to the supplied optimizer. Save after advancing the schedule. Its position is independent of `step`. |

By default, loading restores Python's random state only when an optimizer
is supplied. Use `restore_rng=False` to keep the current random state.
`restore_rng=True` explicitly requests the saved random state and requires
a checkpoint saved with an optimizer.

`load_checkpoint` reads ordinary snapshots (versions 1–3) and files from
`fit` (version 4). Only `fit(resume_from=...)` restores the validation loader,
history and early stopping together. Model code and samples stay outside
the checkpoint.
