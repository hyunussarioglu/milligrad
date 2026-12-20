"""Supervised training and evaluation with sample-weighted epoch summaries."""

import math
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, cast

from stdgrad._state import finite_number, nonnegative, require_keys
from stdgrad.checkpoint import (
    _FIT_VERSION, _checkpoint_data, _read_checkpoint, _restore_checkpoint, _write_checkpoint,
)
from stdgrad.clip import clip_grad_norm_
from stdgrad.data import DataLoader
from stdgrad.engine import Tensor
from stdgrad.grad_mode import is_grad_enabled, no_grad
from stdgrad.losses import CrossEntropyLoss
from stdgrad.lr_scheduler import LRScheduler
from stdgrad.metrics import ClassificationMetrics
from stdgrad.nn import Module
from stdgrad.optim import Optimizer, _parameters_with_grad


_Batch = tuple[Tensor, ...] | list[Tensor]
_Criterion = Callable[[Tensor, Tensor], Tensor]
_Interval = Literal["batch", "epoch"]
_Record = dict[str, int | float]


def _classification(criterion, classification):
    if not callable(criterion):
        raise TypeError("criterion must be callable")
    if classification is None:
        return isinstance(criterion, CrossEntropyLoss)
    if not isinstance(classification, bool):
        raise TypeError("classification must be a boolean or None")
    return classification


def _check_training(model, optimizer, scheduler, scheduler_interval, max_grad_norm):
    if not is_grad_enabled():
        raise RuntimeError("Training requires gradients. Leave the no_grad context first.")
    parameters = {id(p) for p in model.parameters()}
    if not optimizer.params or any(id(p) not in parameters for p in optimizer.params):
        raise ValueError("The optimizer must own parameters of this model")
    if scheduler is not None and scheduler.optimizer is not optimizer:
        raise ValueError("Pass the optimizer associated with the scheduler")
    if scheduler_interval not in ("batch", "epoch"):
        raise ValueError("scheduler_interval must be 'batch' or 'epoch'")
    if max_grad_norm is not None:
        nonnegative(max_grad_norm, "max_grad_norm")


def _run_epoch(model, loader, criterion, classification, *, optimizer=None, scheduler=None,
               scheduler_interval="batch", max_grad_norm=None):
    metrics = ClassificationMetrics() if classification else None
    samples = 0
    losses = []
    for batch in loader:
        if not isinstance(batch, (tuple, list)) or len(batch) < 2:
            raise ValueError("Expected a batch of (*inputs, targets)")
        *inputs, targets = batch
        if not isinstance(targets, Tensor) or not targets.size:
            raise ValueError("Expected a nonempty target tensor")
        count = targets.shape[0] if targets.ndim else 1
        if optimizer is not None:
            optimizer.zero_grad()
        predictions = model(*inputs)
        loss = criterion(predictions, targets)
        if not isinstance(loss, Tensor) or loss.size != 1:
            got = f"shape {loss.shape}" if isinstance(loss, Tensor) else type(loss).__name__
            raise ValueError(f"Expected a scalar tensor containing the mean batch loss, got {got}. "
                             "Use .mean() to reduce per-example losses.")
        value = finite_number(loss.item(), "loss")
        if metrics is not None:
            metrics.update(predictions, targets)

        if optimizer is not None:
            if not loss.requires_grad:
                raise RuntimeError("Training loss does not require gradients")
            loss.backward(retain_graph=False)
            active = _parameters_with_grad(optimizer.params)
            if not active:
                raise RuntimeError("Training loss is disconnected from the optimizer parameters")
            if max_grad_norm is not None:
                clip_grad_norm_(active, max_grad_norm)
            elif any(not all(map(math.isfinite, p.grad._values())) for p in active if p.grad is not None):
                raise RuntimeError("Gradient is non-finite")
            optimizer.step()
            if scheduler is not None and scheduler_interval == "batch":
                scheduler.step()

        losses.append((value, count))
        samples += count

    if not losses:
        raise ValueError("Expected at least one batch")
    # Weight the short final batch correctly. Accurate summation keeps a
    # reorder of the same batch losses from breaking a tie in early stopping.
    mean_loss = math.fsum(value * (count / samples) for value, count in losses)
    if scheduler is not None and scheduler_interval == "epoch":
        scheduler.step()
    result = {"loss": mean_loss, "samples": samples, "batches": len(losses)}
    if metrics is not None:
        result.update(metrics.compute())
    return result


def train_epoch(model: Module, loader: Iterable[_Batch], optimizer: Optimizer, criterion: _Criterion,
                *, scheduler: LRScheduler | None = None, scheduler_interval: _Interval = "batch",
                max_grad_norm: float | None = None, classification: bool | None = None) -> _Record:
    """Train for one epoch and summarize predictions made before each update.

    Batches contain (*inputs, targets). The criterion should return a scalar
    mean over the batch. Set max_grad_norm to clip gradients before each
    update. A scheduler advances after each batch or after the epoch.
    CrossEntropyLoss enables classification metrics by default.
    """
    _check_training(model, optimizer, scheduler, scheduler_interval, max_grad_norm)
    classification = _classification(criterion, classification)
    model.train()
    return _run_epoch(model, loader, criterion, classification, optimizer=optimizer,
                      scheduler=scheduler, scheduler_interval=scheduler_interval,
                      max_grad_norm=max_grad_norm)


@no_grad()
def evaluate(model: Module, loader: Iterable[_Batch], criterion: _Criterion,
             *, classification: bool | None = None) -> _Record:
    """Score one epoch without recording gradients, then restore every module's mode.

    Return mean loss, sample and batch counts, and for classification, accuracy
    and macro precision, recall and F1 computed over the whole epoch.
    """
    classification = _classification(criterion, classification)
    modes = {}
    pending = [model]
    while pending:
        layer = pending.pop()
        if id(layer) not in modes:
            modes[id(layer)] = layer, layer.training
            pending.extend(layer.children())
    try:
        model.eval()
        return _run_epoch(model, loader, criterion, classification)
    finally:
        for layer, training in modes.values():
            layer.training = training


class History:
    """Per-epoch numbers from fit(), including any epochs restored from disk.

    Epochs are numbered from one. The best epoch has the lowest validation
    loss, with ties going to the earlier epoch. Both best fields are None
    when fitting without validation.
    """

    def __init__(self) -> None:
        self.epochs: list[_Record] = []
        self.best_epoch: int | None = None
        self.best_loss: float | None = None
        self.stopped_early: bool = False
        self._reference: float | None = None
        self._wait = 0

    @property
    def step(self) -> int:
        """Total number of optimizer updates across completed epochs."""
        return cast(int, self.epochs[-1]["step"]) if self.epochs else 0

    def _append(self, row, patience, min_delta):
        self.epochs.append(row)
        if "val_loss" not in row:
            return
        loss = row["val_loss"]
        if self.best_loss is None or loss < self.best_loss:
            self.best_loss, self.best_epoch = loss, row["epoch"]
        # Small improvements still deserve a checkpoint. Only a large enough
        # cumulative improvement resets patience.
        if self._reference is None or loss < self._reference - min_delta:
            self._reference, self._wait = loss, 0
        else:
            self._wait += 1
            self.stopped_early = patience is not None and self._wait >= patience


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _read_history(rows, step, settings, validation):
    """Validate records and replay early stopping without a second saved counter."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty fit history")
    metrics = ("accuracy", "precision", "recall", "f1_score") if settings["classification"] else ()
    splits = ("train", "val") if validation else ("train",)
    fields = {"epoch", "step", "lr"}
    for split in splits:
        fields.update(f"{split}_{key}" for key in ("samples", "batches", "loss", *metrics))

    history = History()
    for epoch, row in enumerate(rows, 1):
        require_keys(row, fields, "history record")
        for key in ("epoch", "step"):
            _positive_int(row[key], key)
        nonnegative(row["lr"], "lr")
        for split in splits:
            for key in ("samples", "batches"):
                _positive_int(row[f"{split}_{key}"], key)
            finite_number(row[f"{split}_loss"], "loss")
            for key in metrics:
                if not 0 <= finite_number(row[f"{split}_{key}"], key) <= 1:
                    raise ValueError(f"Invalid history metric {key}")
        next_step = history.step + row["train_batches"]
        if history.stopped_early or row["epoch"] != epoch or row["step"] != next_step:
            raise ValueError("Inconsistent epoch or step in fit history")
        history._append(row, settings["patience"], settings["min_delta"])
    if history.step != step:
        raise ValueError("History step does not match the checkpoint")
    return history


def _resume(path, model, optimizer, train_loader, val_loader, scheduler, settings):
    checkpoint = _read_checkpoint(path)
    if checkpoint["version"] != _FIT_VERSION:
        raise ValueError("resume_from requires a checkpoint written by fit()")
    if ("scheduler" in checkpoint) != (scheduler is not None):
        raise ValueError("Scheduler presence must match the fit checkpoint")
    state = checkpoint["fit"]
    require_keys(state, ("settings", "epochs", "validation"), "fit state")
    require_keys(state["settings"], settings, "fit settings")
    for key, value in settings.items():
        saved = state["settings"][key]
        if type(saved) is not type(value) or saved != value:
            raise ValueError(f"Fit setting {key} does not match the checkpoint")
    if (val_loader is None) != (state["validation"] is None):
        raise ValueError("Validation loader presence must match the fit checkpoint")
    for cursor in (checkpoint["loader"], state["validation"]):
        if isinstance(cursor, dict) and cursor.get("next_batch") != 0:
            raise ValueError("Fit checkpoints must start at an epoch boundary")
    history = _read_history(state["epochs"], checkpoint["step"], settings, val_loader is not None)
    # Stage the validation cursor before the common checkpoint loader commits
    # the model, optimizer, train loader, scheduler and Python random state.
    if val_loader is not None:
        apply_validation = val_loader._prepare_state(state["validation"])
    _restore_checkpoint(checkpoint, model, optimizer, train_loader, scheduler, restore_rng=True)
    if val_loader is not None:
        apply_validation()
    return history


def _check_loaders(train_loader, val_loader, resuming):
    if train_loader is val_loader:
        raise ValueError("Use separate training and validation loaders")
    loaders = (train_loader,) if val_loader is None else (train_loader, val_loader)
    for loader in loaders:
        if not isinstance(loader, DataLoader):
            raise TypeError("fit requires DataLoader instances")
        if not len(loader):
            raise ValueError("Each loader must contain at least one batch")
        if not resuming and loader.state_dict()["next_batch"]:
            raise ValueError("Start fit at an epoch boundary or finish the current epoch first")


def _report(row: _Record) -> None:
    parts = [f"Epoch {row['epoch']}", f"step {row['step']}", f"lr {row['lr']:.4g}"]
    for key in ("train_loss", "train_accuracy", "val_loss", "val_accuracy"):
        if key in row:
            value = format(row[key], ".1%" if key.endswith("accuracy") else ".4f")
            parts.append(f"{key} {value}")
    print("  ".join(parts))


def fit(model: Module, train_loader: DataLoader[Any, Any], optimizer: Optimizer,
        criterion: _Criterion, epochs: int, *, val_loader: DataLoader[Any, Any] | None = None,
        scheduler: LRScheduler | None = None,
        scheduler_interval: _Interval = "batch", max_grad_norm: float | None = None,
        classification: bool | None = None, patience: int | None = None, min_delta: float = 0.0,
        best_path: str | Path | None = None, checkpoint_path: str | Path | None = None,
        resume_from: str | Path | None = None, verbose: bool = False,
        on_epoch_end: Callable[[_Record], None] | None = None) -> History:
    """Run up to `epochs` additional epochs and return the complete history.

    Use separate DataLoaders for training and validation. Stop after `patience`
    epochs without a validation loss decrease greater than `min_delta` since
    the last reset. Save every new lowest loss to best_path and the latest
    completed epoch to checkpoint_path. The model keeps its latest weights.

    To resume, pass either file to resume_from with the same model, data,
    criterion, optimizer and scheduler types, and fit settings. With verbose
    enabled, print a summary after each epoch. Call on_epoch_end with a copy
    of each newly completed history row after saving any checkpoints.
    """
    _positive_int(epochs, "epochs")
    if not isinstance(verbose, bool):
        raise TypeError("verbose must be a boolean")
    if on_epoch_end is not None and not callable(on_epoch_end):
        raise TypeError("on_epoch_end must be None or a callable accepting one history row")
    if patience is not None:
        _positive_int(patience, "patience")
    min_delta = nonnegative(min_delta, "min_delta")
    if val_loader is None and (patience is not None or best_path is not None):
        raise ValueError("Early stopping and best_path require a validation loader")
    if best_path is not None and checkpoint_path is not None:
        if Path(best_path).resolve() == Path(checkpoint_path).resolve():
            raise ValueError("best_path and checkpoint_path must be different files")
    _check_loaders(train_loader, val_loader, resume_from is not None)
    classification = _classification(criterion, classification)
    if max_grad_norm is not None:
        max_grad_norm = nonnegative(max_grad_norm, "max_grad_norm")
    settings = {
        "scheduler_interval": scheduler_interval, "classification": classification,
        "max_grad_norm": max_grad_norm, "patience": patience, "min_delta": min_delta,
    }
    history = History()
    if resume_from is not None:
        _check_training(model, optimizer, scheduler, scheduler_interval, max_grad_norm)
        history = _resume(resume_from, model, optimizer, train_loader, val_loader, scheduler, settings)

    for _ in range(epochs):
        if history.stopped_early:
            break
        row: _Record = {"epoch": len(history.epochs) + 1, "lr": optimizer.lr}
        train = train_epoch(model, train_loader, optimizer, criterion, scheduler=scheduler,
                            scheduler_interval=scheduler_interval, max_grad_norm=max_grad_norm,
                            classification=classification)
        row["step"] = history.step + train["batches"]
        row.update({f"train_{key}": value for key, value in train.items()})
        if val_loader is not None:
            val = evaluate(model, val_loader, criterion, classification=classification)
            row.update({f"val_{key}": value for key, value in val.items()})
        history._append(row, patience, min_delta)

        save_best = best_path is not None and history.best_epoch == row["epoch"]
        if save_best or checkpoint_path is not None:
            state = {"epochs": history.epochs, "settings": settings,
                     "validation": val_loader.state_dict() if val_loader is not None else None}
            snapshot = _checkpoint_data(model, optimizer, history.step, train_loader, scheduler,
                                        fit_state=state)
            if save_best:
                _write_checkpoint(best_path, snapshot)
            if checkpoint_path is not None:
                _write_checkpoint(checkpoint_path, snapshot)
        if verbose:
            _report(row)
            if history.stopped_early:
                print(f"Early stopping at epoch {row['epoch']}. Best epoch {history.best_epoch}.")
        if on_epoch_end is not None:
            on_epoch_end(row.copy())
    return history
