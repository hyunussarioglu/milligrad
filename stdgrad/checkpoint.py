"""Versioned JSON checkpoints for inference and resuming training between steps."""

import json
import os
from pathlib import Path
import random
import tempfile
from typing import Any

from stdgrad._state import finite_number, require_keys
from stdgrad.data import DataLoader
from stdgrad.lr_scheduler import LRScheduler
from stdgrad.nn import Module
from stdgrad.optim import Optimizer


_VERSION = 1
_LOADER_VERSION = 2
_SCHEDULER_VERSION = 3
_FIT_VERSION = 4


def _check_step(step: int) -> None:
    if type(step) is not int or step < 0:
        raise ValueError("Checkpoint step must be a nonnegative integer")


def _parameter_names(model: Module, optimizer: Optimizer) -> list[str]:
    """Identify optimizer slots across processes, including same-shaped parameters."""
    names = {id(p): name for name, p in model.named_parameters()}
    try:
        return [names[id(p)] for p in optimizer.params]
    except KeyError:
        raise ValueError("Optimizer contains a parameter outside the model") from None


def _decode_rng(state) -> tuple:
    """Rebuild Python's RNG tuples and validate on a private generator first."""
    if not isinstance(state, list) or len(state) != 3:
        raise ValueError("Invalid random state")
    version, words, gaussian = state
    if (type(version) is not int or version != random.Random.VERSION
            or not isinstance(words, list) or any(type(n) is not int for n in words)):
        raise ValueError("Invalid random state")
    if gaussian is not None:
        gaussian = finite_number(gaussian, "cached random Gaussian")
    decoded = (version, tuple(words), gaussian)
    probe = random.Random(0)
    try:
        probe.setstate(decoded)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Invalid random state") from exc
    if probe.getstate() != decoded:
        raise ValueError("Invalid random state")
    return decoded


def save_checkpoint(path: str | os.PathLike[str], model: Module, optimizer: Optimizer | None = None,
                    *, step: int = 0, loader: DataLoader[Any, Any] | None = None,
                    scheduler: LRScheduler | None = None) -> None:
    """Save parameters and the completed step count, optionally including training state.

    Pass an optimizer to include its buffers, hyperparameters and Python's
    random state. Pass the training loader to resume at its next batch.
    Pass the optimizer's scheduler after advancing it for the next update.
    A failed write leaves any previous checkpoint in place.
    """
    _write_checkpoint(path, _checkpoint_data(model, optimizer, step, loader, scheduler))


def _checkpoint_data(model, optimizer, step, loader, scheduler, *, fit_state=None):
    _check_step(step)
    training = None
    if optimizer is not None:
        training = {
            "parameters": _parameter_names(model, optimizer),
            "optimizer": optimizer.state_dict(),
            "rng_state": random.getstate(),
        }
    checkpoint = {"version": _VERSION, "step": step, "model": model.state_dict(), "training": training}
    # Preserve older file formats when the extra state is unnecessary.
    if loader is not None:
        checkpoint.update(version=_LOADER_VERSION, loader=loader.state_dict())
    if scheduler is not None:
        if scheduler.optimizer is not optimizer:
            raise ValueError("Pass the optimizer associated with the scheduler")
        checkpoint.update(version=_SCHEDULER_VERSION, scheduler=scheduler.state_dict())
        scheduler._check_optimizer_lr(optimizer.lr)
    if fit_state is not None:
        checkpoint.update(version=_FIT_VERSION, fit=fit_state)
    return checkpoint


def _write_checkpoint(path, checkpoint):
    # A temporary file in the same directory lets us replace the target atomically.
    path = Path(path)
    tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with tmp:
            json.dump(checkpoint, tmp, allow_nan=False)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _unique_keys(pairs):
    """Reject ambiguous records instead of silently taking the last value."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate checkpoint key {key!r}")
        result[key] = value
    return result


def load_checkpoint(path: str | os.PathLike[str], model: Module, optimizer: Optimizer | None = None,
                    *, restore_rng: bool | None = None, loader: DataLoader[Any, Any] | None = None,
                    scheduler: LRScheduler | None = None) -> int:
    """Load into an existing model and return the saved step count.

    Pass a matching optimizer to resume training. By default, only resuming
    training restores Python's global random state. The model keeps its
    training/evaluation mode. No gradients or computation graphs are loaded.
    To resume sampling, pass a loader over the same data in the same order.
    To resume scheduling, pass a scheduler of the saved type bound to the optimizer.
    For checkpoints written by fit(), use fit(resume_from=...) to also continue
    the history, validation loader and early stopping.
    """
    if restore_rng is None:
        restore_rng = optimizer is not None
    if not isinstance(restore_rng, bool):
        raise TypeError("restore_rng must be a boolean or None")
    return _restore_checkpoint(_read_checkpoint(path), model, optimizer, loader, scheduler,
                               restore_rng=restore_rng)


def _read_checkpoint(path):
    with open(path, encoding="utf-8") as file:
        checkpoint = json.load(file, object_pairs_hook=_unique_keys)
    keys: tuple[str, ...] = ("version", "step", "model", "training")
    version = checkpoint.get("version") if isinstance(checkpoint, dict) else None
    if version == _FIT_VERSION:
        keys += ("fit", "loader")
        if "scheduler" in checkpoint:
            keys += ("scheduler",)
    elif version == _SCHEDULER_VERSION:
        keys += ("scheduler",)
        if "loader" in checkpoint:
            keys += ("loader",)
    elif version == _LOADER_VERSION:
        keys += ("loader",)
    require_keys(checkpoint, keys, "checkpoint")
    supported = (_VERSION, _LOADER_VERSION, _SCHEDULER_VERSION, _FIT_VERSION)
    if type(version) is not int or version not in supported:
        raise ValueError("Unsupported checkpoint version")
    _check_step(checkpoint["step"])
    return checkpoint


def _restore_checkpoint(checkpoint, model, optimizer, loader, scheduler, *, restore_rng):
    # Stage every requested change before writing to any live tensor or the RNG.
    apply_model = model._prepare_state(checkpoint["model"])
    training = checkpoint["training"]
    if training is not None:
        require_keys(training, ("parameters", "optimizer", "rng_state"), "training state")
    elif optimizer is not None or restore_rng:
        raise ValueError("This checkpoint contains no training state")
    if optimizer is not None:
        if training["parameters"] != _parameter_names(model, optimizer):
            raise ValueError("Optimizer parameter names or order do not match the checkpoint")
        apply_optimizer = optimizer._prepare_state(training["optimizer"])
    if restore_rng:
        rng_state = _decode_rng(training["rng_state"])
    if loader is not None:
        if "loader" not in checkpoint:
            raise ValueError("This checkpoint contains no data loader state")
        apply_loader = loader._prepare_state(checkpoint["loader"])
    if scheduler is not None:
        if scheduler.optimizer is not optimizer:
            raise ValueError("Pass the optimizer associated with the scheduler")
        if "scheduler" not in checkpoint:
            raise ValueError("This checkpoint contains no scheduler state")
        apply_scheduler = scheduler._prepare_state(
            checkpoint["scheduler"], optimizer_lr=training["optimizer"]["lr"]
        )

    apply_model()
    if optimizer is not None:
        apply_optimizer()
    if loader is not None:
        apply_loader()
    if scheduler is not None:
        apply_scheduler()
    if restore_rng:
        random.setstate(rng_state)
    return checkpoint["step"]
