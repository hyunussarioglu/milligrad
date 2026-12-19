"""Resuming fit should reproduce both the training run and its stopping decision."""

import json
import random

import pytest

import milligrad as mg


@pytest.fixture(autouse=True)
def local_random_state():
    original = random.getstate()
    try:
        yield
    finally:
        random.setstate(original)


def make_run(seed):
    random.seed(seed)
    x = mg.Tensor([[i / 10, i % 3] for i in range(12)])
    y = mg.Tensor([i % 2 for i in range(12)])
    train = mg.DataLoader(mg.TensorDataset(x[:7], y[:7]), 3, shuffle=True, seed=seed)
    valid = mg.DataLoader(mg.TensorDataset(x[7:], y[7:]), 2, shuffle=True, seed=seed + 1)
    model = mg.Sequential(mg.Linear(2, 4), mg.Tanh(), mg.Dropout(0.4), mg.Linear(4, 2))
    optimizer = mg.AdamW(model.parameters(), lr=0.03)
    scheduler = mg.StepLR(optimizer, step_size=2, gamma=0.7, warmup_steps=1)
    return dict(model=model, train_loader=train, optimizer=optimizer,
                criterion=mg.CrossEntropyLoss(), val_loader=valid, scheduler=scheduler)


def snapshot(run):
    keys = ("model", "optimizer", "scheduler", "train_loader", "val_loader")
    return [run[key].state_dict() for key in keys], random.getstate()


@pytest.mark.parametrize("interval,patience", [("batch", None), ("epoch", 2)])
def test_fit_resume_matches_uninterrupted_run(tmp_path, interval, patience):
    # Validation improves slightly in epoch two, then gets worse. The best
    # checkpoint advances, even when the improvement doesn't reset patience.
    options = dict(scheduler_interval=interval, max_grad_norm=0.15,
                   patience=patience, min_delta=10.0 if patience else 0.0)
    reference = make_run(1)
    expected = mg.fit(**reference, epochs=4, **options)
    final = snapshot(reference)

    path = tmp_path / "latest.json"
    best = tmp_path / "best.json"
    first = mg.fit(**make_run(1), epochs=2, checkpoint_path=path, best_path=best, **options)
    assert not first.stopped_early and first.best_epoch == 2
    saved_best = best.read_bytes()
    fresh = make_run(99)
    resumed = mg.fit(**fresh, epochs=2, resume_from=path, checkpoint_path=path,
                     best_path=best, **options)

    completed = 3 if patience else 4
    assert len(resumed.epochs) == completed
    assert resumed.epochs == expected.epochs
    assert resumed.step == expected.step == completed * len(fresh["train_loader"])
    assert resumed.best_epoch == expected.best_epoch == 2
    assert resumed.best_loss == expected.best_loss
    assert resumed.stopped_early == expected.stopped_early == bool(patience)
    assert snapshot(fresh) == final
    assert best.read_bytes() == saved_best
    assert json.loads(path.read_text(encoding="utf-8"))["step"] == resumed.step


@pytest.mark.parametrize("damage", [
    "validation", "history", "train-cursor", "validation-cursor", "missing-scheduler", "interval",
    "missing-validation", "invalid-score", "nonfinite-loss",
])
def test_invalid_fit_resume_is_atomic(tmp_path, damage):
    path = tmp_path / "latest.json"
    mg.fit(**make_run(17), epochs=2, checkpoint_path=path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    target = make_run(99)
    options = target.copy()
    if damage == "validation":
        doc["fit"]["validation"]["batch_size"] += 1
    elif damage == "history":
        doc["fit"]["epochs"][-1]["step"] += 1
    elif damage == "train-cursor":
        doc["loader"]["next_batch"] = 1
    elif damage == "validation-cursor":
        doc["fit"]["validation"]["next_batch"] = 1
    elif damage == "missing-scheduler":
        options["scheduler"] = None
    elif damage == "missing-validation":
        options["val_loader"] = None
    elif damage == "invalid-score":
        doc["fit"]["epochs"][0]["val_accuracy"] = 2
    elif damage == "nonfinite-loss":
        doc["fit"]["epochs"][0]["val_loss"] = float("nan")
    else:
        options["scheduler_interval"] = "epoch"
    path.write_text(json.dumps(doc), encoding="utf-8")

    param = target["model"].parameters()[0]
    grad = param.grad = mg.Tensor.ones(param.shape)
    version = param.storage.version
    before = snapshot(target)
    with pytest.raises(ValueError):
        mg.fit(**options, epochs=1, resume_from=path)
    assert snapshot(target) == before
    assert param.storage.version == version and param.grad is grad
