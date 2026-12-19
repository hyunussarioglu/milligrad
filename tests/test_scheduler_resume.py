"""A scheduled, clipped AdamW run must continue exactly across a checkpoint."""

from itertools import chain
import json
import math
import random

import pytest

import milligrad as mg


@pytest.fixture(autouse=True)
def local_random_state():
    original = random.getstate()
    random.seed(42)
    try:
        yield
    finally:
        random.setstate(original)


def make_run(kind, *, fresh=False):
    x = mg.Tensor([[i, 1] for i in range(7)])
    y = mg.Tensor([[i + 10] for i in range(7)])  # Large residuals trigger clipping.
    loader = mg.DataLoader(mg.TensorDataset(x, y), 2, shuffle=True, seed=99 if fresh else 17)
    model = mg.Sequential(mg.Dropout(0.25), mg.Linear(2, 1))
    opt = mg.AdamW(model.parameters(), lr=0.2 if fresh else 0.03, weight_decay=0.07)
    if fresh:
        scheduler = kind(opt, 1)  # Restore both the phase and the original settings.
    else:
        options = dict(step_size=2, gamma=0.5) if kind is mg.StepLR else dict(T_max=6, eta_min=0.004)
        scheduler = kind(opt, warmup_steps=2, start_factor=0.25, **options)
    return model, opt, scheduler, loader


def train_step(model, opt, scheduler, batch):
    x, y = batch
    opt.zero_grad()
    loss = mg.MSELoss()(model(x), y)
    loss.backward(retain_graph=False)
    mg.clip_grad_norm_(model.parameters(), 0.1)
    grads = [v for p in model.parameters() for v in p.grad.storage.data]
    assert math.hypot(*grads) == pytest.approx(0.1)
    lr = opt.lr
    opt.step()
    scheduler.step()
    return x.to_list(), loss.item(), grads, lr


def snapshot(model, opt, scheduler, loader):
    return (model.state_dict(), opt.state_dict(), scheduler.state_dict(),
            loader.state_dict(), random.getstate())


@pytest.mark.parametrize("kind", [mg.StepLR, mg.CosineAnnealingLR])
@pytest.mark.parametrize("completed", [1, 2], ids=["during-warmup", "warmup-boundary"])
def test_resume_scheduled_training(tmp_path, kind, completed):
    model, opt, scheduler, loader = make_run(kind)
    batches = iter(loader)
    for _ in range(completed):
        train_step(model, opt, scheduler, next(batches))
    path = tmp_path / "training.json"
    saved = snapshot(model, opt, scheduler, loader)
    mg.save_checkpoint(path, model, opt, step=completed, loader=loader, scheduler=scheduler)
    assert snapshot(model, opt, scheduler, loader) == saved

    # Finish the current shuffled epoch and run another with a new permutation.
    expected = [train_step(model, opt, scheduler, batch) for batch in chain(batches, loader)]
    assert len(expected) == 2 * len(loader) - completed
    final = snapshot(model, opt, scheduler, loader)

    fresh, optimizer, schedule, data = make_run(kind, fresh=True)
    step = mg.load_checkpoint(path, fresh, optimizer, loader=data, scheduler=schedule)
    assert step == completed
    assert snapshot(fresh, optimizer, schedule, data) == saved
    assert [train_step(fresh, optimizer, schedule, batch) for batch in chain(data, data)] == expected
    assert snapshot(fresh, optimizer, schedule, data) == final


@pytest.mark.parametrize("damage", ["type", "last_epoch", "lr", "other-optimizer"])
def test_invalid_schedule_cannot_partially_restore_training(tmp_path, damage):
    model, opt, scheduler, loader = make_run(mg.StepLR)
    train_step(model, opt, scheduler, next(iter(loader)))
    path = tmp_path / "training.json"
    mg.save_checkpoint(path, model, opt, step=1, loader=loader, scheduler=scheduler)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["version"] == 3
    target, target_opt, schedule, data = make_run(mg.StepLR, fresh=True)
    if damage == "type":
        doc["scheduler"]["type"] = "UnknownLR"
    elif damage == "last_epoch":
        doc["scheduler"]["last_epoch"] = 2  # Valid step, inconsistent with the saved LR.
    elif damage == "lr":
        doc["training"]["optimizer"]["lr"] = 0.8
    else:
        schedule = mg.StepLR(mg.AdamW(target.parameters(), lr=target_opt.lr), 1)
    path.write_text(json.dumps(doc), encoding="utf-8")

    param = target.parameters()[0]
    grad = param.grad = mg.Tensor.ones(param.shape)
    version = param.storage.version
    before = snapshot(target, target_opt, schedule, data)
    with pytest.raises(ValueError, match="scheduler"):
        mg.load_checkpoint(path, target, target_opt, loader=data, scheduler=schedule)
    assert snapshot(target, target_opt, schedule, data) == before
    assert param.storage.version == version and param.grad is grad
