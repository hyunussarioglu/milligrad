"""Check the rate used by each update and the boundaries between phases."""

import json
import math

import pytest

import milligrad as mg


@pytest.mark.parametrize("kind, options, rates", [
    (mg.LinearWarmup, dict(warmup_steps=2, start_factor=0), [0, 0.4, 0.8, 0.8]),
    (mg.StepLR, dict(step_size=2, gamma=0.5, warmup_steps=2, start_factor=0.25),
     [0.2, 0.5, 0.8, 0.8, 0.4, 0.4, 0.2]),
    (mg.CosineAnnealingLR, dict(T_max=2, eta_min=0.2, warmup_steps=1),
     [0.08, 0.8, 0.5, 0.2, 0.5, 0.8]),
])
def test_rates_and_standalone_resume(kind, options, rates):
    p = mg.Tensor(10)
    p.grad = mg.Tensor(1)
    opt = mg.SGD([p], lr=0.8)
    schedule = kind(opt, **options)
    for i, rate in enumerate(rates):
        if i == 1:
            saved = schedule.state_dict()
        assert schedule.last_epoch == i
        assert schedule.get_last_lr() == [opt.lr]
        assert opt.lr == pytest.approx(rate)
        opt.step()
        schedule.step()
        assert p.item() == pytest.approx(10 - sum(rates[:i + 1]))

    fresh = mg.SGD([mg.Tensor(0)])
    restored = kind(fresh, 1)
    restored.load_state_dict(json.loads(json.dumps(saved)))
    for rate in rates[1:]:
        assert fresh.lr == pytest.approx(rate)
        restored.step()
    assert restored.state_dict() == schedule.state_dict()
    assert saved["last_epoch"] == 1


@pytest.mark.parametrize("kind, options", [
    (mg.LinearWarmup, dict(warmup_steps=0)),
    (mg.LinearWarmup, dict(warmup_steps=True)),
    (mg.LinearWarmup, dict(warmup_steps=2, start_factor=1.1)),
    (mg.StepLR, dict(step_size=0)),
    (mg.StepLR, dict(step_size=1, gamma=-0.01)),
    (mg.StepLR, dict(step_size=1, warmup_steps=-1)),
    (mg.StepLR, dict(step_size=1, start_factor=math.nan)),
    (mg.CosineAnnealingLR, dict(T_max=2.5)),
    (mg.CosineAnnealingLR, dict(T_max=0)),
    (mg.CosineAnnealingLR, dict(T_max=3, eta_min=math.inf)),
])
def test_invalid_settings_leave_optimizer_alone(kind, options):
    opt = mg.SGD([mg.Tensor(1)], lr=0.3)
    with pytest.raises(ValueError):
        kind(opt, **options)
    assert opt.lr == 0.3


def test_reject_invalid_base_lr_and_rate_overflow():
    opt = mg.SGD([mg.Tensor(1)], lr=-1)
    with pytest.raises(ValueError, match="base_lr"):
        mg.StepLR(opt, 1)
    opt.lr = 0.1
    schedule = mg.StepLR(opt, 1, gamma=1e300)
    schedule.step()
    before = opt.lr
    with pytest.raises(ValueError, match="overflow"):
        schedule.step()
    assert schedule.last_epoch == 1 and opt.lr == before


@pytest.mark.parametrize("damage", [
    {"last_epoch": -1}, {"last_epoch": True}, {"type": "LinearWarmup"},
    {"base_lr": math.nan}, {"gamma": -1}, {"step_size": 0}, {"unexpected": 0},
])
def test_restore_validates_before_changing_rate_or_schedule(damage):
    opt = mg.Adam([mg.Tensor(1)], lr=0.2)
    schedule = mg.StepLR(opt, 2)
    before = schedule.state_dict()
    with pytest.raises(ValueError):
        schedule.load_state_dict({**before, "base_lr": 0.9, **damage})
    assert schedule.state_dict() == before
    assert opt.lr == 0.2


def test_scheduled_checkpoint_without_loader_and_independent_step_count(tmp_path):
    model = mg.Linear(1, 1)
    opt = mg.SGD(model.parameters(), lr=0.01)
    schedule = mg.CosineAnnealingLR(opt, T_max=4)
    schedule.step()  # One epoch containing 17 optimizer updates.
    path = tmp_path / "scheduled.json"
    mg.save_checkpoint(path, model, opt, step=17, scheduler=schedule)
    restored = mg.Linear(1, 1)
    assert mg.load_checkpoint(path, restored) == 17
    assert restored.state_dict() == model.state_dict()

    # A tiny platform rounding difference accepted on load must also save.
    doc = json.loads(path.read_text(encoding="utf-8"))
    lr = math.nextafter(opt.lr, 1)
    doc["training"]["optimizer"]["lr"] = lr
    path.write_text(json.dumps(doc), encoding="utf-8")
    fresh = mg.SGD(restored.parameters())
    new = mg.CosineAnnealingLR(fresh, T_max=1)
    assert mg.load_checkpoint(path, restored, fresh, scheduler=new) == 17
    assert new.last_epoch == 1 and fresh.lr == lr
    mg.save_checkpoint(path, restored, fresh, step=17, scheduler=new)
    assert json.loads(path.read_text(encoding="utf-8")) == doc


def test_scheduler_requires_matching_optimizer_and_saved_state(tmp_path):
    model = mg.Linear(1, 1)
    opt = mg.Adam(model.parameters())
    schedule = mg.StepLR(opt, 2)
    path = tmp_path / "training.json"
    mg.save_checkpoint(path, model, opt)
    previous = path.read_bytes()
    with pytest.raises(ValueError, match="no scheduler"):
        mg.load_checkpoint(path, model, opt, scheduler=schedule)
    with pytest.raises(ValueError, match="optimizer"):
        mg.save_checkpoint(path, model, scheduler=schedule)
    opt.lr *= 2
    with pytest.raises(ValueError, match="learning rate"):
        mg.save_checkpoint(path, model, opt, scheduler=schedule)
    assert path.read_bytes() == previous
