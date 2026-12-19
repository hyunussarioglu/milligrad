"""Decoupled weight decay, skipped gradients, and optimizer snapshots."""

import json
import math

import pytest

from milligrad import Adam, AdamW, SGD, Tensor


@pytest.mark.parametrize("kind", [SGD, Adam, AdamW])
def test_invalid_gradient_does_not_partially_update_parameters_or_state(kind):
    a, b = Tensor(2), Tensor(1)
    opt = kind([a, b])
    a.grad, b.grad = Tensor(3), Tensor([1, 2])
    before = opt.state_dict()
    with pytest.raises(ValueError, match="gradient shape"):
        opt.step()
    assert opt.state_dict() == before
    assert a.storage.version == b.storage.version == 0


@pytest.mark.parametrize("kind", [Adam, AdamW])
def test_large_finite_gradient_keeps_representable_second_moment(kind):
    p = Tensor(1)
    p.grad = Tensor(1e155)
    opt = kind([p], lr=0.1)
    opt.step()
    assert opt.state_dict()["v"][0]["data"][0] == pytest.approx(1e307)
    assert p.item() == pytest.approx(0.9 - 0.1 * getattr(opt, "weight_decay", 0))


def test_adamw_decays_once_outside_moments_and_honors_views():
    base = Tensor([9, 4, 8, -2])
    p = base[3:0:-2]
    p.grad = Tensor([0, 7, 3])[::2]
    opt = AdamW([p, p], lr=0.1, weight_decay=0.2, betas=(0.5, 0.75), eps=1)
    opt.step()

    # The zero gradient still decays its weight. Neither moment includes decay.
    assert base.to_list() == pytest.approx([9, 4 * 0.98 - 0.1 * 3 / 4, 8, -2 * 0.98])
    assert opt.m[id(p)].to_list() == [0, 1.5]
    assert opt.v[id(p)].to_list() == [0, 2.25]
    assert opt.state_dict()["steps"] == [1]


@pytest.mark.parametrize("kind, options", [(Adam, {}), (AdamW, {"weight_decay": 0.2})])
def test_skipped_gradient_matches_independent_run_and_survives_resume(kind, options):
    settings = dict(lr=0.03, betas=(0.5, 0.8), eps=0.02, **options)
    a, b = Tensor(1), Tensor(2)
    opt = kind([a, b], **settings)
    b.grad = Tensor(4)
    opt.step()
    value = b.item()
    b.grad, a.grad = None, Tensor(-2)
    opt.step()
    assert b.item() == value
    decay = 1 - 0.03 * options.get("weight_decay", 0)
    assert a.item() == pytest.approx(decay + 0.03 * 2 / 2.02)

    opt.step()
    state = json.loads(json.dumps(opt.state_dict(), allow_nan=False))
    assert state["steps"] == [2, 1] and state["t"] == 3
    new_a, new_b = Tensor(a), Tensor(b)
    resumed = kind([new_a, new_b])
    resumed.load_state_dict(state)
    assert resumed.state_dict() == state
    state["steps"][1] = 0
    new_b.grad = Tensor(-3)
    resumed.step()

    independent = Tensor(2)
    ref = kind([independent], **settings)
    for g in (4, -3):
        independent.grad = Tensor(g)
        ref.step()
    assert new_a.item() == a.item()
    assert new_b.item() == independent.item()
    assert resumed.state_dict()["steps"] == [2, 2]


def test_legacy_dense_adam_snapshot_restores_counts_from_t():
    x = Tensor(2)
    opt = Adam([x], lr=0.1, betas=(0.5, 0.75), eps=1)
    x.grad = Tensor(3)
    opt.step()
    state = {
        "type": "Adam", "lr": 0.1, "betas": [0.5, 0.75], "eps": 1, "t": 1,
        "m": [{"shape": [], "data": [1.5]}], "v": [{"shape": [], "data": [2.25]}],
    }
    assert opt.state_dict() == state
    y = Tensor(x)
    restored = Adam([y])
    restored.load_state_dict(state)
    x.grad = y.grad = Tensor(-1)
    opt.step()
    restored.step()
    assert y.item() == x.item()
    assert restored.state_dict() == opt.state_dict()


@pytest.mark.parametrize("kwargs", [
    {"lr": -1}, {"betas": (0.4, 1)}, {"eps": 0},
    {"weight_decay": -0.1}, {"weight_decay": math.inf}, {"weight_decay": True},
])
def test_adamw_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        AdamW([Tensor(1)], **kwargs)


@pytest.mark.parametrize("change", [
    {"type": "Adam"}, {"weight_decay": -1}, {"weight_decay": math.nan},
    {"steps": []}, {"steps": [-1]}, {"steps": [True]}, {"steps": [0.5]}, {"steps": [2]},
])
def test_adamw_load_checks_entire_snapshot_before_commit(change):
    p = Tensor(1)
    opt = AdamW([p])
    before = opt.state_dict()
    bad = {**before, "t": 1, "lr": 0.2, **change}
    with pytest.raises(ValueError):
        opt.load_state_dict(bad)
    assert opt.state_dict() == before
