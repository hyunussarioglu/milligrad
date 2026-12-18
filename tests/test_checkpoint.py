"""File format, validation and failure behavior of training checkpoints."""

import json
import os
import random

import pytest

from milligrad import Adam, Linear, Sequential, SGD, Tensor, load_checkpoint, save_checkpoint


def test_weights_only_file_and_shared_layers(tmp_path):
    path = tmp_path / "weights.json"
    shared = Linear(2, 2)
    model = Sequential(shared, shared)
    save_checkpoint(str(path), model)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["version"] == 1
    assert payload["training"] is None
    assert list(payload["model"]) == ["0.w", "0.b"]

    target = Linear(2, 2)
    restored = Sequential(target, target).eval()
    assert load_checkpoint(path, restored) == 0
    x = Tensor([[1, 2]])
    assert restored(x).to_list() == model(x).to_list()
    with pytest.raises(ValueError, match="training state"):
        load_checkpoint(path, restored, Adam(restored.parameters()))


def test_can_resume_without_rewinding_rng(tmp_path):
    path = tmp_path / "resume.json"
    model = Linear(2, 3)
    save_checkpoint(path, model, SGD(model.parameters(), lr=0.3), step=7)
    target = Linear(2, 3)
    opt = SGD(target.parameters())
    before = random.getstate()
    assert load_checkpoint(path, target, opt, restore_rng=False) == 7
    assert random.getstate() == before
    assert opt.lr == 0.3


def test_optimizer_must_belong_to_model_and_keep_parameter_order(tmp_path):
    path = tmp_path / "order.json"
    model = Sequential(Linear(1, 1), Linear(1, 1))
    other = Linear(1, 1)
    with pytest.raises(ValueError, match="outside"):
        save_checkpoint(path, model, Adam(other.parameters()))
    assert not path.exists()
    a, b, c, d = model.parameters()
    save_checkpoint(path, model, Adam([a, c]))
    with pytest.raises(ValueError, match="order"):
        load_checkpoint(path, model, Adam([c, a]))
    with pytest.raises(ValueError, match="order"):
        load_checkpoint(path, model, Adam([b, d]))
    with pytest.raises(ValueError, match="optimizer"):
        load_checkpoint(path, model, SGD([a, c]))


@pytest.mark.parametrize("damage", [
    lambda doc: doc.update(version=2),
    lambda doc: doc.update(version=True),
    lambda doc: doc.update(step=-1),
    lambda doc: doc["model"]["b"].update(shape=[3.0]),
    lambda doc: doc["training"]["optimizer"]["v"][-1].update(data=[-1, 0, 1]),
    lambda doc: doc["training"].update(rng_state=[3, [1], None]),
    lambda doc: doc["training"]["rng_state"].__setitem__(2, "bad Gaussian"),
])
def test_bad_checkpoint_leaves_model_optimizer_gradients_and_rng_untouched(tmp_path, damage):
    path = tmp_path / "invalid.json"
    source = Linear(2, 3)
    save_checkpoint(path, source, Adam(source.parameters()), step=3)
    doc = json.loads(path.read_text(encoding="utf-8"))
    damage(doc)
    path.write_text(json.dumps(doc), encoding="utf-8")

    target = Linear(2, 3)
    opt = Adam(target.parameters(), lr=0.2)
    grad = target.w.grad = Tensor.ones(target.w.shape)
    version = target.w.storage.version
    before = target.state_dict(), opt.state_dict(), random.getstate()
    with pytest.raises(ValueError):
        load_checkpoint(path, target, opt)
    assert (target.state_dict(), opt.state_dict(), random.getstate()) == before
    assert target.w.storage.version == version and target.w.grad is grad


@pytest.mark.parametrize("text, message", [
    ('{"version":', "Expecting value"),
    ('{"version": 1, "version": 1}', "Duplicate checkpoint key"),
    ('[]', "dictionary"),
])
def test_malformed_json_records(tmp_path, text, message):
    path = tmp_path / "malformed.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_checkpoint(path, Linear(1, 1))


@pytest.mark.parametrize("step", [-1, 1.5, True])
def test_invalid_step_does_not_create_a_file(tmp_path, step):
    path = tmp_path / "training.json"
    with pytest.raises(ValueError, match="step"):
        save_checkpoint(path, Linear(1, 1), step=step)
    assert not path.exists()


def test_nonfinite_weight_cannot_replace_valid_checkpoint(tmp_path):
    path = tmp_path / "weights.json"
    model = Linear(1, 1)
    before = model.state_dict()
    save_checkpoint(path, model)
    model.w.storage[0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        save_checkpoint(path, model)
    load_checkpoint(path, model)
    assert model.state_dict() == before


def test_failed_save_preserves_previous_checkpoint_and_cleans_up(tmp_path, monkeypatch):
    path = tmp_path / "latest.json"
    model = Linear(1, 1)
    save_checkpoint(path, model, step=1)
    before = path.read_bytes()

    def fail_replace(src, dst):
        raise OSError("simulated replacement failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated"):
        save_checkpoint(path, model, step=2)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]
