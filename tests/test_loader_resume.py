"""Training checkpoints preserve the next shuffled batch and the next dropout mask."""

import json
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


def make_run(seed, *, batch_size=2, drop_last=False, shuffle=True, size=5):
    x = mg.Tensor([[i, 1] for i in range(size)])
    y = mg.Tensor([i % 2 for i in range(size)])
    loader = mg.DataLoader(mg.TensorDataset(x, y), batch_size=batch_size,
                           shuffle=shuffle, seed=seed, drop_last=drop_last)
    model = mg.Sequential(mg.Linear(2, 3), mg.Dropout(0.4), mg.Linear(3, 2))
    return model, mg.Adam(model.parameters(), lr=0.02), loader


def step(model, optimizer, batch):
    x, y = batch
    optimizer.zero_grad()
    loss = mg.CrossEntropyLoss()(model(x), y)
    loss.backward(retain_graph=False)
    optimizer.step()
    return x.to_list(), y.to_list(), loss.item()


def snapshot(model, optimizer, loader):
    return model.state_dict(), optimizer.state_dict(), loader.state_dict(), random.getstate()


@pytest.mark.parametrize("drop_last", [False, True], ids=["partial-batch", "drop-last"])
@pytest.mark.parametrize("at_end", [False, True], ids=["mid-epoch", "epoch-end"])
def test_resume_shuffled_training_into_next_epoch(tmp_path, drop_last, at_end):
    model, opt, loader = make_run(17, drop_last=drop_last)
    batches = iter(loader)
    completed = len(loader) if at_end else 1
    for _ in range(completed):
        step(model, opt, next(batches))

    # At the boundary, save immediately after the final batch, before StopIteration.
    path = tmp_path / "run.json"
    saved = snapshot(model, opt, loader)
    mg.save_checkpoint(path, model, opt, step=completed, loader=loader)
    assert snapshot(model, opt, loader) == saved

    remaining = [step(model, opt, batch) for batch in batches]
    assert len(remaining) == len(loader) - completed
    next_epoch = [step(model, opt, batch) for batch in loader]
    assert [len(x) for x, _, _ in next_epoch] == ([2, 2] if drop_last else [2, 2, 1])
    expected = snapshot(model, opt, loader)

    fresh, fresh_opt, fresh_loader = make_run(99, drop_last=drop_last)
    assert mg.load_checkpoint(path, fresh, fresh_opt, loader=fresh_loader) == completed
    assert snapshot(fresh, fresh_opt, fresh_loader) == saved
    if not at_end:
        assert [step(fresh, fresh_opt, batch) for batch in fresh_loader] == remaining
    assert [step(fresh, fresh_opt, batch) for batch in fresh_loader] == next_epoch
    assert snapshot(fresh, fresh_opt, fresh_loader) == expected


@pytest.mark.parametrize("change", [
    {"batch_size": 3}, {"drop_last": True}, {"shuffle": False}, {"size": 6},
], ids=["batch-size", "drop-last", "shuffle", "dataset-length"])
def test_incompatible_loader_does_not_partially_restore_training(tmp_path, change):
    model, opt, loader = make_run(17)
    step(model, opt, next(iter(loader)))
    path = tmp_path / "run.json"
    mg.save_checkpoint(path, model, opt, step=1, loader=loader)

    target, target_opt, target_loader = make_run(99, **change)
    param = target.parameters()[0]
    grad = param.grad = mg.Tensor.ones(param.shape)
    version = param.storage.version
    before = snapshot(target, target_opt, target_loader)
    with pytest.raises(ValueError, match="loader"):
        mg.load_checkpoint(path, target, target_opt, loader=target_loader)
    assert snapshot(target, target_opt, target_loader) == before
    assert param.storage.version == version and param.grad is grad


def test_legacy_file_loads_normally_but_cannot_restore_a_missing_cursor(tmp_path):
    model, opt, _ = make_run(9)
    path = tmp_path / "legacy.json"
    mg.save_checkpoint(path, model, opt, step=4)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["version"] == 1 and "loader" not in payload
    target, target_opt, loader = make_run(10)
    before = snapshot(target, target_opt, loader)
    with pytest.raises(ValueError, match="loader"):
        mg.load_checkpoint(path, target, target_opt, loader=loader)
    assert snapshot(target, target_opt, loader) == before
    assert mg.load_checkpoint(path, target, target_opt) == 4
    assert target.state_dict() == model.state_dict()


def test_loader_checkpoint_can_be_used_for_inference_and_unseeded_resume(tmp_path):
    model, opt, loader = make_run(None)
    path = tmp_path / "v2.json"
    next(iter(loader))
    mg.save_checkpoint(path, model, opt, step=1, loader=loader)
    expected = [x.to_list() for x, _ in loader]

    target, _, fresh = make_run(None)
    target.eval()
    rng = random.getstate()
    assert mg.load_checkpoint(path, target) == 1
    assert not target.training and target.state_dict() == model.state_dict()
    mg.load_checkpoint(path, target, loader=fresh)
    assert [x.to_list() for x, _ in fresh] == expected
    assert random.getstate() == rng
