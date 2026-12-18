"""Resuming a checkpoint must reproduce the next training steps exactly."""

import random

import pytest

from milligrad import (
    Adam, CrossEntropyLoss, Dropout, Embedding, Linear, SGD, Sequential, Tensor,
    load_checkpoint, save_checkpoint,
)


@pytest.fixture(autouse=True)
def local_random_state():
    original = random.getstate()
    random.seed(42)
    try:
        yield
    finally:
        random.setstate(original)


def make_model():
    # Nine Gaussian draws leave a cached sample alongside the dropout RNG state.
    return Sequential(Embedding(3, 3), Dropout(0.25), Linear(3, 3))


def train_step(model, optimizer):
    optimizer.zero_grad()
    scores = model(Tensor([0, 2, 2, 1]))
    loss = CrossEntropyLoss()(scores, Tensor([1, 0, 0, 2]))
    loss.backward(retain_graph=False)
    optimizer.step()
    return loss.item()


@pytest.mark.parametrize("optimizer_cls, options", [
    (SGD, dict(lr=0.075, momentum=0.8)),
    (Adam, dict(lr=0.02, betas=(0.75, 0.9), eps=1e-6)),
], ids=["sgd-momentum", "adam"])
def test_resume_matches_uninterrupted_training(tmp_path, optimizer_cls, options):
    model = make_model()
    optimizer = optimizer_cls(model.parameters(), **options)
    for _ in range(2):
        train_step(model, optimizer)

    weights = model.state_dict()
    history = optimizer.state_dict()
    rng = random.getstate()
    path = tmp_path / "training.json"
    save_checkpoint(path, model, optimizer, step=2)
    assert random.getstate() == rng

    # Continue the original run before reloading into fresh objects.
    expected = [train_step(model, optimizer) for _ in range(3)]
    expected_rng = random.getstate()
    resumed = make_model()
    fresh_optimizer = optimizer_cls(resumed.parameters())  # Different hyperparameters.
    assert load_checkpoint(path, resumed, fresh_optimizer) == 2
    assert random.getstate() == rng
    assert resumed.state_dict() == weights
    assert fresh_optimizer.state_dict() == history
    assert all(p.grad is None for p in resumed.parameters())

    assert [train_step(resumed, fresh_optimizer) for _ in range(3)] == expected
    assert resumed.state_dict() == model.state_dict()
    assert fresh_optimizer.state_dict() == optimizer.state_dict()
    assert random.getstate() == expected_rng


def test_weights_only_load_preserves_evaluation_mode_and_random_state(tmp_path):
    model = make_model()
    optimizer = Adam(model.parameters())
    train_step(model, optimizer)
    path = tmp_path / "training.json"
    save_checkpoint(path, model, optimizer, step=1)

    inference = make_model().eval()
    rng = random.getstate()
    assert load_checkpoint(path, inference) == 1
    assert inference.state_dict() == model.state_dict()
    assert not inference.training and all(not layer.training for layer in inference.children())
    assert all(p.grad is None for p in inference.parameters())
    assert random.getstate() == rng
