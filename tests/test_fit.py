"""History, reporting, validation loss and the two fit checkpoint roles."""

import random

import pytest

import milligrad as mg


def regression(target, size=1, **options):
    x = mg.Tensor([[0]] * size)
    y = mg.Tensor([[target]] * size)
    return mg.DataLoader(mg.TensorDataset(x, y), **options)


def test_best_and_latest_checkpoints_keep_different_weights(tmp_path, capsys):
    model = mg.Linear(1, 1)
    opt = mg.SGD(model.parameters(), lr=0.25)
    best, last = tmp_path / "best.json", tmp_path / "last.json"
    # The learned bias approaches the training target and moves away from
    # the validation target. The first epoch should stay the best.
    options = dict(val_loader=regression(0), patience=2, best_path=best, checkpoint_path=last)
    history = mg.fit(model, regression(1), opt, mg.MSELoss(), epochs=8, verbose=True, **options)
    assert isinstance(history, mg.History)
    assert history.stopped_early and history.step == 3
    assert history.best_epoch == 1 and history.best_loss == 0.25
    assert [row["val_loss"] for row in history.epochs] == [0.5**2, 0.75**2, 0.875**2]
    assert model.b.item() == 0.875
    output = capsys.readouterr().out.splitlines()
    assert len(output) == 4
    assert "Epoch 1" in output[0] and "val_loss 0.2500" in output[0]
    assert "Early stopping" in output[-1]

    restored = mg.Linear(1, 1).eval()
    rng = random.getstate()
    assert mg.load_checkpoint(best, restored) == 1
    assert restored.b.item() == 0.5 and not restored.training
    assert mg.load_checkpoint(last, restored) == 3
    assert restored.state_dict() == model.state_dict()
    assert random.getstate() == rng
    # An already stopped run stays stopped when loaded.
    resumed = mg.fit(model, regression(1), opt, mg.MSELoss(), epochs=2, resume_from=last, **options)
    assert resumed.epochs == history.epochs and resumed.stopped_early


def test_shuffling_identical_validation_losses_does_not_reset_patience():
    x = mg.Tensor([[0]] * 4)
    data = mg.TensorDataset(x, mg.Tensor([[1], [2], [3], [4]]))
    valid = mg.DataLoader(data, shuffle=True, seed=6)
    model = mg.Linear(1, 1)
    opt = mg.SGD(model.parameters(), lr=0)
    history = mg.fit(model, mg.DataLoader(data), opt, mg.MSELoss(), epochs=4,
                     val_loader=valid, patience=1)
    assert history.stopped_early and history.best_epoch == 1
    assert [row["val_loss"] for row in history.epochs] == [7.5, 7.5]


def test_patience_resets_only_after_exceeding_cumulative_min_delta():
    model = mg.Linear(1, 1)
    opt = mg.SGD(model.parameters(), lr=0.25)
    # Epoch two improves by exactly min_delta. Epoch three crosses the
    # threshold relative to epoch one, so patience starts over there.
    history = mg.fit(model, regression(1), opt, mg.MSELoss(), 8,
                     val_loader=regression(1), patience=2, min_delta=0.1875)
    assert [row["val_loss"] for row in history.epochs] == [0.25**n for n in range(1, 6)]
    assert history.stopped_early and history.best_epoch == 5


def test_history_without_validation_resumes_quietly(tmp_path, capsys):
    model = mg.Linear(1, 1)
    opt = mg.SGD(model.parameters(), lr=0.25)
    path = tmp_path / "latest.json"
    first = mg.fit(model, regression(1, 3, batch_size=2), opt, mg.MSELoss(), 1, checkpoint_path=path)
    assert first.epochs == [dict(epoch=1, step=2, lr=0.25, train_loss=0.75,
                                 train_batches=2, train_samples=3)]
    resumed = mg.fit(model, regression(1, 3, batch_size=2), opt, mg.MSELoss(), 2, resume_from=path)
    assert len(first.epochs) == 1 and len(resumed.epochs) == 3
    assert resumed.epochs[0] == first.epochs[0] and resumed.step == 6
    assert resumed.best_epoch is None and resumed.best_loss is None
    assert not resumed.stopped_early and not capsys.readouterr().out


def test_classification_history_and_progress_use_epoch_start_lr(capsys):
    data = mg.TensorDataset(mg.Tensor([[-1], [1]]), mg.Tensor([0, 1]))
    model = mg.Linear(1, 2)
    model.w = mg.Tensor([[-1, 1]], requires_grad=True)
    opt = mg.SGD(model.parameters(), lr=0.2)
    schedule = mg.StepLR(opt, step_size=1, gamma=0.5)
    history = mg.fit(model, mg.DataLoader(data), opt, mg.CrossEntropyLoss(), 2,
                     val_loader=mg.DataLoader(data, 2), scheduler=schedule, verbose=True)
    assert [row["lr"] for row in history.epochs] == [0.2, 0.05]
    for row in history.epochs:
        assert row["train_batches"] == 2 and row["val_batches"] == 1
        for split in ("train", "val"):
            for score in ("accuracy", "precision", "recall", "f1_score"):
                assert row[f"{split}_{score}"] == 1
    assert "val_accuracy 100.0%" in capsys.readouterr().out


@pytest.mark.parametrize("options", [
    {"epochs": 0}, {"epochs": True}, {"patience": -1}, {"patience": 2},
    {"best_path": "best.json"}, {"min_delta": -1}, {"min_delta": float("nan")},
    {"classification": 1}, {"verbose": "yes"}, {"val_loader": []},
    {"val_loader": regression(1, batch_size=2, drop_last=True)},
    {"val_loader": regression(1), "checkpoint_path": "one.json", "best_path": "./one.json"},
])
def test_fit_rejects_invalid_settings_before_updates(options):
    model = mg.Linear(1, 1).eval()
    opt = mg.Adam(model.parameters())
    train = regression(1)
    before = model.state_dict(), opt.state_dict(), train.state_dict()
    with pytest.raises((TypeError, ValueError)):
        mg.fit(model, train, opt, mg.MSELoss(), **{"epochs": 1, **options})
    assert not model.training
    assert (model.state_dict(), opt.state_dict(), train.state_dict()) == before


def test_fit_requires_separate_loaders_at_epoch_boundaries():
    model = mg.Linear(1, 1)
    opt = mg.SGD(model.parameters())
    train = regression(1, 3)
    with pytest.raises(ValueError, match="separate"):
        mg.fit(model, train, opt, mg.MSELoss(), 1, val_loader=train)
    next(iter(train))
    with pytest.raises(ValueError, match="epoch boundary"):
        mg.fit(model, train, opt, mg.MSELoss(), 1)
    assert train.state_dict()["next_batch"] == 1


def test_fit_does_not_guess_history_for_an_ordinary_checkpoint(tmp_path):
    path = tmp_path / "manual.json"
    model = mg.Linear(1, 1)
    opt = mg.Adam(model.parameters())
    train = regression(1)
    mg.save_checkpoint(path, model, opt, step=42, loader=train)
    with pytest.raises(ValueError, match="fit"):
        mg.fit(model, train, opt, mg.MSELoss(), 1, resume_from=path)
