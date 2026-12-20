"""Reporting should observe exactly the epochs completed by each fit call."""

import pytest

import stdgrad as sg


def run(lr=0.25):
    model = sg.Linear(1, 1)
    data = sg.TensorDataset(sg.Tensor([[0]]), sg.Tensor([[1]]))
    return model, sg.DataLoader(data), sg.SGD(model.parameters(), lr=lr), sg.MSELoss()


def test_progress_is_opt_in_and_receives_independent_rows(tmp_path, capsys):
    reference = tmp_path / "reference.json"
    with sg.seeded(42):
        quiet = sg.fit(*run(), epochs=2, checkpoint_path=reference)
    assert capsys.readouterr().out == ""

    rows = []

    def record(row):
        rows.append(row.copy())
        row.clear()

    path = tmp_path / "observed.json"
    with sg.seeded(42):
        observed = sg.fit(*run(), epochs=2, checkpoint_path=path, verbose=True, on_epoch_end=record)
    assert rows == observed.epochs == quiet.epochs
    assert path.read_bytes() == reference.read_bytes()
    assert capsys.readouterr().out.splitlines() == [
        "Epoch 1  step 1  lr 0.25  train_loss 1.0000",
        "Epoch 2  step 2  lr 0.25  train_loss 0.2500",
    ]


def test_resume_reports_only_new_epochs_including_the_stopping_epoch(tmp_path, capsys):
    path = tmp_path / "last.json"
    args = run(lr=0)
    options = dict(val_loader=sg.DataLoader(args[1].dataset), patience=1, checkpoint_path=path)
    sg.fit(*args, epochs=1, **options)
    rows = []
    resumed = sg.fit(*args, epochs=3, resume_from=path, on_epoch_end=rows.append, **options)
    assert resumed.stopped_early and len(resumed.epochs) == 2
    assert rows == [resumed.epochs[-1]]
    assert rows[0]["epoch"] == 2 and rows[0]["val_loss"] == 1
    sg.fit(*args, epochs=3, resume_from=path, on_epoch_end=rows.append, **options)
    assert len(rows) == 1 and capsys.readouterr().out == ""


def test_progress_exception_propagates_after_checkpoint(tmp_path):
    def fail(row):
        raise RuntimeError("logger failed")

    path = tmp_path / "last.json"
    with pytest.raises(RuntimeError, match="logger failed"):
        sg.fit(*run(), epochs=2, checkpoint_path=path, on_epoch_end=fail)
    resumed = sg.fit(*run(), epochs=1, resume_from=path)
    assert [row["train_loss"] for row in resumed.epochs] == [1.0, 0.25]


def test_invalid_callback_fails_before_training_or_resume(tmp_path):
    model, loader, optimizer, loss = run()
    model.eval()
    with pytest.raises(TypeError, match="on_epoch_end"):
        sg.fit(model, loader, optimizer, loss, epochs=1, on_epoch_end=True,
               resume_from=tmp_path / "missing.json")
    assert not model.training and loader.epoch == 0


def test_non_scalar_loss_reports_shape_and_suggests_reduction():
    model, loader, *_ = run()
    with pytest.raises(ValueError, match=r"shape \(2,\).*\.mean\(\)"):
        sg.evaluate(model, loader, lambda pred, target: sg.Tensor([1, 2]))


def test_metric_errors_show_expected_and_received_shapes():
    predictions = sg.Tensor.zeros((3, 2))
    with pytest.raises(ValueError, match=r"\(3,\).*got \(2,\)"):
        sg.accuracy(predictions, sg.Tensor([0, 1]))
    with pytest.raises(ValueError, match="3 classes, got 2"):
        sg.precision(predictions, sg.Tensor([0, 1, 2]), num_classes=3)
