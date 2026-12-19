"""Epoch helpers should match explicit training and evaluation loops."""

from contextlib import nullcontext

import pytest

import milligrad as mg


def regression_run():
    x = mg.Tensor([[1], [2], [3], [4], [5]])
    loader = mg.DataLoader(mg.TensorDataset(x, 2 * x + 5), batch_size=2)
    model = mg.Linear(1, 1)
    model.w.storage[0] = 0.5
    opt = mg.SGD(model.parameters(), lr=0.1, momentum=0.8)
    return model, loader, opt, mg.StepLR(opt, step_size=1, gamma=0.5)


@pytest.mark.parametrize("interval", ["batch", "epoch"])
def test_train_epoch_matches_clipped_scheduled_steps(interval):
    reference, data, opt, schedule = regression_run()
    total = 0
    for x, y in data:
        opt.zero_grad()
        loss = mg.MSELoss()(reference(x), y)
        total += loss.item() * x.shape[0]
        loss.backward(retain_graph=False)
        mg.clip_grad_norm_(reference.parameters(), 0.4)
        opt.step()
        if interval == "batch":
            schedule.step()
    if interval == "epoch":
        schedule.step()

    model, loader, optimizer, scheduler = regression_run()
    model.eval()
    losses = []

    def criterion(pred, target):
        assert model.training
        losses.append(mg.MSELoss()(pred, target))
        return losses[-1]

    result = mg.train_epoch(model, loader, optimizer, criterion, scheduler=scheduler,
                            scheduler_interval=interval, max_grad_norm=0.4)
    assert result == pytest.approx({"loss": total / 5, "samples": 5, "batches": 3})
    assert model.training and model.state_dict() == reference.state_dict()
    assert optimizer.state_dict() == opt.state_dict()
    assert scheduler.state_dict() == schedule.state_dict()
    for loss in losses:
        with pytest.raises(RuntimeError, match="released"):
            loss.backward()


def test_classification_metrics_use_whole_epoch_including_absent_class():
    # Predictions are [0, 1, 1, 1, 2]. Class 3 contributes zero to each macro mean.
    x = mg.Tensor([[-2], [-0.5], [0], [0.5], [2]])
    y = mg.Tensor([0, 0, 1, 2, 2])
    loader = mg.DataLoader(mg.TensorDataset(x, y), batch_size=2)
    model = mg.Linear(1, 4)
    model.w = mg.Tensor([[-1, 0, 1, 0]], requires_grad=True)
    model.b = mg.Tensor([0, 1, 0, -1], requires_grad=True)
    criterion = mg.CrossEntropyLoss()
    summary = {"loss": criterion(model(x), y).item(), "samples": 5, "batches": 3}
    expected = pytest.approx(dict(summary, accuracy=3 / 5, precision=7 / 12,
                                  recall=1 / 2, f1_score=11 / 24))
    assert mg.evaluate(model, loader, criterion) == expected
    optimizer = mg.SGD(model.parameters(), lr=0)
    assert mg.train_epoch(model, loader, optimizer, criterion) == expected
    assert mg.evaluate(model, loader, criterion.__call__, classification=True) == expected
    assert mg.evaluate(model, loader, criterion, classification=False) == pytest.approx(summary)


@pytest.mark.parametrize("fail", [False, True])
def test_evaluate_preserves_mixed_modes_buffers_and_gradients(fail):
    norm = mg.BatchNorm2d(1)
    dropout = mg.Dropout(1).eval()
    block = mg.Sequential(norm, dropout)
    model = mg.Sequential(block)
    grad = norm.weight.grad = mg.Tensor([3])
    before = model.state_dict()
    x = mg.Tensor([1, 2], (2, 1, 1, 1))
    loader = mg.DataLoader(mg.TensorDataset(x, x), batch_size=2)

    def criterion(pred, target):
        assert not any(layer.training for layer in (model, block, norm, dropout))
        assert not mg.is_grad_enabled() and not pred.requires_grad
        if fail:
            raise RuntimeError("loss failed")
        return mg.MSELoss()(pred, target)

    with pytest.raises(RuntimeError, match="loss failed") if fail else nullcontext():
        mg.evaluate(model, loader, criterion)
    assert mg.is_grad_enabled()
    assert model.training and block.training and norm.training and not dropout.training
    assert model.state_dict() == before
    assert norm.weight.grad is grad and grad.item() == 3
    assert norm.bias.grad is None


def test_evaluate_counts_only_remaining_batches():
    model, loader, _, _ = regression_run()
    next(iter(loader))
    loss = mg.MSELoss()
    x, y = loader.dataset.tensors
    result = mg.evaluate(model, loader, loss)
    assert result == pytest.approx({"loss": loss(model(x[2:]), y[2:]).item(),
                                    "samples": 3, "batches": 2})
    assert loader.epoch == 1


def test_multiple_inputs_and_scalar_label_from_one_shot_iterator():
    class Difference(mg.Module):
        def forward(self, left, right):
            return left - right

    model = Difference().eval()
    left, right, label = mg.Tensor([[3, 2]]), mg.Tensor([[5, 0]]), mg.Tensor(1)
    batches = iter([(left, right, label)])
    criterion = mg.CrossEntropyLoss()
    result = mg.evaluate(model, batches, criterion)
    assert result["loss"] == pytest.approx(criterion(left - right, label).item())
    assert result["samples"] == result["batches"] == result["accuracy"] == 1
    assert not model.training


def test_empty_epoch_does_not_advance_scheduler():
    model, data, opt, schedule = regression_run()
    empty = mg.DataLoader(data.dataset, batch_size=6, drop_last=True)
    before = schedule.state_dict()
    with pytest.raises(ValueError):
        mg.train_epoch(model, empty, opt, mg.MSELoss(), scheduler=schedule,
                       scheduler_interval="epoch")
    assert schedule.state_dict() == before
    with pytest.raises(ValueError):
        mg.evaluate(model, empty, mg.MSELoss())


@pytest.mark.parametrize("key, value", [
    ("scheduler_interval", "step"), ("max_grad_norm", -1), ("max_grad_norm", float("nan")),
])
def test_invalid_training_options_leave_loader_and_model_untouched(key, value):
    model, loader, opt, scheduler = regression_run()
    model.eval()
    before = loader.state_dict(), model.state_dict(), scheduler.state_dict()
    with pytest.raises(ValueError, match=key):
        mg.train_epoch(model, loader, opt, mg.MSELoss(), scheduler=scheduler, **{key: value})
    assert not model.training
    assert (loader.state_dict(), model.state_dict(), scheduler.state_dict()) == before


def test_training_rejects_mismatched_optimizers_and_disabled_gradients_before_iteration():
    model, loader, opt, scheduler = regression_run()
    _, _, other, _ = regression_run()
    before = loader.state_dict()
    with pytest.raises(ValueError, match="optimizer"):
        mg.train_epoch(model, loader, other, mg.MSELoss())
    with pytest.raises(ValueError, match="scheduler"):
        mg.train_epoch(model, loader, mg.SGD(model.parameters()), mg.MSELoss(), scheduler=scheduler)
    with pytest.raises(TypeError, match="criterion"):
        mg.train_epoch(model, loader, opt, None)
    with mg.no_grad(), pytest.raises(RuntimeError, match="no_grad"):
        mg.train_epoch(model, loader, opt, mg.MSELoss())
    assert loader.state_dict() == before


@pytest.mark.parametrize("loss, error", [
    (1.0, ValueError), (mg.Tensor([1, 2]), ValueError),
    (mg.Tensor(float("nan")), ValueError), (mg.Tensor(0.0), RuntimeError),
    (mg.Tensor(0.0, requires_grad=True), RuntimeError),
])
def test_invalid_or_disconnected_loss_cannot_advance_optimizer_or_schedule(loss, error):
    model, loader, opt, schedule = regression_run()
    before = model.state_dict(), opt.state_dict(), schedule.state_dict()
    with pytest.raises(error, match="loss"):
        mg.train_epoch(model, loader, opt, lambda pred, target: loss, scheduler=schedule)
    assert (model.state_dict(), opt.state_dict(), schedule.state_dict()) == before


def test_finite_loss_with_overflowing_gradient_fails_before_update():
    model, _, opt, schedule = regression_run()
    model.w.storage[0] = 0
    before = model.state_dict(), opt.state_dict(), schedule.state_dict()
    batch = mg.Tensor([[1e308]]), mg.Tensor([[2]])
    with pytest.raises(RuntimeError, match="non-finite"):
        mg.train_epoch(model, [batch], opt, mg.MSELoss(), scheduler=schedule)
    assert (model.state_dict(), opt.state_dict(), schedule.state_dict()) == before


@pytest.mark.parametrize("batch", [
    mg.Tensor([1]), (mg.Tensor([1]),), (mg.Tensor([1]), 0), (mg.Tensor([]), mg.Tensor([])),
])
def test_invalid_batch_is_rejected(batch):
    with pytest.raises(ValueError):
        mg.evaluate(mg.Linear(1, 1), [batch], mg.MSELoss())
