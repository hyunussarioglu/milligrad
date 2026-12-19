"""Per-channel normalization, running statistics and training checkpoints."""

import json
import math
import random

import pytest

import milligrad as mg


def test_population_variance_for_training_and_sample_variance_for_running_stats():
    layer = mg.BatchNorm2d(2, eps=3, momentum=0.5)
    layer.weight.storage[0], layer.weight.storage[1] = 2, 4
    layer.bias.storage[0], layer.bias.storage[1] = 1, -1
    x = mg.Tensor([1, -1, 3, 1], (2, 2, 1, 1), requires_grad=True)
    y = layer(x)
    assert y.flatten().to_list() == [0, -3, 2, 1]
    assert layer.running_mean.to_list() == [1, 0]
    assert layer.running_var.to_list() == [1.5, 1.5]
    assert layer.num_batches_tracked.item() == 1
    (y * mg.Tensor([1, 2, 3, 5], x.shape)).sum().backward()
    assert layer.weight.grad.to_list() == [1, 1.5]
    assert layer.bias.grad.to_list() == [4, 7]
    assert x.grad.flatten().to_list() == [-0.75, -2.25, 0.75, 2.25]
    assert all(not b.requires_grad and not b._prev and b.grad is None for b in layer.buffers())


def test_cumulative_stats_under_no_grad_and_eval_with_gradients():
    layer = mg.BatchNorm2d(1, momentum=None, eps=4, affine=False)
    with mg.no_grad():
        layer(mg.Tensor([1, 3], (1, 1, 2, 1)))
        layer(mg.Tensor([6, 6, 6], (1, 1, 1, 3)))
    assert layer.parameters() == []
    assert layer.num_batches_tracked.item() == 2
    assert layer.running_mean.item() == 4 and layer.running_var.item() == 1
    before = layer.state_dict()
    x = mg.Tensor([7], (1, 1, 1, 1), requires_grad=True)
    y = layer.eval()(x)
    assert y.item() == pytest.approx(3 / math.sqrt(5))
    y.backward()
    assert x.grad.item() == pytest.approx(1 / math.sqrt(5))
    assert layer.state_dict() == before


def test_stateless_eval_uses_current_batch_and_preserves_small_differences():
    layer = mg.BatchNorm2d(1, eps=3, track_running_stats=False, affine=False).eval()
    x = mg.Tensor([1e16, 1e16 + 2], (1, 1, 1, 2))
    assert layer(x).flatten().to_list() == [-0.5, 0.5]
    assert layer.buffers() == [] and layer.state_dict() == {}
    with pytest.raises(ValueError, match="per channel"):
        layer(mg.Tensor.ones((1, 1, 1, 1)))


def test_running_updates_respect_buffer_offsets_and_strides():
    layer = mg.BatchNorm2d(2, momentum=None)
    mean, var, count = mg.Tensor([88, 0, 0, 77]), mg.Tensor([88, 1, 1, 77]), mg.Tensor([55, 0])
    layer.running_mean, layer.running_var = mean[2:0:-1], var[2:0:-1]
    layer.num_batches_tracked = count[1]
    layer(mg.Tensor([1, 3, 4, 8], (1, 2, 1, 2)))
    assert mean.to_list() == [88, 6, 2, 77]
    assert var.to_list() == [88, 8, 2, 77]
    assert count.to_list() == [55, 1]
    assert layer.state_dict()["running_mean"]["data"] == [2, 6]


def test_failed_variance_computation_leaves_cumulative_average_unchanged():
    layer = mg.BatchNorm2d(1, momentum=None)
    before = layer.state_dict()
    with pytest.raises(OverflowError):
        layer(mg.Tensor([0, 1e155], (1, 1, 1, 2)))
    assert layer.state_dict() == before


def test_empty_batch_and_constant_channel():
    layer = mg.BatchNorm2d(1)
    x = mg.Tensor([], (0, 1, 3, 2), requires_grad=True)
    layer(x).sum().backward()
    assert x.grad.shape == x.shape and all(p.grad.item() == 0 for p in layer.parameters())
    assert layer.num_batches_tracked.item() == 1
    assert layer.running_mean.item() == 0 and layer.running_var.item() == 1
    x = mg.Tensor([2, 2], (1, 1, 2, 1), requires_grad=True)
    layer(x).sum().backward()
    assert x.grad.flatten().to_list() == [0, 0]


@pytest.mark.parametrize("settings", [
    {"num_features": 0}, {"num_features": True}, {"eps": 0}, {"eps": math.nan},
    {"momentum": -0.1}, {"momentum": 1.1}, {"momentum": True},
])
def test_invalid_settings(settings):
    with pytest.raises(ValueError):
        mg.BatchNorm2d(**{"num_features": 2, **settings})


@pytest.mark.parametrize("shape", [(2, 3, 4), (1, 3, 2, 2), (1, 2, 1, 1)])
def test_invalid_input_does_not_change_statistics(shape):
    layer = mg.BatchNorm2d(2)
    before = layer.state_dict()
    with pytest.raises(ValueError):
        layer(mg.Tensor.ones(shape))
    assert layer.state_dict() == before


def test_shared_nested_buffers_have_one_path_and_do_not_enter_optimizer():
    norm = mg.BatchNorm2d(1)
    model = mg.Sequential(mg.Sequential(norm), norm)
    model.cache = mg.Tensor(9)
    assert list(dict(model.named_parameters())) == ["0.0.weight", "0.0.bias"]
    assert list(dict(model.named_buffers())) == [
        "0.0.running_mean", "0.0.running_var", "0.0.num_batches_tracked",
    ]
    assert model.buffers() == [norm.running_mean, norm.running_var, norm.num_batches_tracked]
    assert "cache" not in model.state_dict()
    assert mg.Adam(model.parameters()).params == [norm.weight, norm.bias]


@pytest.mark.parametrize("key, value", [
    ("running_var", -1), ("running_mean", math.inf),
    ("num_batches_tracked", -1), ("num_batches_tracked", 0.5),
])
def test_invalid_buffer_cannot_partially_restore_a_checkpoint(tmp_path, key, value):
    model = mg.Sequential(mg.BatchNorm2d(2))
    opt = mg.Adam(model.parameters())
    path = tmp_path / "training.json"
    mg.save_checkpoint(path, model, opt)
    doc = json.loads(path.read_text())
    doc["model"]["0.weight"]["data"][0] = 7
    doc["model"]["0." + key]["data"][0] = value
    path.write_text(json.dumps(doc))
    versions = [p.storage.version for p in model.parameters() + model.buffers()]
    before = model.state_dict(), opt.state_dict(), random.getstate()
    with pytest.raises(ValueError):
        mg.load_checkpoint(path, model, opt)
    assert (model.state_dict(), opt.state_dict(), random.getstate()) == before
    assert [p.storage.version for p in model.parameters() + model.buffers()] == versions


def test_cnn_checkpoint_reproduces_inference_and_the_next_training_step(tmp_path):
    def build():
        model = mg.Sequential(mg.Conv2d(1, 2, 2), mg.BatchNorm2d(2, momentum=None),
                              mg.AvgPool2d(2), mg.Flatten(), mg.Linear(2, 2))
        return model, mg.AdamW(model.parameters())

    x = mg.Tensor(list(range(18)), (2, 1, 3, 3))

    def update(model, opt, images):
        opt.zero_grad()
        loss = mg.CrossEntropyLoss()(model.train()(images), mg.Tensor([0, 1]))
        loss.backward(retain_graph=False)
        opt.step()
        return loss.item()

    model, opt = build()
    update(model, opt, x)
    path = tmp_path / "cnn.json"
    mg.save_checkpoint(path, model, opt, step=1)
    other, resumed = build()
    buffers = other.buffers()
    assert mg.load_checkpoint(path, other.eval()) == 1
    assert other.buffers() == buffers and not other.training
    with mg.no_grad():
        assert other(x).to_list() == model.eval()(x).to_list()
    mg.load_checkpoint(path, other, resumed)
    assert update(model, opt, x[::-1]) == update(other, resumed, x[::-1])
    assert model.state_dict() == other.state_dict()
    assert opt.state_dict() == resumed.state_dict()
