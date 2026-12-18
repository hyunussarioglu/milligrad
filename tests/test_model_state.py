"""Model snapshots preserve parameter identity and omit graph history."""

import json

import pytest

from milligrad import Linear, Module, Sequential, Tensor, TransformerEncoderBlock


def test_named_parameters_follow_nested_paths_and_parameter_order():
    model = Module()
    first = Linear(4, 4)
    last = Linear(4, 4)
    last.w = first.w
    model.layers = Sequential(first, Sequential(first, last))
    model.block = TransformerEncoderBlock(4, 2)
    model.cache = Tensor(3, requires_grad=True)

    named = dict(model.named_parameters())
    assert list(named)[:3] == ["layers.0.w", "layers.0.b", "layers.1.1.b"]
    assert named["block.attn.q_proj.w"] is model.block.attn.q_proj.w
    assert named["block.norm2.bias"] is model.block.norm2.bias
    assert list(named.values()) == model.parameters()
    assert list(named) == list(model.state_dict())
    assert "cache" not in named


def test_ambiguous_paths_cannot_silently_overwrite_weights():
    model = Module()
    model.layer = Sequential(Linear(1, 2))
    setattr(model, "layer.0", Linear(1, 2))
    with pytest.raises(ValueError, match="Duplicate parameter name"):
        model.state_dict()


def test_custom_parameters_and_callable_layers_keep_declared_order():
    class Scale:
        def __init__(self):
            self.factor = Tensor(2, requires_grad=True)

        def parameters(self):
            return [self.factor]

        def __call__(self, x):
            return x * self.factor

    class Shift(Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = Tensor(3), Tensor(4)

        def parameters(self):
            return [self.b, self.a]

    scale, shift = Scale(), Shift()
    model = Sequential(scale, lambda x: x, shift, scale)
    assert list(model.named_parameters()) == [
        ("0.factor", scale.factor), ("2.b", shift.b), ("2.a", shift.a)
    ]
    assert model.state_dict()["0.factor"] == {"shape": [], "data": [2.0]}


def test_snapshot_and_load_are_independent_and_preserve_live_parameters():
    model = Linear(1, 2).eval()
    weight, bias = model.parameters()
    weight.storage[0] = 4
    bias.requires_grad = False
    storage = weight.storage
    weight.grad = Tensor.ones(weight.shape)
    state = model.state_dict()
    storage[0] = -2
    assert state["w"]["data"][0] == 4

    restored = json.loads(json.dumps(state))
    model.load_state_dict(restored)
    restored["w"]["data"][0] = 12
    assert model.state_dict() == state
    assert model.w is weight and model.w.storage is storage and model.b is bias
    assert weight.requires_grad and not bias.requires_grad
    assert weight.grad is None and not model.training


@pytest.mark.parametrize("corrupt", [
    lambda s: s.pop("b"),
    lambda s: s.update(extra={}),
    lambda s: s["b"].update(shape=[1, 2]),
    lambda s: s["b"].update(data=[1]),
    lambda s: s["b"].update(data=[1, float("nan")]),
    lambda s: s["b"].update(data=[1, True]),
])
def test_invalid_state_preserves_values_versions_and_gradients(corrupt):
    model = Linear(1, 2)
    before = model.state_dict()
    version = model.w.storage.version
    grad = model.w.grad = Tensor.ones(model.w.shape)
    state = model.state_dict()
    state["w"]["data"][0] += 1
    corrupt(state)
    with pytest.raises(ValueError):
        model.load_state_dict(state)
    assert model.state_dict() == before
    assert model.w.storage.version == version and model.w.grad is grad


def test_loading_invalidates_saved_graph_values():
    model = Linear(1, 2)
    loss = (model.w ** 2).sum()
    state = model.state_dict()
    state["w"]["data"][0] += 1
    model.load_state_dict(state)
    with pytest.raises(RuntimeError, match="modified"):
        loss.backward()


def test_overlapping_views_load_in_logical_order_or_reject_conflicts():
    model = Linear(2, 2)
    base = Tensor([[0, 1, 2], [3, 4, 5]])
    model.w = base[:, 2:0:-1].transpose(0, 1)
    model.b = base[0, 1:]
    state = model.state_dict()
    assert state["w"] == {"shape": [2, 2], "data": [2, 5, 1, 4]}
    state["w"]["data"] = [12, 15, 11, 14]
    with pytest.raises(ValueError, match="conflict"):
        model.load_state_dict(state)
    assert base.to_list() == [[0, 1, 2], [3, 4, 5]]
    state["b"]["data"] = [11, 12]
    model.load_state_dict(state)
    assert base.to_list() == [[0, 11, 12], [3, 14, 15]]
