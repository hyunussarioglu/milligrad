"""Training mode is independent of gradient recording."""

import random

import pytest

from milligrad import Dropout, Linear, Module, Sequential, Tensor, no_grad


def test_modes_propagate_through_nested_and_shared_layers():
    shared = Dropout()
    inner = Sequential(Linear(2, 2), shared)
    model = Sequential(inner, shared)
    layers = [model, inner, *inner.layers]
    assert all(m.training for m in layers)
    assert model.eval() is model
    assert not any(m.training for m in layers)
    assert model.train() is model
    assert all(m.training for m in layers)
    assert model.train(False) is model
    assert not any(m.training for m in layers)
    with pytest.raises(TypeError):
        model.train("false")


def test_custom_module_propagates_mode_and_collects_shared_parameters():
    class Block(Module):
        def __init__(self):
            super().__init__()
            self.dropout = Dropout()
            self.linear = Linear(2, 2)
            self.other = Sequential(self.linear, self.dropout)

    block = Block()
    assert block.parameters() == [block.linear.w, block.linear.b]
    block.eval()
    assert not block.dropout.training
    block.train()
    assert block.dropout.training


def test_sequential_keeps_parameters_from_callable_layers():
    class Scale:
        def __init__(self):
            self.factor = Tensor(2, requires_grad=True)

        def __call__(self, x):
            return x * self.factor

        def parameters(self):
            return [self.factor]

    scale = Scale()
    model = Sequential(scale, lambda x: x + 1, scale).eval()
    model(Tensor(3)).backward()
    assert model.parameters() == [scale.factor]
    assert scale.factor.grad.item() == 13
    model.zero_grad()
    assert scale.factor.grad is None


def test_dropout_rescales_survivors_and_reuses_the_forward_mask(monkeypatch):
    draws = iter([0.1, 0.3, 0.9, 0.2])
    monkeypatch.setattr(random, "random", lambda: next(draws))
    x = Tensor([[3, 6], [9, 12]], requires_grad=True)
    layer = Dropout(0.25)
    out = layer(x.transpose(0, 1))
    assert out.to_list() == [[0, 12], [8, 0]]
    layer.eval()
    (out * Tensor([[1, 3], [6, 2]])).sum().backward()
    assert x.grad.to_list() == [[0, 8], [4, 0]]


def test_dropout_eval_and_no_grad_are_independent():
    layer = Dropout(1.0)
    x = Tensor([1, 2], requires_grad=True)
    with no_grad():
        assert layer(x).to_list() == [0, 0]
    assert layer.training
    layer.eval()
    assert layer(x) is x
    layer(x).sum().backward()
    assert x.grad.to_list() == [1, 1]


@pytest.mark.parametrize("p, expected", [(0.0, 1), (1.0, 0)])
def test_dropout_endpoints(p, expected):
    x = Tensor(2.0, requires_grad=True)
    out = Dropout(p)(x)
    assert out.item() == 2 * expected
    out.backward()
    assert x.grad.item() == expected


@pytest.mark.parametrize("p", [-0.1, 1.1, float("nan")])
def test_dropout_rejects_invalid_probabilities(p):
    with pytest.raises(ValueError):
        Dropout(p)
