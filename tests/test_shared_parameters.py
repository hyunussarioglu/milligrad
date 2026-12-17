"""Shared tensors accumulate all gradient contributions but update only once."""

import pytest

from milligrad import Adam, Linear, SGD, Sequential, Tensor


def test_reused_layer_accumulates_gradients_and_updates_once():
    layer = Linear(1, 1)
    layer.w.storage[0] = 1.0
    model = Sequential(layer, layer)
    model(Tensor([[1.0]])).sum().backward()

    assert layer.w.grad.item() == 2.0
    assert model.parameters() == [layer.w, layer.b]
    SGD(model.parameters(), lr=0.1).step()
    assert layer.w.item() == pytest.approx(0.8)


@pytest.mark.parametrize("optimizer, expected", [(SGD, 0.8), (Adam, 0.9)])
@pytest.mark.parametrize("container", [list, iter])
def test_optimizer_deduplicates_by_identity(optimizer, expected, container):
    first, second = Tensor(1.0), Tensor(1.0)
    first.grad = Tensor(2.0)
    second.grad = Tensor(2.0)
    opt = optimizer(container([first, second, first]), lr=0.1)
    opt.step()

    assert first.item() == pytest.approx(expected)
    assert second.item() == pytest.approx(expected)
    assert opt.params == [first, second]
