"""Check that graph bookkeeping does not keep old training steps alive."""

import gc
import weakref

import pytest

from milligrad import Tensor, no_grad


def test_gradients_do_not_record_a_second_graph():
    x = Tensor([1., 2.], requires_grad=True)
    y = (x * x).tanh()
    loss = y.sum()
    loss.backward()
    for t in (x, y, loss):
        assert not t.grad.requires_grad
        assert not t.grad._prev
        assert t.grad._backward is None
    first = x.grad.to_list()
    loss.backward()
    assert x.grad.to_list() == pytest.approx([2 * g for g in first])
    assert not x.grad._prev


def test_parameter_gradients_do_not_hold_on_to_the_batch():
    weight = Tensor([[2.]], requires_grad=True)

    def step():
        batch = Tensor([[3.]])
        hidden = (batch @ weight).relu()
        loss = (hidden ** 2).sum()
        loss.backward()
        return weakref.ref(batch), weakref.ref(hidden), weakref.ref(loss)

    refs = step()
    gc.collect()
    assert weight.grad.item() == 36
    assert all(ref() is None for ref in refs)


def test_kept_predictions_do_not_keep_their_inputs_alive():
    x = Tensor([1., 2.], requires_grad=True)
    ref = weakref.ref(x)
    with no_grad():
        prediction = x * 3
    detached = (x * 2).detach()
    del x
    gc.collect()
    assert ref() is None
    assert prediction.to_list() == [3, 6]
    assert detached.to_list() == [2, 4]


def test_release_graph_keeps_values_and_gradients():
    x = Tensor(2., requires_grad=True)
    hidden = x * x
    loss = hidden * 3
    ref = weakref.ref(hidden)
    del hidden
    loss.backward(retain_graph=False)
    gc.collect()
    assert ref() is None
    assert loss.item() == 12
    assert loss.grad.item() == 1
    assert x.grad.item() == 12
    with pytest.raises(RuntimeError, match="released"):
        loss.backward()

    # The leaf can still accumulate gradients from a fresh forward pass.
    (x * 2).backward(retain_graph=False)
    assert x.grad.item() == 14


def test_released_shared_graph_fails_before_changing_gradients():
    x = Tensor(2., requires_grad=True)
    y = Tensor(3., requires_grad=True)
    shared = x ** 2
    first = shared * 3
    second = shared + y
    first.backward(retain_graph=False)
    with pytest.raises(RuntimeError, match="released"):
        second.backward()
    assert x.grad.item() == 12
    assert y.grad is None
    assert second.grad is None
