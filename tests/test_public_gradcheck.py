"""Numerical checks should find bad derivatives without changing a live model."""

import math
import random

import pytest

import stdgrad as sg
from stdgrad.gradcheck import gradcheck


def test_all_untracked_inputs_are_checked_and_views_keep_their_layout():
    x = sg.Tensor([[1, 2, 3], [4, 5, 6]])[::-1, ::2]
    y = sg.Tensor([0.1, 0.2])

    def fn(a, b):
        assert a.strides == x.strides and a.offset == x.offset
        assert a.requires_grad and b.requires_grad
        return (a * b).tanh().transpose(0, 1)

    assert gradcheck(fn, [x, y])
    assert not x.requires_grad and not y.requires_grad
    assert x.grad is y.grad is None


def test_only_marked_inputs_are_perturbed_when_labels_are_constant():
    scores = sg.Tensor([[0.2, 0.5], [-1, 2]], requires_grad=True)
    labels = sg.Tensor([0, 1])
    assert gradcheck(sg.CrossEntropyLoss(), (scores, labels))


def test_vector_derivatives_that_cancel_in_the_sum_are_checked_separately():
    def broken(a, b):
        # Stopping one gradient creates equal and opposite errors.
        value = a + b[1].detach()
        return sg.Tensor.stack([value, -value])

    args = (sg.Tensor(2), sg.Tensor([1, 3]))
    with pytest.raises(RuntimeError, match=r"input 1 at \(1,\), output \(0,\).*analytical=0.*numerical="):
        gradcheck(broken, args)
    assert gradcheck(broken, args, raise_on_error=False) is False


def test_wrong_backward_rule_and_configurable_tolerance():
    def broken(x):
        y = x * 2
        y._backward = lambda out: x._accumulate_grad(out.grad * 2.01)
        return y

    x = sg.Tensor(1.5)
    assert not gradcheck(broken, x, raise_on_error=False)
    assert gradcheck(broken, x, atol=0.02, rtol=0)
    assert gradcheck(broken, x, atol=0, rtol=0.01)


def test_original_graph_and_captured_gradients_survive_success_and_failure():
    with sg.seeded(10):
        model = sg.Linear(2, 2)
    x = sg.Tensor([[1, 2]], requires_grad=True)
    hidden = model(x)
    loss = (hidden ** 2).sum()
    hidden.sum().backward()
    tracked = [x, hidden, *model.parameters()]
    before = [(t.grad, t.grad.to_list(), t.storage.version) for t in tracked]

    assert gradcheck(model, hidden)
    assert gradcheck(lambda a: a * hidden, x)
    assert not gradcheck(lambda a: model(a.detach()), hidden, raise_on_error=False)
    for tensor, (grad, values, version) in zip(tracked, before):
        assert tensor.grad is grad and grad.to_list() == values
        assert tensor.storage.version == version
    loss.backward()  # The original graph is still usable.


def test_randomness_is_replayed_and_caller_exceptions_propagate():
    state = random.getstate()
    assert gradcheck(lambda x: x * random.random(), sg.Tensor(2))
    assert random.getstate() == state

    def fail(x):
        random.random()
        if x.item() > 2:
            raise RuntimeError("user failure")
        return x

    with pytest.raises(RuntimeError, match="user failure"):
        gradcheck(fail, sg.Tensor(2), raise_on_error=False)
    assert random.getstate() == state


def test_nonfinite_or_unresolvable_differences_cannot_pass():
    def bad_slope(x):
        y = x * 2
        y._backward = lambda out: x._accumulate_grad(sg.Tensor(math.nan))
        return y

    with pytest.raises(RuntimeError, match=r"analytical=nan, numerical=2"):
        gradcheck(bad_slope, sg.Tensor(1))
    assert not gradcheck(lambda x: x / 0, sg.Tensor(1), raise_on_error=False)
    assert not gradcheck(lambda x: x, sg.Tensor(1), eps=1e-25, raise_on_error=False)
    with pytest.raises(RuntimeError, match="shape changed"):
        gradcheck(lambda x: x if x.item() <= 1 else x.reshape((1,)), sg.Tensor(1))


def test_input_validation_is_not_suppressed_by_raise_on_error():
    for kwargs in ({"eps": 0}, {"eps": True}, {"atol": math.nan}, {"rtol": -1}):
        with pytest.raises(ValueError):
            gradcheck(lambda x: x, sg.Tensor(1), raise_on_error=False, **kwargs)
    for args in ([], sg.Tensor([]), sg.Tensor([math.inf])):
        with pytest.raises(ValueError):
            gradcheck(lambda x: x, args, raise_on_error=False)
    with pytest.raises(ValueError, match="overlapping"):
        gradcheck(lambda x: x, sg.Tensor([1], (2,), strides=(0,)))
    with pytest.raises(TypeError, match="inputs"):
        gradcheck(lambda x: x, [1])
    with pytest.raises(TypeError, match="return a Tensor"):
        gradcheck(lambda x: x.item(), sg.Tensor(1))
    with sg.no_grad(), pytest.raises(RuntimeError, match="no_grad"):
        gradcheck(lambda x: x, sg.Tensor(1))
