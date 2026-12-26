"""Layer observers report local derivatives without editing the training run."""

import gc
import weakref
from contextlib import ExitStack

import pytest

import stdgrad as sg


def test_forward_hooks_receive_original_arguments_and_clean_up_independently():
    layer = sg.ReLU()
    x = sg.Tensor(-1, requires_grad=True)
    calls = []

    def observe(module, inputs, output):
        calls.append((module, inputs, output))
        return sg.Tensor(42)  # Observers cannot replace results.

    handle = layer.register_forward_hook(observe)
    with layer.register_forward_hook(observe), sg.no_grad():
        out = layer(x)
        assert not out.requires_grad and out.item() == 0
        assert calls == [(layer, (x,), out)] * 2
    layer.forward(x)
    layer(x=x)
    assert len(calls) == 3 and calls[-1][1] == ()
    handle.remove()
    handle.remove()
    layer(x)
    assert len(calls) == 3


def test_backward_reports_only_this_calls_contribution_on_every_pass():
    layer = sg.Dropout(0)
    x = sg.Tensor(3, requires_grad=True)
    calls = []

    def observe(module, inputs, outputs):
        assert module is layer and not sg.is_grad_enabled()
        assert not inputs[0].requires_grad and not outputs[0].requires_grad
        calls.append((inputs[0].item(), outputs[0].item()))

    with layer.register_backward_hook(observe):
        out = layer(x)
        loss = out * 2 + out * 3 + x * 7
        loss.backward()
        loss.backward(retain_graph=False)
        assert calls == [(5, 5), (5, 5)]
        assert x.grad.item() == 24
        with pytest.raises(RuntimeError, match="released"):
            loss.backward()
    assert layer(x) is x


def test_repeated_arguments_unused_and_non_tensor_inputs():
    class Mix(sg.Module):
        def forward(self, left, right, unused, bias, scale):
            return scale * left - right + bias

    layer = Mix()
    x = sg.Tensor(2, requires_grad=True)
    calls = []
    with layer.register_backward_hook(lambda m, g, out: calls.append(g)):
        layer(x, x, x, sg.Tensor(1), 2).backward()
    left, right, *others = calls[0]
    assert (left.item(), right.item()) == (2, -1)
    assert others == [None, None, None]
    assert x.grad.item() == 1


def test_shared_module_gets_one_callback_per_call_in_reverse_graph_order():
    layer = sg.Tanh()
    x = sg.Tensor(0.5, requires_grad=True)
    calls = []
    with layer.register_backward_hook(lambda m, g, out: calls.append((g[0], out[0]))):
        inner = layer(x)
        layer(inner).backward()
    assert len(calls) == 2
    assert calls[0][1].item() == 1
    assert calls[0][0].item() == calls[1][1].item() == inner.grad.item()
    assert calls[1][0].item() == x.grad.item()


def test_first_layer_gradient_snapshots_cannot_change_optimizer_or_other_observers():
    layer = sg.Linear(1, 1)
    before = layer.state_dict()
    calls = []

    def change(module, inputs, outputs):
        assert inputs == (None,)
        outputs[0].storage[0] = 999

    with layer.register_backward_hook(change), layer.register_backward_hook(
        lambda m, g, out: calls.append(out[0].item())
    ):
        assert layer.state_dict() == before
        result = layer(sg.Tensor([[2]]))
        (result * 3).backward(retain_graph=False)
    assert calls == [3]
    assert result.grad.item() == 3
    assert layer.w.grad.item() == 6 and layer.b.grad.item() == 3


def test_hook_lifetime_must_cover_both_forward_and_backward():
    layer = sg.ReLU()
    x = sg.Tensor(1, requires_grad=True)
    calls = []
    with layer.register_backward_hook(lambda *args: calls.append("early")):
        loss = layer(x)
    with layer.register_backward_hook(lambda *args: calls.append("late")):
        loss.backward()
        with sg.no_grad():
            assert not layer(x).requires_grad
        assert not layer(sg.Tensor(1)).requires_grad
    assert calls == [] and x.grad.item() == 1


def test_hook_does_not_keep_released_inputs_alive():
    layer = sg.Tanh()
    with layer.register_backward_hook(lambda *args: None):
        x = sg.Tensor(0.5, requires_grad=True)
        ref = weakref.ref(x)
        y = layer(x)
        y.backward(retain_graph=False)
        del x
        gc.collect()
        assert ref() is None


def test_handle_does_not_own_other_hooks_or_their_layer():
    def setup():
        layer = sg.Linear(1, 1)
        handle = layer.register_backward_hook(lambda *_: None)
        layer.register_backward_hook(lambda *_: layer.parameters())
        return handle, weakref.ref(layer)

    handle, ref = setup()
    gc.collect()
    assert ref() is None
    handle.remove()


def test_instrumented_fit_matches_ordinary_updates_and_history():
    x = sg.Tensor([[-1], [0], [1], [2]])
    data = sg.TensorDataset(x, 2 * x + 1)
    calls = []

    def run(debug):
        with sg.seeded(10), ExitStack() as stack:
            hidden = sg.Tanh()
            model = sg.Sequential(sg.Linear(1, 3), hidden, sg.Linear(3, 1))
            if debug:
                stack.enter_context(sg.detect_anomaly())
                stack.enter_context(hidden.register_backward_hook(
                    lambda m, g, out: calls.append(sg.tensor_stats(g[0]))
                ))
            optimizer = sg.Adam(model.parameters(), lr=0.01)
            batches = sg.DataLoader(data, batch_size=2)
            history = sg.fit(model, batches, optimizer, sg.MSELoss(), epochs=2, max_grad_norm=0.5)
            return history.epochs, model.state_dict(), optimizer.state_dict()

    assert run(True) == run(False)
    assert len(calls) == 4 and all(stats.shape == (2, 3) for stats in calls)


@pytest.mark.parametrize("method", ["register_forward_hook", "register_backward_hook"])
def test_hook_validation_and_errors(method):
    layer = sg.ReLU()
    register = getattr(layer, method)
    with pytest.raises(TypeError, match="callable"):
        register(None)

    def fail(*args):
        raise ValueError("hook failure")

    x = sg.Tensor(2, requires_grad=True)
    with pytest.raises(ValueError, match="hook failure"), register(fail):
        layer(x).backward()
    assert sg.is_grad_enabled()
    layer(x).backward()
