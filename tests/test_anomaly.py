"""Anomaly reports should identify the source without changing ordinary training."""

import asyncio
import math

import pytest

import stdgrad as sg


def test_forward_error_includes_user_site_shape_and_logical_index():
    x = sg.Tensor([[4, -1], [9, 16]], requires_grad=True)
    with pytest.raises(RuntimeError) as error, sg.detect_anomaly():
        x.transpose(0, 1).log()
    message = str(error.value)
    assert "Forward Log" in message and "nan at index (1, 0) of shape (2, 2)" in message
    assert "test_anomaly.py:" in message and "test_forward_error" in message
    assert not sg.is_anomaly_enabled()


def test_anomaly_checks_are_optional_and_can_be_suspended():
    x = sg.Tensor(1, requires_grad=True)
    assert math.isinf((x / 0).item())
    with sg.detect_anomaly():
        with sg.detect_anomaly(False):
            assert not sg.is_anomaly_enabled()
            assert math.isinf((x / 0).item())
        with sg.no_grad():
            assert math.isinf((x / 0).item())
        with pytest.raises(RuntimeError, match="Forward /.*inf"):
            x / 0
    with pytest.raises(TypeError, match="boolean"), sg.detect_anomaly(1):
        pass


def test_backward_points_back_to_finite_forward_result():
    x = sg.Tensor([1, 0], requires_grad=True)

    def transform():
        return x.sqrt().sum()

    with sg.detect_anomaly():
        loss = transform()
        assert loss.item() == 1
        with pytest.raises(RuntimeError, match=r"Backward Sqrt input 0.*inf at index \(1,\).*in transform"):
            loss.backward()
        assert sg.is_grad_enabled()


def test_check_backward_on_an_existing_graph():
    x = sg.Tensor(0, requires_grad=True)
    y = x.sqrt()
    with pytest.raises(RuntimeError, match="Backward Sqrt") as error, sg.detect_anomaly():
        y.backward()
    assert "forward at" not in str(error.value)
    y.backward()
    assert math.isinf(x.grad.item())


def test_annotate_arithmetic_exceptions_only_in_debug_mode():
    with pytest.raises(OverflowError):
        sg.Tensor(1000).exp()
    x = sg.Tensor(0, requires_grad=True)
    with sg.detect_anomaly():
        with pytest.raises(RuntimeError, match="Forward Exp.*test_anomaly.py") as error:
            sg.Tensor(1000).exp()
        assert isinstance(error.value.__cause__, OverflowError)
        with pytest.raises(RuntimeError, match="complex"):
            sg.Tensor(-1) ** 0.5
        with pytest.raises(RuntimeError, match=r"Backward \^0.5.*test_anomaly.py") as error:
            (x ** 0.5).backward()
        assert isinstance(error.value.__cause__, ZeroDivisionError)


def test_anomaly_context_is_local_to_each_task():
    async def check(enabled):
        with sg.detect_anomaly(enabled):
            await asyncio.sleep(0)
            return sg.is_anomaly_enabled()

    async def both():
        return await asyncio.gather(check(True), check(False))

    assert asyncio.run(both()) == [True, False]


def test_causal_mask_does_not_trigger_anomaly_or_disable_other_checks():
    with sg.seeded(7), sg.detect_anomaly():
        layer = sg.MultiHeadAttention(4, 2, causal=True)
        x = sg.Tensor.ones((2, 3, 4))
        layer(x).sum().backward(retain_graph=False)
        assert all(s is not None and not s.nonfinite for s in sg.gradient_stats(layer).values())
        with pytest.raises(RuntimeError, match="Forward"):
            layer(x * math.nan)
