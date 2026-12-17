"""Gradient recording, inference, and detached tensor views."""

import asyncio

import pytest

from milligrad import Linear, Tensor, is_grad_enabled, no_grad


def assert_untracked(tensor):
    assert not tensor.requires_grad
    assert not tensor._prev
    assert not tensor._op
    assert tensor._backward is None


def test_nested_no_grad_restores_mode_after_exception():
    assert is_grad_enabled()
    with pytest.raises(ValueError, match="inference"):
        with no_grad():
            with no_grad():
                assert not is_grad_enabled()
            assert not is_grad_enabled()
            raise ValueError("inference")
    assert is_grad_enabled()


def test_grad_mode_is_local_to_each_async_task():
    async def read_mode():
        return is_grad_enabled()

    async def run():
        training = asyncio.create_task(read_mode())
        with no_grad():
            inference = asyncio.create_task(read_mode())
            assert await training
        assert not await inference
        assert is_grad_enabled()

    asyncio.run(run())


def test_async_no_grad_decorator_stays_active_across_await():
    @no_grad()
    async def predict(x):
        await asyncio.sleep(0)
        return x * 2

    async def run():
        out = await predict(Tensor(2, requires_grad=True))
        assert_untracked(out)
        assert is_grad_enabled()

    asyncio.run(run())


def test_no_grad_preserves_existing_graph_and_explicit_leaf():
    x = Tensor(2, requires_grad=True)
    square = x * x
    with no_grad():
        y = Tensor(3, requires_grad=True)
        assert square.requires_grad and y.requires_grad
        assert_untracked(square * y)
    (square + y).backward()
    assert x.grad.item() == 4
    assert y.grad.item() == 1


@pytest.mark.parametrize("operation", [
    lambda x: x[1:], lambda x: x.transpose(0, 1), lambda x: x.reshape((4,)),
    Tensor.contiguous, Tensor.tanh, Tensor.max, lambda x: x + 1, lambda x: x @ x,
], ids=["slice", "transpose", "reshape", "contiguous", "tanh", "max", "add", "matmul"])
def test_operations_record_only_when_needed_and_enabled(operation):
    x = Tensor([[1, 2], [3, 4]], requires_grad=True).transpose(0, 1)
    tracked = operation(x)
    assert tracked.requires_grad and tracked._prev and tracked._op
    assert_untracked(operation(x.detach()))
    with no_grad():
        assert_untracked(operation(x))


def test_no_grad_decorator_allows_training_after_prediction():
    model = Linear(2, 1)
    x = Tensor([[2, 3]])

    @no_grad()
    def predict():
        return model(x)

    prediction = predict()
    assert_untracked(prediction)
    output = model(x)
    assert prediction.to_list() == output.to_list()
    output.sum().backward()
    assert model.w.grad.to_list() == [[2], [3]]
    assert model.b.grad.to_list() == [1]


def test_detached_view_shares_layout_and_can_become_an_independent_leaf():
    x = Tensor([[1, 2, 3], [4, 5, 6]], requires_grad=True)
    view = x[:, 2:0:-1]
    leaf = view.detach()
    assert_untracked(leaf)
    assert leaf.storage is view.storage
    assert (leaf.shape, leaf.strides, leaf.offset) == (view.shape, view.strides, view.offset)

    leaf.requires_grad = True
    (leaf ** 2).sum().backward()
    assert leaf.grad.to_list() == [[6, 4], [12, 10]]
    assert view.grad is None and x.grad is None
    view.sum().backward()
    assert x.grad.to_list() == [[0, 1, 1], [0, 1, 1]]


def test_detach_blocks_only_one_branch():
    x = Tensor(3, requires_grad=True)
    y = x * x
    (y * y.detach()).backward()
    assert y.grad.item() == 9
    assert x.grad.item() == 54


@pytest.mark.parametrize("target", ["input", "output"])
def test_mutation_through_detach_cannot_silently_change_backward(target):
    x = Tensor(2, requires_grad=True)
    y = x * x if target == "input" else x.tanh()
    alias = (x if target == "input" else y).detach()
    alias.storage[0] = 3
    with pytest.raises(RuntimeError, match="modified"):
        y.backward()
    assert x.grad is None
    assert is_grad_enabled()
