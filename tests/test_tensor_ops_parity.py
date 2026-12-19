"""Optional float64 PyTorch comparisons for tensor operations and gradients."""

import operator

import pytest

import milligrad as mg

torch = pytest.importorskip("torch", minversion="2.0")


def pair(values):
    return mg.Tensor(values, requires_grad=True), torch.tensor(
        values, dtype=torch.float64, requires_grad=True
    )


def assert_close(actual, expected):
    values = torch.tensor(actual.to_list(), dtype=torch.float64)
    torch.testing.assert_close(values, expected, atol=1e-12, rtol=1e-12)


def check_gradients(actual, expected, *inputs):
    assert_close(actual, expected)
    # Distinct upstream weights reveal misplaced or incorrectly summed gradients.
    weights = torch.arange(1, expected.numel() + 1, dtype=torch.float64).reshape_as(expected)
    (actual * mg.Tensor(weights.tolist())).sum().backward()
    expected.backward(weights)
    for x, ref in inputs:
        assert_close(x.grad, ref.grad)


TIES = [[1, -2, -2, 9], [3, -2, 9, 7], [9, -2, 5, 9]]


@pytest.mark.parametrize("name", ["sum", "mean"])
@pytest.mark.parametrize("axis, keepdim", [(None, False), (1, False), ((0, -1), True)])
def test_strided_reductions(name, axis, keepdim):
    x, ref = pair([TIES, TIES])
    actual = getattr(x.transpose(1, 2), name)(axis=axis, keepdim=keepdim)
    expected = getattr(ref.transpose(1, 2), name)(dim=axis, keepdim=keepdim)
    check_gradients(actual, expected, (x, ref))


@pytest.mark.parametrize("axis, keepdim", [(None, False), (0, True), (-1, False), ((0, -1), True)])
def test_min_shares_gradients_at_ties(axis, keepdim):
    x, ref = pair([TIES, TIES])
    actual = x.transpose(1, 2).min(axis=axis, keepdim=keepdim)
    expected = ref.transpose(1, 2).amin(dim=axis, keepdim=keepdim)
    check_gradients(actual, expected, (x, ref))


@pytest.mark.parametrize("axis, keepdim", [(None, False), (None, True), (0, True), (-1, False)])
def test_argmax_picks_first_logical_index(axis, keepdim):
    x, ref = pair(TIES)
    indices = x.transpose(0, 1).argmax(axis=axis, keepdim=keepdim)
    expected = ref.transpose(0, 1).argmax(dim=axis, keepdim=keepdim)
    assert isinstance(indices, mg.Tensor)
    assert not indices.requires_grad and not indices._prev
    assert indices.shape == tuple(expected.shape)
    assert indices.to_list() == expected.tolist()


@pytest.mark.parametrize("op, values", [
    (abs, [[-2, 0], [1, -0.5]]),
    (lambda x: x.abs(), [[-2, 0], [1, -0.5]]),
    (lambda x: x.sqrt(), [[0.5, 2], [4, 1.25]]),
], ids=["abs", "method-abs", "sqrt"])
def test_unary(op, values):
    x, ref = pair(values)
    check_gradients(op(x.transpose(0, 1)), op(ref.transpose(0, 1)), (x, ref))


@pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul, operator.truediv])
@pytest.mark.parametrize("views", [
    lambda x, y: (x, y),
    lambda x, y: (x[1:], y[:-1]),
    lambda x, y: (x[:, ::2], y[:, 1::2]),
    lambda x, y: (x[:, :1], y[-1]),
    lambda x, y: (x, y[1, 2]),
], ids=["dense", "offset", "strided", "row-column", "scalar"])
def test_binary(op, views):
    x, a = pair(TIES)
    y, b = pair([[2, -1, 3, 4], [3, 4, -2, 0.5], [-5, 2, 1, 6]])
    check_gradients(op(*views(x, y)), op(*views(a, b)), (x, a), (y, b))


def test_batched_strided_matmul():
    x, a = pair(torch.arange(30).reshape(2, 3, 5).tolist())
    y, b = pair(torch.arange(20).reshape(1, 5, 4).tolist())

    def product(left, right):
        return left[:, :, 1:].transpose(1, 2) @ right[:, 1:4, ::2]

    check_gradients(product(x, y), product(a, b), (x, a), (y, b))
