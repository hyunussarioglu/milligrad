"""Pointwise values and gradients should depend only on logical input elements."""

from itertools import product
import math
import operator
import random
import sys

import pytest

from milligrad import Tensor


def flat(t):
    """Read one index at a time, independently of the optimized traversal."""
    return [t[index].item() for index in product(*(range(d) for d in t.shape))]


@pytest.mark.parametrize("op, partials", [
    (operator.add, lambda a, b: (1, 1)),
    (operator.sub, lambda a, b: (1, -1)),
    (operator.mul, lambda a, b: (b, a)),
    (operator.truediv, lambda a, b: (1 / b, -a / b**2)),
])
@pytest.mark.parametrize("left, right", [
    (Tensor([2, -3, 6]), Tensor([4, -2, 2])),
    (Tensor([9, 2, -3, 6, 7])[1:4], Tensor([8, 9, 4, -2, 2, 8])[2:5]),
    (Tensor([9, 2, -3, 6], (2, 3), strides=(0, -1), offset=3),
     Tensor([8, 4, -2], (2, 3), strides=(-1, 0), offset=2)),
], ids=["dense", "contiguous-offsets", "negative-and-zero-strides"])
def test_equal_shape_views(op, partials, left, right):
    x, y = left.detach(), right.detach()
    x.requires_grad = y.requires_grad = True
    before = x.storage.data[:], y.storage.data[:]
    pairs = list(zip(flat(x), flat(y)))
    weights = list(range(1, x.size + 1))
    out = op(x, y)
    assert out.shape == x.shape
    assert flat(out) == [op(a, b) for a, b in pairs]
    (out * Tensor(weights, out.shape)).sum().backward()
    dx, dy = zip(*(partials(a, b) for a, b in pairs))
    for t, slopes in ((x, dx), (y, dy)):
        assert t.grad.shape == t.shape
        assert flat(t.grad) == pytest.approx([w * slope for w, slope in zip(weights, slopes)])
    out.storage[0] = -100
    assert (x.storage.data, y.storage.data) == before


@pytest.mark.parametrize("row_shape", [(2,), (1, 2)])
@pytest.mark.parametrize("op, values, dx, dy", [
    (operator.add, [[3, 4], [5, 6]], [4, 6], [[3], [7]]),
    (operator.sub, [[-1, 0], [-3, -2]], [4, 6], [[-3], [-7]]),
    (operator.mul, [[2, 4], [4, 8]], [14, 20], [[5], [11]]),
    (operator.truediv, [[0.5, 1], [0.25, 0.5]], [1.25, 2], [[-1.25], [-0.6875]]),
])
def test_broadcast_row_and_column(row_shape, op, values, dx, dy):
    x = Tensor([1, 2], row_shape, requires_grad=True)
    y = Tensor([[2], [4]], requires_grad=True)
    out = op(x, y)
    assert out.to_list() == values
    (out * Tensor([[1, 2], [3, 4]])).sum().backward()
    assert x.grad.to_list() == Tensor(dx, row_shape).to_list()
    assert y.grad.to_list() == dy


def test_scalar_view_on_either_side():
    x = Tensor([9, 2], requires_grad=True)[1]
    y = Tensor([1, 4], requires_grad=True)
    out = (x + y) + (y * x) + (x / y) + (y / x)
    assert out.to_list() == [7.5, 16.5]
    out.sum().backward()
    assert x.grad.shape == () and x.grad.item() == 7
    assert y.grad.to_list() == [1.5, 3.375]


def test_broadcast_traversal_does_not_recurse_per_axis():
    singleton_axes = (1,) * sys.getrecursionlimit()
    x = Tensor([10, 20], (2,) + singleton_axes)
    y = Tensor([1, 2], singleton_axes + (2,))
    assert (x + y).reshape((2, 2)).to_list() == [[11, 12], [21, 22]]


def test_subtract_sequence_as_values():
    x = Tensor([[2, 5], [3, 4]])
    assert (x - [1, 2]).to_list() == [[1, 3], [2, 2]]
    assert (10 - x).to_list() == [[8, 5], [7, 6]]


@pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul, operator.truediv])
def test_empty_middle_axis(op):
    x = Tensor([], (2, 0, 3), requires_grad=True)
    y = Tensor([1, 2, 4], requires_grad=True)
    out = op(x, y)
    assert out.shape == x.shape and out.to_list() == [[], []]
    out.sum().backward()
    assert x.grad.shape == x.shape
    assert y.grad.to_list() == [0, 0, 0]


@pytest.mark.parametrize("zero, expected", [(0.0, math.inf), (-0.0, -math.inf)])
def test_division_by_signed_zero(zero, expected):
    x = Tensor([1, -1, 0, math.nan], requires_grad=True)
    for result in (x / zero, x / Tensor([zero] * 4), x / Tensor([[zero]])):
        values = flat(result)
        assert values[:2] == [expected, -expected]
        assert all(math.isnan(v) for v in values[2:])
    (x / zero).sum().backward()
    assert x.grad[0].item() == expected


def test_reflected_division_preserves_zero_sign():
    x = Tensor([0.0, -0.0], requires_grad=True)
    out = 1.0 / x
    assert out.to_list() == [math.inf, -math.inf]
    out.sum().backward()
    assert x.grad.to_list() == [-math.inf, -math.inf]


@pytest.mark.parametrize("denominator", [1e-200, -1e200])
def test_division_gradient_when_denominator_squared_is_out_of_range(denominator):
    x = Tensor(abs(denominator), requires_grad=True)
    y = Tensor(denominator, requires_grad=True)
    (x / y).backward()
    assert x.grad.item() == pytest.approx(1 / denominator, rel=1e-12, abs=0)
    assert y.grad.item() == pytest.approx(-1 / abs(denominator), rel=1e-12, abs=0)


def test_flat_data_and_shape_are_copied():
    data, shape = [1.0, 2.0], [2]
    x = Tensor(data, shape)
    data[0] = shape[0] = 5
    x.storage[1] = 8
    assert data == [5, 2] and x.shape == (2,) and x.to_list() == [1, 8]


@pytest.mark.parametrize("factory, draw", [
    (Tensor.zeros, lambda rng: 0.0),
    (Tensor.ones, lambda rng: 1.0),
    (Tensor.randn, lambda rng: rng.gauss(0, 1)),
    (lambda shape: Tensor.uniform(shape, -2, 5), lambda rng: rng.uniform(-2, 5)),
], ids=["zeros", "ones", "randn", "uniform"])
def test_factory_values_and_storage(factory, draw, monkeypatch):
    rng = random.Random(13)
    monkeypatch.setattr(random, "gauss", rng.gauss)
    monkeypatch.setattr(random, "uniform", rng.uniform)
    shape = [2, 3]
    x, y = factory(shape), factory(iter(shape))
    reference = random.Random(13)
    assert x.to_list() == [[draw(reference) for _ in range(3)] for _ in range(2)]
    assert y.shape == (2, 3) and len(y.storage) == y.size
    original = y.to_list()
    shape[0] = 7
    x.storage[0] = 100
    assert x.shape == y.shape == (2, 3) and y.to_list() == original
    assert factory(()).shape == ()
    assert factory((2, 0, 3)).to_list() == [[], []]
