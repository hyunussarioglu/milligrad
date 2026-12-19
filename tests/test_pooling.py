"""Pooling windows, boundary conditions and backward scatter."""

import math

import pytest

from milligrad import Tensor, no_grad
from milligrad.nn import AvgPool2d, MaxPool2d


def test_overlapping_max_windows_choose_the_first_tied_pixel():
    x = Tensor([[[2, 5, 5], [1, 5, 3], [2, 1, 4]]], requires_grad=True)
    out = MaxPool2d(2, stride=1)(x)
    assert out.to_list() == [[[5, 5], [5, 5]]]
    loss = (out * Tensor([[[1, 2], [3, 4]]])).sum()
    loss.backward()
    assert x.grad.to_list() == [[[0, 3, 0], [0, 7, 0], [0, 0, 0]]]
    loss.backward()
    assert x.grad.to_list() == [[[0, 6, 0], [0, 14, 0], [0, 0, 0]]]


def test_max_padding_never_wins_and_dilation_can_skip_every_pixel():
    x = Tensor([[[-math.inf]]], requires_grad=True)
    out = MaxPool2d(2, padding=1, stride=1)(x)
    assert out.to_list() == [[[-math.inf] * 2] * 2]
    out.sum().backward()
    assert x.grad.item() == 4

    x = Tensor([[[3]]], requires_grad=True)
    out = MaxPool2d((1, 2), padding=(0, 1), dilation=(1, 2))(x)
    assert out.item() == -math.inf
    out.backward()
    assert x.grad.item() == 0


def test_max_dilation_and_nan_indices():
    x = Tensor([[[1, 8, 2], [math.nan, 3, math.nan]]], requires_grad=True)
    out = MaxPool2d((1, 2), dilation=(1, 2))(x)
    assert out[0, 0, 0].item() == 2
    assert math.isnan(out[0, 1, 0].item())
    out.sum().backward()
    assert x.grad.to_list() == [[[0, 0, 1], [0, 0, 1]]]


@pytest.mark.parametrize("include, corner, edge, slope", [(True, 2, 3, 1), (False, 8, 6, 2.25)])
def test_average_padding_divisor_is_used_in_both_directions(include, corner, edge, slope):
    x = Tensor([[[8, 4], [2, 6]]], requires_grad=True)
    y = AvgPool2d(2, stride=1, padding=1, count_include_pad=include)(x)
    assert y.shape == (1, 3, 3)
    assert y[0, 0, :2].to_list() == [corner, edge]
    assert y[0, 1, 1].item() == 5
    y.sum().backward()
    assert x.grad.to_list() == [[[slope, slope], [slope, slope]]]


@pytest.mark.parametrize("pool, expected, gradient", [
    (MaxPool2d, [[3, 2], [6, 5]], [0, 1, 1]),
    (AvgPool2d, [[2.5, 1.5], [5.5, 4.5]], [0.5, 1, 0.5]),
])
def test_pooling_offset_and_reversed_views(pool, expected, gradient):
    x = Tensor([[[9, 8, 7]], [[1, 2, 3]], [[4, 5, 6]]], requires_grad=True)
    layer = pool((1, 2), stride=1)
    y = layer(x[1:, :, ::-1])
    assert y.to_list() == [[row] for row in expected]
    y.sum().backward()
    assert x.grad.to_list() == [[[0, 0, 0]], [gradient], [gradient]]
    with no_grad():
        out = layer(x[1:])
    assert out.to_list() == [[list(reversed(row))] for row in expected]
    assert not out.requires_grad and not out._prev


@pytest.mark.parametrize("pool", [MaxPool2d, AvgPool2d])
def test_pooling_default_stride_and_empty_batch(pool):
    layer = pool((2, 3))
    assert layer.parameters() == []
    assert layer(Tensor.ones((2, 3, 5, 7))).shape == (2, 3, 2, 2)
    x = Tensor([], (0, 3, 5, 7), requires_grad=True)
    out = layer(x)
    assert out.shape == (0, 3, 2, 2)
    out.sum().backward()
    assert x.grad.shape == x.shape


@pytest.mark.parametrize("pool", [MaxPool2d, AvgPool2d])
def test_reject_bad_settings_and_incompatible_shapes(pool):
    for options in (dict(kernel_size=True), dict(kernel_size=(1,)), dict(kernel_size=2, stride=0),
                    dict(kernel_size=2, padding=-1), dict(kernel_size=(2, 3), padding=(0, 2))):
        with pytest.raises(ValueError):
            pool(**options)
    for shape in ((3, 3), (1, 2, 3, 4, 5), (2, 0, 3, 3), (3, 0, 4), (1, 2, 1)):
        with pytest.raises(ValueError):
            pool(2)(Tensor.zeros(shape))


def test_reject_invalid_dilation_and_count_include_pad():
    with pytest.raises(ValueError):
        MaxPool2d(2, dilation=(1, 0))
    with pytest.raises(TypeError):
        AvgPool2d(2, count_include_pad=1)
