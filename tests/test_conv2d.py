"""Convolution geometry, overlapping gradients and parameter ownership."""

import math

import pytest

from milligrad import Tensor, no_grad
from milligrad.nn import Conv2d


def test_unbatched_cross_correlation_and_overlapping_input_gradients():
    layer = Conv2d(1, 1, 2)
    layer.weight = Tensor([1, 2, 3, 4], (1, 1, 2, 2), requires_grad=True)
    layer.bias.storage[0] = 5
    x = Tensor(list(range(1, 10)), (1, 3, 3), requires_grad=True)
    y = layer(x)
    assert y.to_list() == [[[42, 52], [72, 82]]]

    loss = (y * Tensor([[1, 2], [3, 4]])).sum()
    loss.backward()
    assert x.grad.to_list() == [[[1, 4, 4], [6, 20, 16], [9, 24, 16]]]
    assert layer.weight.grad.to_list() == [[[[37, 47], [67, 77]]]]
    assert layer.bias.grad.to_list() == [10]
    loss.backward(retain_graph=False)
    assert x.grad[0, 1, 1].item() == 40
    assert layer.weight.grad[0, 0, 1, 1].item() == 154
    assert layer.bias.grad.item() == 20


def test_two_groups_route_channel_blocks_and_share_filters_across_images():
    layer = Conv2d(4, 4, 1, groups=2, bias=False)
    layer.weight = Tensor([1, 2, 2, -1, -1, 1, 3, 2], (4, 2, 1, 1), requires_grad=True)
    x = Tensor([1, 2, 3, 4, -1, 0, 1, 1], (2, 4, 1, 1), requires_grad=True)
    y = layer(x)
    assert y[:, :, 0, 0].to_list() == [[5, 0, 1, 17], [-1, -2, 0, 5]]
    y.sum().backward()
    assert x.grad[:, :, 0, 0].to_list() == [[3, 1, 2, 3]] * 2
    assert layer.weight.grad[:, :, 0, 0].to_list() == [[0, 2], [0, 2], [4, 5], [4, 5]]
    assert layer.bias is None and layer.parameters() == [layer.weight]
    assert list(layer.state_dict()) == ["weight"]


def test_strided_input_and_filter_with_dilation_and_zero_padding():
    layer = Conv2d(1, 1, (1, 2), stride=(1, 2), padding=(0, 2), dilation=(1, 2))
    image = Tensor([9, 5, 4, 3, 2, 1, 9], (1, 1, 7), requires_grad=True)
    kernel = Tensor([9, 3, 2, 9], (1, 1, 1, 4), requires_grad=True)
    layer.weight = kernel[:, :, :, 2:0:-1]
    y = layer(image[:, :, 5:0:-1])
    # The four windows see (pad, 1), (1, 3), (3, 5), (5, pad).
    assert y.to_list() == [[[3, 11, 21, 10]]]
    y.sum().backward()
    assert image.grad.to_list() == [[[0, 5, 0, 5, 0, 5, 0]]]
    assert kernel.grad.to_list() == [[[[0, 9, 9, 0]]]]


def test_fully_padded_windows_still_contribute_to_bias():
    layer = Conv2d(1, 1, 1, padding=1)
    layer.weight.storage[0] = 3
    layer.bias.storage[0] = 1
    y = layer(Tensor([2], (1, 1, 1, 1)))
    assert y[0, 0].to_list() == [[1, 1, 1], [1, 7, 1], [1, 1, 1]]
    y.sum().backward()
    assert layer.weight.grad.item() == 2
    assert layer.bias.grad.item() == 9


def test_depthwise_initialization_and_empty_batch():
    layer = Conv2d(2, 4, (2, 3), groups=2)
    assert layer.weight.shape == (4, 1, 2, 3)
    assert all(abs(v) <= 1 / math.sqrt(6) for v in layer.weight.storage.data)
    assert layer.bias.to_list() == [0] * 4
    x = Tensor([], (0, 2, 4, 5), requires_grad=True)
    y = layer(x)
    assert y.shape == (0, 4, 3, 3)
    y.sum().backward()
    for t in [x, *layer.parameters()]:
        assert t.grad.shape == t.shape
        assert t.grad.storage.data == [0] * t.size


def test_frozen_parameters_and_no_grad():
    layer = Conv2d(1, 1, 1)
    layer.weight.storage[0] = 2
    for p in layer.parameters():
        p.requires_grad = False
    x = Tensor([1], (1, 1, 1), requires_grad=True)
    with no_grad():
        y = layer(x)
        assert not y.requires_grad and not y._prev
    layer(x).sum().backward()
    assert x.grad.item() == 2
    assert all(p.grad is None for p in layer.parameters())


@pytest.mark.parametrize("edit_weight", [True, False])
def test_modified_saved_values_fail_before_backward(edit_weight):
    layer = Conv2d(1, 1, 1)
    x = Tensor([1], (1, 1, 1), requires_grad=True)
    loss = layer(x).sum()
    (layer.weight if edit_weight else x).detach().storage[0] += 1
    with pytest.raises(RuntimeError, match="modified"):
        loss.backward()
    assert all(t.grad is None for t in [x, *layer.parameters()])


@pytest.mark.parametrize("settings", [
    {"in_channels": 0}, {"out_channels": True}, {"groups": 0},
    {"in_channels": 3, "groups": 2}, {"out_channels": 3, "groups": 2},
    {"kernel_size": (1, 0)}, {"stride": 1.5}, {"padding": -1}, {"dilation": (1,)},
])
def test_reject_invalid_settings(settings):
    args = dict(in_channels=2, out_channels=2, kernel_size=2)
    with pytest.raises(ValueError):
        Conv2d(**{**args, **settings})


@pytest.mark.parametrize("shape", [(4, 4), (1, 2, 4, 4, 1), (1, 4, 4), (2, 0, 4), (2, 2, 4)])
def test_reject_bad_rank_channels_or_insufficient_space(shape):
    with pytest.raises(ValueError):
        Conv2d(2, 2, 2, dilation=2)(Tensor.zeros(shape))
