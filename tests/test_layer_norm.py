"""Layer normalization over one or more trailing dimensions."""

import math

import pytest

from milligrad.engine import Tensor
from milligrad.nn import LayerNorm


def test_affine_values_and_shared_parameter_gradients():
    layer = LayerNorm(2, eps=3)
    assert layer.normalized_shape == (2,)
    assert layer.parameters() == [layer.weight, layer.bias]
    assert all(p.requires_grad for p in layer.parameters())
    assert layer.weight.to_list() == [1, 1]
    assert layer.bias.to_list() == [0, 0]

    layer.weight.storage[0], layer.weight.storage[1] = 2, 4
    layer.bias.storage[0], layer.bias.storage[1] = 1, -2
    x = Tensor([[1, 3], [7, 5]], requires_grad=True)
    y = layer(x)
    assert y.to_list() == [[0, 0], [2, -4]]
    (y * Tensor([[1, 2], [3, 4]])).sum().backward()
    assert layer.weight.grad.to_list() == [1, -1]
    assert layer.bias.grad.to_list() == [4, 6]
    assert x.grad.to_list() == [[-1.125, 1.125], [-1.875, 1.875]]


def test_multiple_dimensions_with_large_offset_and_strided_input():
    layer = LayerNorm((2, 2), eps=4, bias=False)
    assert layer.bias is None
    assert layer.parameters() == [layer.weight]
    assert layer.weight.shape == (2, 2)
    base = Tensor([[[0, 0], [1, 5], [3, 7]], [[0, 0], [7, 3], [5, 1]]]) + 1e12
    x = base[:, 1:].transpose(1, 2)
    assert not x.is_contiguous()
    y = layer(x)
    assert y.shape == x.shape
    # The four values in each example have population variance 5.
    assert y[0].to_list() == [[-1, -1 / 3], [1 / 3, 1]]
    assert y[1].to_list() == [[1, 1 / 3], [-1 / 3, -1]]


def test_centering_preserves_a_mean_between_representable_values():
    layer = LayerNorm(2, eps=3)
    x = Tensor([1e16, 1e16 + 2], requires_grad=True)
    out = layer(x)
    assert out.to_list() == [-0.5, 0.5]
    out[0].backward()
    assert x.grad.to_list() == [0.1875, -0.1875]


def test_constant_vector_without_affine_parameters():
    layer = LayerNorm(3, elementwise_affine=False)
    assert layer.weight is None and layer.bias is None
    assert layer.parameters() == []
    x = Tensor([2, 2, 2], requires_grad=True)
    y = layer(x)
    assert y.to_list() == [0, 0, 0]
    (y * Tensor([1, 2, 3])).sum().backward()
    scale = 1 / math.sqrt(1e-5)
    assert x.grad.to_list() == pytest.approx([-scale, 0, scale])


@pytest.mark.parametrize("shape", [(), 0, -1, (2, 0), (1.5,), True])
def test_invalid_normalized_shape(shape):
    with pytest.raises(ValueError, match="normalized_shape"):
        LayerNorm(shape)


@pytest.mark.parametrize("shape", [(2,), (2, 1), (3, 2)])
def test_input_must_match_all_trailing_dimensions(shape):
    with pytest.raises(ValueError, match="shape"):
        LayerNorm((2, 3))(Tensor.ones(shape))


@pytest.mark.parametrize("eps", [0, -1, math.inf, math.nan])
def test_invalid_epsilon(eps):
    with pytest.raises(ValueError, match="eps"):
        LayerNorm(3, eps=eps)
