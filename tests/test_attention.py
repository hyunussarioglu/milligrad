"""Attention weights, gradients, head layout and causal masking."""

import math
import random

import pytest

from milligrad import (
    MultiHeadAttention, Tensor, TransformerEncoderBlock, no_grad,
    scaled_dot_product_attention,
)


def test_attention_scales_by_key_width_and_normalizes_over_keys():
    q = Tensor([[0, 0], [math.sqrt(2), 0]])
    k = Tensor([[0, 0], [math.log(3), 0]])
    # Identity values expose the attention probabilities directly.
    weights = scaled_dot_product_attention(q, k, Tensor([[1, 0], [0, 1]]))
    assert weights[0].to_list() == [0.5, 0.5]
    assert weights[1].to_list() == pytest.approx([0.25, 0.75])


@pytest.mark.parametrize("causal, expected", [(False, 10), (True, 1)])
def test_scaling_prevents_overflow_in_the_unscaled_dot_product(causal, expected):
    q = Tensor([[1e154, 1e154]])
    k = Tensor([[1, 0], [1e154, 1e154]])
    v = Tensor([[1], [10]])
    assert scaled_dot_product_attention(q, k, v, causal=causal).item() == expected


def test_causal_mask_excludes_a_large_future_score_before_softmax():
    q = Tensor([[1], [1]], requires_grad=True)
    k = Tensor([[0], [0], [1e6]], requires_grad=True)
    v = Tensor([[3], [9], [100]], requires_grad=True)
    out = scaled_dot_product_attention(q, k, v, causal=True)
    assert out.to_list() == [[3], [6]]
    out.sum().backward()
    assert q.grad.to_list() == [[0], [0]]
    assert k.grad.to_list() == [[-1.5], [1.5], [0]]
    assert v.grad.to_list() == [[1.5], [0.5], [0]]


def test_attention_dropout_masks_whole_values_per_query(monkeypatch):
    draws = iter([0.1, 0.9, 0.8, 0.3])
    monkeypatch.setattr(random, "random", lambda: next(draws))
    q = k = Tensor.zeros((2, 1))
    v = Tensor([[1, 2], [3, 4]], requires_grad=True)
    out = scaled_dot_product_attention(q, k, v, dropout_p=0.5)
    assert out.to_list() == [[3, 4], [1, 2]]
    out[0].sum().backward()
    assert v.grad.to_list() == [[0, 0], [1, 1]]


def test_empty_keys_give_zero_output_and_gradients():
    q = Tensor.ones((2, 3))
    q.requires_grad = True
    k, v = Tensor.zeros((0, 3)), Tensor.zeros((0, 1))
    out = scaled_dot_product_attention(q, k, v, causal=True)
    assert out.to_list() == [[0], [0]]
    out.sum().backward()
    assert q.grad.to_list() == [[0, 0, 0], [0, 0, 0]]


def test_unbatched_cross_attention_has_independent_heads():
    layer = MultiHeadAttention(2, 2, dropout=1)
    for proj in (layer.q_proj, layer.k_proj, layer.v_proj, layer.out_proj):
        proj.w = Tensor([[1, 0], [0, 1]], requires_grad=True)

    query = Tensor([[1, 1]])
    key = Tensor([[0, math.log(3)], [math.log(3), 0]])
    value = Tensor([[1, 2], [5, 6]], requires_grad=True)
    assert layer(query, key, value).to_list() == [[0, 0]]
    layer.eval()
    out = layer(query, key, value)
    assert out.shape == query.shape
    assert out[0].to_list() == pytest.approx([4, 3])
    out.sum().backward()
    assert value.grad[0].to_list() == pytest.approx([0.25, 0.75])
    assert value.grad[1].to_list() == pytest.approx([0.75, 0.25])


def test_causal_block_matches_prefix_and_blocks_future_gradients():
    block = TransformerEncoderBlock(4, 2, dropout=0.4, causal=True).eval()
    x = Tensor([[[1, 2, 3, 4], [3, 1, 2, 1], [-2, 4, 0, 3]]], requires_grad=True)
    y = block(x)
    with no_grad():
        prefix = block(x[:, :2])
    assert not prefix.requires_grad
    assert prefix.to_list() == y[:, :2].to_list()
    y[:, :2].sum().backward(retain_graph=False)
    assert x.grad[0, 2].to_list() == [0, 0, 0, 0]
    assert len(block.parameters()) == 16
    assert all(p.grad is not None and p.grad.shape == p.shape for p in block.parameters())


def test_residual_paths_survive_full_dropout():
    block = TransformerEncoderBlock(2, 1, dropout=1)
    x = Tensor([[1, 2], [-1, 3]], requires_grad=True)
    y = block(x)
    assert y.to_list() == x.to_list()
    y.sum().backward()
    assert x.grad.to_list() == [[1, 1], [1, 1]]


@pytest.mark.parametrize("q,k,v", [
    ((2,), (1, 2), (1, 2)),        # missing sequence dimension
    ((1, 0), (1, 0), (1, 2)),      # no scale for an empty feature axis
    ((1, 2), (1, 3), (1, 2)),      # mismatched query/key widths
    ((1, 2), (2, 2), (1, 2)),      # mismatched key/value lengths
    ((2, 1, 2), (3, 1, 2), (1, 2)),  # incompatible batches
])
def test_invalid_attention_shapes(q, k, v):
    with pytest.raises(ValueError):
        scaled_dot_product_attention(Tensor.zeros(q), Tensor.zeros(k), Tensor.zeros(v))


@pytest.mark.parametrize("width,heads", [(0, 2), (4, 0), (5, 2), (2, 1.5), (True, 1)])
def test_invalid_heads(width, heads):
    with pytest.raises(ValueError):
        MultiHeadAttention(width, heads)


def test_invalid_module_inputs():
    layer = MultiHeadAttention(4, 2)
    x = Tensor.ones((2, 3, 4))
    with pytest.raises(ValueError, match="both"):
        layer(x, x)
    with pytest.raises(ValueError, match="batch"):
        layer(x, x[0], x[0])
    with pytest.raises(ValueError, match="Expected"):
        layer(x[:, :, :2])
    with pytest.raises(ValueError, match="ff_dim"):
        TransformerEncoderBlock(4, 2, ff_dim=0)


def test_causal_flag_requires_a_boolean():
    x = Tensor.ones((2, 4))
    with pytest.raises(TypeError, match="causal"):
        scaled_dot_product_attention(x, x, x, causal="false")
    with pytest.raises(TypeError, match="causal"):
        MultiHeadAttention(4, 2, causal="false")
