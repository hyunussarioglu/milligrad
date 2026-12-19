"""Check backward rules against numerical derivatives of the forward pass."""

import math
import random
from itertools import product

import pytest

from milligrad import (
    CrossEntropyLoss, Embedding, LayerNorm, Tensor,
    TransformerEncoderBlock, scaled_dot_product_attention,
)


def gradcheck(fn, *inputs, eps=1e-5, atol=1e-7, rtol=1e-5):
    """Compare every input derivative of a smooth scalar function to a central difference."""
    # Work on independent leaves so the caller's data and gradients stay intact.
    xs = [Tensor(x, requires_grad=True) for x in inputs]
    loss = fn(*xs)
    assert loss.size == 1, f"Expected a scalar loss, got shape {loss.shape}"
    loss.backward()

    for n, x in enumerate(xs):
        assert x.grad is not None, f"Missing gradient for input {n}"
        assert x.grad.shape == x.shape, f"Wrong gradient shape for input {n}"
        for index in product(*(range(d) for d in x.shape)):
            offset = x._get_physical_index(index)
            value = x.storage[offset]
            h = eps * max(1.0, abs(value))
            try:
                x.storage[offset] = value + h
                plus = fn(*xs).item()
                x.storage[offset] = value - h
                minus = fn(*xs).item()
            finally:
                x.storage[offset] = value

            numerical = (plus - minus) / (2 * h)
            actual = x.grad[index].item()
            assert math.isfinite(actual) and math.isclose(
                actual, numerical, abs_tol=atol, rel_tol=rtol
            ), f"Input {n} at {index}: backward={actual}, central difference={numerical}"


def test_broadcast_arithmetic():
    x = Tensor([[1.5], [-0.7]])
    scale = Tensor([0.3, -0.5, 1.2])
    divisor = Tensor([[1.1, 2.0, -0.8]])
    gradcheck(lambda x, s, d: ((x * s / d) ** 2).mean(), x, scale, divisor)


@pytest.mark.parametrize("op", [Tensor.exp, Tensor.log, Tensor.tanh, Tensor.sigmoid, Tensor.sqrt, Tensor.abs])
def test_unary_on_strided_view(op):
    x = Tensor([[0.1, 0.3, 0.5, 1.2], [0.8, 1.6, 0.9, 0.4]])
    weights = Tensor([[1, -2], [3, 4]])
    gradcheck(lambda x: (op(x.transpose(0, 1)[1::2, ::-1]) * weights).sum(), x)


def test_batched_matmul_with_shared_weights():
    x = Tensor([[[1, 2, -1], [0, 3, 1]], [[-1, 1, 0], [2, -3, 1]]])
    w = Tensor([[[0.5, -1], [0.3, 0.8], [-0.4, 0.1]]])
    gradcheck(lambda x, w: ((x @ w) ** 2).mean(), x, w)


@pytest.mark.parametrize("reduce", [Tensor.sum, Tensor.mean, Tensor.max, Tensor.min])
def test_multi_axis_reduction(reduce):
    # Each reduction group has a unique minimum and maximum.
    x = Tensor([[[1, -3], [2, 4]], [[5, 0], [-1, 3]]])
    gradcheck(lambda x: (reduce(x, axis=(0, -1)) ** 2).sum(), x)


def test_softmax_across_rows():
    x = Tensor([[0.5, 2], [-1, 1.5], [3, 0]])
    weights = Tensor([[1, -2], [3, 4], [-0.8, 0.7]])
    gradcheck(lambda x: (x.softmax(axis=0) * weights).sum(), x)


def test_causal_attention_inputs():
    q = Tensor([[0.3, -0.6], [0.8, 0.5], [-1, 0.2]])
    k = Tensor([[0.7, 0.2], [-0.3, 0.9], [0.2, -0.4]])
    v = Tensor([[0.4, -0.5], [-1, 0.6], [0.3, 0.7]])

    def loss(q, k, v):
        return (scaled_dot_product_attention(q, k, v, causal=True) ** 2).mean()

    gradcheck(loss, q, k, v)


def test_two_head_encoder_input(monkeypatch):
    # Fix the projections away from ReLU kinks without changing the global RNG state.
    monkeypatch.setattr(random, "uniform", random.Random(10).uniform)
    block = TransformerEncoderBlock(embed_dim=4, num_heads=2, ff_dim=3)
    x = Tensor([[[0.2, -0.7, 1.1, 0.4], [-0.5, 1.4, 0.3, -0.8]]])
    gradcheck(lambda x: (block(x) ** 2).mean(), x)


def test_layer_norm_across_trailing_dimensions():
    layer = LayerNorm((2, 2), elementwise_affine=False)
    x = Tensor([[[1, -3], [2, 4]], [[5, 0], [-1, 3]]])
    weights = Tensor([[1, -2], [3, 4]])
    gradcheck(lambda x: (layer(x) * weights).sum(), x)


def test_repeated_embedding_lookup():
    layer = Embedding(3, 2)
    ids = Tensor([2, 0, 2])

    def loss(weight):
        layer.weight = weight
        return (layer(ids) ** 2).sum()

    gradcheck(loss, Tensor([[1, 0.2], [-1, 0.5], [3, -2]]))


def test_classifier_loss():
    labels = Tensor([2, 0])
    x = Tensor([[0.6, -0.1], [-0.3, 0.8]])
    w = Tensor([[0.3, -0.4, 0.8], [0.1, 0.7, -0.5]])
    bias = Tensor([0.1, -0.2, 0.3])

    def loss(x, w, bias):
        logits = (x @ w + bias).tanh()
        return CrossEntropyLoss()(logits, labels)

    gradcheck(loss, x, w, bias)
