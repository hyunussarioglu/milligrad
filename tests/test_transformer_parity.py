"""Optional float64 comparisons against PyTorch attention and encoder layers."""

import pytest

import milligrad as mg

torch = pytest.importorskip("torch", minversion="2.0")


def assert_close(actual, expected):
    values = torch.tensor(actual.to_list(), dtype=torch.float64)
    torch.testing.assert_close(values, expected, atol=1e-10, rtol=1e-9)


def compare_and_backward(actual, expected):
    assert_close(actual, expected)
    # Use a different upstream gradient at each position to expose axis mixups.
    weights = torch.arange(1, expected.numel() + 1, dtype=expected.dtype).sin().reshape_as(expected)
    (actual * mg.Tensor(weights.tolist())).sum().backward()
    expected.backward(weights)


@pytest.mark.parametrize("causal, nq, nk", [(False, 3, 5), (True, 3, 5), (True, 5, 3)])
def test_broadcast_attention(causal, nq, nk):
    generator = torch.Generator().manual_seed(321)
    shapes = [(2, 1, nq, 3), (1, 2, nk, 3), (1, 1, nk, 4)]
    refs = [torch.randn(s, generator=generator, dtype=torch.float64, requires_grad=True)
            for s in shapes]
    inputs = [mg.Tensor(t.tolist(), requires_grad=True) for t in refs]
    actual = mg.scaled_dot_product_attention(*inputs, causal=causal)
    expected = torch.nn.functional.scaled_dot_product_attention(*refs, is_causal=causal)
    compare_and_backward(actual, expected)
    for x, ref in zip(inputs, refs):
        assert_close(x.grad, ref.grad)


def parameter_pairs(block, ref, *, gradients=False):
    """Match Milligrad tensors to the corresponding PyTorch values or gradients."""
    def read(p):
        return p.grad if gradients else p

    # PyTorch packs Q, K and V together and stores every linear weight transposed.
    projections = (block.attn.q_proj, block.attn.k_proj, block.attn.v_proj)
    weights = read(ref.self_attn.in_proj_weight).chunk(3)
    biases = read(ref.self_attn.in_proj_bias).chunk(3)
    for layer, weight, bias in zip(projections, weights, biases):
        yield layer.w, weight.T
        yield layer.b, bias
    for layer, other in [(block.attn.out_proj, ref.self_attn.out_proj),
                         (block.linear1, ref.linear1), (block.linear2, ref.linear2)]:
        yield layer.w, read(other.weight).T
        yield layer.b, read(other.bias)
    for layer, other in [(block.norm1, ref.norm1), (block.norm2, ref.norm2)]:
        yield layer.weight, read(other.weight)
        yield layer.bias, read(other.bias)


def test_causal_pre_norm_encoder():
    block = mg.TransformerEncoderBlock(4, 2, ff_dim=7, causal=True)
    ref = torch.nn.TransformerEncoderLayer(
        4, 2, dim_feedforward=7, dropout=0, batch_first=True, norm_first=True, dtype=torch.float64
    )
    generator = torch.Generator().manual_seed(123)
    with torch.no_grad():
        for param in ref.parameters():
            param.uniform_(-0.5, 0.5, generator=generator)
        for param, other in parameter_pairs(block, ref):
            for i, value in enumerate(other.reshape(-1).tolist()):
                param.storage[i] = value

    src = torch.randn((2, 3, 4), generator=generator, dtype=torch.float64, requires_grad=True)
    x = mg.Tensor(src.tolist(), requires_grad=True)
    mask = torch.ones(3, 3, dtype=torch.bool).triu(1)
    compare_and_backward(block(x), ref(src, src_mask=mask))
    assert_close(x.grad, src.grad)
    pairs = list(parameter_pairs(block, ref, gradients=True))
    assert {p for p, _ in pairs} == set(block.parameters())
    for param, grad in pairs:
        assert_close(param.grad, grad)
