"""Compare a small sequence model and all its parameter gradients to PyTorch."""

import pytest

import stdgrad as sg


def test_sequence_model_matches_pytorch():
    torch = pytest.importorskip("torch")
    nn = torch.nn
    embed, norm, linear = sg.Embedding(4, 3), sg.LayerNorm(3), sg.Linear(3, 2)
    model = sg.Sequential(embed, norm, sg.Dropout(0.4), linear, sg.Softmax(dim=-1))
    model.eval()
    reference = nn.Sequential(
        nn.Embedding(4, 3), nn.LayerNorm(3), nn.Dropout(0.4), nn.Linear(3, 2), nn.Softmax(dim=-1)
    ).double().eval()

    # StdGrad stores Linear weights in (input, output) order.
    pairs = [
        (embed.weight, reference[0].weight, [1, 2, -1, 0.5, -2, 1, -1, 0.3, 2, 1, 0, 3]),
        (norm.weight, reference[1].weight, [0.7, -0.5, 1.2]),
        (norm.bias, reference[1].bias, [-0.1, 0.2, 0.5]),
        (linear.w, reference[3].weight, [0.3, -0.2, 0.6, 0.1, -0.4, 0.8]),
        (linear.b, reference[3].bias, [0.2, -0.5]),
    ]
    with torch.no_grad():
        for param, ref, values in pairs:
            for i, value in enumerate(values):
                param.storage[i] = float(value)
            data = torch.tensor(param.to_list(), dtype=torch.float64)
            ref.copy_(data.T if param is linear.w else data)

    ids = [[0, 2], [2, 1]]  # Row 2 accumulates twice, row 3 stays unused.
    actual = model(sg.Tensor(ids))
    expected = reference(torch.tensor(ids))
    torch.testing.assert_close(torch.tensor(actual.to_list(), dtype=torch.float64), expected)

    # A plain sum over softmax outputs would give zero gradients.
    weights = [[[1, -2], [0.3, 0.8]], [[-1, 0.2], [2, 0.5]]]
    (actual * sg.Tensor(weights)).sum().backward()
    (expected * torch.tensor(weights, dtype=torch.float64)).sum().backward()
    for param, ref, _ in pairs:
        grad = torch.tensor(param.grad.to_list(), dtype=torch.float64)
        torch.testing.assert_close(grad, ref.grad.T if param is linear.w else ref.grad)
