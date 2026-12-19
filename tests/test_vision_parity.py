"""Optional float64 comparisons of image layers, gradients and running statistics."""

import pytest

import milligrad as mg

torch = pytest.importorskip("torch", minversion="2.0")
nn = torch.nn


def images(shape, seed=36):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def match_parameters(layer, reference):
    generator = torch.Generator().manual_seed(17)
    with torch.no_grad():
        for param, ref in zip(layer.parameters(), reference.parameters(), strict=True):
            assert param.shape == tuple(ref.shape)
            ref.uniform_(-0.7, 0.7, generator=generator)
            for i, value in enumerate(ref.flatten().tolist()):
                param.storage[i] = value


def assert_close(actual, expected):
    # Empty batches lose their trailing dimensions when converted to nested lists.
    values = torch.tensor(actual.to_list(), dtype=torch.float64).reshape(actual.shape)
    torch.testing.assert_close(values, expected, atol=1e-10, rtol=1e-9)


def compare_and_backward(actual, expected):
    assert_close(actual, expected)
    # Distinct upstream gradients expose misplaced and overlapping windows.
    weights = images(expected.shape, seed=81)
    (actual * mg.Tensor(weights.tolist(), tuple(weights.shape))).sum().backward()
    expected.backward(weights)


def check_layer(layer, reference, data, *, transpose=False):
    layer.zero_grad()
    reference.zero_grad()
    x = mg.Tensor(data.tolist(), tuple(data.shape), requires_grad=True)
    src = data.requires_grad_()
    actual = layer(x.transpose(-2, -1) if transpose else x)
    expected = reference(src.transpose(-2, -1) if transpose else src)
    compare_and_backward(actual, expected)
    assert_close(x.grad, src.grad)
    for param, ref in zip(layer.parameters(), reference.parameters(), strict=True):
        assert_close(param.grad, ref.grad)


@pytest.mark.parametrize("shape, options", [
    ((2, 4, 5, 7), dict(kernel_size=(2, 3), stride=(2, 1), padding=(1, 2), dilation=(1, 2), groups=2)),
    ((3, 6, 7), dict(kernel_size=3, stride=2, padding=1, groups=3, bias=False)),
    ((0, 2, 3, 4), dict(kernel_size=2)),
], ids=["grouped-dilated", "unbatched-depthwise", "empty-batch"])
def test_conv2d(shape, options):
    layer = mg.Conv2d(shape[-3], 6, **options)
    reference = nn.Conv2d(shape[-3], 6, **options).double()
    match_parameters(layer, reference)
    check_layer(layer, reference, images(shape), transpose=True)


@pytest.mark.parametrize("shape", [(2, 3, 5, 6), (3, 5, 6)])
@pytest.mark.parametrize("name, options", [
    ("MaxPool2d", dict(dilation=(1, 2))),
    ("AvgPool2d", dict(count_include_pad=False)),
    ("AvgPool2d", dict(count_include_pad=True)),
])
def test_overlapping_padded_windows(shape, name, options):
    args = dict(kernel_size=(2, 3), stride=(1, 2), padding=1, **options)
    # Negative integers create ties and distinguish implicit max padding from zero.
    data = images(shape).abs().round().neg() - 1
    check_layer(getattr(mg, name)(**args), getattr(nn, name)(**args), data, transpose=True)


@pytest.mark.parametrize("shape", [(), (2, 3, 4), (0, 3, 4)])
def test_tensor_flatten_all_dimensions(shape):
    src = images(shape).requires_grad_()
    x = mg.Tensor(src.tolist(), shape, requires_grad=True)
    compare_and_backward(x.flatten(), src.flatten())
    assert_close(x.grad, src.grad)


def test_flatten_partial_view():
    check_layer(mg.Flatten(-3, -2), nn.Flatten(-3, -2), images((2, 3, 4, 5)), transpose=True)


@pytest.mark.parametrize("options", [
    dict(momentum=0.25), dict(momentum=None), dict(affine=False), dict(track_running_stats=False),
])
def test_batch_norm_training_and_evaluation(options):
    layer = mg.BatchNorm2d(3, eps=0.002, **options)
    reference = nn.BatchNorm2d(3, eps=0.002, **options).double()
    match_parameters(layer, reference)
    for step, training in enumerate((True, True, False)):
        layer.train(training)
        reference.train(training)
        data = images((2, 3, 3, 4), seed=step) * (step + 1) + step
        check_layer(layer, reference, data, transpose=True)
        if reference.track_running_stats:
            assert_close(layer.running_mean, reference.running_mean)
            assert_close(layer.running_var, reference.running_var)
            assert layer.num_batches_tracked.item() == reference.num_batches_tracked.item()
        else:
            assert layer.running_mean is layer.running_var is layer.num_batches_tracked is None


def test_image_feature_extractor():
    def model(lib):
        return lib.Sequential(
            lib.Conv2d(2, 3, 3, padding=1), lib.BatchNorm2d(3), lib.ReLU(),
            lib.MaxPool2d(2), lib.Flatten(),
        )

    layer, reference = model(mg), model(nn).double()
    match_parameters(layer, reference)
    check_layer(layer, reference, images((2, 2, 5, 6)))
