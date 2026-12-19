"""Grouped 2D cross-correlation and its backward pass."""

from milligrad._spatial import _image_shape, _windows
from milligrad.engine import Storage, Tensor


def _flat(tensor: Tensor) -> list[float]:
    """Use dense storage directly, materializing only nontrivial views."""
    values = tensor._values()
    return values if isinstance(values, list) else list(values)


def _conv2d(x: Tensor, weight: Tensor, stride: tuple, padding: tuple,
            dilation: tuple, groups: int) -> Tensor:
    batch, channels, height, width = _image_shape(x)
    filters, group_channels, kh, kw = weight.shape
    if channels != groups * group_channels:
        raise ValueError(f"Conv2d expected {groups * group_channels} channels, got {channels}")
    (oh, ow), windows = _windows((height, width), (kh, kw), stride, padding, dilation)
    shape = x.shape[:-3] + (filters, oh, ow)
    filters_per_group = filters // groups

    def planes():
        # Each filter sees the same contiguous block of channels throughout its group.
        for n in range(batch):
            for f in range(filters):
                first = (f // filters_per_group) * group_channels
                dst = (n * filters + f) * oh * ow
                for c in range(group_channels):
                    src = (n * channels + first + c) * height * width
                    kernel = (f * group_channels + c) * kh * kw
                    yield src, kernel, dst

    # Reuse the spatial windows across all planes. Omitted pixels are zero padding.
    inputs, weights = _flat(x), _flat(weight)
    data = [0.0] * (batch * filters * oh * ow)
    for src, kernel, dst in planes():
        for pos, window in enumerate(windows):
            total = data[dst + pos]
            for k, pixel in window:
                total += inputs[src + pixel] * weights[kernel + k]
            data[dst + pos] = total
    out = Tensor(Storage(data), shape)

    def _backward(out):
        dy = _flat(out.grad)
        dx = [0.0] * x.size if x.requires_grad else None
        dw = [0.0] * weight.size if weight.requires_grad else None
        # Overlapping windows and repeated uses of each filter contribute additively.
        for src, kernel, dst in planes():
            for pos, window in enumerate(windows):
                grad = dy[dst + pos]
                for k, pixel in window:
                    if dx is not None:
                        dx[src + pixel] += grad * weights[kernel + k]
                    if dw is not None:
                        dw[kernel + k] += grad * inputs[src + pixel]
        if dx is not None:
            x._accumulate_grad(Tensor(Storage(dx), x.shape))
        if dw is not None:
            weight._accumulate_grad(Tensor(Storage(dw), weight.shape))

    return out._record("Conv2d", (x, weight), _backward, save=(x, weight))
