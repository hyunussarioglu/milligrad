"""Spatial pooling with one autograd operation per layer invocation."""

import math

from stdgrad._spatial import _image_shape, _pair, _windows
from stdgrad.engine import Storage, Tensor
from stdgrad.grad_mode import is_grad_enabled


def _pool_settings(kernel_size, stride, padding):
    kernel = _pair(kernel_size, "kernel_size")
    stride = kernel if stride is None else _pair(stride, "stride")
    padding = _pair(padding, "padding", allow_zero=True)
    if any(2 * pad > size for pad, size in zip(padding, kernel)):
        raise ValueError("Pooling padding cannot exceed half the kernel size")
    return kernel, stride, padding


def _pool2d(x: Tensor, kernel: tuple, stride: tuple, padding: tuple, *,
            maximum: bool, dilation=(1, 1), count_include_pad=True) -> Tensor:
    n, channels, h, w = _image_shape(x)
    size, windows = _windows((h, w), kernel, stride, padding, dilation)
    planes = range(n * channels)
    # Window indices refer to a logical H x W plane, even for a flipped view.
    source = x.detach().contiguous()
    data = source.storage.data
    values = []

    if maximum:
        winners: list[int | None] | None = [] if x.requires_grad and is_grad_enabled() else None
        for plane in planes:
            base = plane * h * w
            for window in windows:
                best, winner = -math.inf, None
                for _, pixel in window:
                    value = data[source.offset + base + pixel]
                    # The first maximum wins ties, including a real -inf next to padding.
                    if winner is None or value > best or math.isnan(value):
                        best, winner = value, base + pixel
                values.append(best)
                if winners is not None:
                    winners.append(winner)

        def backward(out):
            if not x.requires_grad or winners is None: return
            grad = [0.0] * x.size
            for pixel, g in zip(winners, out.grad._values()):
                if pixel is not None:  # A dilated window may contain only padding.
                    grad[pixel] += g
            x._accumulate_grad(Tensor(Storage(grad), x.shape))

    else:
        area = math.prod(kernel)
        divisors = [area if count_include_pad else len(window) for window in windows]
        for plane in planes:
            base = source.offset + plane * h * w
            for window, count in zip(windows, divisors):
                total = 0.0
                for _, pixel in window:
                    total += data[base + pixel]
                values.append(total / count)

        def backward(out):
            if not x.requires_grad: return
            grad = [0.0] * x.size
            incoming = iter(out.grad._values())
            for plane in planes:
                base = plane * h * w
                for window, count in zip(windows, divisors):
                    share = next(incoming) / count
                    for _, pixel in window:
                        grad[base + pixel] += share
            x._accumulate_grad(Tensor(Storage(grad), x.shape))

    result = Tensor(Storage(values), x.shape[:-2] + size)
    return result._record("MaxPool2d" if maximum else "AvgPool2d", (x,), backward)
