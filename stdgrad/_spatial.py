"""Shared image layouts and sliding windows for convolution and pooling."""

from stdgrad.engine import Tensor


def _pair(value, name: str, *, allow_zero: bool = False) -> tuple[int, int]:
    """Normalize a spatial setting to (height, width)."""
    pair = value if isinstance(value, (tuple, list)) else (value, value)
    minimum = 0 if allow_zero else 1
    if len(pair) != 2 or any(type(n) is not int or n < minimum for n in pair):
        kind = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a {kind} integer or a pair of {kind} integers")
    return tuple(pair)


def _image_shape(x: Tensor) -> tuple[int, int, int, int]:
    """Treat one CHW image as a batch of one without copying it."""
    if x.ndim not in (3, 4) or 0 in x.shape[-3:]:
        raise ValueError(f"Expected shape (C, H, W) or (N, C, H, W) with positive C, H, W, got {x.shape}")
    channels, height, width = x.shape[-3:]
    return (1 if x.ndim == 3 else x.shape[0]), channels, height, width


def _windows(size, kernel, stride, padding, dilation):
    """Return output size and valid (kernel, image) offsets for each output pixel.

    Offsets are logical indices within one plane. All channels and images reuse
    the same geometry. Each operation handles missing (padded) pixels itself.
    """
    height, width = size
    kh, kw = kernel
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    out_h = (height + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    out_w = (width + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"Kernel {kernel} with dilation {dilation} exceeds the padded input size {size}")

    windows = []
    for i in range(out_h):
        for j in range(out_w):
            window = []
            for u in range(kh):
                y = i * sh - ph + u * dh
                if not 0 <= y < height:
                    continue
                for v in range(kw):
                    x = j * sw - pw + v * dw
                    if 0 <= x < width:
                        window.append((u * kw + v, y * width + x))
            windows.append(window)
    return (out_h, out_w), windows
