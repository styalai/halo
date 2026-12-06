"""What the camera saw change: pure numpy, no model, no calibration.

Two measurements, both from two frames of the same camera:

    shift   how far the picture moved, in pixels, as a translation
    scale   whether it grew or shrank, i.e. whether the hand came closer

They are what makes a command mean something without a unit. "Move until the picture has
shifted a third of the frame" is true on any arm, with any lens, at any distance; "move
3 cm" is true on one arm and one mount. Phase correlation gives the first in a few
milliseconds on a 320×320 frame, and it needs no intrinsics — which is the whole point:
an arm that can measure its own picture needs no one to calibrate it.
"""

from __future__ import annotations

import numpy as np


def grey(image) -> np.ndarray:
    """A single float plane from an RGB array, a colour image, or a grey one."""
    a = np.asarray(image)
    if a.ndim == 3:
        a = a[..., :3].astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    return a.astype(np.float64)


def _window(shape: tuple[int, int]) -> np.ndarray:
    """A Hann window: without it the frame's edge dominates the correlation."""
    h, w = shape
    return np.outer(np.hanning(h), np.hanning(w))


def shift(before, after, limit: float | None = None) -> tuple[float, float]:
    """(du, dv) in pixels: how far the *content* moved from `before` to `after`.

    Positive `du` means the picture slid right, positive `dv` down — the same sense as
    the pixel axes, so a caller can add it to an image coordinate without a sign table.
    `limit` rejects a peak further than that many pixels, which is what a large motion or
    a moving occluder looks like: the answer is unreliable, so say so.


    This assumes the frame moves as one. A camera on a hand sees its own body, which does
    not move at all, so for that case use `translate` with a mask instead.
    """
    a = grey(before)
    b = grey(after)
    if a.shape != b.shape or a.size == 0:
        return 0.0, 0.0
    window = _window(a.shape)
    fa = np.fft.fft2((a - a.mean()) * window)
    fb = np.fft.fft2((b - b.mean()) * window)
    cross = fa * np.conj(fb)
    cross /= np.abs(cross) + 1e-12
    correlation = np.fft.ifft2(cross).real
    h, w = correlation.shape
    peak = int(np.argmax(correlation))
    iy, ix = divmod(peak, w)
    du = -_subpixel(correlation, iy, ix, axis=1, size=w)
    dv = -_subpixel(correlation, iy, ix, axis=0, size=h)
    if abs(du) > w / 2:
        du -= np.sign(du) * w
    if abs(dv) > h / 2:
        dv -= np.sign(dv) * h
    if limit is not None and (abs(du) > limit or abs(dv) > limit):
        return 0.0, 0.0
    return float(du), float(dv)


def _subpixel(correlation: np.ndarray, iy: int, ix: int, axis: int, size: int) -> float:
    """Parabolic interpolation around the peak, in the one axis asked for.

    Without it a one-pixel step is reported as 0 or 1, and a step size built out of those
    integers is a step size with a 50% error — which is exactly the jitter that makes a
    servo overshoot.
    """
    index = ix if axis == 1 else iy
    values = correlation[iy, :] if axis == 1 else correlation[:, ix]
    left = values[(index - 1) % size]
    right = values[(index + 1) % size]
    centre = values[index % size]
    curvature = left - 2.0 * centre + right
    offset = 0.0 if abs(curvature) < 1e-12 else 0.5 * (left - right) / curvature
    return float(index + np.clip(offset, -0.5, 0.5))


def frequency(image, mask=None) -> float:
    """Mean spatial frequency of the picture, in cycles per pixel.

    Moving towards a surface magnifies whatever is on it, which moves its detail to lower
    frequencies: this number falls. Unlike a gradient energy it does not change when the
    picture merely slides, so it measures *approach* and not motion — which is why it can
    tell the third axis apart from the two that phase correlation already found.
    """
    a = grey(image)
    if a.size == 0:
        return 0.0
    if mask is not None and np.any(mask):
        a = np.where(mask, a - float(a[mask].mean()), 0.0)
    else:
        a = a - a.mean()
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(a * _window(a.shape))))
    h, w = a.shape
    ky = np.fft.fftshift(np.fft.fftfreq(h))[:, None]
    kx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    weight = np.hypot(ky, kx)
    total = float(spectrum.sum())
    return 0.0 if total <= 1e-9 else float((spectrum * weight).sum() / total)


def scale(before, after, mask=None) -> float:
    """log(frequency ratio): positive when the picture grew, i.e. the lens came closer."""
    a = frequency(before, mask)
    b = frequency(after, mask)
    if a <= 1e-9 or b <= 1e-9:
        return 0.0
    return float(np.log(a / b))


def _blur(plane: np.ndarray, radius: int) -> np.ndarray:
    """A box blur by cumulative sums: no scipy, and separable, so it is cheap."""
    if radius <= 0:
        return plane
    pad = np.pad(plane, radius, mode="edge")
    total = np.cumsum(np.cumsum(pad, axis=0), axis=1)
    total = np.pad(total, ((1, 0), (1, 0)))
    h, w = plane.shape
    size = 2 * radius + 1
    window = (total[size:size + h, size:size + w]
              - total[:-size, size:size + w]
              - total[size:size + h, :-size]
              + total[:-size, :-size])
    return window / (size * size)


def highpass(plane: np.ndarray, radius: int = 3) -> np.ndarray:
    """Subtract the local average: keeps edges and texture, drops slow shading.

    A shadow is a smooth dark patch, so on a low-texture table it can be the biggest thing
    in the difference between two frames — and a shadow moves *opposite* to the hand that
    casts it, which inverts every direction the arm measures. Filtering first asks about
    what moved, not about what changed brightness.
    """
    return plane - _blur(plane, radius)


def translate(before, after, mask=None, reach: int = 24, coarse: int = 4,
              filtered: bool = True) -> tuple[float, float]:
    """(du, dv) by block matching, optionally only where `mask` is true.

    Phase correlation answers "how did the whole frame move", which is the right question
    for a camera bolted to a table. A camera bolted to a *hand* is different: most of its
    frame is the hand's own body, which never moves, and the world it is looking at is a
    minority of the pixels. So this is a masked best-translation search — "what shift best
    explains the pixels that changed" — computed on a quarter-size image and refined at
    full size. Slow enough to be honest, fast enough to run a handful of times per episode.
    """
    a = grey(before)
    b = grey(after)
    if a.shape != b.shape or a.size == 0:
        return 0.0, 0.0
    if filtered:
        a, b = highpass(a), highpass(b)
    weight = np.ones_like(a)
    if mask is not None:
        weight = np.asarray(mask, dtype=float)
        if weight.shape != a.shape:
            return 0.0, 0.0

    a4, b4, w4 = _shrink(a, coarse), _shrink(b, coarse), _shrink(weight, coarse)
    m = int(np.ceil(reach / coarse))
    if a4.shape[0] < 2 * m + 2 or a4.shape[1] < 2 * m + 2:
        return 0.0, 0.0
    best = (np.inf, 0, 0)
    for dy in range(-m, m + 1):
        for dx in range(-m, m + 1):
            cost = _ssd(a4, b4, w4, dy, dx, m)
            if cost < best[0]:
                best = (cost, dy, dx)
    if not np.isfinite(best[0]):
        return 0.0, 0.0
    y0, x0 = best[1] * coarse, best[2] * coarse
    # one pass at full size around the coarse answer, which is all the precision a step
    # size needs: a pixel here is a fraction of a millimetre on the table
    fine = (np.inf, y0, x0)
    margin = int(reach) + int(coarse) + 1
    for dy in range(y0 - coarse, y0 + coarse + 1):
        for dx in range(x0 - coarse, x0 + coarse + 1):
            cost = _ssd(a, b, weight, dy, dx, margin)
            if cost < fine[0]:
                fine = (cost, dy, dx)
    if not np.isfinite(fine[0]):
        return 0.0, 0.0
    # b shifted by (dy, dx) matches a, so the content moved by (+dx, +dy)
    return float(fine[2]), float(fine[1])


def _ssd(a: np.ndarray, b: np.ndarray, weight: np.ndarray, dy: int, dx: int, margin: int):
    """Mean squared difference of `a` with `b` shifted by (dy, dx), over the overlap."""
    h, w = a.shape
    top, left = margin, margin
    bottom, right = h - margin, w - margin
    if bottom <= top or right <= left:
        return np.inf
    y, x = top + dy, left + dx
    if y < 0 or x < 0 or y + (bottom - top) > h or x + (right - left) > w:
        return np.inf
    aa = a[top:bottom, left:right]
    bb = b[y:y + (bottom - top), x:x + (right - left)]
    ww = weight[top:bottom, left:right]
    total = float(ww.sum())
    if total <= 1e-9:
        return np.inf
    difference = aa - bb
    return float((ww * difference * difference).sum() / total)


def _shrink(plane: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return plane
    h, w = plane.shape
    h -= h % factor
    w -= w % factor
    return plane[:h, :w].reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3))


def stage(before, after, threshold: float = 8.0) -> np.ndarray:
    """Which pixels changed: the parts of the frame that carry information about motion."""
    a = np.asarray(before, dtype=np.int16)
    b = np.asarray(after, dtype=np.int16)
    if a.shape != b.shape:
        return np.zeros(a.shape[:2], dtype=bool)
    if a.ndim == 3:
        return np.abs(a - b).max(axis=2) > threshold
    return np.abs(a - b) > threshold
