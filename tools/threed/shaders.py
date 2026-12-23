"""Shaders the scenes share (see `render.Model.add_quad`).

Apart from the kits, so that an edit to a kit does not render every
model again (`render_cache.py`): import nothing here that changes often.
"""
from __future__ import annotations

import math

import numpy as np

from .frame import Frame
from .hex_synth import hash_noise01


def speckle_shader(base):
    """Brick or plaster grain: per-pixel noise, a few darker and
    lighter flecks."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy):
        n = hash_noise01(sx.astype(np.uint32) // 2, sy.astype(np.uint32))
        k = np.where(n < 0.12, 0.84, np.where(n > 0.93, 1.1,
                                              0.96 + 0.06 * n))
        return base * k[:, None], np.ones(len(wx), bool)

    return shader


def course_shader(fr: Frame, base, pitch=0.045):
    """Slate or tile courses parallel to a ridge along the frame's `s`."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy):
        d = np.abs(fr.local(wx, wy)[1]) / pitch
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
        k = 0.95 + 0.08 * n
        k = np.where(d % 1.0 < 0.22, 0.84, k)
        return base * k[:, None], np.ones(len(wx), bool)

    return shader


def ground_shader(base, *, grain=0.16, patches=()):
    """Plain ground with per-pixel grain; `patches` are `(frame, s, p,
    radius, colour)` discs painted over it with a ragged rim."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy):
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
        rgb = base * (1 - grain / 2 + grain * n)[:, None]
        for fr, s, p, r, colour in patches:
            ls, lp = fr.local(wx, wy)
            inside = np.hypot(ls - s, lp - p) < r * (0.85 + 0.3 * n)
            rgb[inside] = np.array(colour, float) * (0.9 + 0.2 * n[inside])[:, None]
        return rgb, np.ones(len(wx), bool)

    return shader


def facade_shader(fr: Frame, a, b, wall, storeys, bays, z0, storey, *,
                  glass, frame, h, w):
    """Wall colour with `bays` windows a storey along the wall from `a`
    to `b` (frame `(s, p)`), the first `storey`'s sill at `z0`."""
    wall = np.array(wall, float)
    glass, frame = np.array(glass, float), np.array(frame, float)
    ax, ay = fr.world(*a, 0)[:2]
    bx, by = fr.world(*b, 0)[:2]
    length = math.dist((ax, ay), (bx, by))
    ux, uy = (bx - ax) / length, (by - ay) / length
    pitch = length / bays

    def shader(wx, wy, sx, sy, wz):
        t = ((wx - ax) * ux + (wy - ay) * uy) / pitch
        n = hash_noise01(sx.astype(np.uint32) // 2, sy.astype(np.uint32))
        rgb = wall * np.where(n < 0.12, 0.88, 0.96 + 0.06 * n)[:, None]
        zz = (wz - z0 - 0.05) / storey
        k = np.floor(zz)
        fz = (zz - k) * storey
        fx = np.abs(t % 1.0 - 0.5) * pitch
        in_storeys = (k >= 0) & (k < storeys) & (t > 0) & (t < bays)
        win = in_storeys & (fz < h) & (fx < pitch * w / 2)
        rim = in_storeys & (fz < h + 0.008) & (fx < pitch * w / 2 + 0.008) \
            & ~win
        rgb[rim] = frame
        rgb[win] = glass * (0.9 + 0.25 * n[win])[:, None]
        return rgb, np.ones(len(wx), bool)

    shader.wants_z = True
    return shader


def grid_shader(fr: Frame, a, b, wall, windows: dict, panels):
    """Wall colour, along the wall from `a` to `b` (frame `(s, p)`), with
    `windows`, and over them `panels`, `(from, to, low, high, colour)`.
    There is a window where one of the `cols`, `(from, to)`, crosses
    one of the `rows`, of `glass`, in a `frame` and with `shutters`
    over a fifth of its width on either side if they have a colour."""
    wall = np.array(wall, float)
    cols, rows = (windows.get(k, ()) for k in ("cols", "rows"))
    glass, frame, shutters = (
        windows.get(k) and np.array(windows[k], float)
        for k in ("glass", "frame", "shutters"))
    ax, ay = fr.world(*a, 0)[:2]
    bx, by = fr.world(*b, 0)[:2]
    length = math.dist((ax, ay), (bx, by))
    ux, uy = (bx - ax) / length, (by - ay) / length

    def shader(wx, wy, sx, sy, wz):
        t = (wx - ax) * ux + (wy - ay) * uy
        n = hash_noise01(sx.astype(np.uint32) // 2, sy.astype(np.uint32))
        rgb = wall * np.where(n < 0.12, 0.88, 0.96 + 0.06 * n)[:, None]
        # How far inside a row, and then a window.
        up = np.max([np.minimum(wz - c, d - wz) for c, d in rows]
                    or [np.full(len(t), -1.0)], 0)
        for c, d in cols:
            inside = np.minimum(up, np.minimum(t - c, d - t))
            pane = inside > 0
            rgb[pane] = glass * (0.9 + 0.25 * n[pane])[:, None]
            if shutters is not None:
                at = np.abs((t - c) / (d - c) - 0.5)
                rgb[pane & (at > 0.3)] = shutters
            if frame is not None:
                rgb[pane & (inside < 0.018)] = frame
        for c, d, low, high, colour in panels:
            on = (t > c) & (t < d) & (wz > low) & (wz < high)
            rgb[on] = np.multiply(colour, 0.95 + 0.1 * n[on, None])
        return rgb, np.ones(len(wx), bool)

    shader.wants_z = True
    return shader
