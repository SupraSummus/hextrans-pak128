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


def garden_shader(fr: Frame, lawn, path, s0):
    """Lawn with a path along the frame's `s` from `s0` outwards."""
    lawn, path = np.array(lawn, float), np.array(path, float)

    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
        rgb = lawn * (0.88 + 0.22 * n)[:, None]
        on_path = (np.abs(p) < 0.07) & (s > s0)
        rgb[on_path] = path * (0.92 + 0.12 * n[on_path])[:, None]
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


def timber_shader(fr: Frame, a, b, wall, z0, storey):
    """Plaster between dark posts and rails, a brace in every bay."""
    wall = np.array(wall, float)
    beam = np.array((70, 50, 36), float)
    ax, ay = fr.world(*a, 0)[:2]
    bx, by = fr.world(*b, 0)[:2]
    length = math.dist((ax, ay), (bx, by))
    ux, uy = (bx - ax) / length, (by - ay) / length
    bays = max(2, round(length / 0.12))
    pitch = length / bays

    def shader(wx, wy, sx, sy, wz):
        t = ((wx - ax) * ux + (wy - ay) * uy) / pitch
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
        rgb = wall * (0.95 + 0.07 * n)[:, None]
        fz = (wz - z0) / storey
        fx = t % 1.0
        post = (fx < 0.12) | (fx > 0.88)
        rail = (np.abs(fz % 1.0) < 0.08) | (np.abs(fz % 1.0 - 0.5) < 0.04)
        brace = np.abs((fz % 1.0) * 0.5 - np.abs(fx - 0.5)) < 0.05
        rgb[post | rail | brace] = beam
        return rgb, np.ones(len(wx), bool)

    shader.wants_z = True
    return shader
