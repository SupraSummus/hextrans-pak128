"""Shaders the scenes share (see `render.Model.add_quad`)."""
from __future__ import annotations

import numpy as np

from .hex_synth import hash_noise01


def speckle_shader(base):
    """Brick or plaster grain: per-pixel noise, a few darker and
    lighter flecks."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy, wz):
        n = hash_noise01(sx.astype(np.uint32) // 2, sy.astype(np.uint32))
        k = np.where(n < 0.12, 0.84, np.where(n > 0.93, 1.1,
                                              0.96 + 0.06 * n))
        return base * k[:, None], np.ones(len(wx), bool)

    return shader


def ground_shader(base, *, grain=0.16):
    """Plain ground with per-pixel grain."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy, wz):
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
        return (base * (1 - grain / 2 + grain * n)[:, None],
                np.ones(len(wx), bool))

    return shader


def plaster(wall):
    """A wall, its colour up to `building_kit.WHITEST`."""
    wall = np.array(wall, float)

    def shader(wx, wy, sx, sy, wz):
        n = hash_noise01(sx.astype(np.uint32) // 2, sy.astype(np.uint32))
        return (wall * np.where(n < 0.12, 0.88, 0.96 + 0.06 * n)[:, None],
                np.ones(len(wx), bool))

    return shader
