"""Shaders the scenes share (see `render.Model.add_quad`)."""
from __future__ import annotations

import numpy as np

from .hex_synth import hash_noise01


def pixel_noise(sx, sy, salt=0):
    """Noise in [0, 1) per cell pixel, one independent field per `salt`,
    for the grain of a painted surface."""
    return hash_noise01(sx.astype(np.uint32) + np.uint32(salt * 7919),
                        sy.astype(np.uint32) + np.uint32(salt * 104729))


def cell_noise(*axes):
    """Noise in [0, 1), the same all over each cell between the whole
    numbers of the two `axes`."""
    a, b = (np.floor(x).astype(np.int64) & 0xffff for x in axes)
    return hash_noise01(a.astype(np.uint32), b.astype(np.uint32))


def everywhere(rgb):
    """What a shader returns that leaves no hole: its colours `(n, 3)`,
    and that all of them are drawn."""
    return rgb, np.ones(len(rgb), bool)


def speckle_shader(base):
    """Brick or plaster grain: per-pixel noise, a few darker and
    lighter flecks."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy, wz):
        n = pixel_noise(sx // 2, sy)
        k = np.where(n < 0.12, 0.84, np.where(n > 0.93, 1.1,
                                              0.96 + 0.06 * n))
        return everywhere(base * k[:, None])

    return shader


def ground_shader(base, *, grain=0.16):
    """Plain ground with per-pixel grain."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy, wz):
        n = pixel_noise(sx, sy)
        return everywhere(base * (1 - grain / 2 + grain * n)[:, None])

    return shader


def plaster(wall):
    """A wall, its colour up to `building_kit.WHITEST`."""
    wall = np.array(wall, float)

    def shader(wx, wy, sx, sy, wz):
        n = pixel_noise(sx // 2, sy)
        k = np.where(n < 0.12, 0.88, 0.96 + 0.06 * n)
        return everywhere(wall * k[:, None])

    return shader
