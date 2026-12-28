"""Ponds of any outline in a painted ground."""
from __future__ import annotations

import numpy as np

from tools.threed.shaders import cell_noise
from tools.threed.solids import Frame
from tools.threed.textures import cloud, thawed, water


def shore(s, p, outline):
    """How far each point lies inside a closed `outline`, negative
    outside."""
    near = np.full(len(s), np.inf)
    inside = np.zeros(len(s), bool)
    for (a, b), (c, d) in zip(outline, outline[1:] + outline[:1]):
        ds, dp = c - a, d - b
        t = np.clip(((s - a) * ds + (p - b) * dp) / (ds * ds + dp * dp), 0, 1)
        near = np.minimum(near, np.hypot(s - a - t * ds, p - b - t * dp))
        if b != d:
            inside ^= ((p > b) != (p > d)) & (s < a + (p - b) * ds / dp)
    return np.where(inside, near, -near)


def pools(fr: Frame, ground, colour, outlines, *, bank=(120, 128, 84),
          rim=0.025):
    """`ground` with water in the `outlines`, each in a `rim` of `bank`;
    in winter it is ice with the marks of skates, and tufts of the ground
    show through the snow."""
    wet = water(fr, colour)
    bank, ice = np.array(bank, float), np.array((206, 216, 240), float)

    def shader(wx, wy, sx, sy, wz):
        rgb, keep = ground(wx, wy, sx, sy, wz)
        s, p = fr.local(wx, wy)
        deep = np.max([shore(s, p, o) for o in outlines], axis=0)
        rgb[deep > -rim] = bank
        on = deep > 0
        rgb[on] = wet(wx, wy, sx, sy, wz)[0][on]
        return rgb, keep

    def frozen(wx, wy, sx, sy, wz):
        rgb, keep = ground.winter(wx, wy, sx, sy, wz)
        s, p = fr.local(wx, wy)
        on = np.max([shore(s, p, o) for o in outlines], axis=0) > 0
        marks = np.abs(cloud(s, p, 0.3, 5) - 0.5) % 0.12 < 0.02
        rgb[on] = (ice * np.where(marks, 0.86, 1.0)[:, None])[on]
        return rgb, keep
    thawed(ground, lambda wx, wy, sx, sy, wz: cell_noise(sx, sy) < 0.12)
    shader.winter = frozen
    return shader
