"""Ponds of any outline in a painted ground."""
from __future__ import annotations

import numpy as np

from tools.threed.solids import Frame
from tools.threed.textures import water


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
    """`ground` with water in the `outlines`, each in a `rim` of `bank`."""
    wet = water(fr, colour)
    bank = np.array(bank, float)

    def shader(wx, wy, sx, sy):
        rgb, keep = ground(wx, wy, sx, sy)
        s, p = fr.local(wx, wy)
        deep = np.max([shore(s, p, o) for o in outlines], axis=0)
        rgb[deep > -rim] = bank
        on = deep > 0
        rgb[on] = wet(wx, wy, sx, sy)[0][on]
        return rgb, keep
    return shader
