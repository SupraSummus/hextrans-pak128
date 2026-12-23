"""What pak128 builds bridges, viaducts and tunnels of: rubble, brick,
dressed blocks and concrete, with the shades of their stones read off its
piers (the darkest and the lightest fifth over the median, by channel).

A `Stone` gives the shader of a wall along a frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .frame import Frame
from .hex_synth import hash_noise01
from .textures import render_coat

RGB = tuple[int, int, int]


def _cells(a, b):
    a, b = ((np.floor(v).astype(np.int64) & 0xffff).astype(np.uint32)
            for v in (a, b))
    return hash_noise01(a, b)


@dataclass(frozen=True)
class Stone:
    """Stones `w` long in courses `h` high, from `dark` to `light` times
    `colour`, over a bed joint of `joint` times it; or, with no `h`, a wall
    in one piece."""
    colour: RGB
    w: float = 0.0
    h: float = 0.0
    dark: RGB = (0.75, 0.75, 0.75)
    light: RGB = (1.2, 1.2, 1.2)
    joint: float = 0.7

    def coat(self, fr: Frame):
        if not self.h:
            return render_coat(fr, self.colour)
        base, dark, light = (np.array(c, float) for c in
                             (self.colour, self.dark, self.light))
        w, h, joint = self.w, self.h, self.joint

        def shader(wx, wy, sx, sy, wz):
            s, p = fr.local(wx, wy)
            row = np.floor(wz / h)
            # Every wall runs along s or p, so the sum runs along it.
            along = (s + p) / w + _cells(row, row * 0 + 7)
            t = np.clip(3 * _cells(along, row + 40) - 1.5, -1, 1)[:, None]
            k = 1 + np.where(t < 0, -t * (dark - 1), t * (light - 1))
            gap = (wz / h - row < 0.3) | (along % 1.0 < 0.18)
            k = np.where(gap[:, None], k * joint, k)
            return base * k, np.ones(len(wx), bool)
        shader.wants_z = True
        return shader


RUBBLE = Stone((216, 203, 178), 0.055, 0.042,
               (0.68, 0.7, 0.72), (1.24, 1.23, 1.24))
BRICK = Stone((250, 218, 178), 0.065, 0.028,
              (0.78, 0.7, 0.64), (1.08, 1.14, 1.2), 0.84)
BLOCKS = Stone((226, 214, 200), 0.06, 0.038,
               (0.68, 0.66, 0.64), (1.12, 1.13, 1.15), 0.74)
CONCRETE = Stone((225, 225, 226))
# The dressed stones of copings, arches and the foot of a pier.
TRIM: RGB = (212, 211, 194)
PLINTH = Stone((170, 152, 142), 0.07, 0.04, (0.7, 0.68, 0.68),
               (1.25, 1.25, 1.25))
