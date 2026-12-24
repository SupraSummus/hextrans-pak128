"""What pak128 builds bridges, viaducts and tunnels of: rubble, brick,
dressed blocks and concrete, with the shades of their stones read off its
piers (the darkest and the lightest fifth over the median, by channel).

A `Stone` gives the shader of a wall along a frame.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .frame import Frame
from .hex_synth import hash_noise01
from .textures import render_coat

RGB = tuple[int, int, int]


def _cells(a, b):
    a, b = ((np.floor(v).astype(np.int64) & 0xffff).astype(np.uint32)
            for v in (a, b))
    return hash_noise01(a, b)


def _uneven(a, b):
    """Noise from -1 to 1 by cells that seldom repeats in the next cell of
    a course: light and dark stones gather in no patches."""
    here = _cells(a, b)
    return np.clip(2 * here - _cells(a - 1, b) - _cells(a, b - 1), -1, 1)


@dataclass(frozen=True)
class Stone:
    """Stones `w` long in courses `h` high, from `dark` to `light` times
    `colour`, over a bed joint of `joint` times it; or, with no `h`, a wall
    in one piece.  Each is mottled by `grain`, and some are burnt to
    `burnt` times `colour`."""
    colour: RGB
    w: float = 0.0
    h: float = 0.0
    dark: RGB = (0.75, 0.75, 0.75)
    light: RGB = (1.2, 1.2, 1.2)
    joint: float = 0.7
    grain: float = 0.5
    burnt: RGB = (1.0, 1.0, 1.0)

    def coat(self, fr: Frame):
        if not self.h:
            return render_coat(fr, self.colour)
        base, dark, light, burnt = (np.array(c, float) for c in
                                    (self.colour, self.dark, self.light,
                                     self.burnt))
        w, h, joint, grain = self.w, self.h, self.joint, self.grain

        def shader(wx, wy, sx, sy, wz):
            s, p = fr.local(wx, wy)
            row = np.floor(wz / h)
            # Every wall runs along s or p, so the sum runs along it.
            along = (s + p) / w + _cells(row, row * 0 + 7)
            t = 0.7 * _uneven(along, row + 40) \
                + grain * _uneven(3 * along, 2 * wz / h + 90)
            t = np.clip(t, -1, 1)[:, None]
            k = 1 + np.where(t < 0, -t * (dark - 1), t * (light - 1))
            fired = _uneven(along, row + 170) > 0.4
            k = np.where(fired[:, None], k * burnt, k)
            gap = (wz / h - row < 0.3) | (along % 1.0 < 0.18)
            k = np.where(gap[:, None], k * joint, k)
            return base * k, np.ones(len(wx), bool)
        shader.wants_z = True
        return shader


RUBBLE = Stone((194, 182, 160), 0.042, 0.034,
               (0.56, 0.58, 0.58), (1.26, 1.25, 1.25), 0.84)
DARK_RUBBLE = replace(RUBBLE, colour=(158, 145, 122))
BRICK = Stone((262, 240, 208), 0.07, 0.032,
              (0.68, 0.64, 0.6), (1.12, 1.13, 1.14), 0.8, 0.3,
              (1.02, 0.87, 0.75))
BLOCKS = Stone((236, 220, 206), 0.07, 0.046,
               (0.68, 0.62, 0.58), (1.12, 1.17, 1.2), 0.6, 0.2)
CONCRETE = Stone((225, 225, 226))
# The dressed stones of copings, arches and the foot of a pier.
TRIM: RGB = (212, 211, 194)
PLINTH = Stone((170, 152, 142), 0.07, 0.04, (0.7, 0.68, 0.68),
               (1.25, 1.25, 1.25))
