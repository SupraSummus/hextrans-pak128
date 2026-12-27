"""What the refinery and the power plant share: the plot of three by
three tiles, steel tanks, pipes and what hangs on a wall."""
from __future__ import annotations

import numpy as np

from tools.threed.building_kit import wall_quad
from tools.threed.plot import pipe
from tools.threed.props import shade, turned_frame
from tools.threed.render import METAL
from tools.threed.solids import add_frustum
from tools.threed.textures import cloud

DIMS = (3, 3)
# The original's square, `s` towards the lower right and `p` towards the
# upper right; `Site.shrink` brings it inside the hexes.
PLOT = (turned_frame(DIMS, 60), 1.86, 1.86)
FR = PLOT[0]
ASPHALT = (84, 86, 88)


def piping(model, points, w, colour):
    """A painted pipe through `(s, p, z)` points."""
    pipe(model, FR, points, w, colour, material=None)


WALLS = {"+s": (1, 0), "-s": (-1, 0), "+p": (0, 1), "-p": (0, -1)}


def wall_plate(model, side, at, centre, w, z0, z1, colour, off=0.006):
    """A door or a board, `w` wide, on the wall that faces `side` and
    stands at `at`."""
    ends = [(at, q) if side[1] == "s" else (q, at)
            for q in (centre - w / 2, centre + w / 2)]
    out = WALLS[side]
    wall_quad(model, FR, *ends, z0, z1, off, colour, (-out[0], -out[1]))


def rusted(base, stain, z1, *, length=0.24, share=0.4):
    """Steel, over a `share` of it runs of rust down from the rim at `z1`,
    the longest `length`."""
    base, stain = np.array(base, float), np.array(stain, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = FR.local(wx, wy)
        run = cloud(s * 1.7, p, 0.032) - (1 - share)
        m = np.clip(run * 9, 0, 1) * (z1 - wz < length * (0.5 + 1.4 * run))
        rgb = base * (1 - 0.8 * m[:, None]) + stain * 0.8 * m[:, None]
        return rgb, np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def polished(colour, s, p):
    """Bare steel round `(s, p)`, in which the sky shows as streaks, one to
    each side of the hex."""
    colour = np.array(colour, float)

    def shader(wx, wy, sx, sy):
        ds, dp = FR.local(wx, wy)
        k = np.cos(6 * np.arctan2(dp - p, ds - s))
        return colour * (0.95 + 0.3 * k * abs(k))[:, None], \
            np.ones(len(k), bool)
    return shader


def vessel(model, s, p, r, z0, z1, colour, *, hoops=2, cap=None, stain=None,
           rise=0.12, material=METAL):
    """An upright steel tank or column: hooped, under a flat cone."""
    if stain:
        material = None
    add_frustum(model, FR, s, p, r, r, z0, z1, colour, n=22, material=material,
                side_shader=rusted(colour, stain, z1) if stain else
                polished(colour, s, p))
    if rise:
        add_frustum(model, FR, s, p, r * 1.03, r * 0.15, z1, z1 + rise * r,
                    cap or shade(colour, 1.05), n=22, material=material)
    for k in range(1, hoops + 1):
        z = z0 + (z1 - z0) * k / (hoops + 1)
        add_frustum(model, FR, s, p, r * 1.04, r * 1.04, z - 0.014,
                    z + 0.014, shade(colour, 1.1), n=22, material=material)
