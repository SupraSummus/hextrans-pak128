"""The pond park: water in a ring of rocks on a cobbled square with
lawns, three trees at its corners.

`s` runs towards the lower right of the original's screen, `p` towards
the upper right.
"""
from __future__ import annotations

import math
import random

from tools.threed.building_kit import ground
from tools.threed.plot import limb
from tools.threed.props import along, plot_of, shade, shrub
from tools.threed.render import Model
from tools.threed.sights import rock
from tools.threed.solids import add_block
from tools.threed.textures import masonry, yard
from tools.threed.trees import MOUND, SPINDLE, tree

from .pools import pools

DIMS = (2, 2)
PLOT = plot_of(DIMS)
FR = PLOT[0]

SETTS, KERB, LAWN = (124, 128, 116), (166, 166, 164), (122, 130, 48)
WATER, BANK = (86, 106, 118), (96, 88, 70)
PALE, SAND, BROWN = (240, 244, 230), (232, 206, 140), (130, 100, 84)
OLIVE, SLATE = (128, 134, 108), (90, 100, 124)
LAWNS = ((-1.14, -0.52, -1.14, -0.6), (-0.1, 0.82, -1.14, -0.62),
         (0.92, 1.14, -1.14, -0.04), (0.92, 1.14, 0.08, 0.62),
         (-0.6, 0.36, 0.88, 1.14), (-1.14, -0.94, 0.84, 1.14),
         (-1.14, -0.92, -0.08, 0.66))
POOL = ((-0.63, -0.24), (-0.69, 0.13), (-0.57, 0.4), (-0.25, 0.65),
        (0.08, 0.72), (0.42, 0.62), (0.68, 0.36), (0.56, 0.14), (0.3, 0.12),
        (0.2, -0.11), (0.42, -0.33), (0.5, -0.56), (0.11, -0.49),
        (-0.18, -0.44), (-0.4, -0.44))
LOWER = ((0.65, -0.51), (0.64, -0.23), (0.74, 0.1), (0.9, 0.17), (1.03, 0.02),
         (1.02, -0.25), (0.89, -0.5))


def kerbed(lawns):
    for s0, s1, p0, p1 in lawns:
        k = 0.035
        yield s0 - k, s1 + k, p0 - k, p1 + k, KERB
        yield s0, s1, p0, p1, LAWN


def along_shore(outline, step, out):
    """Points and headings every `step` round an `outline`, `out` outside
    the water."""
    left = 0.0
    for (a, b), (c, d) in zip(outline, outline[1:] + outline[:1]):
        length = math.dist((a, b), (c, d))
        u, v = (c - a) / length, (d - b) / length
        while left < length:
            yield a + u * left - v * out, b + v * left + u * out, math.degrees(
                math.atan2(v, u))
            left += step
        left -= length


def rocks(model):
    """A dry wall under pale slabs behind the water, boulders along the
    rest of the shore, and slabs over the sill of the lower pool."""
    rng = random.Random(5)
    stone = (134, 136, 114)
    for s, p, a in along_shore(POOL, 0.085, 0.05):
        r = rng.uniform(0.06, 0.09)
        if p - s > 0.42:
            h = 0.1 + rng.uniform(0, 0.03)
            f = along(FR, s, p, a)
            add_block(model, f, -0.055, 0.055, -0.03, 0.09, 0.0, h, stone,
                      side_shader=masonry(FR, shade(stone, 0.8), h=0.03, w=0.07,
                                          vary=0.4))
            rock(model, FR, s - 0.03, p + 0.03, r, h + 0.03,
                 rng.choice((PALE, PALE, SAND, OLIVE)), a=a)
        else:
            rock(model, FR, s, p, r, rng.uniform(0.03, 0.07),
                 rng.choice((PALE, SAND, BROWN, OLIVE)), a=a)
    for s, p, a in along_shore(LOWER, 0.075, 0.03):
        rock(model, FR, s, p, 0.045, 0.03 if s > 0.8 else 0.07,
             SAND if s > 0.8 else rng.choice((BROWN, SAND, OLIVE)), a=a)
    for s, p, r, h, c in (
            (0.36, -0.03, 0.12, 0.09, SAND), (0.47, -0.02, 0.12, 0.13, PALE),
            (0.52, -0.2, 0.12, 0.08, SAND), (0.3, 0.06, 0.07, 0.15, SLATE),
            (0.56, -0.38, 0.09, 0.08, OLIVE), (0.58, 0.02, 0.09, 0.08, BROWN),
            (0.68, 0.62, 0.11, 0.09, PALE), (0.82, 0.58, 0.1, 0.06, PALE),
            (0.8, 0.4, 0.1, 0.09, BROWN), (0.72, 0.5, 0.08, 0.1, SAND),
            (0.88, 0.32, 0.08, 0.1, OLIVE), (-0.84, 0.0, 0.13, 0.12, PALE),
            (-0.86, -0.22, 0.12, 0.09, PALE), (-0.35, -0.72, 0.1, 0.07, PALE),
            (0.55, -0.68, 0.1, 0.06, PALE), (0.36, -0.66, 0.07, 0.05, PALE)):
        rock(model, FR, s, p, r, h, c, a=200 * s)


def pond_park():
    model = Model()
    ground(model, PLOT, pools(FR, yard(
        FR, SETTS, setts=0.035, blotch=0.12, grain=0.5, zones=(
            *((a, b, -1.24, 1.24, KERB) for a, b in ((-1.24, -1.21),
                                                     (1.21, 1.24))),
            *((-1.24, 1.24, a, b, KERB) for a, b in ((-1.24, -1.21),
                                                     (1.21, 1.24))),
            *kerbed(LAWNS)), discs=((0.05, 0.0, 0.92, (112, 106, 88)),)),
        WATER, (POOL, LOWER), bank=BANK))
    rocks(model)
    tree(model, FR, -0.93, 0.72, 0.8, 0.24, (44, 88, 32), SPINDLE, foot=0.12)
    tree(model, FR, 0.46, 1.03, 0.72, 0.15, (62, 112, 48), SPINDLE, foot=0.03,
         evergreen=True, dense=True)
    tree(model, FR, -0.7, -0.85, 0.4, 0.2, (58, 138, 16), MOUND, foot=0.06, dense=True)
    for s, p, r in ((-0.02, -0.84, 0.13), (0.14, -0.82, 0.14), (0.3, -0.8, 0.1)):
        shrub(model, FR, s, p, r, colour=(124, 124, 24))
    tree(model, FR, -0.14, -0.72, 0.26, 0.06, (56, 88, 80), SPINDLE, foot=0.0,
         evergreen=True)
    shrub(model, FR, 0.9, 0.42, 0.08, colour=(104, 112, 60))
    limb(model, FR, [(-0.86, 0.75, 0.0), (-0.86, 0.75, 0.3)], 0.016,
         (170, 172, 172))
    add_block(model, FR, -0.9, -0.82, 0.71, 0.79, 0.3, 0.315, (200, 202, 200))
    return model
