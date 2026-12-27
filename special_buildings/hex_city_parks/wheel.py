"""The big wheel: eight cabins between two red rims, on lattice pillars
and yellow stays, over a small garden with its ticket booth.

`s` runs towards the lower left of the original's screen, `p` towards the
lower right, along the wheel.
"""
from __future__ import annotations

import math

from tools.threed.building_kit import ground
from tools.threed.props import hedge, plot_of, shade, shrub
from tools.threed.plot import limb, on_wall
from tools.threed.render import Model
from tools.threed.solids import add_block, add_face, add_spheroid
from tools.threed.special_colours import LAMP_YELLOW
from tools.threed.textures import stripes, yard
from tools.threed.trees import forked

DIMS = (1, 1)
PLOT = plot_of(DIMS, (60, 0.62, 0.62))
FR = PLOT[0]
PHASES = 6
CABINS = 8
HUB, RADIUS, HALF = (0.05, 0.8), 0.61, 0.1    # `(p, z)`, and half its width

RED, YELLOW = (250, 14, 20), (255, 250, 20)
INSIDE = (238, 214, 20)
PILLAR = (164, 24, 18)
LAWN, PLANKS = (98, 118, 50), (108, 56, 52)
LEAVES = (62, 118, 22)


def rim(a, r=RADIUS):
    return HUB[0] + r * math.cos(a), HUB[1] + r * math.sin(a)


def cabin(model, p, z):
    """It hangs from `(p, z)`: a red tub on a yellow floor, open above to
    its yellow inside under a red roof."""
    s, w = 0.06, 0.06
    z -= 0.09
    add_block(model, FR, -s, s, p - w, p + w, z, z + 0.05, RED)
    for a in (-s, s):
        for b in (-w, w):
            limb(model, FR, [(a, p + b, z + 0.05), (a, p + b, z + 0.15)],
                 0.016, RED)
    add_block(model, FR, -s + 0.012, s - 0.012, p - w + 0.012, p + w - 0.012,
              z + 0.05, z + 0.15, INSIDE)
    add_block(model, FR, -s, s, p - w, p + w, z - 0.03, z, YELLOW)
    top, k = FR.world(0, p, z + 0.18), 0.8
    ring = [(-k * s, p - k * w), (k * s, p - k * w), (k * s, p + k * w),
            (-k * s, p + k * w)]
    for a, b in zip(ring, ring[1:] + ring[:1]):
        add_face(model, [FR.world(*a, z + 0.15), FR.world(*b, z + 0.15), top],
                 shade(RED, 0.8), outward=FR.world(0, p, z))


def pillar(model, s):
    """A lattice mast from the ground to the hub."""
    p, half, top = HUB[0], 0.045, HUB[1]
    for a in (-half, half):
        limb(model, FR, [(s, p + a, 0.0), (s, p + a * 0.6, top)], 0.026, PILLAR)
    for k in range(8):
        z, side = top * k / 8, half if k % 2 else -half
        limb(model, FR, [(s, p + side, z), (s, p - side, z + top / 8)], 0.014,
             PILLAR)


def booth(model, s0, s1, p0, p1, h):
    add_block(model, FR, s0, s1, p0, p1, 0.0, h, (190, 30, 24),
              side_shader=stripes(FR, (230, 24, 24), (255, 90, 60),
                                  pitch=0.075, along="p"))
    on_wall(model, FR, "s", s1, [(p0 + p1) / 2], 0.09, 0.03, h - 0.05,
            (150, 86, 30))
    on_wall(model, FR, "back p", p1, [(s0 + s1) / 2], 0.9 * (s1 - s0), 0.0,
            h - 0.03, (236, 196, 40), 0.004)
    on_wall(model, FR, "back p", p1, [(s0 + s1) / 2 + 0.02], 0.08, 0.0,
            h - 0.04, (190, 104, 24), 0.008)
    d = 0.02
    add_block(model, FR, s0 - d, s1 + d, p0 - d, p1 + d, h - 0.025, h,
              (255, 90, 60), side_shader=stripes(FR, RED, (255, 236, 200),
                                                 pitch=0.03, along="p"))
    add_block(model, FR, s0 - d, s1 + d, p0 - d, p1 + d, h, h + 0.02,
              (255, 236, 24))


def wheel(phase):
    model = Model()
    ground(model, PLOT, yard(FR, LAWN, blotch=0.3, grain=0.4, zones=(
        (0.1, 0.62, -0.3, 0.16, PLANKS),)))
    turn = 2 * math.pi / CABINS * phase / PHASES + math.radians(30)
    angles = [turn + 2 * math.pi * k / CABINS for k in range(CABINS)]
    for s in (-HALF, HALF):
        for a, b in zip(angles, angles[1:] + angles[:1]):
            limb(model, FR, [(s, *rim(a)), (s, *rim(b))], 0.013, RED)
            limb(model, FR, [(s, *HUB), (s, *rim(a))], 0.012, RED)
            limb(model, FR, [(s, *rim(a, 0.3)), (s, *rim(b))], 0.009,
                 shade(RED, 0.8))
        side = math.copysign(1, s)
        pillar(model, s)
        for foot in ((side * 0.5, HUB[0]), (side * 0.07, HUB[0] + 0.2),
                     (side * 0.07, HUB[0] - 0.2)):
            limb(model, FR, [(side * 0.12, *HUB), (*foot, 0.0)], 0.012, YELLOW)
    limb(model, FR, [(-0.14, *HUB), (0.14, *HUB)], 0.034, RED)
    for a in angles:
        limb(model, FR, [(-HALF, *rim(a)), (HALF, *rim(a))], 0.018, RED)
        cabin(model, *rim(a))
        for s in (-HALF, HALF):
            add_spheroid(model, FR, s, *rim(a), 0.02, LAMP_YELLOW, rings=3, n=6)

    booth(model, 0.05, 0.32, -0.56, -0.31, 0.2)
    booth(model, 0.34, 0.52, -0.55, -0.37, 0.13)
    for a in ((0.55, 0.61, -0.61, -0.3), (0.55, 0.61, 0.16, 0.61),
              (0.12, 0.55, 0.55, 0.61), (-0.61, -0.45, 0.55, 0.61)):
        hedge(model, FR, *a, h=0.085, colour=LEAVES)
    forked(model, FR, -0.32, -0.27, 0.8, 0.38, (52, 96, 52))
    for s, p, h, r in ((-0.41, 0.4, 0.42, 0.2), (-0.26, 0.5, 0.16, 0.12)):
        forked(model, FR, s, p, h, r, (100, 116, 66))
    for s, p, r in ((-0.05, 0.12, 0.09), (-0.2, 0.28, 0.08), (0.3, 0.42, 0.06)):
        shrub(model, FR, s, p, r, colour=LEAVES)
    return model
