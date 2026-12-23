"""The big wheel: eight cabins between two red rims, on lattice pillars
and yellow stays, over a small garden with its ticket booth.

`s` runs towards the lower left of the original's screen, `p` towards the
lower right, along the wheel.
"""
from __future__ import annotations

import math

from tools.threed.props import hedge, plot_ground, plot_of, shade
from tools.threed.plot import limb, on_wall
from tools.threed.render import Model
from tools.threed.solids import add_block, add_face
from tools.threed.textures import stripes, yard
from tools.threed.trees import tree

DIMS = (1, 1)
PLOT = plot_of(DIMS, (60, 0.62, 0.62))
FR = PLOT[0]
PHASES = 6
CABINS = 8
HUB, RADIUS, HALF = (0.05, 0.78), 0.61, 0.1    # `(p, z)`, and half its width

RED, YELLOW = (255, 24, 30), (255, 255, 20)
PILLAR = (190, 40, 28)
LAWN, PLANKS = (112, 128, 62), (92, 52, 50)
LEAVES = (62, 118, 22)


def rim(a, r=RADIUS):
    return HUB[0] + r * math.cos(a), HUB[1] + r * math.sin(a)


def cabin(model, p, z):
    """It hangs from `(p, z)`, a tub under a canopy."""
    s, w = 0.06, 0.06
    z -= 0.09
    add_block(model, FR, -s, s, p - w, p + w, z, z + 0.09, RED)
    for a in (-s, s):
        for b in (-w, w):
            limb(model, FR, [(a, p + b, z + 0.07), (a, p + b, z + 0.15)],
                 0.012, RED)
    add_block(model, FR, -s + 0.02, s - 0.02, p - w + 0.02, p + w - 0.02,
              z + 0.06, z + 0.1, YELLOW)
    top, k = FR.world(0, p, z + 0.18), 0.8
    ring = [(-k * s, p - k * w), (k * s, p - k * w), (k * s, p + k * w),
            (-k * s, p + k * w)]
    for a, b in zip(ring, ring[1:] + ring[:1]):
        add_face(model, [FR.world(*a, z + 0.15), FR.world(*b, z + 0.15), top],
                 YELLOW, outward=FR.world(0, p, z))


def pillar(model, s):
    """A lattice mast from the ground to the hub."""
    p, half, top = HUB[0], 0.045, HUB[1]
    for a in (-half, half):
        limb(model, FR, [(s, p + a, 0.0), (s, p + a * 0.6, top)], 0.02, PILLAR)
    for k in range(8):
        z, side = top * k / 8, half if k % 2 else -half
        limb(model, FR, [(s, p + side, z), (s, p - side, z + top / 8)], 0.014,
             PILLAR)


def booth(model, s0, s1, p0, p1, h):
    add_block(model, FR, s0, s1, p0, p1, 0.0, h, (190, 30, 24),
              side_shader=stripes(FR, (230, 24, 24), (150, 128, 20),
                                  pitch=0.075, along="p"))
    on_wall(model, FR, "s", s1, [(p0 + p1) / 2], 0.09, 0.03, h - 0.05,
            (150, 86, 30))
    on_wall(model, FR, "p", p1, [(s0 + s1) / 2], 0.1, 0.0, h - 0.04,
            (176, 100, 24))
    d = 0.02
    add_block(model, FR, s0 - d, s1 + d, p0 - d, p1 + d, h - 0.025, h,
              (255, 90, 60), side_shader=stripes(FR, RED, (255, 236, 200),
                                                 pitch=0.03, along="p"))
    add_block(model, FR, s0 - d, s1 + d, p0 - d, p1 + d, h, h + 0.02, YELLOW)


def wheel(phase):
    model = Model()
    plot_ground(model, PLOT, DIMS, yard(FR, LAWN, blotch=0.3, grain=0.4, zones=(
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
            limb(model, FR, [(side * 0.12, *HUB), (*foot, 0.0)], 0.015, YELLOW)
    limb(model, FR, [(-0.14, *HUB), (0.14, *HUB)], 0.04, YELLOW)
    for a in angles:
        limb(model, FR, [(-HALF, *rim(a)), (HALF, *rim(a))], 0.018, RED)
        cabin(model, *rim(a))

    booth(model, 0.05, 0.32, -0.56, -0.31, 0.2)
    booth(model, 0.34, 0.52, -0.55, -0.37, 0.13)
    for a in ((0.55, 0.61, -0.61, -0.3), (0.55, 0.61, 0.16, 0.61),
              (0.12, 0.55, 0.55, 0.61), (-0.61, -0.45, 0.55, 0.61)):
        hedge(model, FR, *a, h=0.085, colour=LEAVES)
    tree(model, FR, -0.29, -0.24, 0.84, 0.34, (40, 84, 40), foot=0.1)
    tree(model, FR, -0.41, 0.42, 0.42, 0.19, (118, 130, 76), foot=0.1)
    return model
