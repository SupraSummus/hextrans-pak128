"""What the food plants on a plot of three by three tiles share: the
plot, picket fences, ponds, crates and signs of the trade."""
from __future__ import annotations

import math

from tools.threed.factory_kit import YELLOW
from tools.threed.plot import limb, on_wall
from tools.threed.props import along, turned_frame
from tools.threed.solids import add_block, add_face, add_frustum, add_spheroid
from tools.threed.textures import water, weathered

DIMS = (3, 3)
# The original's square; `Site.shrink` brings it inside the hexes.
PLOT = (turned_frame(DIMS, 60), 1.86, 1.86)
FR = PLOT[0]
PICKET = (246, 246, 246)
CARTON = (172, 86, 14)


def pickets(model, *runs, h=0.14, colour=PICKET):
    """White pickets on two rails along each run of `(s, p)` points."""
    for run in runs:
        for a, b in zip(run, run[1:]):
            n = max(1, round(math.dist(a, b) / 0.085))
            for k in range(n + 1):
                q = [u + (v - u) * k / n for u, v in zip(a, b)]
                limb(model, FR, [(*q, 0.0), (*q, h)], 0.021, colour)
            for z in (0.35 * h, 0.75 * h):
                limb(model, FR, [(*a, z), (*b, z)], 0.012, colour)


def pond(model, s, p, r, *, wide=1.0, seed=1.0, ducks=()):
    """A pond about `r` round, `wide` times that along `p`."""
    ring = []
    for k in range(18):
        a = 2 * math.pi * k / 18
        q = r * (1 + 0.1 * math.sin(3 * a + seed) + 0.07 * math.sin(5 * a))
        ring.append(FR.world(s + q * math.cos(a), p + wide * q * math.sin(a),
                             0.006))
    for k in range(1, 17, 2):
        add_face(model, [ring[0], ring[k], ring[k + 1], ring[k + 2]],
                 (44, 58, 86), outward=FR.world(s, p, -1),
                 shader=water(FR, (48, 64, 96)))
    for k, (ds, dp) in enumerate(ducks):
        add_spheroid(model, FR, s + ds, p + dp, 0.015, 0.018,
                     (250, 226, 40) if k % 2 else (240, 240, 236), rings=4,
                     n=6)


def cartons(model, *stacks, side=0.19):
    """Brown crates: `(s, p, height)` of each."""
    paint = weathered(CARTON, (130, 58, 6), size=0.1, share=0.4)
    for s, p, h in stacks:
        w = side / 2
        add_block(model, FR, s - w, s + w, p - w, p + w, 0.0, h, CARTON,
                  side_shader=paint, top_shader=paint)


def cooler(model, s, p, z, *, a=0.0):
    """A cooling unit on a roof, its grille on top."""
    f = along(FR, s, p, a)
    add_block(model, f, -0.13, 0.13, -0.085, 0.085, z, z + 0.075,
              (120, 122, 136))
    for i in range(5):
        for j in range(3):
            add_block(model, f, -0.12 + 0.05 * i, -0.09 + 0.05 * i,
                      -0.07 + 0.05 * j, -0.04 + 0.05 * j, z + 0.075, z + 0.077,
                      (20, 20, 26))


def ladder(model, side, wall, at, z0, z1, colour=(120, 118, 116)):
    """Rungs between two rails up a wall."""
    on_wall(model, FR, side, wall, (at - 0.035, at + 0.035), 0.014, z0, z1,
            colour, 0.014)
    n = round((z1 - z0) / 0.045)
    for k in range(n):
        z = z0 + (z1 - z0) * (k + 0.5) / n
        on_wall(model, FR, side, wall, (at,), 0.07, z - 0.005, z + 0.007,
                colour, 0.014)


def hoist(model, s, p, a):
    """A yellow forklift under a black canopy, its fork `a` degrees from
    `s`, as large as pak128 drew it."""
    f = along(FR, s, p, a)
    dark = (16, 16, 18)
    add_block(model, f, -0.1, 0.07, -0.055, 0.055, 0.03, 0.1, YELLOW)
    add_block(model, f, -0.1, -0.04, -0.055, 0.055, 0.1, 0.13, YELLOW)
    for ds in (-0.07, 0.045):
        for q in (-0.055, 0.055):
            add_frustum(model, f, ds, q, 0.026, 0.026, 0.0, 0.05, dark, n=8)
        for q in (-0.05, 0.05):
            limb(model, f, [(ds, q, 0.1), (ds, q, 0.22)], 0.012, dark)
    add_block(model, f, -0.09, 0.07, -0.065, 0.065, 0.22, 0.235, dark)
    for q in (-0.035, 0.035):
        limb(model, f, [(0.09, q, 0.02), (0.09, q, 0.24)], 0.016, dark)
        limb(model, f, [(0.09, q, 0.03), (0.21, q, 0.03)], 0.014, dark)
