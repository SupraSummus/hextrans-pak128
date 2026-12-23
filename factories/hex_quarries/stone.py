"""The stone quarry: a pit in two steps, its ramp from one corner, pale
walls of broken stone and a fence along its rim.

`s` runs towards the lower left of the original's screen and `p` towards
the lower right.
"""
from __future__ import annotations

import numpy as np

from tools.threed.factory_kit import fence
from tools.threed.outline import depth
from tools.threed.plot import limb, on_wall, sashes
from tools.threed.props import (
    along, rect, ring_solid, shrub, tin_shed, turned_frame)
from tools.threed.render import GLASS, Model
from tools.threed.solids import add_block, add_roof, add_solid
from tools.threed.textures import cloud, seams, sheeting

from .ground import blotches, dozer, grain, land, lay, pebbles, place, smooth

DIMS = (3, 3)
QUARRY = turned_frame(DIMS, 120)
PLOT = QUARRY, 1.86, 1.86

RIM = np.array(((1.75, -1.68), (1.49, -1.65), (0.94, -1.62), (0.39, -1.58),
                (-0.1, -1.54), (-0.34, -1.49), (-0.61, -1.54), (-0.88, -1.57),
                (-1.07, -1.5), (-1.35, -1.54), (-1.51, -1.5), (-1.58, -1.38),
                (-1.53, -0.9), (-1.6, -0.5), (-1.57, -0.06), (-1.59, 0.37),
                (-1.52, 0.9), (-1.44, 1.15), (-1.57, 1.28), (-1.45, 1.62),
                (-1.08, 1.57), (-0.87, 1.52), (-0.6, 1.56), (-0.18, 1.5),
                (0.04, 1.47), (0.53, 1.5), (1.05, 1.46), (1.17, 1.24),
                (1.22, 0.66), (1.2, 0.1), (1.18, -0.22), (1.08, -0.46),
                (0.9, -0.93), (1.09, -0.97), (1.45, -1.2), (1.8, -1.25)))
INNER = np.array(((0.9, -0.85), (0.3, -0.95), (-0.5, -0.8), (-0.75, -0.45),
                  (-0.72, 0.1), (-0.85, 0.75), (-0.6, 1.15), (0.6, 1.2),
                  (1.0, 0.8), (1.05, 0.0)))
FLOOR = -0.34

STONE, SLATE = (212, 226, 218), (122, 136, 132)
SCREE, RUBBLE = (128, 116, 112), (92, 74, 74)
GRASS, STRAW = (118, 132, 44), (88, 104, 28)


def pit(s, p):
    """Two steps down, deeper away from the ramp's corner."""
    ragged = 0.09 * (cloud(s, p, 0.16, 1) - 0.5)
    ramp = smooth((np.hypot(s - 1.9, p + 1.6) - 0.5) / 1.5)
    return -0.2 * ramp * smooth((depth(RIM, s, p) + ragged) / 0.22) \
        - 0.14 * ramp * smooth((depth(INNER, s, p) + ragged) / 0.18)


def stones(wx, wy, sx, sy, wz):
    """Meadow outside the rim; inside, broken stone, paler where the
    walls are cut, dark and red on the trodden ground."""
    s, p = QUARRY.local(wx, wy)
    n, m = grain(sx, sy), grain(sx, sy, 1)
    b = blotches(s, p)
    off = depth(RIM, s, p) + 0.09 * (cloud(s, p, 0.16, 1) - 0.5)
    rgb = lay(np.repeat(np.array(SLATE, float)[None], len(s), 0), SCREE,
              0.5 + 1.8 * b)
    cut = np.minimum(np.abs(off - 0.11) - 0.12,
                     np.abs(depth(INNER, s, p) - 0.07) - 0.05)
    # The far wall is the freshly blasted one.
    fresh = np.clip(np.where(s - p < 0, 0.9 - 0.3 * (s + 1.4), 0.3), 0.15, 1)
    rgb = lay(rgb, STONE, fresh * (1 - cut / 0.06))
    rgb = lay(rgb, RUBBLE, (m > 0.88 - 0.25 * b) * 0.6)
    rgb *= (0.8 + 0.4 * n)[:, None]
    grass = off < 0
    rgb[grass] = (lay(np.repeat(np.array(GRASS, float)[None], len(s), 0),
                      STRAW, 0.5 + 2.2 * b)
                  * (0.78 + 0.44 * n)[:, None])[grass]
    return np.clip(rgb, 0, 255), np.ones(len(s), bool)


def crane(model, f):
    """A crawler crane, its lattice jib towards `+s`."""
    yellow = (226, 190, 40)
    for q in (-0.06, 0.06):
        add_block(model, f, -0.12, 0.12, q - 0.022, q + 0.022, 0.0, 0.05,
                  (60, 50, 34))
    add_block(model, f, -0.14, 0.09, -0.06, 0.06, 0.05, 0.12, yellow)
    ring_solid(model, f, rect(0.0, 0.09, -0.055, 0.055), 0.12,
               rect(0.0, 0.07, -0.05, 0.05), 0.2, (20, 130, 150),
               material=GLASS)
    add_block(model, f, -0.005, 0.08, -0.058, 0.058, 0.2, 0.215, yellow)
    for q in (-0.03, 0.03):
        limb(model, f, [(0.06, q, 0.12), (0.36, q * 0.5, 0.52)], 0.016, yellow)
    for k in range(6):
        a, b = k / 6, (k + 1) / 6
        q = 0.03 * (-1) ** k
        limb(model, f, [(0.06 + 0.3 * a, q, 0.12 + 0.4 * a),
                        (0.06 + 0.3 * b, -q, 0.12 + 0.4 * b)], 0.01, yellow)
    limb(model, f, [(0.36, 0, 0.52), (0.36, 0, 0.2)], 0.008, (220, 214, 200))
    limb(model, f, [(-0.12, 0, 0.12), (0.36, 0, 0.52)], 0.008, (70, 66, 60))


def office(model):
    """The gate office: white boards, a red roof falling one way."""
    s0, s1, p0, p1 = 1.32, 1.82, -1.16, -0.87
    white = (236, 232, 230)
    boards = sheeting(QUARRY, white, pitch=0.07, depth=0.16)
    add_solid(model, [QUARRY.world(s, p, 0) for s, p in rect(s0, s1, p0, p1)],
              [QUARRY.world(s, p, 0.34 if p == p0 else 0.23)
               for s, p in rect(s0, s1, p0, p1)], white, side_shader=boards)
    side = along(QUARRY, 0, p0)
    add_roof(model, QUARRY, s0 - 0.03, s1 + 0.03, p0 - 0.03, p1 + 0.04, 0.355,
             0.215, 0.02, (150, 90, 102), shader=seams(side, (150, 90, 102),
                                                     pitch=0.08))
    on_wall(model, QUARRY, "s", s1, [-1.05], 0.1, 0.0, 0.19, (184, 146, 76))
    glass = (150, 150, 226)
    sashes(model, QUARRY, "back p", p1, [1.55], 0.34, 0.08, 0.11, cols=4,
           rows=1, glass=(176, 176, 255),
           frame=(196, 196, 216))
    for face, wall, at in (("p", p0, 1.55), ("back s", s0, -1.02)):
        sashes(model, QUARRY, face, wall, [at], 0.15, 0.11, 0.1, glass=glass)


def stone_quarry():
    model = Model()
    land(model, PLOT, pit, stones)
    # The fence follows the rim, open at the ramp.
    centre = RIM.mean(0)
    line = [tuple(q + 0.07 * (q - centre) / np.hypot(*(q - centre)))
            for q in RIM[:-1]]
    fence(model, [(QUARRY.world(*a, 0)[:2], QUARRY.world(*b, 0)[:2])
                  for a, b in zip(line, line[1:])], (26, 24, 24), h=0.12,
          post_every=0.28)
    office(model)

    def shed(m, f):
        tin_shed(m, f, -0.21, 0.21, -0.28, 0.28, 0.24, 0.31,
                 wall_colour=(150, 132, 112))
        on_wall(m, f, "back p", 0.28, [0.0], 0.15, 0.0, 0.18, (92, 70, 62))
        on_wall(m, f, "back s", -0.21, [0.0], 0.15, 0.1, 0.18, (70, 74, 84))
    place(model, QUARRY, -0.52, 0.27, FLOOR, shed)
    place(model, QUARRY, -0.32, -0.36, FLOOR, dozer, a=90, size=0.85)
    place(model, QUARRY, 0.5, 0.72, FLOOR, dozer, size=0.85)
    place(model, QUARRY, 0.72, -0.42, FLOOR, crane, a=-35)

    def loose(m, f):
        pebbles(m, f, ((0.45, -0.3), (0.5, -0.18), (-0.62, 0.78),
                       (-0.55, 0.84), (-0.5, 0.74)))
        shrub(m, f, 0.02, 0.32, 0.07, colour=(48, 128, 36))
    place(model, QUARRY, 0.0, 0.0, FLOOR, loose)
    pebbles(model, QUARRY, ((1.47, -0.2), (1.45, -0.08), (1.7, 0.3),
                            (1.62, 0.4), (-1.72, 1.62)))
    for s, p in ((1.72, -0.35), (1.6, 0.9), (0.3, 1.62)):
        shrub(model, QUARRY, s, p, 0.035, colour=(70, 128, 36))
    return model
