"""The sand quarry: a dune dug away from the front, the wet floor of the
workings with its puddles, a big wheel loader and the sheds of the works
behind a netting fence.

`s` runs towards the lower left of the original's screen and `p` towards
the lower right.  The sand runs out into the engine's own ground.
"""
from __future__ import annotations

import math

import numpy as np

from tools.threed.building_kit import add_beam
from tools.threed.laid import gravel
from tools.threed.outline import depth
from tools.threed.plot import gateway, limb, on_wall, sashes, wall_sign
from tools.threed.props import (
    along, person, pitched, rect, ring_solid, shade, turned_frame, vaulted,
    wheel)
from tools.threed.render import GLASS, Model
from tools.threed.shaders import pixel_noise
from tools.threed.solids import add_block, add_face, add_frustum
from tools.threed.special_colours import LAMP_WHITE, WINDOW
from tools.threed.textures import cloud, mesh, sheeting

from .ground import blotches, land, lay, place, smooth

DIMS = (4, 4)
PIT = turned_frame(DIMS, 120)
PLOT = PIT, 2.48, 2.48

# How far the sand runs, and the workings dug into it.
SPREAD = np.array(((2.5, -2.45), (1.3, -2.35), (0.2, -2.1), (-0.6, -2.0),
                   (-1.2, -2.0), (-2.0, -2.3), (-2.4, -2.1), (-2.38, -0.9),
                   (-2.38, 0.1), (-2.25, 0.8), (-1.86, 1.15), (-0.95, 1.2),
                   (-0.75, 2.35), (-0.2, 2.42), (0.85, 2.3), (1.7, 2.35),
                   (1.8, 1.0), (2.1, 0.6), (2.35, 0.0), (2.45, -1.2)))
DUG = np.array(((1.45, -2.0), (0.6, -1.85), (0.35, -1.3), (0.1, -0.8),
                (0.1, -0.2), (0.3, 0.2), (0.6, 0.5), (1.36, 0.6),
                (2.05, 0.2), (1.98, -0.55), (1.8, -1.5)))
PUDDLES = ((1.77, 0.07, 0.17), (0.78, 0.43, 0.15), (0.27, -0.62, 0.12),
           (0.22, -0.28, 0.09), (0.78, -0.45, 0.09), (1.14, -0.27, 0.13))

SUN, SHADE, WET = (226, 218, 128), (188, 176, 76), (146, 126, 24)
MUD, WATER = (98, 80, 14), (112, 128, 146)
SHED, FELT, NET = (238, 236, 238), (74, 74, 76), (196, 190, 190)


def dune(s, p):
    """Two crests along the back, a bank round the workings."""
    def hill(cs, cp, rs, rp, h):
        d = np.hypot((s - cs) / rs, (p - cp) / rp)
        d = np.clip(1 - d, 0, 1)
        return h * d * (0.75 + 0.25 * d)
    h = np.maximum.reduce([hill(-1.75, -1.6, 2.2, 1.9, 0.38),
                           hill(-1.8, -0.75, 1.4, 1.5, 0.36),
                           hill(-0.7, -1.6, 2.2, 1.2, 0.3),
                           hill(0.8, -1.75, 1.8, 0.8, 0.26)])
    h = h + 0.035 * (cloud(s, p, 0.45) - 0.5) * np.minimum(1, 8 * h)
    h = h * smooth((depth(SPREAD, s, p) - 0.12) / 0.4)
    return h * (1 - smooth((depth(DUG, s, p) + 0.1) / 0.35))


def sand(wx, wy, sx, sy, wz):
    """Dry sand, dark where it is wet and freshly dug, puddles; it frays
    out towards the edges."""
    s, p = PIT.local(wx, wy)
    n, b = pixel_noise(sx, sy), blotches(s, p)
    c = cloud(s, p, 0.3, 5)
    rgb = lay(np.repeat(np.array(SUN, float)[None], len(s), 0), SHADE,
              1.5 * cloud(s, p, 0.55, 7) - 0.35 + 0.7 * b)
    dug = depth(DUG, s, p) + 0.3 * (c - 0.5)
    rgb = lay(rgb, WET, np.minimum(dug / 0.12, 2.6 * c - 0.65))
    rgb = lay(rgb, MUD, 0.8 - np.abs(dug - 0.03) / 0.05 - 1.2 * (1 - c))
    # The haul road out past the kiosk.
    rgb = lay(rgb, SHADE, 0.75 - np.abs(np.hypot(s - 0.9, p - 0.3) - 1.3)
              / 0.2 + b)
    for ps, pp, r in PUDDLES:
        off = np.hypot((s - ps), 0.8 * (p - pp)) \
            - r * (1.5 * cloud(s, p, 0.14, 8))
        rgb = lay(rgb, WET, 1 - off / 0.09)
        rgb[off < 0] = WATER
    ragged = depth(SPREAD, s, p) + 0.34 * (cloud(s, p, 0.13, 1) - 0.45)
    return rgb * (0.96 + 0.08 * n)[:, None], ragged > 0.03 * (n - 0.5)


def netting(model, points, h=0.17):
    """A fence of wire netting between posts, through plan `points`."""
    for (a, b), (c, d) in zip(points, points[1:]):
        add_face(model, [PIT.world(a, b, 0), PIT.world(c, d, 0),
                         PIT.world(c, d, h), PIT.world(a, b, h)], NET,
                 shader=mesh(NET, step=1))
        limb(model, PIT, [(a, b, h), (c, d, h)], 0.012, NET)
        n = max(1, round(math.dist((a, b), (c, d)) / 0.3))
        for k in range(n + 1):
            s, p = a + (c - a) * k / n, b + (d - b) * k / n
            limb(model, PIT, [(s, p, 0), (s, p, h)], 0.014, shade(NET, 0.8))


def tape(model, points, z=0.05, w=0.014):
    """Red and white barrier tape."""
    for (a, b), (c, d) in zip(points, points[1:]):
        n = max(1, round(math.dist((a, b), (c, d)) / 0.05))
        for k in range(n):
            q = [(a + (c - a) * t, b + (d - b) * t, z)
                 for t in (k / n, (k + 1) / n)]
            limb(model, PIT, q, w, ((222, 60, 50), (240, 236, 232))[k % 2])


def big_loader(model, f):
    """The wheel loader, higher than a man, its bucket towards `+s`."""
    yellow, dark = (240, 226, 26), (44, 46, 58)
    for ds in (-0.15, 0.13):
        for q in (-0.115, 0.115):
            wheel(model, f, ds, q, 0.085, (196, 160, 60), w=0.06)
    add_block(model, f, -0.27, -0.01, -0.085, 0.085, 0.1, 0.23, yellow)
    add_block(model, f, -0.02, 0.18, -0.055, 0.055, 0.08, 0.17, yellow)
    ring_solid(model, f, rect(-0.12, 0.03, -0.075, 0.075), 0.23,
               rect(-0.11, 0.01, -0.07, 0.07), 0.345, (70, 80, 104),
               material=GLASS)
    for ds in (-0.115, 0.012):
        for q in (-0.07, 0.07):
            limb(model, f, [(ds, q, 0.23), (ds, q, 0.35)], 0.016, yellow)
    add_block(model, f, -0.13, 0.03, -0.085, 0.085, 0.345, 0.37, yellow)
    limb(model, f, [(-0.21, 0.05, 0.23), (-0.21, 0.05, 0.36)], 0.026, dark)
    for q in (-0.065, 0.065):
        limb(model, f, [(0.05, q, 0.2), (0.24, q, 0.27), (0.4, q, 0.12)],
             0.032, yellow)
        limb(model, f, [(0.12, q * 0.6, 0.16), (0.36, q * 0.6, 0.22)], 0.016,
             dark)
    w = 0.13
    ring_solid(model, f, rect(0.36, 0.42, -w, w), 0.04,
               rect(0.35, 0.39, -w, w), 0.17, dark)
    ring_solid(model, f, rect(0.38, 0.56, -w, w), 0.02,
               rect(0.38, 0.55, -w, w), 0.045, (216, 200, 40))


def hut(model, s0, s1, p0, p1, eave, ridge, *, on="p"):
    """A white works hut under felt, its low ridge along `on`."""
    fr, box = (along(PIT, 0, 0, 90), (p0, p1, -s1, -s0)) if on == "p" \
        else (PIT, (s0, s1, p0, p1))
    pitched(model, fr, *box, eave, ridge,
            sheeting(PIT, SHED, pitch=0.05, depth=0.1), FELT,
            wall_colour=SHED, over=0.02, tiles=gravel)


def works(model):
    glass = dict(glass=WINDOW, frame=(150, 150, 154), cols=1, rows=1)
    # The hall, a low vault, with fans in its end.
    hall = -1.55, -0.89, 1.26, 2.25
    side = along(PIT, 0, 0, 90)
    vaulted(model, side, hall[2], hall[3], -hall[1], -hall[0], 0.32, 0.11,
            sheeting(PIT, SHED, pitch=0.05, depth=0.1), FELT, n=8,
            wall_colour=SHED, tiles=gravel)
    for wall, face in ((hall[3], "back p"), (hall[2], "p")):
        for s in (-1.37, -1.17):
            on_wall(model, PIT, face, wall, [s], 0.09, 0.18, 0.27, (54, 54, 58))
            on_wall(model, PIT, face, wall, [s], 0.03, 0.21, 0.24, (8, 8, 10),
                    0.01)
    on_wall(model, PIT, "s", hall[1], [1.33], 0.07, 0.07, 0.11, (200, 60, 50))
    on_wall(model, PIT, "s", hall[1], [1.48], 0.06, 0.21, 0.235, LAMP_WHITE)
    gateway(model, PIT, "back s", hall[0], 1.75, 0.36, 0.26,
            leaf=(176, 176, 180), leaves=2)
    # The long hut along the front.
    hut(model, 1.75, 2.01, 1.07, 2.18, 0.23, 0.275)
    for face, wall in (("s", 2.01), ("back s", 1.75)):
        sashes(model, PIT, face, wall, (1.15, 1.26, 1.37, 1.48, 1.59, 1.91),
               0.075, 0.1, 0.08, **glass)
        on_wall(model, PIT, face, wall, [1.75], 0.09, 0.0, 0.17,
                (212, 210, 212))
    for face, wall in (("back p", 2.18), ("p", 1.07)):
        sashes(model, PIT, face, wall, [1.88], 0.08, 0.1, 0.09, **glass)
    for p in (1.25, 1.45, 1.9):
        add_block(model, PIT, 1.85, 1.89, p, p + 0.04, 0.26, 0.31, (40, 40, 42))
    # The office with the sign over its yellow door, and its mast.
    hut(model, 0.62, 1.08, 1.36, 1.71, 0.24, 0.29, on="s")
    sashes(model, PIT, "s", 1.08, [1.48], 0.08, 0.1, 0.09, **glass)
    sashes(model, PIT, "back s", 0.62, [1.48, 1.61], 0.08, 0.1, 0.09, **glass)
    sashes(model, PIT, "back p", 1.71, [1.0], 0.15, 0.09, 0.1, **glass)
    sashes(model, PIT, "back p", 1.71, [0.7], 0.09, 0.09, 0.1, **glass)
    sashes(model, PIT, "p", 1.36, [0.75, 0.95], 0.1, 0.1, 0.08, **glass)
    on_wall(model, PIT, "back p", 1.71, [0.85], 0.1, 0.0, 0.18, (216, 200, 60))
    wall_sign(model, PIT, "SAND", "back p", 1.71, 0.84, 0.205, dot=0.0194,
              ink=(240, 40, 46), board=(240, 238, 236))
    for a in range(3):
        t = 2.1 * a
        add_beam(model, PIT.world(0.98 + 0.05 * math.cos(t),
                                  1.44 + 0.05 * math.sin(t), 0.25),
                 PIT.world(0.98, 1.44, 0.62), 0.012, (176, 178, 184))
    # The kiosk at the gate with its barrier, and the board on the road.
    add_block(model, PIT, -0.72, -0.56, 1.99, 2.14, 0.0, 0.24, (190, 192, 194),
              side_shader=sheeting(PIT, (206, 208, 210), pitch=0.05, depth=0.1))
    add_frustum(model, along(PIT, -0.64, 2.065, 45), 0, 0, 0.13, 0.05, 0.24,
                0.3, (150, 152, 156), n=4)
    for face, wall, at in (("s", -0.56, 2.04), ("back p", 2.14, -0.64),
                           ("p", 1.99, -0.64)):
        on_wall(model, PIT, face, wall, [at], 0.06, 0.09, 0.19, WINDOW)
    limb(model, PIT, [(-0.48, 2.19, 0), (-0.48, 2.19, 0.09)], 0.03,
         (90, 90, 120))
    tape(model, ((-0.48, 2.19), (-0.48, 1.73)), 0.09, 0.024)
    big_sign(model)
    # Two washing drums on trestles.
    for s, p in ((1.27, 0.91), (0.98, 0.95)):
        for ds, dp in ((-0.06, -0.06), (-0.06, 0.06), (0.06, 0.06),
                       (0.06, -0.06)):
            limb(model, PIT, [(s + ds, p + dp, 0), (s + ds, p + dp, 0.12)],
                 0.016, (124, 84, 50))
        add_frustum(model, PIT, s, p, 0.075, 0.075, 0.06, 0.18, (168, 164, 158),
                    n=12)
        add_frustum(model, PIT, s, p, 0.075, 0.02, 0.18, 0.21, (150, 146, 142),
                    n=12)
    limb(model, PIT, [(1.27, 0.99, 0.02), (1.55, 1.1, 0.02),
                      (1.75, 1.15, 0.02)], 0.02, (92, 88, 70))


def big_sign(model):
    """SUPER SAND, on both sides."""
    s0, s1, p, white = 0.31, 0.83, 2.41, (322, 320, 320)
    add_block(model, PIT, s0, s1, p - 0.01, p + 0.01, 0.03, 0.35, white)
    for side in ("back p", "p"):
        for text, z in (("SUPER", 0.195), ("SAND", 0.045)):
            wall_sign(model, PIT, text, side, p, 0.57,
                      z, dot=0.0194, ink=(240, 40, 46),
                      board=white, off=0.012, pad=1)


def sand_quarry():
    model = Model()
    land(model, PLOT, dune, sand, step=0.08)
    works(model)
    place(model, PIT, 1.3, -0.5, 0.0, big_loader, a=-45, size=0.9)
    person(model, PIT, 1.4, -0.12, k=1)
    for s, p, k in ((0.97, 1.86, 2), (0.82, 1.88, 0)):
        person(model, PIT, s, p, k=k)
    e = 2.42
    netting(model, ((0.02, -e), (-2.0, -e), (-2.42, -1.75), (-2.42, 1.5),
                    (-2.36, 1.62), (-2.3, e), (-0.52, e)))
    netting(model, ((-0.13, e), (0.31, e)))
    netting(model, ((1.1, e), (2.26, e), (2.2, 0.75), (2.4, 0.4),
                    (2.4, -0.7)))
    netting(model, ((2.4, -1.25), (2.4, -1.7)))
    netting(model, ((2.4, -e), (1.36, -e)))
    tape(model, ((1.36, -e), (0.02, -e)))
    tape(model, ((2.4, -0.7), (2.4, -1.25)))
    tape(model, ((2.4, -1.7), (2.4, -e)))
    return model
