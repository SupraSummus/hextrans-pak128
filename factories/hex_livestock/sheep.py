"""The sheep farm: a brick farmhouse and an open shed behind a worn
pasture, the pond in one corner of it and a rail fence round it.

`s` runs towards the lower left of the original's screen and `p` towards
the lower right.
"""
from __future__ import annotations

import math

import numpy as np

from tools.threed.building_kit import ground
from tools.threed.hex_synth import hash_noise01
from tools.threed.laid import bricks
from tools.threed.outline import distance, from_original
from tools.threed.plot import gateway, limb, on_wall, sashes
from tools.threed.props import (
    along, pitched, shrub, tractor, turned_frame, wheel)
from tools.threed.render import Model
from tools.threed.solids import Frame, add_block, add_face
from tools.threed.special_colours import WINDOW
from tools.threed.textures import cloud, seams, sheeting, streaked
from tools.threed.trees import tree

SHEEP_DIMS = (3, 3)
# The original's square.
SHEEP_PLOT = (turned_frame(SHEEP_DIMS, 60), 1.86, 1.86)
FOLD = SHEEP_PLOT[0]

GRASS, PALE = (92, 108, 38), (136, 150, 70)
WORN, STRAW = (120, 94, 38), (158, 156, 44)
WATER, SHORE = (40, 62, 98), (152, 152, 44)
POND = (1.27, -1.13, 0.34)
# The ruts of the yard and how deep they are, then the paths of the flock
# from its gate.
RUTS = ((1.0, ((-0.7, -1.86), (-0.59, -0.79), (-0.78, 0.39), (-1.12, 1.2),
         (-1.62, 1.86))),
        (0.6, ((-0.7, -0.3), (-0.09, -0.22), (0.6, 0.0), (1.5, 1.38))),
        (0.5, ((0.3, -0.12), (0.85, -0.8))))
# The fence from its gate round the pasture and back to it.
RAILS = ((-0.07, 0.03), (-0.64, 1.07), (-0.8, 1.73), (0.6, 1.77),
         (1.21, 1.84), (1.8, 1.8), (1.83, 0.64), (1.69, -0.37),
         (1.8, -1.8), (0.7, -1.72), (0.52, -1.54), (-0.33, -1.54),
         (-0.17, -0.66), (-0.07, -0.36))
# The sheep, written as the `HERD` of `cattle.py`.
FLOCK = ((-67, 25, 1), (-45, 8, 0), (-134, -9, 1), (-107, -16, 0),
         (-76, -32, 0), (-52, -36, 1), (-11, -24, 1), (14, -29, 0),
         (-24, -53, 0), (40, -59, 0), (-6, -71, 1))


def pasture(wx, wy, sx, sy, wz):
    """Mottled grass, worn to the earth on the ruts and round the pond."""
    s, p = FOLD.local(wx, wy)
    n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
    a, b = cloud(s, p, 0.45), cloud(s, p, 0.2, 1)

    def lay(rgb, colour, k):
        k = np.clip(k, 0, 1)[:, None]
        return rgb * (1 - k) + np.array(colour, float) * k
    rgb = np.repeat(np.array(GRASS, float)[None], len(s), 0)
    rgb = lay(rgb, PALE, 1.8 * a - 0.5)
    rgb = lay(rgb, WORN, 2.4 * cloud(s, p, 0.6, 3) + 0.8 * b - 2.4)
    for worn, line in RUTS:
        off = np.abs(distance(line, s, p) - 0.07)
        rgb = lay(rgb, WORN, worn * (1.5 - off / 0.045) * (0.3 + b))
    ps, pp, r = POND
    shore = np.hypot(s - ps, p - pp) - r - 0.05 * (b - 0.5)
    rgb = lay(rgb, WORN, 0.8 - shore / 0.4 + a - 0.7)
    rgb = lay(rgb, SHORE, 1.4 - shore / 0.13)
    rgb = lay(rgb, STRAW, 1.4 - np.hypot(s + 0.35, p - 1.05) / 0.35 + b - 0.5)
    rgb *= (0.8 + 0.4 * n)[:, None]
    wet = shore < 0
    rgb[wet] = np.outer(0.94 + 0.12 * n[wet], WATER)
    rgb[wet & (n > 0.94)] = SHORE
    return rgb, np.ones(len(s), bool)


def rails(model):
    post, rail = (124, 62, 18), (176, 168, 166)
    for (s0, p0), (s1, p1) in zip(RAILS, RAILS[1:]):
        n = round(math.dist((s0, p0), (s1, p1)) / 0.2)
        for k in range(n + 1):
            s, p = s0 + (s1 - s0) * k / n, p0 + (p1 - p0) * k / n
            limb(model, FOLD, [(s, p, 0.0), (s, p, 0.14)], 0.03, post)
        for z in (0.06, 0.115):
            limb(model, FOLD, [(s0, p0, z), (s1, p1, z)], 0.014, rail)
    white = (232, 226, 224)
    (s0, p0), (s1, p1) = RAILS[-1], RAILS[0]
    for a, b in ((0.03, 0.03), (0.12, 0.12), (0.03, 0.12), (0.12, 0.03)):
        limb(model, FOLD, [(s0, p0, a), (s1, p1, b)], 0.018, white)


def rusty(fr, colour):
    """Sheets of a roof, rust in patches on them."""
    sheets = seams(fr, colour, pitch=0.06)

    def shader(wx, wy, sx, sy, wz):
        rgb, keep = sheets(wx, wy, sx, sy, wz)
        rust = np.clip(6 * cloud(*fr.local(wx, wy), 0.13, 2) - 4, 0, 0.6)
        return rgb * (1 - rust[:, None]) \
            + rust[:, None] * np.array((126, 84, 80), float), keep
    return shader


def farmhouse(model):
    s0, s1, p0, p1, eave, ridge = -1.7, -0.96, -1.39, 0.19, 0.3, 0.475
    brick, slate = (240, 150, 124), (122, 121, 119)
    side = along(FOLD, 0, 0, 90)        # its `s` is our `p`, its `p` our `-s`
    walls = streaked(FOLD, bricks(FOLD, brick), (110, 66, 56), length=0.6,
                     h=0.06, share=0.5)
    pitched(model, side, p0, p1, -s1, -s0, eave, ridge, walls, slate,
            wall_colour=brick, over=0.04, tiles=rusty)
    add_block(model, FOLD, s0 - 0.01, s1 + 0.01, p0 - 0.01, p1 + 0.01, 0.0,
              0.035, (206, 186, 176))
    for p, out in ((p0 - 0.004, 1), (p1 + 0.004, -1)):     # the gables
        add_face(model, [FOLD.world(s1, p, eave), FOLD.world(s0, p, eave),
                         FOLD.world((s0 + s1) / 2, p, ridge)], (150, 200, 196),
                 outward=FOLD.world(s0, p + out, 0.0))
    shutter, glass = (22, 62, 34), dict(glass=WINDOW,
                                        frame=(236, 236, 236))
    front, back, ends = (-0.72, -0.21), (-1.05, -0.6, -0.15), (-1.21, -1.47)
    for face, wall, at in (("s", s1, front), ("back s", s0, back),
                           ("back p", p1, ends), ("p", p0, ends)):
        on_wall(model, FOLD, face, wall, at, 0.16, 0.1, 0.235, shutter)
        sashes(model, FOLD, face, wall, at, 0.09, 0.1, 0.135, **glass)
    for face, wall, at in (("s", s1, -1.27), ("back s", s0, 0.05)):
        gateway(model, FOLD, face, wall, at, 0.1, 0.24, leaf=(70, 56, 50))
    # Flowers along the front, the chimney on the ridge.
    for k in range(9):
        shrub(model, FOLD, s1 + 0.04, -1.08 + 0.11 * k, 0.03 + 0.012 * (k % 3),
              colour=(96, 156, 44))
    add_block(model, FOLD, -1.37, -1.29, -1.3, -1.22, 0.36, 0.54,
              (176, 150, 126))


def shed(model):
    """Corrugated iron on three sides, open towards `+p`."""
    s0, s1, p0, p1, top = -1.76, -1.36, 0.75, 1.31, 0.29
    iron = (184, 180, 180)
    sheet = sheeting(FOLD, iron, pitch=0.045, depth=0.25)
    t = 0.012
    for a in ((s0, s1, p0, p0 + t), (s0, s0 + t, p0, p1), (s1 - t, s1, p0, p1)):
        add_block(model, FOLD, *a, 0.0, top, iron, side_shader=sheet)
    add_block(model, FOLD, s0 - 0.03, s1 + 0.03, p0 - 0.03, p1 + 0.03, top,
              top + 0.02, (174, 160, 160),
              top_shader=sheeting(FOLD, (174, 160, 160), pitch=0.09,
                                  depth=0.12))
    for k in range(5):
        shrub(model, FOLD, s1 + 0.03, 0.82 + 0.11 * k, 0.03,
              colour=(96, 156, 44))


def trailer(model, s, p):
    f = along(FOLD, s, p)
    for q in (-0.075, 0.075):
        wheel(model, f, -0.03, q, 0.045, (226, 226, 226))
    add_block(model, f, -0.17, 0.14, -0.065, 0.065, 0.06, 0.12, (44, 84, 56))
    add_block(model, f, -0.155, 0.125, -0.05, 0.05, 0.12, 0.125,
              (190, 200, 206))
    limb(model, f, [(0.14, 0.0, 0.07), (0.24, 0.0, 0.07)], 0.016,
         (60, 60, 62))


def sheep(model, s, p, a):
    f: Frame = along(FOLD, s, p, a)
    fleece, skin = (255, 250, 230), (232, 216, 188)
    for ds in (-0.038, 0.028):
        for q in (-0.013, 0.013):
            limb(model, f, [(ds, q, 0.0), (ds, q, 0.045)], 0.013, skin)
    add_block(model, f, -0.05, 0.038, -0.022, 0.022, 0.04, 0.078, fleece)
    add_block(model, f, 0.03, 0.06, -0.013, 0.013, 0.07, 0.105, skin)


def sheep_farm():
    model = Model()
    ground(model, SHEEP_PLOT, pasture)
    rails(model)
    farmhouse(model)
    shed(model)
    red, hub = (255, 50, 24), (226, 226, 226)
    tractor(model, FOLD, -1.06, 0.6, red, hub)
    trailer(model, -1.42, 0.6)
    tractor(model, FOLD, -1.56, 1.14, red, hub, a=90)
    for x, y, a in FLOCK:
        sheep(model, *from_original(x, y), -20 if a else 100)
    # A bush by the pond, a pale tree at the corner of the fence.
    for ds, dp, r in ((0.0, 0.0, 0.14), (0.07, -0.1, 0.11), (-0.07, 0.1, 0.11)):
        shrub(model, FOLD, 1.12 + ds, -0.45 + dp, r, colour=(56, 118, 60))
    tree(model, FOLD, -0.37, 1.58, 0.44, 0.19, (176, 190, 84), foot=0.05)
    return model
