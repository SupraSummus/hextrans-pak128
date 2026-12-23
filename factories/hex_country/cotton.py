"""The cotton field: rows of cotton in brown earth, and behind them the
brick farmhouse, an open shed and a log barn with worn tracks between.

`s` runs towards the lower left of the original's screen and `p` towards
the lower right.  The original draws no ground but the field and the
tracks, so the engine's grass lies under the rest.
"""
from __future__ import annotations

import numpy as np

from tools.threed.building_kit import add_beam
from tools.threed.hex_synth import hash_noise01
from tools.threed.outline import distance
from tools.threed.plot import gateway, on_wall, sashes
from tools.threed.props import (
    along, pitched, plot_ground, rect, ring_solid, shrub, tin_shed,
    turned_frame, wheel)
from tools.threed.render import GLASS, Model
from tools.threed.solids import add_block, add_face
from tools.threed.textures import cloud, masonry, tin
from tools.threed.trees import SPINDLE, tree

from .rows import cells, crop

DIMS = (3, 3)
FARM = turned_frame(DIMS, 120)
PLOT = FARM, 1.86, 1.86

FIELD = -0.6                    # the field lies at `s` beyond it
EARTH, DRY = (104, 56, 6), (150, 88, 14)
TRACK = (122, 84, 22)
TRACKS = (((-0.83, -0.09), (-1.6, 0.24)), ((-0.62, 0.0), (-0.68, 0.14),
                                           (-1.39, 0.47)),
          ((-0.62, 0.2), (-0.72, 0.42), (-0.76, 0.62), (-0.8, 0.84),
           (-0.96, 0.92), (-1.15, 0.92)),
          ((-0.7, -0.92), (-0.82, -0.86), (-0.9, -0.84)))
ROW = 0.112
LEAF, SPROUT, STALK, BOLL = ((132, 156, 58), (196, 226, 112), (112, 62, 10),
                             (255, 255, 250))


def fieldwork(wx, wy, sx, sy):
    """The earth under the cotton and the tracks; grass elsewhere."""
    s, p = FARM.local(wx, wy)
    n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
    k = cloud(s, p, 0.4)[:, None]
    rgb = (np.array(EARTH, float) * (1 - k) + np.array(DRY, float) * k) \
        * (0.8 + 0.4 * n)[:, None]
    field = s > FIELD
    # Leaves reach across the rows, seen where one looks along them.
    leafy = field & (cells(s / 0.03 + 80, p / 0.03 + 80, 2) < 0.45)
    rgb[leafy] = np.outer(0.7 + 0.4 * n[leafy], LEAF)
    worn = np.min([distance(t, s, p) for t in TRACKS], axis=0) \
        < 0.045 + 0.02 * cloud(s, p, 0.1, 1)
    track = worn & ~field
    rgb[track] = np.outer(0.9 + 0.2 * n[track], TRACK)
    return np.clip(rgb, 0, 255), field | track


def cotton(fr):
    """Stalks and leaves, the bolls open where the crop is riper, towards
    `+p`."""
    leaf, sprout, stalk, boll = (np.array(c, float)
                                 for c in (LEAF, SPROUT, STALK, BOLL))

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        t, row = s / 0.04 + 50, np.floor(p / ROW) * 4 + 200
        n = cells(2 * t, row + wz / 0.03)
        m = cells(t, row, 1)
        rgb = np.where((m < 0.4)[:, None], sprout, leaf)
        rgb = np.where((n < 0.6 - 9 * wz)[:, None], stalk, rgb)
        ripe = 0.02 + 0.03 * np.clip(s + 1.7, 0, 3.4)
        rgb = np.where(((n > 1 - ripe) & (wz > 0.03))[:, None], boll, rgb)
        rgb = np.where((t % 1.0 < 0.25)[:, None], 0.55 * stalk, rgb)
        return rgb * (0.9 + 0.2 * m)[:, None], n > 0.1
    shader.wants_z = True
    return shader


def logs(fr):
    """Squared logs, every other gap of them caulked dark."""
    log, gap = np.array((176, 132, 114), float), np.array((52, 60, 48), float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        k = 0.84 + 0.3 * cloud((s + p) * 0.6, wz * 6, 0.12)
        rgb = np.where((wz / 0.068 % 1.0 < 0.36)[:, None], gap, log)
        return np.clip(rgb * k[:, None], 0, 255), np.ones(len(s), bool)
    shader.wants_z = True
    return shader


def farmhouse(model):
    s0, s1, p0, p1, eave, ridge = -1.75, -0.95, -1.64, -0.82, 0.24, 0.42
    brick = (244, 128, 116)
    side = along(FARM, 0, 0, 90)        # its `s` is our `p`, its `p` our `-s`
    pitched(model, side, p0, p1, -s1, -s0, eave, ridge,
            masonry(FARM, brick, h=0.03, w=0.08, vary=0.3, joint=0.7),
            (118, 124, 126), wall_colour=brick, over=0.03,
            tiles=lambda f, c: tin(f, c, (134, 96, 92), pitch=0.05, share=0.3))
    for p, out in ((p0 - 0.004, 1), (p1 + 0.004, -1)):     # the gables
        add_face(model, [FARM.world(s1, p, eave), FARM.world(s0, p, eave),
                         FARM.world((s0 + s1) / 2, p, ridge)], (128, 176, 172),
                 outward=FARM.world(s0, p + out, 0.0))
    glass = dict(glass=(120, 140, 156), frame=(238, 238, 238))
    for face, wall, at in (("s", s1, (-1.52, -1.24)),
                           ("back s", s0, (-1.46, -1.0)),
                           ("p", p0, (-1.55, -1.15)),
                           ("back p", p1, (-1.1, -1.36, -1.62))):
        on_wall(model, FARM, face, wall, at, 0.17, 0.09, 0.215, (44, 46, 52))
        sashes(model, FARM, face, wall, at, 0.09, 0.09, 0.125, **glass)
    for face, wall, at in (("s", s1, -0.9), ("back s", s0, -1.23)):
        gateway(model, FARM, face, wall, at, 0.1, 0.23, leaf=(84, 70, 54))
    add_block(model, FARM, -1.4, -1.34, -0.95, -0.88, 0.4, 0.51,
              (240, 236, 232))
    add_block(model, FARM, -1.39, -1.35, -0.94, -0.89, 0.51, 0.53,
              (40, 38, 38))
    add_beam(model, FARM.world(-1.42, -1.36, 0.4),
             FARM.world(-1.42, -1.36, 0.72), 0.012, (214, 214, 214))
    for k, p in enumerate((-1.6, -1.55, -1.46, -1.08, -1.02)):
        shrub(model, FARM, s1 + 0.04, p, 0.04 + 0.01 * (k % 2),
              colour=(84, 146, 40))


def old_car(model, s, p):
    """The farmer's round red car, its bonnet towards `+s`."""
    f, red, white = along(FARM, s, p), (250, 62, 22), (236, 236, 236)
    for ds in (-0.09, 0.1):
        for q in (-0.06, 0.06):
            wheel(model, f, ds, q, 0.034, white, w=0.03)
            ring_solid(model, f, rect(ds - 0.05, ds + 0.05, q - 0.02, q + 0.02),
                       0.045,
                       rect(ds - 0.025, ds + 0.025, q - 0.015, q + 0.015),
                       0.082, red)
    ring_solid(model, f, rect(-0.16, 0.0, -0.05, 0.05), 0.035,
               rect(-0.14, 0.0, -0.05, 0.05), 0.105, red)
    ring_solid(model, f, rect(0.0, 0.15, -0.042, 0.042), 0.035,
               rect(0.0, 0.135, -0.022, 0.022), 0.105, red)
    ring_solid(model, f, rect(-0.13, 0.03, -0.05, 0.05), 0.105,
               rect(-0.11, 0.0, -0.043, 0.043), 0.155, (150, 176, 190),
               material=GLASS)
    ring_solid(model, f, rect(-0.115, 0.005, -0.046, 0.046), 0.155,
               rect(-0.09, -0.015, -0.03, 0.03), 0.178, red)
    for q in (-0.055, 0.055):
        add_block(model, f, 0.14, 0.152, q - 0.012, q + 0.012, 0.055, 0.075,
                  (250, 246, 214))


def cotton_field():
    model = Model()
    plot_ground(model, PLOT, DIMS, fieldwork)
    rows = along(FARM, 0, 0, 90)
    crop(model, rows, -1.84, 1.84, -1.84, -FIELD, 0.07, cotton(rows),
         row=ROW, plant=0.04, gap=0.4, seed=3)
    farmhouse(model)
    tin_shed(model, FARM, -1.03, -0.64, -0.5, 0.02, 0.26, 0.335, open_end=True)
    for k in range(6):
        shrub(model, FARM, -0.61, -0.46 + 0.08 * k, 0.045 + 0.012 * (k % 2),
              colour=(84, 146, 40))
    barn = -1.78, -1.13, 0.66, 1.84
    tin_shed(model, FARM, *barn, 0.31, 0.43, wall=logs(FARM),
             wall_colour=(176, 132, 114))
    for face, wall in (("s", barn[1]), ("back s", barn[0])):
        gateway(model, FARM, face, wall, 0.88, 0.17, 0.21, leaf=(156, 98, 30))
    old_car(model, -1.42, 0.3)
    for s, p, h, r in ((-0.71, -1.76, 0.65, 0.1), (-1.36, -0.66, 0.88, 0.14),
                       (-0.94, 0.68, 0.2, 0.04)):
        tree(model, FARM, s, p, h, r, (72, 150, 44), SPINDLE, foot=0.1,
             evergreen=True)
    for s, p in ((-1.61, -0.13), (-0.66, 1.69)):
        tree(model, FARM, s, p, 0.62, 0.25, (138, 160, 100))
    return model
