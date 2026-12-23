"""The landmarks of `special_buildings/monuments`: statues, most on the
black plinth or among the corner beds of `parts`."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.building_kit import add_beam, wall_quad
from tools.threed.factory_kit import fence_round
from tools.threed.hex_synth import hash_noise01
from tools.threed.plot import (
    COBBLE, CORNERS, DARK_STONE, GOLD, LEAF, Look, PLOT, RED, SLATE, TRUNK,
    WHITE, bed_square, broadleaf, cypress, dome, lathe, limb, loft, paved,
    viewer)
from tools.threed.props import bench, shade, shrub, wall_sign
from tools.threed.shaders import speckle_shader
from tools.threed.solids import (
    Frame, add_block, add_face, add_frustum, add_solid, add_spheroid, ngon)
from tools.threed.textures import foliage, masonry, windows, yard

BASALT = (30, 40, 48)
YEW = (62, 94, 50)
BOX = (124, 122, 78)


def plinth(model, fr: Frame, look: Look, top, **kw):
    """The black stone block most monuments stand on, in a cobbled square
    with a strip of grass round its foot; `top` colours what lies on it,
    painted by `kw` as by `textures.yard`.  Returns its height."""
    w, h, rim = 0.35, 0.295, (150, 152, 142)
    paved(model, fr, look, COBBLE, PLOT, setts=0.045, grain=0.4, zones=[
        (-w - 0.04, w + 0.04, -w - 0.04, w + 0.04, (98, 112, 44))])
    add_block(model, fr, -w, w, -w, w, 0.0, h, rim,
              side_shader=speckle_shader(BASALT))
    w -= 0.03
    add_face(model, [fr.world(s, p, h + 0.004) for s, p in
                     ((-w, -w), (w, -w), (w, w), (-w, w))], top,
             outward=fr.world(0, 0, 0), shader=yard(fr, top, **kw))
    return h


def mosaic(model, fr: Frame, look: Look, colours, discs=()):
    """A square of 5 by 5 coloured fields with white joints; `colours` is
    read from the centre out by the distance to it."""
    n, w = 5, 2 * PLOT / 5
    paved(model, fr, look, (206, 204, 196), PLOT, zones=[
        (i * w - w / 2 + 0.012, i * w + w / 2 - 0.012,
         j * w - w / 2 + 0.012, j * w + w / 2 - 0.012,
         colours[(i * i + j * j + (i * j > 0)) % len(colours)])
        for i in range(-(n // 2), n // 2 + 1)
        for j in range(-(n // 2), n // 2 + 1)], discs=discs)


def topiary(model, fr: Frame, s, p, r, h, look: Look, colour=YEW):
    """A tree clipped to a cone with a round shoulder."""
    colour = look.lawn(colour)
    lathe(model, fr, s, p, [
        (z * h, r * k, colour) for z, k in
        ((0.0, 0.8), (0.18, 1.0), (0.45, 0.86), (0.75, 0.5), (1.0, 0.05))],
        n=10, side_shader=foliage(colour))


def jet(model, fr: Frame, s, p, z, h=0.13):
    """A small fountain."""
    add_frustum(model, fr, s, p, 0.055, 0.055, z, z + 0.02, (96, 196, 206),
                n=8)
    add_frustum(model, fr, s, p, 0.03, 0.014, z + 0.02, z + h,
                (176, 226, 232), n=6)


def figure(model, f: Frame, z, h, top, legs=None, skin=None, *,
           shoes=None, arms="down", broad=1.0, hat=None):
    """A person `h` tall on `z`, looking along `f`: `top` on the body,
    `legs` and `skin` of the same stone unless given.  `arms` hang
    `down`, are `folded` or meet at a sword's `hilt`."""
    legs, skin = legs or top, skin or top
    b = broad * h
    for side in (-1, 1):
        loft(model, f, [(z, 0.02 * h, side * 0.06 * b, 0.07 * h, 0.04 * b),
                        (z + 0.05 * h, 0.0, side * 0.06 * b, 0.04 * h,
                         0.04 * b)], shoes or legs, n=6)
        loft(model, f, [(z + 0.05 * h, 0.0, side * 0.06 * b, 0.04 * h,
                         0.042 * b),
                        (z + 0.27 * h, 0.0, side * 0.055 * b, 0.045 * h,
                         0.05 * b),
                        (z + 0.5 * h, 0.0, side * 0.05 * b, 0.065 * h,
                         0.065 * b)], legs, n=8)
        shoulder = (0.0, side * 0.11 * b, z + 0.78 * h)
        way = {"down": [(0.0, side * 0.145 * b, z + 0.62 * h),
                        (0.04 * h, side * 0.135 * b, z + 0.46 * h)],
               "folded": [(0.02 * h, side * 0.15 * b, z + 0.65 * h),
                          (0.1 * h, -side * 0.06 * b, z + 0.68 * h)],
               "hilt": [(0.02 * h, side * 0.165 * b, z + 0.62 * h),
                        (0.11 * h, side * 0.03 * b, z + 0.5 * h)]}[arms]
        limb(model, f, [shoulder, way[0]], 0.06 * h, top)
        limb(model, f, way, 0.05 * h, top)
        s, p, zh = way[1]
        add_spheroid(model, f, s, p, zh, 0.035 * h, skin, rings=4, n=6)
    loft(model, f, [(z + 0.46 * h, 0.0, 0.0, 0.06 * h, 0.09 * b),
                    (z + 0.6 * h, 0.0, 0.0, 0.06 * h, 0.085 * b),
                    (z + 0.74 * h, 0.0, 0.0, 0.075 * h, 0.12 * b),
                    (z + 0.81 * h, 0.0, 0.0, 0.05 * h, 0.105 * b),
                    (z + 0.84 * h, 0.0, 0.0, 0.035 * h, 0.04 * h)], top)
    add_frustum(model, f, 0.0, 0.0, 0.032 * h, 0.032 * h, z + 0.82 * h,
                z + 0.88 * h, skin, n=8)
    add_spheroid(model, f, 0.01 * h, 0.0, z + 0.925 * h, 0.06 * h, skin,
                 rise=1.25, rings=6, n=10)
    if hat:
        add_frustum(model, f, 0.0, 0.0, 0.1 * h, 0.09 * h, z + 0.95 * h,
                    z + 0.97 * h, hat, n=12)
        add_frustum(model, f, 0.0, 0.0, 0.06 * h, 0.05 * h, z + 0.97 * h,
                    z + 1.03 * h, hat, n=10)


def fence_ring(model, fr: Frame, s, p, r, colour, h, *, n=24):
    ring = [fr.world(a, b, 0)[:2] for a, b in ngon(s, p, r, n)]
    fence_round(model, ring, colour, h=h, post_every=0.045)


def fountains(model, fr, look):
    """An angel over four fountains."""
    z = plinth(model, fr, look, (126, 116, 62), blotch=0.5, zones=[
        (min(a * 0.12, a * 0.32), max(a * 0.12, a * 0.32),
         min(b * 0.12, b * 0.32), max(b * 0.12, b * 0.32), (150, 200, 204))
        for a, b in CORNERS])
    for a, b in CORNERS:
        jet(model, fr, 0.21 * a, 0.21 * b, z, 0.17)
    add_block(model, fr, -0.1, 0.1, -0.1, 0.1, z, z + 0.24, (176, 156, 128),
              side_shader=speckle_shader((176, 156, 128)))
    f, z = viewer(fr), z + 0.24
    stone = (156, 166, 156)
    loft(model, f,
         [(z, 0.0, 0.0, 0.05, 0.055), (z + 0.2, 0.0, 0.0, 0.04, 0.05),
                    (z + 0.34, 0.0, 0.0, 0.035, 0.05),
                    (z + 0.37, 0.0, 0.0, 0.015, 0.015)], stone)
    add_spheroid(model, f, 0.0, -0.015, z + 0.42, 0.036, stone, rings=5, n=8)
    for side in (-1, 1):
        add_solid(model, [f.world(-0.05, side * q, z + a) for q, a in
                          ((0.02, 0.1), (0.07, 0.06), (0.1, 0.2),
                           (0.07, 0.36))],
                  [f.world(-0.03, side * q, z + a) for q, a in
                   ((0.02, 0.1), (0.07, 0.06), (0.1, 0.2), (0.07, 0.36))],
                  shade(stone, 0.9))


def goddess(model, fr, look):
    """A tall stone woman in a robe between two clipped trees."""
    bed_square(model, fr, look)
    for d in (-0.4, 0.4):
        topiary(model, fr, d, d, 0.145, 0.72, look)
    base, stone = (206, 172, 124), (172, 132, 106)
    add_block(model, fr, -0.115, 0.115, -0.115, 0.115, 0.0, 0.19, base,
              side_shader=speckle_shader(base))
    f, z = viewer(fr), 0.19
    for side in (-1, 1):        # the robe parts over the legs
        loft(model, f, [(z, 0.0, side * 0.055, 0.06, 0.05),
                        (z + 0.4, 0.0, side * 0.055, 0.06, 0.06),
                        (z + 0.62, 0.0, side * 0.04, 0.07, 0.07)], stone)
        loft(model, f, [(z + 0.18, -0.03, side * 0.13, 0.03, 0.02),
                        (z + 0.95, -0.02, side * 0.12, 0.04, 0.03)],
             shade(stone, 0.86), n=6)
    loft(model, f, [(z + 0.58, 0.0, 0.0, 0.08, 0.12),
                    (z + 0.78, 0.0, 0.0, 0.07, 0.09),
                    (z + 0.95, 0.02, 0.0, 0.09, 0.125),
                    (z + 1.05, 0.0, 0.0, 0.06, 0.12),
                    (z + 1.08, 0.0, 0.0, 0.035, 0.035)], stone)
    loft(model, f, [(z + 1.05, 0.0, -0.02, 0.05, 0.06),
                    (z + 1.18, 0.0, -0.02, 0.06, 0.065),
                    (z + 1.27, 0.0, -0.02, 0.03, 0.03)], stone)
    limb(model, f, [(0.0, 0.13, z + 1.02), (0.05, 0.16, z + 0.85),
                    (0.05, 0.12, z + 1.12)], 0.055, stone)
    limb(model, f, [(0.0, -0.14, z + 1.02), (0.02, -0.15, z + 0.8),
                    (0.09, -0.03, z + 0.86)], 0.055, stone)
    loft(model, f, [(z + 1.08, 0.04, 0.12, 0.03, 0.035),
                    (z + 1.24, 0.04, 0.12, 0.02, 0.03)], stone, n=6)


def town_house(model, fr, look):
    """A blue house in miniature, turrets on its corners."""
    z = plinth(model, fr, look, (104, 112, 64), blotch=0.4)
    for a, b in CORNERS[:3]:
        topiary(model, fr, 0.5 * a, 0.5 * b, 0.12, 0.58, look, BOX)
    wall, frame = (118, 112, 160), (178, 78, 48)
    roof = look.roof((112, 146, 176))
    w, top = 0.15, z + 0.42
    add_block(model, fr, -w, w, -w, w, z, top, wall,
              side_shader=windows(fr, wall, (70, 66, 108), frame, t=0.1,
                                  z=0.14, z0=z, w=0.5, h=0.7))
    for a, b in CORNERS:
        add_block(model, fr, a * w - 0.015, a * w + 0.015, b * w - 0.015,
                  b * w + 0.015, z, top, frame)
    add_solid(model, [fr.world(a * 0.17, b * 0.17, top) for a, b in CORNERS],
              [fr.world(a * 0.12, b * 0.12, top + 0.14) for a, b in CORNERS],
              roof)
    for a, b in CORNERS:
        lathe(model, fr, 0.145 * a, 0.145 * b, [
            (top - 0.06, 0.035, (54, 60, 88)), (top + 0.1, 0.035,
                                                (54, 60, 88)),
            (top + 0.18, 0.0, SLATE)], n=8)
    for s, p in ((0.25, -0.12), (0.1, -0.27), (-0.2, 0.2)):
        add_spheroid(model, fr, s, p, z + 0.04, 0.05, (74, 100, 60), rings=4,
                     n=8, shader=foliage((74, 100, 60)))


def gardener(model, fr, look):
    """A man in black on a stepped round stage among flowers."""
    soil, red = (112, 122, 40), (196, 44, 30)
    paved(model, fr, look, soil, PLOT, blotch=0.5, zones=[
        (min(a * 0.42, a * PLOT), max(a * 0.42, a * PLOT),
         min(b * 0.42, b * PLOT), max(b * 0.42, b * PLOT), (96, 28, 92))
        for a, b in CORNERS], discs=[
        (0.5 * math.cos(t), 0.5 * math.sin(t), 0.075, red)
        for t in (k * math.pi / 6 for k in range(12))
        if round(t * 4 / math.pi) % 2 == 0])
    for a, b in CORNERS[:3]:
        topiary(model, fr, 0.45 * a, 0.45 * b, 0.105, 0.42, look,
                (48, 104, 40))
    grey, ring = (112, 112, 118), (122, 66, 70)
    lathe(model, fr, 0.0, 0.0, [
        (0.0, 0.37, (134, 144, 88)), (0.05, 0.37, ring), (0.17, 0.39, ring),
        (0.2, 0.39, ring), (0.21, 0.3, grey), (0.26, 0.29, shade(grey, 0.85)),
        (0.28, 0.25, grey), (0.32, 0.24, shade(grey, 0.85)), (0.34, 0.2, grey),
        (0.38, 0.18, shade(grey, 0.85)), (0.4, 0.13, grey), (0.42, 0.13,
                                                             grey)],
        n=28)
    for s, p in ((-0.1, -0.5), (0.5, 0.05), (0.1, 0.5), (0.35, -0.5)):
        add_beam(model, fr.world(s, p, 0), fr.world(s, p, 0.22), 0.015, LEAF)
        add_spheroid(model, fr, s, p, 0.24, 0.05, (236, 214, 40), rings=3, n=6)
    figure(model, viewer(fr), 0.42, 0.68, (38, 38, 42), (20, 20, 24),
           (196, 160, 130), broad=1.15, hat=(222, 192, 112))


def boatman(model, fr, look):
    """A man on the shore, his boat on end beside him, before the sea."""
    z = plinth(model, fr, look, (226, 214, 214), zones=[
        (-0.32, 0.32, 0.03, 0.32, (28, 32, 104))])
    figure(model, viewer(fr, -0.06, -0.14), z, 0.45, (222, 200, 206),
           (24, 24, 28), (200, 150, 130), broad=1.0)
    f, wood = viewer(fr, 0.17, -0.02), (150, 98, 54)
    for k, colour in ((1.0, wood), (0.7, (196, 140, 84))):
        d = 0.0 if k == 1.0 else 0.035
        loft(model, f, [(z, d, 0.0, 0.03 * k, 0.035 * k),
                        (z + 0.1, d, 0.0, 0.035 * k, 0.065 * k),
                        (z + 0.22, d, 0.0, 0.035 * k, 0.06 * k),
                        (z + 0.33 * k, d, 0.0, 0.01, 0.01)], colour)


def apple(model, fr, look):
    """An apple as large as a house."""
    bed_square(model, fr, look, (104, 116, 48))
    for a, b in CORNERS[:3]:
        bench(model, viewer(fr, 0.43 * a, 0.43 * b), 0.0, 0.0,
              colour=(104, 40, 44))
    stone = (238, 198, 148)
    add_block(model, fr, -0.22, 0.22, -0.22, 0.22, 0.0, 0.27, (150, 146, 140),
              side_shader=speckle_shader(stone))
    wall_quad(model, fr, (-0.12, -0.22), (0.04, -0.22), 0.12, 0.22, 0.004,
              (196, 200, 200), (0, 1))
    f = viewer(fr)
    skin, blush = np.array((182, 34, 20), float), np.array((232, 96, 40),
                                                           float)

    def peel(wx, wy, sx, sy):
        """Redder to the right, streaked."""
        s, p = f.local(wx, wy)
        t = np.clip(0.45 - 2.2 * p + 0.3 * hash_noise01(
            sx.astype(np.uint32), sy.astype(np.uint32)), 0, 1)[:, None]
        return skin + (blush - skin) * t * 0.7, np.ones(len(wx), bool)
    lathe(model, fr, 0, 0, [(z, r, (190, 40, 24)) for z, r in (
        (0.2, 0.1), (0.23, 0.17), (0.31, 0.235), (0.42, 0.265), (0.52, 0.262),
        (0.6, 0.22), (0.655, 0.14), (0.66, 0.05))],
          n=20, side_shader=peel)
    add_beam(model, fr.world(0, 0, 0.64), fr.world(0.0, 0.03, 0.7), 0.02,
             TRUNK)


def express(model, fr, look):
    """An express train running out over the plinth's edge."""
    z = plinth(model, fr, look, (156, 160, 150), lines=[
        (-0.12, -0.3, -0.12, 0.3, 0.03, (112, 72, 60)),
        (0.12, -0.3, 0.12, 0.3, 0.03, (112, 72, 60))])
    for d in (-0.5, 0.5):
        topiary(model, fr, d, d, 0.14, 0.74, look)
    black, orange, white = (52, 52, 58), (214, 112, 30), (226, 228, 232)
    for p0, p1, w, bands in (
            (-0.2, 0.36, 0.085, ((0.0, 0.05, black), (0.05, 0.08, orange),
                                 (0.08, 0.15, white), (0.15, 0.2, black))),
            (-0.28, -0.2, 0.08, ((0.0, 0.05, black), (0.05, 0.08, orange),
                                 (0.08, 0.13, white))),
            (-0.35, -0.28, 0.065, ((0.0, 0.04, black), (0.04, 0.09, white)))):
        for z0, z1, colour in bands:
            add_block(model, fr, -w, w, p0, p1, z + z0, z + z1, colour)
    wall_sign(model, fr, "RUS", (0.05, -0.35), "s", -1, 0.12, dot=0.018,
              ink=(222, 164, 50), board=BASALT)


def exhibition(model, fr, look):
    """A man before two boards of pictures."""
    z = plinth(model, fr, look, (226, 214, 214))
    for s, p in ((-0.2, -0.2), (0.2, -0.2), (0.2, 0.2)):
        cypress(model, fr, s, p, 0.035, 0.19, look, (34, 110, 40), z)
    post, board = (150, 96, 44), (222, 222, 216)
    for a, b, inward in (((-0.33, -0.2), (-0.33, 0.24), (-1, 0)),
                         ((-0.25, 0.33), (0.2, 0.33), (0, 1))):
        for s, p in (a, b):
            add_beam(model, fr.world(s, p, z), fr.world(s, p, z + 0.32), 0.016,
                     post)
        s0, s1 = min(a[0], b[0]) - 0.004, max(a[0], b[0]) + 0.004
        p0, p1 = min(a[1], b[1]) - 0.004, max(a[1], b[1]) + 0.004
        add_block(model, fr, s0, s1, p0, p1, z + 0.02, z + 0.31, board)
        wall_quad(model, fr, tuple(np.add(np.multiply(a, 0.8),
                                          np.multiply(b, 0.2))),
                  tuple(np.add(np.multiply(a, 0.3), np.multiply(b, 0.7))),
                  z + 0.12, z + 0.25, 0.012, (110, 140, 140), inward)
    figure(model, viewer(fr), z, 0.5, (58, 54, 72), (72, 98, 156),
           (120, 90, 80))


def thinker(model, fr, look):
    """A white man, arms folded, a plate for a head, on a goblet of a
    column, slim trees in the corners."""
    bed_square(model, fr, look)
    for a, b, d in ((-0.4, -0.4, 0.0), (0.42, -0.42, 0.06), (0.4, 0.4, 0.05),
                    (-0.36, 0.36, 0.1)):
        for side in ((-1, 1) if d else (1,)):
            cypress(model, fr, a + side * d, b + side * d, 0.105, 0.74, look)
    white, line = (226, 220, 226), (96, 84, 100)
    lathe(model, fr, 0, 0, [
        (0.0, 0.1, white), (0.04, 0.06, white), (0.32, 0.085, line),
        (0.35, 0.1, white), (0.48, 0.145, white), (0.52, 0.15, line),
        (0.54, 0.15, white), (0.57, 0.12, white)], n=16)
    f, z, h = viewer(fr), 0.57, 0.72
    figure(model, f, z, h, white, arms="folded", broad=1.05)
    for d in (0.0, 0.05):
        limb(model, f, [(0.1, -0.07, z + 0.66 * h - d),
                        (0.1, 0.07, z + 0.66 * h - d)], 0.012, line)
    lathe(model, f, 0.0, 0.0, [(z + 0.94 * h, 0.05, white),
                               (z + 0.98 * h, 0.125, line),
                               (z + 1.0 * h, 0.125, white),
                               (z + 1.05 * h, 0.07, white)], n=16)


def knight(model, fr, look):
    """A knight in armour, his hands on his sword."""
    bed_square(model, fr, look)
    for a, b in CORNERS:
        topiary(model, fr, 0.41 * a, 0.41 * b, 0.12, 0.55, look, BOX)
    base, steel = (196, 156, 118), (164, 160, 144)
    add_block(model, fr, -0.115, 0.115, -0.115, 0.115, 0.0, 0.18, base,
              side_shader=speckle_shader(base))
    f, z, h = viewer(fr), 0.18, 1.28
    figure(model, f, z, h, steel, (112, 108, 96), steel, arms="hilt",
           shoes=(60, 58, 54))
    loft(model, f, [(z + 0.42 * h, 0.0, 0.0, 0.1, 0.14),
                    (z + 0.56 * h, 0.0, 0.0, 0.075, 0.105)],
         shade(steel, 0.9))                              # the skirt
    for side in (-1, 1):
        add_spheroid(model, f, 0.0, side * 0.15, z + 0.78 * h, 0.07, steel,
                     rings=5, n=8)
    add_beam(model, f.world(0.15, 0.0, z + 0.5 * h), f.world(0.11, 0.0, z),
             0.035, (66, 64, 62))
    add_block(model, f, 0.07, 0.09, -0.05, 0.05, z + 0.92 * h, z + 0.935 * h,
              (50, 48, 46))


def lecturer(model, fr, look):
    """A bust on a column among four round beds with fountains."""
    z = plinth(model, fr, look, (166, 164, 172), setts=0.09, discs=[
        (0.21 * a, 0.21 * b, r, c) for a, b in CORNERS
        for r, c in ((0.1, (76, 130, 40)), (0.07, (170, 90, 40)))])
    for a, b in CORNERS:
        jet(model, fr, 0.21 * a, 0.21 * b, z, 0.15)
    stone = (196, 196, 194)
    add_block(model, fr, -0.05, 0.05, -0.05, 0.05, z, z + 0.2, stone)
    f, z = viewer(fr), z + 0.2
    loft(model, f,
         [(z, 0.0, 0.0, 0.03, 0.035), (z + 0.08, 0.0, 0.0, 0.035, 0.06),
                    (z + 0.13, 0.0, 0.0, 0.025, 0.05)], (206, 200, 216))
    add_spheroid(model, f, 0.0, 0.0, z + 0.18, 0.036, (206, 150, 124), rings=5,
                 n=8)
    add_spheroid(model, f, -0.01, 0.0, z + 0.195, 0.036, (150, 60, 40),
                 rings=4, n=8, dome=True)


def lawn_rim(model, fr, look):
    """The plinth with a bright strip of grass round a stone middle."""
    return plinth(model, fr, look, (96, 156, 40), zones=[
        (-0.2, 0.2, -0.2, 0.2, (150, 150, 144))])


def railcar(model, fr, look):
    """A blue railcar on a cut stone."""
    z = lawn_rim(model, fr, look)
    stone, blue = (160, 160, 154), (58, 62, 160)
    add_solid(model, [fr.world(a * 0.165, b * 0.165, z) for a, b in CORNERS],
              [fr.world(a * 0.13, b * 0.13, z + 0.15) for a, b in CORNERS],
              stone, side_shader=speckle_shader(stone))
    z += 0.15
    add_block(model, fr, -0.17, 0.17, -0.05, 0.05, z, z + 0.025, (60, 44, 38))
    for z0, z1, c in ((0.025, 0.06, blue), (0.06, 0.085, (34, 36, 80)),
                      (0.085, 0.115, blue)):
        add_block(model, fr, -0.16, 0.16, -0.06, 0.06, z + z0, z + z1, c)


def stupa(model, fr, look):
    """A white dome on five steps under a golden spire."""
    z = lawn_rim(model, fr, look)
    white = (214, 212, 216)
    for k in range(5):
        w = 0.16 - 0.011 * k
        add_block(model, fr, -w, w, -w, w, z + 0.058 * k,
                  z + 0.058 * k + 0.045, white)
        w -= 0.012
        add_block(model, fr, -w, w, -w, w, z + 0.058 * k + 0.045,
                  z + 0.058 * (k + 1), shade(white, 0.75))
    z += 0.29
    add_block(model, fr, -0.155, 0.155, -0.155, 0.155, z, z + 0.03,
              (150, 150, 170))
    dome(model, fr, 0, 0, z + 0.03, 0.13, white)
    lathe(model, fr, 0, 0, [(z + 0.15, 0.04, GOLD), (z + 0.18, 0.04, GOLD),
                            (z + 0.19, 0.015, GOLD), (z + 0.27, 0.0, GOLD)],
          n=8)
    limb(model, viewer(fr), [(0, -0.03, z + 0.22), (0, 0.03, z + 0.22)], 0.018,
         GOLD)


MOSAIC = ((150, 128, 150), (166, 142, 116), (124, 142, 142), (148, 116, 104),
          (134, 134, 120), (112, 130, 134), (160, 148, 96))


def torch(model, fr, look):
    """Liberty's forearm holding up the torch."""
    olive, red = (104, 104, 50), (164, 72, 62)
    mosaic(model, fr, look, MOSAIC, [
        (-0.5, -0.5, 0.13, olive), (0.5, 0.5, 0.13, olive),
        (0.44, -0.44, 0.17, red), (0.44, -0.44, 0.1, (196, 176, 140))])
    for d in (-0.48, 0.48):
        cypress(model, fr, d, d, 0.07, 0.4, look, (32, 108, 40))
    base, arm = (108, 128, 142), (104, 148, 178)
    add_block(model, fr, -0.19, 0.19, -0.19, 0.19, 0.0, 0.18, base,
              side_shader=masonry(fr, base, h=0.07, w=0.12))
    f = viewer(fr)
    loft(model, f,
         [(0.18, 0.0, 0.03, 0.13, 0.155), (0.3, 0.0, 0.03, 0.12, 0.14),
                    (0.5, 0.0, 0.08, 0.11, 0.125), (0.7, 0.0, 0.13, 0.08, 0.1),
                    (0.78, 0.0, 0.15, 0.07, 0.08)], arm)
    limb(model, f, [(0.06, 0.09, 0.72), (0.08, 0.2, 0.68), (0.06, 0.22, 0.6)],
         0.05, shade(arm, 0.85))
    f = viewer(fr, 0.1, 0.1)
    lathe(model, f, 0, 0, [
        (0.74, 0.07, arm), (0.8, 0.09, arm), (0.86, 0.15, arm),
        (0.9, 0.16, shade(arm, 0.8)), (0.93, 0.13, arm), (0.99, 0.14, arm),
        (1.0, 0.1, arm)], n=16)
    flame = (232, 186, 56)
    loft(model, f, [(0.99, 0, 0, 0.09, 0.1), (1.08, 0, 0.0, 0.12, 0.13),
                    (1.18, 0, 0.0, 0.1, 0.13), (1.26, 0, 0.03, 0.06, 0.09),
                    (1.31, 0, 0.07, 0.02, 0.03)], flame)
    loft(model, f,
         [(1.12, 0.02, -0.06, 0.06, 0.07), (1.25, 0.02, -0.08, 0.04, 0.05),
                    (1.38, 0.02, -0.12, 0.005, 0.01)], shade(flame, 1.08), n=8)


def dictator(model, fr, look):
    """A bearded giant on a red stone inside a ring of red posts."""
    mosaic(model, fr, look, MOSAIC)
    for a, b in CORNERS[:3]:
        cypress(model, fr, 0.51 * a, 0.51 * b, 0.07, 0.42, look, (32, 108, 40))
    red = (150, 38, 30)
    posts = [(0.31 * a, 0.31 * b) for a, b in
             ((-1, -0.5), (-0.5, -1), (0.5, -1), (1, -0.5), (1, 0.5), (0.5, 1),
              (-0.5, 1), (-1, 0.5))]
    for (s, p), (s1, p1) in zip(posts, posts[1:] + posts[:1]):
        add_frustum(model, fr, s, p, 0.02, 0.02, 0.0, 0.16, red, n=6)
        limb(model, fr, [(s, p, 0.13), ((s + s1) / 2, (p + p1) / 2, 0.07),
                         (s1, p1, 0.13)], 0.008, (60, 50, 50))
    add_block(model, fr, -0.125, 0.125, -0.125, 0.125, 0.0, 0.13, red)
    f, z, h, stone = viewer(fr), 0.13, 1.07, (104, 164, 144)
    figure(model, f, z, h, stone, broad=1.25)
    for side in (-1, 1):        # a cloak over the shoulders
        loft(model, f, [(z + 0.4 * h, -0.05, side * 0.13, 0.03, 0.04),
                        (z + 0.8 * h, -0.03, side * 0.13, 0.05, 0.07)],
             shade(stone, 0.8), n=6)
    add_spheroid(model, f, 0.05, 0.0, z + 0.875 * h, 0.05, shade(stone, 0.85),
                 rings=5, n=8, rise=1.3)


def bust(model, fr, look):
    """A golden bust between two standards."""
    white, red = (220, 214, 190), (176, 56, 48)
    mosaic(model, fr, look, ((150, 116, 90), (158, 140, 160), (164, 160, 90),
                             (146, 128, 160), (170, 166, 104)), [
        (0.36 * a, 0.36 * b, r, c) for a, b in ((-1, -1), (1, 1))
        for r, c in ((0.2, red), (0.155, white))] + [
        (0.4, -0.4, 0.16, (176, 134, 50)), (0.4, -0.4, 0.11, (176, 160, 130))])
    for d in (-0.36, 0.36):
        f = viewer(fr, d, d)
        add_beam(model, f.world(0, 0, 0), f.world(0, 0, 0.5), 0.018, BASALT)
        for side in (-1, 1):
            add_block(model, f, 0.0, 0.03, side * 0.045 - 0.035,
                      side * 0.045 + 0.035, 0.14, 0.38, (188, 18, 22))
        add_spheroid(model, f, 0.0, 0.0, 0.56, 0.12, (86, 88, 28), rings=6,
                     n=10, shader=foliage((86, 88, 28)))
    base, gold = (84, 84, 116), (196, 136, 34)
    add_block(model, fr, -0.155, 0.155, -0.155, 0.155, 0.0, 0.14, base,
              side_shader=speckle_shader(base))
    f = viewer(fr)
    loft(model, f, [(0.14, 0, 0, 0.09, 0.1), (0.2, 0, 0, 0.07, 0.07),
                    (0.24, 0, 0, 0.1, 0.12), (0.3, 0.0, 0.0, 0.16, 0.3),
                    (0.42, 0.0, 0.0, 0.17, 0.355), (0.52, 0, 0, 0.16, 0.33),
                    (0.61, 0, 0, 0.13, 0.23), (0.66, 0, 0, 0.1, 0.12)], gold,
         n=14)
    for k in range(5):          # folds of the toga
        limb(model, f, [(0.13, -0.24 + 0.07 * k, 0.58 - 0.02 * k),
                        (0.185, -0.02 + 0.05 * k, 0.36 - 0.015 * k)], 0.022,
             shade(gold, 0.68))
    loft(model, f, [(0.62, 0, 0, 0.09, 0.09), (0.74, 0, 0, 0.09, 0.09)], gold)
    loft(model, f, [(0.68, 0.03, 0, 0.06, 0.05), (0.74, 0.02, 0, 0.12, 0.11),
                    (0.88, 0.0, 0, 0.15, 0.145), (0.98, -0.01, 0, 0.14, 0.145),
                    (1.05, -0.02, 0, 0.09, 0.1), (1.08, -0.02, 0, 0.02, 0.02)],
         gold, n=14)
    dark = (104, 62, 16)
    for side in (-1, 1):
        add_block(model, f, 0.12, 0.147, side * 0.055 - 0.026,
                  side * 0.055 + 0.026, 0.865, 0.89, dark)
        add_block(model, f, -0.03, 0.02, side * 0.15 - 0.012,
                  side * 0.15 + 0.012, 0.8, 0.9, shade(gold, 0.85))
    add_block(model, f, 0.12, 0.165, -0.016, 0.016, 0.8, 0.88,
              shade(gold, 1.1))
    add_block(model, f, 0.1, 0.142, -0.035, 0.035, 0.76, 0.772, dark)


def roundabout(model, fr, look):
    """A great tree in a round garden, lamps and posts outside its fence."""
    paved(model, fr, look, (134, 136, 122), PLOT, discs=[
        (0, 0, 0.56, (112, 122, 60)), (0, 0, 0.47, (94, 128, 14))])
    fence_ring(model, fr, 0, 0, 0.49, (86, 62, 40), 0.13)
    broadleaf(model, fr, 0, 0, 1.3, 0.42, look, (66, 118, 36))
    for s, p in ((-0.14, -0.2), (0.3, -0.13), (-0.03, 0.22)):
        shrub(model, fr, s, p, 0.14, colour=look.lawn((52, 104, 74)))
    grey = (176, 180, 182)
    for s, p in ((-0.05, -0.55), (0.55, 0.05), (-0.55, -0.05), (0.05, 0.55)):
        f = viewer(fr, s, p)
        out = -1 if s + p < 0 else 1
        add_beam(model, f.world(0, 0, 0), f.world(0, 0, 0.8), 0.018, grey)
        limb(model, f, [(0, 0, 0.8), (0, out * 0.09, 0.81)], 0.03, grey)
    for s, p in ((0.34, -0.6), (0.6, -0.34), (-0.3, -0.6), (0.6, 0.3)):
        for z, c in ((0.0, WHITE), (0.08, DARK_STONE), (0.16, WHITE)):
            add_beam(model, fr.world(s, p, z), fr.world(s, p, z + 0.08), 0.02,
                     c)


def server(model, fr, look):
    """A computer and its router on a grey block, on a paved cross."""
    for s0, s1, p0, p1 in ((-0.22, 0.22, -PLOT, PLOT),
                           (-PLOT, -0.22, -0.22, 0.22),
                           (0.22, PLOT, -0.22, 0.22)):
        add_face(model, [fr.world(s, p, 0.003) for s, p in
                         ((s0, p0), (s1, p0), (s1, p1), (s0, p1))], COBBLE,
                 outward=fr.world(0, 0, -1), shader=yard(fr, COBBLE,
                                                         setts=0.045,
                                                   grain=0.4))
    for a, b in CORNERS:
        add_frustum(model, fr, 0.44 * a, 0.44 * b, 0.045, 0.055, 0.0, 0.07,
                    (150, 122, 72), n=8)
        cypress(model, fr, 0.44 * a, 0.44 * b, 0.06, 0.29, look, (28, 72, 44),
                0.05)
    dark, face, light = (92, 92, 94), (190, 190, 192), (240, 240, 242)
    add_block(model, fr, -0.17, 0.16, -0.27, 0.28, 0.0, 0.24, dark)
    wall_quad(model, fr, (-0.17, -0.27), (0.16, -0.27), 0.0, 0.24, 0.003, face,
              (0, 1))
    wall_quad(model, fr, (-0.12, -0.27), (0.1, -0.27), 0.06, 0.19, 0.008,
              (246, 190, 70), (0, 1))
    for k in range(3):
        wall_quad(model, fr, (-0.08 + 0.06 * k, -0.27),
                  (-0.05 + 0.06 * k, -0.27), 0.1, 0.15, 0.012, BASALT, (0, 1))
    add_block(model, fr, -0.05, 0.05, -0.12, -0.02, 0.24, 0.38, face)
    add_block(model, fr, -0.09, 0.09, -0.17, 0.17, 0.36, 0.76, (166, 166, 168))
    wall_quad(model, fr, (-0.09, -0.17), (0.09, -0.17), 0.36, 0.76, 0.003,
              light, (0, 1))
    for k in range(5):
        wall_quad(model, fr, (-0.06, -0.17), (0.06, -0.17), 0.52 + 0.058 * k,
                  0.535 + 0.058 * k, 0.006, dark, (0, 1))
    wall_quad(model, fr, (0.02, -0.17), (0.05, -0.17), 0.44, 0.47, 0.006, RED,
              (0, 1))
    add_block(model, fr, -0.06, 0.06, -0.08, 0.1, 0.76, 0.8, (56, 58, 62))
    add_beam(model, fr.world(-0.05, 0.02, 0.78), fr.world(-0.05, 0.02, 0.94),
             0.014, DARK_STONE)


LANDMARKS = {
    "DenkFlor": fountains,
    "denkforum": goddess,
    "DenkGeorg": town_house,
    "DenkHajo": gardener,
    "DenkOwen": boatman,
    "DenkPatrick": apple,
    "DenkRaven": express,
    "DenkSeth": exhibition,
    "DenkTomas": thinker,
    "denktrack": knight,
    "DenkTrikky": lecturer,
    "DenkVM": railcar,
    "DenkVolker": stupa,
    "rmax_DenkManualTeam": torch,
    "rmax_dictator_statue": dictator,
    "rmax_fabio_bust": bust,
    "roundabout": roundabout,
    "WernerServer": server,
}
