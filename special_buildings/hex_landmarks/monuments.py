"""The landmarks of `special_buildings/monuments`: statues, most on the
black plinth or among the corner beds of `parts`."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.building_kit import add_beam, wall_quad
from tools.threed.factory_kit import fence_round
from tools.threed.hex_synth import hash_noise01
from tools.threed.plot import (
    BLOOMS, COBBLE, CORNERS, DARK_STONE, GOLD, LEAF, PLOT, RED, SETTS, SLATE,
    TRUNK, bed_square, cypress, dome, lathe, limb, loft, on_wall, paved,
    rod, viewer)
from tools.threed.props import along, bench, shade, shrub, wall_sign
from tools.threed.sculpture import both, face, figure, sculpt
from tools.threed.shaders import speckle_shader
from tools.threed.snow import summer_only, sweep
from tools.threed.solids import (
    Frame, add_block, add_face, add_frustum, add_solid, add_spheroid, ngon)
from tools.threed.textures import (
    flowers, foliage, weathered, windows, yard)
from tools.threed.trees import MOUND, tree

from .parts import HOLLY, clipped, flame, plan

BASALT, VEIN = (34, 50, 60), (66, 84, 92)
YEW = ((150, 176, 92), (20, 50, 22))    # its leaves in the sun, in the shade
BOX = ((222, 212, 150), (30, 42, 14))


def plinth(model, fr: Frame, top, **kw):
    """The black stone block most monuments stand on, in a cobbled square
    with a strip of grass round its foot; `top` colours what lies on it,
    painted by `kw` as by `textures.yard`.  Returns its height."""
    w, h, rim = 0.35, 0.325, (150, 152, 142)
    paved(model, fr, COBBLE, **SETTS, zones=[
        (-w - 0.04, w + 0.04, -w - 0.04, w + 0.04, (98, 112, 44))])
    add_block(model, fr, -w, w, -w, w, 0.0, h, rim,
              side_shader=weathered(BASALT, VEIN, size=0.09, share=0.55))
    w -= 0.03
    add_face(model, [fr.world(s, p, h + 0.004) for s, p in
                     ((-w, -w), (w, -w), (w, w), (-w, w))], top,
             outward=fr.world(0, 0, 0), shader=yard(fr, top, **kw))
    return h


def mosaic(model, fr: Frame, fields, n, **kw):
    """A square of `n` by `n` coloured fields with white joints; `fields`
    holds the colour by how many fields off the middle a field lies, the
    nearer axis first."""
    w, m = 2 * PLOT / n, n // 2
    paved(model, fr, (214, 212, 204), grain=0.42, zones=[
        (i * w - w / 2 + 0.01, i * w + w / 2 - 0.01,
         j * w - w / 2 + 0.01, j * w + w / 2 - 0.01,
         fields[tuple(sorted((abs(i), abs(j))))])
        for i in range(-m, m + 1) for j in range(-m, m + 1)], **kw)


def topiary(model, fr: Frame, s, p, r, h, colours=YEW):
    """A tree clipped to a cone with a round shoulder."""
    clipped(model, fr, s, p, r, h, colours, (
        (0.0, 0.8), (0.16, 1.0), (0.42, 0.9), (0.66, 0.66), (0.86, 0.36),
        (0.96, 0.14), (1.0, 0.03)), grain=0.8)


def wreath(model, fr: Frame, s, p, r0, r1, shader, *, z=0.008, n=20):
    """A flat ring on the ground from `r0` to `r1` round `(s, p)`."""
    for k in range(n):
        a, b = math.tau * k / n, math.tau * (k + 1) / n
        add_face(model, [fr.world(s + r * math.cos(t), p + r * math.sin(t), z)
                         for r, t in ((r0, a), (r1, a), (r1, b), (r0, b))],
                 (0, 0, 0), outward=fr.world(s, p, -9), shader=shader)


def carpet(model, fr: Frame, corners, colour, *, z=0.006, **kw):
    """A flat field of the paving through convex plan `corners`."""
    add_face(model, [fr.world(s, p, z) for s, p in corners], colour,
             outward=fr.world(0, 0, -9), shader=yard(fr, colour, **kw))


def blossom(model, f: Frame, s, p, z, colour=(250, 232, 60)):
    """A yellow flower as large as a head on its stalk, six petals round
    an eye, looking along `f`."""
    limb(model, f, [(s, p, 0.0), (s, p, z)], 0.013, (84, 96, 104))
    for k in range(6):
        a = math.tau * k / 6
        add_spheroid(model, f, s + 0.01, p + 0.038 * math.cos(a),
                     z + 0.038 * math.sin(a), 0.021, colour, rings=3, n=6)
    add_spheroid(model, f, s, p, z, 0.02, (178, 130, 20), rings=3, n=6)


def jet(model, fr: Frame, s, p, z, h=0.13):
    """A small fountain."""
    add_frustum(model, fr, s, p, 0.055, 0.055, z, z + 0.02, (96, 196, 206),
                n=8)
    add_frustum(model, fr, s, p, 0.03, 0.014, z + 0.02, z + h,
                (176, 226, 232), n=6)


def fence_ring(model, fr: Frame, s, p, r, colour, h, *, n=24):
    ring = [fr.world(a, b, 0)[:2] for a, b in ngon(s, p, r, n)]
    fence_round(model, ring, colour, h=h, post_every=0.045)


FLOWERS = (108, 120, 40), (244, 190, 60), (226, 110, 40)


def fountains(model, fr):
    """An angel over four fountains."""
    z = plinth(model, fr, (126, 116, 62), blotch=0.5, zones=[
        (min(a * 0.12, a * 0.32), max(a * 0.12, a * 0.32),
         min(b * 0.12, b * 0.32), max(b * 0.12, b * 0.32), (150, 200, 204))
        for a, b in CORNERS])
    for a, b in CORNERS:
        jet(model, fr, 0.21 * a, 0.21 * b, z, 0.17)
    for k in range(4):
        add_block(model, along(fr, 0, 0, 90 * k), 0.1, 0.32, -0.11, 0.11, z,
                  z + 0.025, FLOWERS[0], top_shader=flowers(*FLOWERS),
                  side_shader=flowers(*FLOWERS))
    add_block(model, fr, -0.1, 0.1, -0.1, 0.1, z, z + 0.24, (176, 156, 128),
              side_shader=speckle_shader((176, 156, 128)))
    f, z = viewer(fr), z + 0.24
    stone = (156, 166, 156)
    sculpt(model, f, z, [
        (stone, [
            [(0.0, 0.0, 0.03, 0.05), (0.0, 0.0, 0.18, 0.036),
             (0.0, 0.0, 0.29, 0.038)],
            [(0.0, -0.045, 0.31, 0.02), (0.0, 0.0, 0.32, 0.022),
             (0.0, 0.045, 0.31, 0.02)],
            *both([(0.0, 0.05, 0.31, 0.018), (0.03, 0.055, 0.22, 0.015),
                   (0.06, 0.015, 0.25, 0.013)]),
            [(0.0, 0.0, 0.33, 0.016), (0.005, -0.008, 0.42, 0.032)]]),
        (shade(stone, 0.85), both(          # the wings
            [(-0.03, 0.025, 0.12, 0.012), (-0.035, 0.03, 0.29, 0.02)],
            [(-0.04, 0.05, 0.07, 0.012), (-0.045, 0.055, 0.32, 0.022)],
            [(-0.045, 0.075, 0.13, 0.012), (-0.05, 0.08, 0.36, 0.018)])),
        (shade(stone, 0.7), [[(-0.01, -0.01, 0.43, 0.03)]])], cell=0.011)


def goddess(model, fr):
    """A tall stone woman in a robe between two clipped trees."""
    bed_square(model, fr)
    for d in (-0.4, 0.4):
        topiary(model, fr, d, d, 0.145, 0.73)
    base, stone = (268, 226, 178), (236, 190, 164)
    add_block(model, fr, -0.115, 0.115, -0.115, 0.115, 0.0, 0.19, base,
              side_shader=speckle_shader(base))
    f, z, start = viewer(fr, 0.02, 0.02), 0.19, len(model.quads)
    sculpt(model, f, z, [
        (stone, [
            *both([(0.06, 0.035, 0.02, 0.028), (0.0, 0.035, 0.05, 0.032),
                   (0.0, 0.04, 0.3, 0.042), (0.0, 0.045, 0.62, 0.06)],
                  [(0.05, 0.045, 0.9, 0.04)],
                  [(0.0, 0.0, 0.98, 0.045), (0.0, 0.1, 0.94, 0.04)]),
            [(0.01, 0.0, 0.7, 0.085), (0.0, 0.0, 0.82, 0.07),
             (0.01, 0.0, 0.92, 0.075)],
            [(0.0, 0.0, 0.98, 0.04), (0.03, 0.0, 1.09, 0.042),
             (0.02, 0.0, 1.14, 0.052)],
            [(0.0, -0.11, 0.94, 0.04), (0.01, -0.125, 0.78, 0.032),
             (0.07, -0.085, 0.64, 0.026)],
            [(0.0, 0.11, 0.94, 0.04), (0.03, 0.14, 0.83, 0.032),
             (0.05, 0.12, 1.03, 0.024)],
            [(0.015, 0.0, 1.18, 0.058), (0.0, 0.0, 1.28, 0.022)]]),
        (shade(stone, 0.8), [
            # Her hair, the shawl, two folds of the skirt.
            *both([(0.0, 0.05, 1.14, 0.034), (0.0, 0.065, 1.09, 0.034)],
                  [(-0.04, 0.1, 0.92, 0.045), (-0.03, 0.12, 0.6, 0.034),
                   (-0.03, 0.115, 0.32, 0.032)],
                  [(0.0, 0.03, 0.62, 0.078), (0.0, 0.045, 0.3, 0.058)]),
            [(0.08, 0.06, 0.72, 0.016), (0.09, 0.02, 0.56, 0.018),
             (0.07, 0.03, 0.32, 0.016)],
            [(0.07, -0.07, 0.6, 0.014), (0.06, -0.065, 0.32, 0.016)]]),
        (shade(stone, 0.5), [
            [(0.05, -0.1, 0.72, 0.012), (0.09, 0.0, 0.69, 0.014),
             (0.05, 0.1, 0.72, 0.012)]]),               # the girdle
        (shade(stone, 0.9), [                           # the lotus
            [(0.05, 0.12, 1.05, 0.024), (0.05, 0.12, 1.14, 0.038),
             (0.05, 0.11, 1.23, 0.018)]])])
    face(model, f, 0.074, z + 1.1, 0.05, stone)
    sweep(model, start)


def town_house(model, fr):
    """A blue house in miniature, turrets on its corners."""
    z = plinth(model, fr, (150, 158, 152), setts=0.07, zones=[
        (-0.25, 0.25, -0.25, 0.25, (92, 108, 56))])
    for a, b in CORNERS[:3]:
        topiary(model, fr, 0.5 * a, 0.5 * b, 0.115, 0.56, BOX)
    wall, frame = (176, 166, 250), (250, 124, 70)
    roof, dark = (126, 160, 190), (44, 52, 84)
    f = along(fr, 0.0, 0.03)
    w, top = 0.15, z + 0.38
    add_block(model, f, -w, w, -w, w, z, top, wall,
              side_shader=windows(f, wall, (104, 92, 176), (226, 130, 100),
                                  t=0.1, z=0.19, z0=z, w=0.55, h=0.8))
    for a, b in CORNERS:
        add_block(model, f, a * w - 0.013, a * w + 0.013, b * w - 0.013,
                  b * w + 0.013, z, top, frame)
    for q in (0.0, 0.19, 0.38):       # string courses
        add_block(model, f, -w - 0.008, w + 0.008, -w - 0.008, w + 0.008,
                  z + q - 0.008, z + q + 0.008, frame)
    add_solid(model, [f.world(a * 0.165, b * 0.165, top) for a, b in CORNERS],
              [f.world(a * 0.13, b * 0.13, top + 0.1) for a, b in CORNERS],
              roof, side_shader=speckle_shader(shade(roof, 0.75)),
              top_shader=speckle_shader(roof))
    for a, b in CORNERS:                    # turrets, chimneys, dormers
        lathe(model, f, 0.15 * a, 0.15 * b, [
            (top - 0.03, 0.024, dark), (top + 0.07, 0.024, dark),
            (top + 0.13, 0.0, SLATE)], n=8)
        add_block(model, f, 0.05 * a - 0.012, 0.05 * a + 0.012,
                  0.09 * b - 0.012, 0.09 * b + 0.012, top + 0.08,
                  top + 0.15, dark)
    for t in (-0.05, 0.05):
        for side, at in (("s", 0.165), ("p", -0.165)):
            on_wall(model, f, side, at, [t], 0.05, top + 0.005, top + 0.06,
                    (240, 214, 130))
    for x, y, r in ((-16, 24, 0.075), (3, 13, 0.05), (20, 23, 0.06),
                    (-20, 20, 0.05)):
        s, p = plan(x, y, z)
        tree(model, fr, s, p, 1.35 * r, r, (70, 100, 60), MOUND, z=z,
             foot=0.0, evergreen=True)
    for x, y, c in ((-9, 14, (240, 200, 110)), (11, 17, (240, 90, 20)),
                    (-19, 20, (240, 90, 20)), (1, 10, (240, 190, 90))):
        s, p = plan(x, y, z)
        add_spheroid(model, fr, s, p, z + 0.01, 0.025, c, rings=3, n=6)


def gardener(model, fr):
    """A man in black on a stepped round stage among flowers."""
    paved(model, fr, (112, 114, 46), blotch=0.7, grain=0.4, zones=[
        (min(a * 0.35, a * PLOT), max(a * 0.35, a * PLOT),
         min(b * 0.35, b * PLOT), max(b * 0.35, b * PLOT), (84, 26, 84))
        for a, b in CORNERS])
    bloom = flowers((64, 96, 24), (232, 24, 12), (206, 30, 10),
                    (240, 210, 40), share=0.62)
    for k in range(12):         # beds round the stage
        q = [(r * math.cos(a), r * math.sin(a)) for r, a in
             ((0.41, k * math.pi / 6 - 0.17), (0.57, k * math.pi / 6 - 0.15),
              (0.57, k * math.pi / 6 + 0.15), (0.41, k * math.pi / 6 + 0.17))]
        add_face(model, [fr.world(*c, 0.006) for c in q], LEAF,
                 outward=fr.world(0, 0, -1), shader=bloom)
    for a, b in CORNERS[:3]:
        clipped(model, fr, 0.415 * a, 0.415 * b, 0.112, 0.45,
                ((74, 150, 50), (18, 54, 18)),
                ((0.0, 0.8), (0.12, 0.94), (0.45, 1.0),
                                (0.7, 0.86), (0.88, 0.58), (1.0, 0.1)))
    grey, ring, dark = (150, 150, 162), (178, 96, 98), (40, 34, 36)
    lathe(model, fr, 0.0, 0.0, [
        (0.0, 0.37, ring), (0.025, 0.36, (190, 200, 140)),
        (0.03, 0.29, dark), (0.13, 0.29, dark), (0.14, 0.34, ring),
        (0.185, 0.35, ring), (0.186, 0.32, grey)], n=28)
    for k in range(10):         # the pillars under its rim
        a = math.tau * (k + 0.5) / 10
        limb(model, fr, [(0.33 * math.cos(a), 0.33 * math.sin(a), 0.02),
                         (0.33 * math.cos(a), 0.33 * math.sin(a), 0.15)],
             0.03, dark)
    for k in range(6):
        r, z = 0.32 - 0.035 * k, 0.185 + 0.028 * k
        lathe(model, fr, 0.0, 0.0, [
            (z, r, shade(grey, 0.5)), (z + 0.018, r, grey),
            (z + 0.028, r - 0.02, grey), (z + 0.028, r - 0.035, grey)], n=28)
    for x, y, h in ((17, 8, 0.45), (-39, -3, 0.18), (-14, -22, 0.29),
                    (41, 6, 0.32)):
        blossom(model, viewer(fr, *plan(x, y)), 0.0, 0.0, h)
    f, z, h = viewer(fr, 0.02, 0.02), 0.35, 0.66
    black, skin = (62, 62, 68), (210, 160, 130)
    straw = (236, 206, 124)
    figure(model, f, z, h, black, (26, 26, 30), skin, broad=1.1,
           hair=(130, 80, 60), shoes=(90, 60, 40), arms="crook")
    lathe(model, f, 0.0, 0.0, [
        (z + 0.96 * h, 0.1 * h, straw), (z + 0.98 * h, 0.09 * h, straw),
        (z + 0.98 * h, 0.06 * h, straw), (z + 1.04 * h, 0.05 * h, straw)],
          n=12)
    add_block(model, f, 0.09, 0.1, -0.08, -0.03, z + 0.45, z + 0.47,
              (220, 200, 50))                         # the badge


def boatman(model, fr):
    """A man on the shore, his boat on end beside him, before the sea."""
    shore, sea = (232, 216, 214), (24, 30, 104)
    z = plinth(model, fr, shore, zones=[(-0.32, 0.32, 0.03, 0.32, sea)])
    add_face(model, [fr.world(s, p, z + 0.006) for s, p in
                     ((-0.32, 0.03), (0.32, 0.03), (0.32, 0.32),
                      (-0.32, 0.32))], sea, outward=fr.world(0, 0, 0),
             shader=flowers(sea, (96, 170, 214), share=0.06))
    figure(model, viewer(fr, -0.03, -0.15), z, 0.43, (290, 264, 270),
           (24, 20, 24), (214, 150, 126), broad=0.85, hair=(170, 96, 90))
    f, wood, inside = viewer(fr, 0.19, -0.025), (246, 186, 116), (112, 40, 22)
    hull = [(0.0, 0.02), (0.02, 0.045), (0.06, 0.06), (0.22, 0.06),
            (0.26, 0.045), (0.28, 0.02)]
    loft(model, f, [(z + a, -0.02, 0.0, 0.03, w) for a, w in hull], wood)
    for (a, v), (b, w) in zip(hull, hull[1:]):
        for side, colour in ((-1, inside), (1, wood)):
            rim = [(0.05, side * v, z + a), (0.05, side * w, z + b)]
            add_face(model, [f.world(*q) for q in
                             (*rim, (0.012, 0, z + b), (0.012, 0, z + a))],
                     colour, outward=f.world(-1, 0, z))
            limb(model, f, rim, 0.016, shade(wood, 0.8))
    for a in (0.09, 0.18):      # the thwarts
        limb(model, f, [(0.045, -0.055, z + a), (0.045, 0.055, z + a)], 0.016,
             shade(wood, 0.5))


def apple(model, fr):
    """An apple as large as a house."""
    bed_square(model, fr, (104, 116, 48))
    for a, b in CORNERS[:3]:
        bench(model, viewer(fr, 0.43 * a, 0.43 * b), 0.0, 0.0,
              colour=(104, 40, 44))
    stone = (322, 264, 200)
    add_block(model, fr, -0.22, 0.22, -0.22, 0.22, 0.0, 0.27, (150, 146, 140),
              side_shader=speckle_shader(stone))
    wall_quad(model, fr, (-0.12, -0.22), (0.04, -0.22), 0.12, 0.22, 0.004,
              (196, 200, 200), (0, 1))
    f = viewer(fr)
    skin, blush = np.array((150, 22, 14), float), np.array((255, 104, 50),
                                                           float)

    def peel(wx, wy, sx, sy):
        """Redder to the right, streaked."""
        s, p = f.local(wx, wy)
        t = np.clip(0.55 - 3.4 * p + 0.3 * hash_noise01(
            sx.astype(np.uint32), sy.astype(np.uint32)), 0, 1)[:, None]
        return skin + (blush - skin) * t * 0.85, np.ones(len(wx), bool)
    lathe(model, fr, 0, 0, [(z, r, (190, 40, 24)) for z, r in (
        (0.2, 0.1), (0.23, 0.17), (0.31, 0.235), (0.42, 0.265), (0.52, 0.262),
        (0.6, 0.22), (0.655, 0.14), (0.66, 0.05))],
          n=20, side_shader=peel)
    add_beam(model, fr.world(0, 0, 0.64), fr.world(0.0, 0.03, 0.7), 0.02,
             TRUNK)


def express(model, fr):
    """An express train running out over the plinth's edge."""
    z = plinth(model, fr, (156, 160, 150), lines=[
        (-0.12, -0.3, -0.12, 0.3, 0.03, (112, 72, 60)),
        (0.12, -0.3, 0.12, 0.3, 0.03, (112, 72, 60))])
    for d in (-0.5, 0.5):
        topiary(model, fr, d, d, 0.14, 0.74)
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


def exhibition(model, fr):
    """A man before two boards of pictures."""
    z = plinth(model, fr, (226, 214, 214))
    for s, p in ((-0.12, -0.23), (0.17, -0.17), (0.15, 0.12)):
        cypress(model, fr, s, p, 0.035, 0.19, (34, 110, 40), z)
    post, board = (150, 96, 44), (330, 330, 326)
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
    figure(model, viewer(fr, -0.04, 0.04), z, 0.45, (58, 54, 72),
           (72, 98, 156), (170, 130, 110), hair=(50, 40, 40))


def thinker(model, fr):
    """A white man, arms folded, a plate for a head, on a goblet of a
    column, slim trees in the corners."""
    bed_square(model, fr)
    for x, y, h in ((-42, -5, 0.8), (-7, 22, 0.62), (10, 22, 0.62),
                    (37, 4, 0.67), (43, -3, 0.66), (-6, -21, 0.66),
                    (6, -21, 0.66)):
        flame(model, fr, *plan(x, y), 0.105, h)
    white, line = (276, 268, 278), (44, 38, 46)
    lathe(model, fr, 0, 0, [
        (0.0, 0.04, white), (0.44, 0.095, line), (0.455, 0.095, line),
        (0.47, 0.1, white), (0.51, 0.13, line), (0.525, 0.14, line),
        (0.54, 0.15, white), (0.575, 0.15, white), (0.59, 0.135, white)],
        n=16)
    f = viewer(fr, 0.02, 0.02)
    # A dark one behind him draws his outline.
    figure(model, viewer(fr, 0.0, 0.04), 0.6, 0.62, line, arms="folded",
           broad=1.32)
    figure(model, f, 0.59, 0.62, white, arms="folded", broad=1.2, more=[
        (line, [        # his belt, the shadow under his arms, his collar
            [(0.055, -0.06, 0.46, 0.022), (0.075, 0.0, 0.45, 0.022),
             (0.055, 0.06, 0.46, 0.022)],
            [(0.09, -0.1, 0.59, 0.016), (0.1, 0.05, 0.595, 0.016),
             (0.06, 0.12, 0.59, 0.016)],
            [(0.085, 0.0, 0.72, 0.012), (0.05, 0.0, 0.8, 0.012)]])])
    lathe(model, f, 0.0, 0.0, [
        (1.1, 0.04, white), (1.23, 0.044, line), (1.24, 0.1, line),
        (1.25, 0.12, white), (1.275, 0.12, white), (1.3, 0.07, white),
        (1.305, 0.0, white)], n=18)


def knight(model, fr):
    """A knight in armour, his hands on his sword."""
    bed_square(model, fr)
    for a, b in CORNERS:
        topiary(model, fr, 0.41 * a, 0.41 * b, 0.12, 0.55, BOX)
    base, steel = (268, 212, 170), (132, 134, 120)
    add_block(model, fr, -0.115, 0.115, -0.115, 0.115, 0.0, 0.18, base,
              side_shader=speckle_shader(base))
    f, z, h = viewer(fr, 0.03, 0.03), 0.18, 1.28
    start, iron = len(model.quads), (104, 102, 92)
    figure(model, f, z, h, steel, steel, iron, arms="hilt", gloss=2.4,
           shoes=(54, 56, 66), broad=0.8, more=[
               (steel, [*both([(0.0, 0.12, 0.77, 0.055)],
                              [(0.02, 0.04, 0.72, 0.075)]),
                        [(0.0, -0.05, 0.46, 0.075), (0.0, 0.05, 0.46, 0.075)],
                        [(0.0, 0.0, 0.5, 0.1), (0.0, 0.0, 0.42, 0.1)]])])
    add_beam(model, f.world(0.17, 0.0, z + 0.5 * h), f.world(0.13, 0.0, z),
             0.035, (66, 64, 62))
    sweep(model, start)


def lecturer(model, fr):
    """A bust on a column among four round beds with fountains."""
    z = plinth(model, fr, (166, 164, 172), setts=0.09, discs=[
        (0.21 * a, 0.21 * b, r, c) for a, b in CORNERS
        for r, c in ((0.1, (76, 130, 40)), (0.07, (170, 90, 40)))])
    for a, b in CORNERS:
        jet(model, fr, 0.21 * a, 0.21 * b, z, 0.15)
    stone = (246, 246, 240)
    add_frustum(model, fr, 0, 0, 0.055, 0.045, z, z + 0.18, stone, n=10)
    add_frustum(model, fr, 0, 0, 0.055, 0.055, z + 0.18, z + 0.2, stone, n=10)
    f, z = viewer(fr), z + 0.2
    skin = (216, 160, 132)
    sculpt(model, f, z, [
        ((206, 200, 216), [[(0.0, 0.0, 0.0, 0.035), (0.0, 0.0, 0.06, 0.048)],
                           [(0.0, -0.04, 0.09, 0.035),
                            (0.0, 0.04, 0.09, 0.035)]]),
        (skin, [[(0.0, 0.0, 0.1, 0.02), (0.0, 0.0, 0.17, 0.03)]]),
        ((150, 60, 40), [[(-0.01, 0.0, 0.185, 0.031)]])], cell=0.011)
    face(model, f, 0.031, z + 0.165, 0.026, skin)


def lawn_rim(model, fr):
    """The plinth with a bright strip of grass round a stone middle."""
    return plinth(model, fr, (96, 156, 40), zones=[
        (-0.2, 0.2, -0.2, 0.2, (150, 150, 144))])


def railcar(model, fr):
    """A blue railcar on a cut stone."""
    z = lawn_rim(model, fr)
    stone, blue = (160, 160, 154), (58, 62, 160)
    add_solid(model, [fr.world(a * 0.165, b * 0.165, z) for a, b in CORNERS],
              [fr.world(a * 0.13, b * 0.13, z + 0.15) for a, b in CORNERS],
              stone, side_shader=speckle_shader(stone))
    z += 0.15
    add_block(model, fr, -0.17, 0.17, -0.05, 0.05, z, z + 0.025, (60, 44, 38))
    for z0, z1, c in ((0.025, 0.06, blue), (0.06, 0.085, (34, 36, 80)),
                      (0.085, 0.115, blue)):
        add_block(model, fr, -0.16, 0.16, -0.06, 0.06, z + z0, z + z1, c)


def stupa(model, fr):
    """A white dome on five steps under a golden spire."""
    z = lawn_rim(model, fr)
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


def torch(model, fr):
    """Liberty's hand holding up the torch."""
    olive, red, sand = (108, 108, 46), (160, 62, 52), (168, 156, 116)
    slate, joint, w = (134, 146, 148), (214, 214, 206), 0.3
    paved(model, fr, slate, grain=0.4, zones=[
        (-0.27, 0.27, -0.27, 0.27, (146, 128, 140))] + [
        (min(a * w, a * PLOT), max(a * w, a * PLOT),
         min(b * w, b * PLOT), max(b * w, b * PLOT),
         olive if a == b else sand) for a, b in CORNERS], lines=[
        (*q, 0.02, joint) for v in (-w, w)
        for q in ((v, -PLOT, v, PLOT), (-PLOT, v, PLOT, v))])
    for d in (-1, 1):
        s, p = plan(0, -20 * d)
        wreath(model, fr, s, p, 0.14, 0.19, flowers(sand, red, share=0.6))
        carpet(model, fr, ngon(s, p, 0.155, 20), red, grain=0.5, z=0.009)
        carpet(model, fr, ngon(s, p, 0.1, 16), (214, 200, 164), z=0.012)
        flame(model, fr, d * 0.455, d * 0.455, 0.07, 0.4, HOLLY)
    base, arm = (104, 124, 140), (140, 196, 232)
    add_block(model, fr, -0.185, 0.185, -0.185, 0.185, 0.0, 0.17, base,
              side_shader=weathered((112, 132, 148), (58, 72, 88), size=0.07,
                                    share=0.6))
    f, pole = viewer(fr), 0.15
    loft(model, f, [(0.17, 0.0, -0.03, 0.09, 0.1), (0.3, 0.0, -0.025, 0.09,
                                                    0.095),
                    (0.42, 0.0, 0.0, 0.085, 0.09), (0.52, 0.0, 0.04, 0.08,
                                                    0.085),
                    (0.6, 0.01, 0.08, 0.085, 0.09),
                    (0.68, 0.01, 0.105, 0.085, 0.09),
                    (0.76, 0.0, 0.12, 0.07, 0.075),
                    (0.8, 0.0, 0.13, 0.03, 0.04)], arm, n=16)
    rod(model, f, [(0.02, pole, 0.22), (0.0, pole, 0.86)], 0.036, arm, n=10)
    for k in range(4):          # the fingers, closed round it
        z, r = 0.5 + 0.062 * k, 0.033
        rod(model, f, [(0.09, 0.05 + 0.012 * k, z + 0.03),
                       (0.115, 0.13 + 0.012 * k, z + 0.01),
                       (0.05, 0.215 - 0.006 * k, z - 0.005)], r, arm)
        add_spheroid(model, f, 0.05, 0.215 - 0.006 * k, z - 0.005, r, arm,
                     rings=4, n=8)
    rod(model, f, [(0.06, 0.06, 0.68), (0.1, 0.13, 0.77)], 0.032, arm)
    add_spheroid(model, f, 0.1, 0.13, 0.77, 0.032, arm, rings=4, n=8)
    lathe(model, f, 0, pole, [
        (0.78, 0.06, arm), (0.82, 0.08, arm), (0.85, 0.14, arm),
        (0.88, 0.15, shade(arm, 0.75)), (0.9, 0.145, arm),
        (0.92, 0.135, shade(arm, 0.8)), (0.95, 0.13, arm), (1.0, 0.15, arm),
        (1.03, 0.145, shade(arm, 0.8)), (1.05, 0.08, arm)], n=20)
    fire = (246, 206, 48)
    add_spheroid(model, f, 0.0, 0.165, 1.16, 0.14, fire, rise=0.95, rings=8,
                 n=16)
    for tip, z in ((-0.045, 1.33), (0.07, 1.36)):
        loft(model, f, [
            (1.12, 0.03, 0.1 + 0.4 * tip, 0.1, 0.09),
            (1.22, 0.03, 0.1 + 0.6 * tip, 0.075, 0.07),
            (0.5 * (1.22 + z), 0.03, 0.04 + 0.9 * tip, 0.045, 0.045),
            (z, 0.03, tip, 0.005, 0.01)], fire, n=10)


def dictator(model, fr):
    """A bearded giant wrapped in a cloak on a red stone inside a ring of
    red posts."""
    yellow, brick, stone = (176, 162, 70), (150, 102, 90), (118, 126, 112)
    mosaic(model, fr, {
        (0, 0): yellow, (0, 1): yellow, (1, 1): yellow, (0, 2): (104, 98, 122),
        (1, 2): brick, (2, 2): brick, (0, 3): (108, 142, 138), (1, 3): stone,
        (2, 3): stone, (3, 3): (112, 112, 50)}, 7)
    for a, b in CORNERS[:3]:
        flame(model, fr, 0.53 * a, 0.53 * b, 0.07, 0.4, HOLLY)
    red = (232, 34, 18)
    posts = [(a * u, b * v) for (a, b), ends in zip(CORNERS, (
        ((0.33, 0.14), (0.3, 0.3), (0.14, 0.33)),
        ((0.14, 0.33), (0.33, 0.14)),
        ((0.33, 0.14), (0.3, 0.3), (0.14, 0.33)),
        ((0.14, 0.33), (0.33, 0.14)))) for u, v in ends]
    for (s, p), (s1, p1) in zip(posts, posts[1:] + posts[:1]):
        lathe(model, fr, s, p, [(0.0, 0.021, red), (0.11, 0.021, red),
                                (0.125, 0.005, red)], n=8)
        limb(model, fr, [(s, p, 0.1), ((s + s1) / 2, (p + p1) / 2, 0.05),
                         (s1, p1, 0.1)], 0.008, (60, 50, 50))
    add_block(model, fr, -0.125, 0.125, -0.125, 0.125, 0.0, 0.13,
              (206, 40, 20))
    f, z, stone = viewer(fr, 0.02, -0.02), 0.12, (140, 208, 188)
    sculpt(model, f, z, [
        (stone, [
            # His weight is on the leg to the right, the other knee bent.
            [(0.09, -0.05, 0.02, 0.03), (0.01, -0.02, 0.05, 0.032),
             (0.02, -0.02, 0.2, 0.045), (0.06, -0.03, 0.33, 0.05),
             (0.02, -0.05, 0.52, 0.075)],
            [(0.06, 0.09, 0.02, 0.03), (-0.02, 0.055, 0.05, 0.034),
             (-0.02, 0.05, 0.2, 0.048), (-0.01, 0.05, 0.33, 0.046),
             (0.0, 0.05, 0.52, 0.075)],
            [(0.01, 0.0, 0.58, 0.095), (0.03, 0.0, 0.68, 0.1),
             (0.01, 0.0, 0.8, 0.1)],
            *both([(0.0, 0.0, 0.88, 0.055), (0.0, 0.1, 0.83, 0.065)],
                  [(0.07, 0.05, 0.8, 0.05)]),
            [(0.0, -0.115, 0.81, 0.058), (0.01, -0.15, 0.67, 0.045),
             (0.1, -0.06, 0.65, 0.036), (0.12, -0.03, 0.65, 0.036)],
            [(0.0, 0.12, 0.82, 0.06), (0.0, 0.16, 0.68, 0.047),
             (0.08, 0.1, 0.55, 0.034), (0.1, 0.07, 0.53, 0.036)],
            [(0.0, -0.01, 0.88, 0.05), (0.03, -0.03, 0.97, 0.052),
             (0.025, -0.03, 1.02, 0.056)]]),
        (shade(stone, 0.8), [
            # The cloak: behind him, over his shoulder and round his hips.
            [(-0.05, 0.1, 0.84, 0.05), (-0.05, 0.1, 0.55, 0.055),
             (-0.05, 0.08, 0.26, 0.035)],
            [(-0.05, -0.08, 0.84, 0.05), (-0.05, -0.08, 0.45, 0.045)],
            [(0.06, 0.12, 0.86, 0.022), (0.12, 0.05, 0.74, 0.022),
             (0.1, -0.07, 0.58, 0.022)],
            [(0.08, -0.08, 0.58, 0.022), (0.11, 0.02, 0.5, 0.022),
             (0.07, 0.1, 0.44, 0.022)]]),
        (shade(stone, 0.55), [      # his beard and his long hair
            [(0.075, -0.03, 0.95, 0.03), (0.09, -0.03, 0.9, 0.016)],
            [(0.0, -0.03, 1.05, 0.062)],
            *([(0.0, p, 1.03, 0.032), (0.0, 1.25 * p, 0.92, 0.024)]
              for p in (-0.085, 0.03))])])
    face(model, along(f, 0.0, -0.03), 0.082, z + 1.0, 0.05, stone)


def bust(model, fr):
    """A golden bust between two standards."""
    white, red = (222, 216, 190), (170, 52, 46)
    rose, yellow, grass = (146, 112, 126), (176, 168, 74), (138, 160, 78)
    mosaic(model, fr, {
        (0, 0): rose, (0, 1): rose, (1, 1): yellow, (0, 2): yellow,
        (1, 2): grass, (2, 2): (150, 122, 150)}, 5, discs=[
        (0.36 * a, 0.36 * a, r, c) for a in (-1, 1)
        for r, c in ((0.2, red), (0.16, white))])
    for d in (-0.36, 0.36):
        wreath(model, fr, d, d, 0.09, 0.13, flowers(white, (90, 130, 100),
                                                    share=0.6))
        f = viewer(fr, d, d)
        limb(model, f, [(0, 0, 0), (0, 0, 0.5)], 0.014, (52, 84, 52))
        add_block(model, f, -0.02, 0.02, -0.08, 0.08, 0.37, 0.385,
                  (90, 110, 80))
        for side in (-1, 1):    # two rolled banners
            lathe(model, f, 0.0, side * 0.045, [
                (0.14, 0.03, (150, 0, 0)), (0.2, 0.035, (200, 0, 0)),
                (0.37, 0.035, (200, 0, 0))], n=8)
        add_spheroid(model, f, 0.0, 0.0, 0.56, 0.12, (78, 78, 26), rings=6,
                     n=12, shader=foliage((78, 78, 26), 0.02))
    laurel = flowers((150, 40, 44), (226, 196, 60), (120, 124, 60), share=0.6)
    s, p = plan(0, -18)
    wreath(model, fr, s, p, 0.115, 0.175, laurel)
    base, gold = (78, 84, 130), (196, 142, 38)
    add_block(model, fr, -0.155, 0.155, -0.155, 0.155, 0.0, 0.14, base,
              side_shader=weathered(base, (30, 34, 60), size=0.08, share=0.6))
    f = viewer(fr)
    side = along(f, 0.0, -0.055, -24)       # his head is turned
    sculpt(model, f, 0.0, [(gold, [
        [(0.0, 0.0, 0.14, 0.09), (0.0, 0.0, 0.24, 0.075)],
        [(0.0, 0.0, 0.36, 0.13), (0.0, 0.0, 0.5, 0.15)],
        *both([(0.0, 0.1, 0.4, 0.13), (0.0, 0.23, 0.43, 0.12)],
              [(0.0, 0.05, 0.55, 0.11), (0.0, 0.23, 0.51, 0.1)]),
        [(0.0, 0.0, 0.58, 0.1), (-0.01, -0.045, 0.82, 0.08)],
        # The cloak hangs across his chest, its end over the shoulder.
        [(0.04, 0.2, 0.62, 0.03), (0.13, 0.04, 0.54, 0.03),
         (0.13, -0.08, 0.53, 0.03), (0.06, -0.2, 0.62, 0.03)],
        [(0.08, 0.28, 0.56, 0.03), (0.17, 0.06, 0.41, 0.032),
         (0.15, -0.12, 0.43, 0.032), (0.1, -0.24, 0.57, 0.03)],
        [(0.09, 0.32, 0.46, 0.03), (0.14, 0.12, 0.3, 0.03),
         (0.12, -0.08, 0.29, 0.03)],
        [(0.08, -0.22, 0.61, 0.03), (0.14, -0.25, 0.45, 0.034),
         (0.09, -0.27, 0.31, 0.03)]])], gloss=0.9, soft=0.06, cell=0.014)
    sculpt(model, side, 0.0, [(gold, [
        [(-0.03, 0.0, 0.97, 0.125), (0.01, 0.0, 0.98, 0.125)],
        [(0.04, 0.0, 0.9, 0.11), (0.07, 0.0, 0.8, 0.08)],
        [(0.15, 0.0, 0.95, 0.01), (0.17, 0.0, 0.88, 0.018)],        # nose
        *both([(-0.01, 0.135, 0.95, 0.026), (0.0, 0.13, 0.88, 0.018)])])],
        gloss=0.9, soft=0.02)
    face(model, side, 0.15, 0.925, 0.13, shade(gold, 1.5))


def roundabout(model, fr):
    """A great tree in a round garden, lamps and posts outside its fence."""
    paved(model, fr, (150, 154, 138), grain=0.9, blotch=0.3, discs=[
        (0, 0, 0.62, (122, 130, 78)), (0, 0, 0.47, (92, 126, 12))])
    fence_ring(model, fr, 0, 0, 0.48, (150, 136, 84), 0.09)
    crown = ((0.0, 0.7), (0.06, 0.96), (0.14, 1.0), (0.3, 0.82), (0.62, 0.7),
             (0.8, 0.5), (0.93, 0.24), (1.0, 0.04))
    # A thin crown round a dense dark one.
    for h, r, leaf, airy in ((1.27, 0.46, (60, 112, 18), True),
                             (1.12, 0.3, (40, 78, 12), False)):
        tree(model, fr, 0, 0, h, r, leaf, crown, foot=0.3,
             bark=(44, 46, 20), airy=airy)
    for s, p, r in ((-0.14, -0.2, 0.15), (0.3, -0.1, 0.15),
                    (-0.02, 0.18, 0.11)):
        shrub(model, fr, s, p, r, colour=(66, 128, 66))
    for k in range(20):     # flowers along the fence
        a = math.tau * k / 20
        r = 0.36 + 0.05 * (k % 2)
        summer_only(add_spheroid)(
            model, fr, r * math.cos(a), r * math.sin(a), 0.015, 0.018,
            BLOOMS[k % 3], rings=3, n=6)
    grey, head = (330, 330, 326), (190, 200, 214)
    for s, p in ((0.0, -0.59), (0.59, 0.0), (-0.59, 0.0), (0.0, 0.59)):
        f = viewer(fr, s, p)
        out = -1 if s + p < 0 else 1
        limb(model, f, [(0, 0, 0), (0, 0, 0.37)], 0.015, grey)
        limb(model, f, [(0, 0, 0.37), (0, out * 0.03, 0.385)], 0.015, grey)
        limb(model, f, [(0, out * 0.02, 0.38), (0, out * 0.09, 0.37)], 0.026,
             head)
    white = (400, 400, 400)
    for a, b in ((0.585, 0.315), (0.315, 0.585)):
        for m, n in CORNERS:
            for z, c in ((0.0, white), (0.06, DARK_STONE), (0.1, white)):
                add_beam(model, fr.world(a * m, b * n, z),
                         fr.world(a * m, b * n, z + 0.05), 0.016, c)


def server(model, fr):
    """A computer and its router on a grey block, on a paved cross."""
    for s0, s1, p0, p1 in ((-0.22, 0.22, -PLOT, PLOT),
                           (-PLOT, -0.22, -0.22, 0.22),
                           (0.22, PLOT, -0.22, 0.22)):
        add_face(model, [fr.world(s, p, 0.003) for s, p in
                         ((s0, p0), (s1, p0), (s1, p1), (s0, p1))], COBBLE,
                 outward=fr.world(0, 0, -1), shader=yard(fr, COBBLE,
                                                         **SETTS))
    for a, b in CORNERS:
        add_frustum(model, fr, 0.44 * a, 0.44 * b, 0.045, 0.055, 0.0, 0.07,
                    (150, 122, 72), n=8)
        cypress(model, fr, 0.44 * a, 0.44 * b, 0.06, 0.29, (28, 72, 44),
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
