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
    TRUNK, Look, bed_square, cypress, dome, lathe, limb, loft, on_wall,
    paved, polished, rod, viewer)
from tools.threed.props import along, bench, shade, shrub, wall_sign
from tools.threed.shaders import speckle_shader
from tools.threed.snow import sweep
from tools.threed.solids import (
    Frame, add_block, add_face, add_frustum, add_solid, add_spheroid, ngon)
from tools.threed.textures import (
    cloud, flowers, foliage, weathered, windows, yard)
from tools.threed.trees import MOUND, tree

from .parts import HOLLY, clipped, flame, plan

BASALT, VEIN = (34, 50, 60), (66, 84, 92)
YEW = ((150, 176, 92), (20, 50, 22))    # its leaves in the sun, in the shade
BOX = ((222, 212, 150), (30, 42, 14))


def plinth(model, fr: Frame, look: Look, top, **kw):
    """The black stone block most monuments stand on, in a cobbled square
    with a strip of grass round its foot; `top` colours what lies on it,
    painted by `kw` as by `textures.yard`.  Returns its height."""
    w, h, rim = 0.35, 0.325, (150, 152, 142)
    paved(model, fr, look, COBBLE, **SETTS, zones=[
        (-w - 0.04, w + 0.04, -w - 0.04, w + 0.04, (98, 112, 44))])
    add_block(model, fr, -w, w, -w, w, 0.0, h, rim,
              side_shader=weathered(BASALT, VEIN, size=0.09, share=0.55))
    w -= 0.03
    add_face(model, [fr.world(s, p, h + 0.004) for s, p in
                     ((-w, -w), (w, -w), (w, w), (-w, w))], top,
             outward=fr.world(0, 0, 0), shader=yard(fr, top, **kw))
    return h


def mosaic(model, fr: Frame, look: Look, fields, n, **kw):
    """A square of `n` by `n` coloured fields with white joints; `fields`
    holds the colour by how many fields off the middle a field lies, the
    nearer axis first."""
    w, m = 2 * PLOT / n, n // 2
    paved(model, fr, look, (214, 212, 204), grain=0.42, zones=[
        (i * w - w / 2 + 0.01, i * w + w / 2 - 0.01,
         j * w - w / 2 + 0.01, j * w + w / 2 - 0.01,
         fields[tuple(sorted((abs(i), abs(j))))])
        for i in range(-m, m + 1) for j in range(-m, m + 1)], **kw)


def topiary(model, fr: Frame, s, p, r, h, look: Look, colours=YEW):
    """A tree clipped to a cone with a round shoulder."""
    clipped(model, fr, s, p, r, h, look, colours, (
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


def reflecting(f: Frame, base, *, low=0.32):
    """Bright metal that mirrors light and dark in long uneven streaks."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = f.local(wx, wy)
        t = cloud(p - 0.7 * s, 0.16 * wz, 0.03)
        k = low + (1.25 - low) * np.clip(1.9 * t - 0.45, 0, 1)
        return base * k[:, None], np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def drapery(f: Frame, base, *, fold=0.075, lean=0.7, hang=0.0, depth=0.6):
    """Cloth in stone or bronze: uneven folds about `fold` apart, rising
    to the right by `lean` and to both sides by `hang`."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = f.local(wx, wy)
        t = (wz - lean * p - hang * p * p) / fold + 2.6 * cloud(p, wz, 0.13)
        k = 1.12 - depth * (0.3 + 0.7 * cloud(p, wz, 0.12, 3)) \
            * (1 + np.sin(2 * math.pi * t)) / 1.4
        return base * k[:, None], np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def jet(model, fr: Frame, s, p, z, h=0.13):
    """A small fountain."""
    add_frustum(model, fr, s, p, 0.055, 0.055, z, z + 0.02, (96, 196, 206),
                n=8)
    add_frustum(model, fr, s, p, 0.03, 0.014, z + 0.02, z + h,
                (176, 226, 232), n=6)


def head(model, f: Frame, s, p, z, r, skin, hair=None, *, beard=False,
         locks=0.0):
    """A head `r` across at the ears about `(s, p, z)`: a shadow under the
    brow and one for the mouth, `hair` round crown and nape, falling
    `locks` below the ears."""
    dark, hair = shade(skin, 0.45), hair or shade(skin, 0.6)
    add_spheroid(model, f, s, p, z, r, skin, rise=1.3, rings=8, n=12)
    add_spheroid(model, f, s - 0.3 * r, p, z + 0.35 * r, 1.03 * r, hair,
                 rise=1.1, rings=6, n=12)
    for side in (-1, 1):
        add_block(model, f, s + 0.5 * r, s + 0.99 * r, p + side * 0.4 * r
                  - 0.2 * r, p + side * 0.4 * r + 0.2 * r, z - 0.02 * r,
                  z + 0.2 * r, dark)
        if locks:
            loft(model, f, [
                (z - locks, s, p + side * 0.9 * r, 0.3 * r, 0.25 * r),
                (z + 0.4 * r, s - 0.1 * r, p + side * 0.9 * r, 0.5 * r,
                 0.3 * r)], hair, n=8)
    if beard:
        loft(model, f, [(z - 2.0 * r, s + 0.6 * r, p, 0.15 * r, 0.2 * r),
                        (z - 0.5 * r, s + 0.5 * r, p, 0.6 * r, 0.75 * r)],
             hair, n=10)
    add_block(model, f, s + 0.5 * r, s + 0.92 * r, p - 0.28 * r, p + 0.28 * r,
              z - 0.62 * r, z - 0.48 * r, dark)


def figure(model, f: Frame, z, h, top, legs=None, skin=None, *,
           shoes=None, arms="down", broad=1.0, hat=None, hair=None, **kw):
    """A person `h` tall on `z`, looking along `f`: `top` on the body,
    `legs` and `skin` of the same stone unless given.  `arms` hang
    `down`, one bent in a `crook`, are `folded` or meet at a sword's
    `hilt`; `kw` goes to
    the lofts of the body."""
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
                         0.065 * b)], legs, n=8, **kw)
        shoulder = (0.0, side * 0.11 * b, z + 0.78 * h)
        way = {"down": [(0.0, side * 0.145 * b, z + 0.62 * h),
                        (0.04 * h, side * 0.135 * b, z + 0.46 * h)],
               "crook": [(0.0, side * 0.15 * b, z + 0.62 * h),
                         (0.08 * h, side * 0.07 * b, z + 0.6 * h)
                         if side > 0 else
                         (0.04 * h, side * 0.135 * b, z + 0.46 * h)],
               "folded": [(0.02 * h, side * 0.15 * b, z + 0.65 * h),
                          (0.1 * h, -side * 0.06 * b, z + 0.68 * h)],
               "hilt": [(0.02 * h, side * 0.165 * b, z + 0.62 * h),
                        (0.11 * h, side * 0.03 * b, z + 0.5 * h)]}[arms]
        sleeve = {"shader": kw["side_shader"]} if kw else {}
        rod(model, f, [shoulder, way[0]], 0.033 * h, top, **sleeve)
        rod(model, f, way, 0.028 * h, top, **sleeve)
        s, p, zh = way[1]
        add_spheroid(model, f, s, p, zh, 0.035 * h, skin, rings=4, n=6)
    loft(model, f, [(z + 0.46 * h, 0.0, 0.0, 0.06 * h, 0.09 * b),
                    (z + 0.6 * h, 0.0, 0.0, 0.06 * h, 0.085 * b),
                    (z + 0.74 * h, 0.0, 0.0, 0.075 * h, 0.12 * b),
                    (z + 0.81 * h, 0.0, 0.0, 0.05 * h, 0.105 * b),
                    (z + 0.84 * h, 0.0, 0.0, 0.035 * h, 0.04 * h)], top, **kw)
    add_frustum(model, f, 0.0, 0.0, 0.032 * h, 0.032 * h, z + 0.82 * h,
                z + 0.88 * h, skin, n=8)
    head(model, f, 0.01 * h, 0.0, z + 0.925 * h, 0.06 * h, skin, hair)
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
        topiary(model, fr, d, d, 0.145, 0.73, look)
    base, stone = (268, 226, 178), (250, 200, 176)
    add_block(model, fr, -0.115, 0.115, -0.115, 0.115, 0.0, 0.19, base,
              side_shader=speckle_shader(base))
    f, z, start = viewer(fr, 0.02, 0.02), 0.19, len(model.quads)
    dark = shade(stone, 0.5)
    folds = {"side_shader": drapery(f, stone, lean=0.0, hang=1.5, fold=0.13,
                                    depth=0.6), "n": 14}
    for side in (-1, 1):        # bare shins, the shawl beside them
        loft(model, f, [(z, 0.03, side * 0.045, 0.05, 0.035),
                        (z + 0.05, 0.0, side * 0.04, 0.035, 0.03),
                        (z + 0.4, 0.0, side * 0.045, 0.05, 0.045),
                        (z + 0.64, 0.0, side * 0.045, 0.065, 0.065)], stone,
             **folds)
        loft(model, f, [(z + 0.3, -0.04, side * 0.1, 0.03, 0.03),
                        (z + 0.6, -0.04, side * 0.12, 0.04, 0.03),
                        (z + 0.95, -0.04, side * 0.11, 0.04, 0.03)],
             shade(stone, 0.8), n=8)
    loft(model, f, [(z + 0.55, 0.0, 0.0, 0.075, 0.11),
                    (z + 0.7, 0.0, 0.0, 0.075, 0.105),
                    (z + 0.79, 0.0, 0.0, 0.055, 0.07),
                    (z + 0.92, 0.02, 0.0, 0.08, 0.1),
                    (z + 1.0, 0.0, 0.0, 0.06, 0.11),
                    (z + 1.04, 0.0, 0.0, 0.035, 0.035)], stone, **folds)
    limb(model, f, [(0.06, -0.09, z + 0.68), (0.09, 0.0, z + 0.65),
                    (0.06, 0.09, z + 0.68)], 0.018, dark)      # the girdle
    limb(model, f, [(0.08, -0.06, z + 0.85), (0.1, 0.0, z + 0.87),
                    (0.08, 0.06, z + 0.85)], 0.014, dark)
    head(model, f, 0.0, 0.0, z + 1.11, 0.06, stone, shade(stone, 0.78),
         locks=0.07)
    for side in (-1, 1):
        add_spheroid(model, f, -0.02, side * 0.06, z + 1.08, 0.045,
                     shade(stone, 0.85), rings=5, n=8)
    lathe(model, f, -0.01, 0.0, [(z + 1.17, 0.055, stone),
                                 (z + 1.27, 0.02, stone)], n=10)
    for way in ([(0.0, 0.115, z + 0.98), (0.03, 0.15, z + 0.82),
                 (0.05, 0.12, z + 1.04)],
                [(0.0, -0.115, z + 0.98), (0.02, -0.14, z + 0.8),
                 (0.07, -0.13, z + 0.62)]):
        rod(model, f, way, 0.026, stone)
        add_spheroid(model, f, *way[-1], 0.03, stone, rings=4, n=8)
    loft(model, f, [(z + 1.04, 0.05, 0.12, 0.02, 0.025),
                    (z + 1.13, 0.05, 0.12, 0.035, 0.04),
                    (z + 1.24, 0.05, 0.11, 0.02, 0.02)], shade(stone, 0.9),
         n=8)
    sweep(model, start)


def town_house(model, fr, look):
    """A blue house in miniature, turrets on its corners."""
    z = plinth(model, fr, look, (150, 158, 152), setts=0.07, zones=[
        (-0.25, 0.25, -0.25, 0.25, (92, 108, 56))])
    for a, b in CORNERS[:3]:
        topiary(model, fr, 0.5 * a, 0.5 * b, 0.115, 0.56, look, BOX)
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


def gardener(model, fr, look):
    """A man in black on a stepped round stage among flowers."""
    paved(model, fr, look, (112, 114, 46), blotch=0.7, grain=0.4, zones=[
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
        clipped(model, fr, 0.415 * a, 0.415 * b, 0.112, 0.45, look,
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
    figure(model, f, z, h, black, (26, 26, 30), skin, broad=1.15,
           hat=(236, 206, 124), hair=(130, 80, 60), shoes=(90, 60, 40),
           arms="crook")
    add_block(model, f, 0.08, 0.09, -0.08, -0.03, z + 0.45, z + 0.47,
              (220, 200, 50))                         # the badge


def boatman(model, fr, look):
    """A man on the shore, his boat on end beside him, before the sea."""
    shore, sea = (232, 216, 214), (24, 30, 104)
    z = plinth(model, fr, look, shore, zones=[(-0.32, 0.32, 0.03, 0.32, sea)])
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


def apple(model, fr, look):
    """An apple as large as a house."""
    bed_square(model, fr, look, (104, 116, 48))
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
    for s, p in ((-0.12, -0.23), (0.17, -0.17), (0.15, 0.12)):
        cypress(model, fr, s, p, 0.035, 0.19, look, (34, 110, 40), z)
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


def thinker(model, fr, look):
    """A white man, arms folded, a plate for a head, on a goblet of a
    column, slim trees in the corners."""
    bed_square(model, fr, look)
    for x, y, h in ((-42, -5, 0.8), (-7, 22, 0.62), (10, 22, 0.62),
                    (37, 4, 0.67), (43, -3, 0.66), (-6, -21, 0.66),
                    (6, -21, 0.66)):
        flame(model, fr, *plan(x, y), 0.105, h, look)
    white, line = (276, 268, 278), (44, 38, 46)
    lathe(model, fr, 0, 0, [
        (0.0, 0.02, white), (0.44, 0.09, line), (0.455, 0.095, line),
        (0.47, 0.1, white), (0.51, 0.13, line), (0.525, 0.14, line),
        (0.54, 0.15, white), (0.575, 0.15, white), (0.59, 0.135, white)],
        n=16)
    f = viewer(fr, 0.02, 0.02)
    # The body, on a dark one a little wider that draws its outline.
    for wide, back, c in ((0.0, 0.0, white), (0.012, -0.03, line)):
        for side in (-1, 1):
            loft(model, f, [(0.59, 0.02 + back, side * 0.04, 0.05,
                             0.03 + wide),
                            (0.63, back, side * 0.04, 0.03, 0.03 + wide),
                            (0.74, back, side * 0.04, 0.04, 0.034 + wide),
                            (0.85, back, side * 0.038, 0.045, 0.04 + wide)],
                 c, n=10)
        loft(model, f, [(0.83, back, 0.0, 0.06, 0.082 + wide),
                        (0.92, back, 0.0, 0.055, 0.062 + wide),
                        (1.04, back, 0.0, 0.07, 0.1 + wide),
                        (1.09, back, 0.0, 0.055, 0.1 + wide),
                        (1.12, back, 0.0, 0.03, 0.04)], c, n=14)
        lathe(model, f, back, 0.0, [
            (1.1, 0.03 + wide, c), (1.23, 0.034 + wide, c),
            (1.24, 0.08 + wide, c), (1.255, 0.12 + wide, c)], n=18)
    lathe(model, f, 0.0, 0.0, [
        (1.25, 0.12, white), (1.275, 0.12, white), (1.3, 0.07, white),
        (1.305, 0.0, white)], n=18)
    limb(model, f, [(0.055, 0.0, 0.6), (0.055, 0.0, 0.83)], 0.02, line)
    limb(model, f, [(0.07, -0.08, 0.835), (0.075, 0.0, 0.82),
                    (0.07, 0.08, 0.835)], 0.014, line)
    limb(model, f, [(0.07, 0.0, 1.03), (0.05, 0.0, 1.1)], 0.014, line)
    for side in (-1, 1):        # the arms, a shadow under each
        rod(model, f, [(0.0, side * 0.105, 1.07), (0.03, side * 0.115, 0.95),
                       (0.1, -side * 0.05, 0.98 + 0.025 * side)], 0.028,
            white)
        limb(model, f, [(0.09, side * 0.085, 0.925),
                        (0.125, -side * 0.05, 0.95 + 0.025 * side)], 0.014,
             line)


def knight(model, fr, look):
    """A knight in armour, his hands on his sword."""
    bed_square(model, fr, look)
    for a, b in CORNERS:
        topiary(model, fr, 0.41 * a, 0.41 * b, 0.12, 0.55, look, BOX)
    base, steel = (268, 212, 170), (206, 206, 184)
    add_block(model, fr, -0.115, 0.115, -0.115, 0.115, 0.0, 0.18, base,
              side_shader=speckle_shader(base))
    f, z, h = viewer(fr, 0.03, 0.03), 0.18, 1.28
    start = len(model.quads)
    sheen = {"side_shader": reflecting(f, steel, low=0.2)}
    figure(model, f, z, h, steel, steel, (150, 146, 130), arms="hilt",
           shoes=(54, 56, 66), broad=0.74, hair=(150, 146, 130), **sheen)
    loft(model, f, [(z + 0.42 * h, 0.0, 0.0, 0.1, 0.125),
                    (z + 0.56 * h, 0.0, 0.0, 0.075, 0.095)],
         steel, **sheen)                              # the skirt
    loft(model, f, [(z + 0.55 * h, 0.0, 0.0, 0.08, 0.09),
                    (z + 0.7 * h, 0.0, 0.0, 0.11, 0.13),
                    (z + 0.81 * h, 0.0, 0.0, 0.07, 0.11)], steel, **sheen)
    for side in (-1, 1):
        add_spheroid(model, f, 0.0, side * 0.12, z + 0.77 * h, 0.065, steel,
                     rings=6, n=10, shader=reflecting(f, steel, low=0.3))
    add_beam(model, f.world(0.15, 0.0, z + 0.5 * h), f.world(0.11, 0.0, z),
             0.035, (66, 64, 62))
    add_block(model, f, 0.07, 0.095, -0.06, 0.06, z + 0.925 * h,
              z + 0.94 * h, (50, 48, 46))             # the visor's slit
    sweep(model, start)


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
    head(model, f, 0.0, 0.0, z + 0.18, 0.036, (216, 160, 132), (150, 60, 40))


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


def torch(model, fr, look):
    """Liberty's hand holding up the torch."""
    olive, red, sand = (108, 108, 46), (160, 62, 52), (168, 156, 116)
    slate, joint, w = (134, 146, 148), (214, 214, 206), 0.3
    paved(model, fr, look, slate, grain=0.4, zones=[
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
        flame(model, fr, d * 0.455, d * 0.455, 0.07, 0.4, look, HOLLY)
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


def dictator(model, fr, look):
    """A bearded giant wrapped in a cloak on a red stone inside a ring of
    red posts."""
    yellow, brick, stone = (176, 162, 70), (150, 102, 90), (118, 126, 112)
    mosaic(model, fr, look, {
        (0, 0): yellow, (0, 1): yellow, (1, 1): yellow, (0, 2): (104, 98, 122),
        (1, 2): brick, (2, 2): brick, (0, 3): (108, 142, 138), (1, 3): stone,
        (2, 3): stone, (3, 3): (112, 112, 50)}, 7)
    for a, b in CORNERS[:3]:
        flame(model, fr, 0.53 * a, 0.53 * b, 0.07, 0.4, look, HOLLY)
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
    folds = {"side_shader": drapery(f, stone, lean=-0.9, hang=3.0,
                                    fold=0.12, depth=0.75), "n": 16}
    legs = {"side_shader": drapery(f, stone, lean=0.5, fold=0.16,
                                   depth=0.4), "n": 12}
    dark = shade(stone, 0.35)
    for side, s, foot in ((-1, 0.0, 0.0), (1, -0.03, 0.045)):
        # His weight is on the leg to the right, the other knee bent.
        loft(model, f, [(z, s + 0.05, foot, 0.06, 0.034),
                        (z + 0.05, s, foot, 0.04, 0.034),
                        (z + 0.25, s, foot + side * 0.012, 0.05, 0.045),
                        (z + 0.45, s, side * 0.04, 0.07, 0.065),
                        (z + 0.6, s, side * 0.04, 0.07, 0.075)], stone,
             **legs)
    limb(model, f, [(0.05, 0.02, z + 0.06), (0.075, 0.01, z + 0.42)], 0.016,
         dark)
    loft(model, f, [(z + 0.2, -0.06, 0.05, 0.03, 0.06),
                    (z + 0.45, -0.05, 0.03, 0.06, 0.12),
                    (z + 0.7, -0.05, 0.01, 0.06, 0.15),
                    (z + 0.88, -0.03, 0.0, 0.06, 0.11)], shade(stone, 0.8),
         **folds)                                       # the cloak behind
    loft(model, f, [(z + 0.44, 0.0, -0.01, 0.08, 0.1),
                    (z + 0.62, 0.0, -0.01, 0.085, 0.11),
                    (z + 0.78, 0.0, -0.01, 0.095, 0.125),
                    (z + 0.87, 0.0, -0.02, 0.07, 0.1),
                    (z + 0.92, 0.0, -0.03, 0.04, 0.045)], stone, **folds)
    for way in ([(0.0, -0.12, z + 0.82), (0.02, -0.16, z + 0.62),
                 (0.1, -0.06, z + 0.55)],          # one hand on his belt
                [(0.0, 0.11, z + 0.82), (0.0, 0.165, z + 0.64),
                 (0.08, 0.09, z + 0.5)]):
        rod(model, f, way, 0.036, stone,
            shader=drapery(f, stone, fold=0.09, depth=0.6))
        limb(model, f, [(s + 0.03, p, q - 0.045) for s, p, q in way[1:]],
             0.02, dark)
        add_spheroid(model, f, *way[-1], 0.038, stone, rings=5, n=8)
    head(model, f, 0.01, -0.035, z + 0.98, 0.066, stone, shade(stone, 0.75),
         beard=True, locks=0.09)


def bust(model, fr, look):
    """A golden bust between two standards."""
    white, red = (222, 216, 190), (170, 52, 46)
    rose, yellow, grass = (146, 112, 126), (176, 168, 74), (138, 160, 78)
    mosaic(model, fr, look, {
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
    base, gold = (78, 84, 130), (212, 138, 30)
    add_block(model, fr, -0.155, 0.155, -0.155, 0.155, 0.0, 0.14, base,
              side_shader=weathered(base, (30, 34, 60), size=0.08, share=0.6))
    f = viewer(fr)
    robe = drapery(f, gold, lean=0.5, hang=2.4, fold=0.1, depth=0.5)
    loft(model, f, [(0.14, 0, 0, 0.09, 0.1), (0.2, 0, 0, 0.07, 0.07),
                    (0.23, 0, 0, 0.1, 0.12), (0.27, 0.0, 0.0, 0.16, 0.26),
                    (0.4, 0.0, 0.0, 0.17, 0.35), (0.52, 0, 0, 0.16, 0.34),
                    (0.61, 0, 0, 0.13, 0.25), (0.66, 0, 0, 0.1, 0.12)], gold,
         n=20, side_shader=robe)
    loft(model, f, [(0.62, 0, -0.03, 0.085, 0.085),
                    (0.84, -0.01, -0.05, 0.08, 0.08)], gold)
    f = along(f, 0.0, -0.055, -34)       # the head, turned aside
    loft(model, f, [(0.755, 0.05, 0, 0.07, 0.05), (0.79, 0.03, 0, 0.11, 0.085),
                    (0.87, 0.0, 0, 0.145, 0.115), (0.98, 0.0, 0, 0.145, 0.13),
                    (1.03, -0.01, 0, 0.13, 0.125), (1.07, -0.02, 0, 0.09, 0.1),
                    (1.09, -0.02, 0, 0.03, 0.03)],
         gold, n=20, side_shader=polished(f.world(0.0, 0, 0.94), 0.18,
                                          (300, 220, 50)))
    dark, light = shade(gold, 0.4), (290, 230, 80)
    for side in (-1, 1):        # brows, eyes, cheeks, ears
        for z, s, c in ((0.955, 0.145, shade(gold, 0.6)), (0.93, 0.145, dark)):
            limb(model, f, [(s, side * 0.025, z), (s - 0.025, side * 0.08, z)],
                 0.013, c)
        limb(model, f, [(0.13, side * 0.075, 0.89),
                        (0.125, side * 0.05, 0.83)], 0.012, shade(gold, 0.7))
        add_spheroid(model, f, -0.02, side * 0.13, 0.92, 0.035, gold, rings=5,
                     n=8)
    limb(model, f, [(0.15, 0.0, 0.95), (0.175, 0.0, 0.88)], 0.022, light)
    limb(model, f, [(0.168, -0.022, 0.868), (0.168, 0.022, 0.868)], 0.01,
         dark)
    limb(model, f, [(0.148, -0.035, 0.83), (0.148, 0.035, 0.83)], 0.012, dark)


def roundabout(model, fr, look):
    """A great tree in a round garden, lamps and posts outside its fence."""
    paved(model, fr, look, (150, 154, 138), grain=0.9, blotch=0.3, discs=[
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
    for k in range(0 if look.snow else 20):     # flowers along the fence
        a = math.tau * k / 20
        r = 0.36 + 0.05 * (k % 2)
        add_spheroid(model, fr, r * math.cos(a), r * math.sin(a), 0.015,
                     0.018, BLOOMS[k % 3], rings=3,
                     n=6)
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


def server(model, fr, look):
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
