"""The landmarks of `special_buildings/monuments`: statues, most on the
black plinth or among the corner beds of `parts`."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.building_kit import add_beam, wall_quad
from tools.threed.factory_kit import fence_round
from tools.threed.hex_synth import hash_noise01
from tools.threed.plot import (
    BLOOMS, COBBLE, CORNERS, DARK_STONE, GOLD, LEAF, Look, PLOT, RED, SETTS,
    SLATE, TRUNK, bed_square, cypress, dome, lathe, limb, loft, paved,
    polished, rod, viewer)
from tools.threed.props import along, bench, shade, shrub, wall_sign
from tools.threed.shaders import speckle_shader
from tools.threed.solids import (
    Frame, add_block, add_face, add_frustum, add_solid, add_spheroid, ngon)
from tools.threed.textures import (
    cloud, flowers, foliage, masonry, weathered, windows, yard)
from tools.threed.trees import tree

BASALT, VEIN = (28, 38, 46), (84, 98, 102)
YEW = (104, 134, 62)
BOX = (176, 172, 108)


def plinth(model, fr: Frame, look: Look, top, **kw):
    """The black stone block most monuments stand on, in a cobbled square
    with a strip of grass round its foot; `top` colours what lies on it,
    painted by `kw` as by `textures.yard`.  Returns its height."""
    w, h, rim = 0.35, 0.295, (150, 152, 142)
    paved(model, fr, look, COBBLE, **SETTS, zones=[
        (-w - 0.04, w + 0.04, -w - 0.04, w + 0.04, (98, 112, 44))])
    add_block(model, fr, -w, w, -w, w, 0.0, h, rim,
              side_shader=weathered(BASALT, VEIN, size=0.09, share=0.55))
    w -= 0.03
    add_face(model, [fr.world(s, p, h + 0.004) for s, p in
                     ((-w, -w), (w, -w), (w, w), (-w, w))], top,
             outward=fr.world(0, 0, 0), shader=yard(fr, top, **kw))
    return h


def mosaic(model, fr: Frame, look: Look, colours, discs=()):
    """A square of 5 by 5 coloured fields with white joints; `colours` is
    read from the centre out by the distance to it."""
    n, w = 5, 2 * PLOT / 5
    paved(model, fr, look, (214, 212, 204), grain=0.42, zones=[
        (i * w - w / 2 + 0.012, i * w + w / 2 - 0.012,
         j * w - w / 2 + 0.012, j * w + w / 2 - 0.012,
         colours[(i * i + j * j + (i * j > 0)) % len(colours)])
        for i in range(-(n // 2), n // 2 + 1)
        for j in range(-(n // 2), n // 2 + 1)], discs=discs)


def needles(base):
    """Clipped twigs, pale tips over deep shade from pixel to pixel."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy):
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
        k = np.where(n < 0.32, 0.25 + 0.5 * n, 0.7 + 0.95 * (n - 0.32))
        return base * k[:, None], np.ones(len(wx), bool)
    return shader


def reflecting(f: Frame, base, *, low=0.32):
    """Bright metal that mirrors light and dark in long uneven streaks."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = f.local(wx, wy)
        t = cloud(p - 0.7 * s, 0.22 * wz, 0.03)
        k = low + (1.25 - low) * np.clip(1.5 * t - 0.25, 0, 1)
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


def topiary(model, fr: Frame, s, p, r, h, look: Look, colour=YEW):
    """A tree clipped to a cone with a round shoulder."""
    colour = look.lawn(colour)
    lathe(model, fr, s, p, [
        (z * h, r * k, colour) for z, k in
        ((0.0, 0.8), (0.18, 1.0), (0.45, 0.86), (0.75, 0.5), (1.0, 0.05))],
        n=10, side_shader=needles(colour))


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
    `down`, are `folded` or meet at a sword's `hilt`; `kw` goes to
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
        topiary(model, fr, d, d, 0.145, 0.72, look)
    base, stone = (236, 198, 146), (222, 172, 140)
    add_block(model, fr, -0.115, 0.115, -0.115, 0.115, 0.0, 0.19, base,
              side_shader=speckle_shader(base))
    f, z = viewer(fr, 0.02, 0.02), 0.19
    dark = shade(stone, 0.5)
    folds = {"side_shader": drapery(f, stone, lean=0.0, hang=1.5, fold=0.16,
                                    depth=0.3), "n": 14}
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


def town_house(model, fr, look):
    """A blue house in miniature, turrets on its corners."""
    z = plinth(model, fr, look, (104, 112, 64), blotch=0.4)
    for a, b in CORNERS[:3]:
        topiary(model, fr, 0.5 * a, 0.5 * b, 0.12, 0.58, look, BOX)
    wall, frame = (142, 138, 200), (196, 104, 84)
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
    soil = (128, 128, 52)
    paved(model, fr, look, soil, blotch=0.5, zones=[
        (min(a * 0.42, a * PLOT), max(a * 0.42, a * PLOT),
         min(b * 0.42, b * PLOT), max(b * 0.42, b * PLOT), (96, 28, 92))
        for a, b in CORNERS])
    bloom = flowers(look.lawn((84, 104, 32)), (226, 20, 16), (236, 60, 20),
                    share=0.55)
    for k in range(12):         # beds round the stage
        q = [(r * math.cos(a), r * math.sin(a), z) for r, a, z in
             ((0.4, k * math.pi / 6 - 0.2, 0.006),
              (0.55, k * math.pi / 6 - 0.17, 0.006),
              (0.55, k * math.pi / 6 + 0.17, 0.006),
              (0.4, k * math.pi / 6 + 0.2, 0.006))]
        add_face(model, [fr.world(*c) for c in q], LEAF,
                 outward=fr.world(0, 0, -1), shader=bloom)
    for a, b in CORNERS[:3]:
        topiary(model, fr, 0.45 * a, 0.45 * b, 0.125, 0.46, look,
                (48, 104, 40))
    grey, ring = (136, 136, 144), (150, 82, 86)
    lathe(model, fr, 0.0, 0.0, [
        (0.0, 0.37, (134, 144, 88)), (0.04, 0.35, (34, 30, 32)),
        (0.14, 0.37, ring),
        (0.19, 0.39, ring), (0.2, 0.32, grey), (0.24, 0.31, shade(grey, 0.6)),
        (0.25, 0.27, grey), (0.28, 0.26, shade(grey, 0.6)), (0.29, 0.21, grey),
        (0.32, 0.2, shade(grey, 0.6)), (0.33, 0.15, grey), (0.36, 0.14, grey)],
        n=28)
    for s, p in ((-0.1, -0.5), (0.5, 0.05), (0.1, 0.5), (0.35, -0.5)):
        add_beam(model, fr.world(s, p, 0), fr.world(s, p, 0.22), 0.015, LEAF)
        add_spheroid(model, fr, s, p, 0.24, 0.05, (236, 214, 40), rings=3, n=6)
    figure(model, viewer(fr), 0.36, 0.68, (38, 38, 42), (20, 20, 24),
           (196, 160, 130), hat=(222, 192, 112), hair=(90, 64, 40))


def boatman(model, fr, look):
    """A man on the shore, his boat on end beside him, before the sea."""
    z = plinth(model, fr, look, (226, 214, 214), zones=[
        (-0.32, 0.32, 0.03, 0.32, (28, 32, 104))])
    figure(model, viewer(fr, -0.06, -0.14), z, 0.45, (222, 200, 206),
           (24, 24, 28), (200, 150, 130), hair=(112, 70, 60))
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
    for a, b, d in ((-0.4, -0.4, 0.0), (0.42, -0.42, 0.06), (0.4, 0.4, 0.05),
                    (-0.36, 0.36, 0.1)):
        for side in ((-1, 1) if d else (1,)):
            cypress(model, fr, a + side * d, b + side * d, 0.105, 0.74, look)
    white, line = (276, 268, 278), (44, 38, 46)
    lathe(model, fr, 0, 0, [
        (0.0, 0.03, white), (0.45, 0.085, line), (0.47, 0.095, line),
        (0.49, 0.12, white), (0.53, 0.145, white), (0.57, 0.15, line),
        (0.585, 0.15, white), (0.6, 0.13, white)], n=16)
    f = viewer(fr)
    for side in (-1, 1):
        loft(model, f, [(0.6, 0.03, side * 0.045, 0.055, 0.035),
                        (0.64, 0.0, side * 0.045, 0.035, 0.032),
                        (0.86, 0.0, side * 0.04, 0.05, 0.05)], white, n=10)
    loft(model, f, [(0.84, 0.0, 0.0, 0.07, 0.088),
                    (0.93, 0.0, 0.0, 0.06, 0.07),
                    (1.05, 0.0, 0.0, 0.075, 0.105),
                    (1.11, 0.0, 0.0, 0.06, 0.105),
                    (1.14, 0.0, 0.0, 0.03, 0.04)], white, n=14)
    limb(model, f, [(0.055, 0.0, 0.62), (0.055, 0.0, 0.84)], 0.018, line)
    limb(model, f, [(0.07, -0.08, 0.845), (0.075, 0.0, 0.83),
                    (0.07, 0.08, 0.845)], 0.014, line)
    for side in (-1, 1):        # the arms, a shadow under each
        rod(model, f, [(0.0, side * 0.115, 1.09), (0.03, side * 0.125, 0.97),
                       (0.1, -side * 0.05, 1.0 + 0.025 * side)], 0.03, white)
        limb(model, f, [(0.09, side * 0.09, 0.945),
                        (0.125, -side * 0.05, 0.97 + 0.025 * side)], 0.014,
             line)
    lathe(model, f, 0.0, 0.0, [
        (1.12, 0.036, white), (1.19, 0.036, line), (1.2, 0.08, white),
        (1.225, 0.125, white), (1.25, 0.125, white), (1.29, 0.07, white),
        (1.3, 0.0, white)], n=18)


def knight(model, fr, look):
    """A knight in armour, his hands on his sword."""
    bed_square(model, fr, look)
    for a, b in CORNERS:
        topiary(model, fr, 0.41 * a, 0.41 * b, 0.12, 0.55, look, BOX)
    base, steel = (232, 188, 148), (214, 209, 190)
    add_block(model, fr, -0.115, 0.115, -0.115, 0.115, 0.0, 0.18, base,
              side_shader=speckle_shader(base))
    f, z, h = viewer(fr, 0.03, 0.03), 0.18, 1.28
    sheen = {"side_shader": reflecting(f, steel)}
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
                     rings=6, n=10, shader=reflecting(f, steel, low=0.45))
    add_beam(model, f.world(0.15, 0.0, z + 0.5 * h), f.world(0.11, 0.0, z),
             0.035, (66, 64, 62))
    add_block(model, f, 0.07, 0.095, -0.06, 0.06, z + 0.925 * h,
              z + 0.94 * h, (50, 48, 46))             # the visor's slit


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


MOSAIC = ((178, 168, 100), (176, 166, 98), (126, 120, 150), (134, 138, 126),
          (168, 128, 116), (120, 148, 150), (134, 138, 126),
          (120, 148, 150), COBBLE, COBBLE)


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
    """A bearded giant wrapped in a cloak on a red stone inside a ring of
    red posts."""
    mosaic(model, fr, look, MOSAIC)
    for a, b in CORNERS[:3]:
        cypress(model, fr, 0.53 * a, 0.53 * b, 0.075, 0.42, look,
                (32, 124, 36))
    red = (212, 48, 34)
    posts = [(0.33 * a, 0.33 * b) for a, b in
             ((-1, -0.5), (-0.5, -1), (0.5, -1), (1, -0.5), (1, 0.5), (0.5, 1),
              (-0.5, 1), (-1, 0.5))]
    for (s, p), (s1, p1) in zip(posts, posts[1:] + posts[:1]):
        add_frustum(model, fr, s, p, 0.024, 0.024, 0.0, 0.14, red, n=6)
        limb(model, fr, [(s, p, 0.12), ((s + s1) / 2, (p + p1) / 2, 0.05),
                         (s1, p1, 0.12)], 0.008, (60, 50, 50))
    add_block(model, fr, -0.125, 0.125, -0.125, 0.125, 0.0, 0.13, red)
    f, z, stone = viewer(fr, 0.0, -0.03), 0.13, (134, 206, 184)
    folds = {"side_shader": drapery(f, stone, lean=-0.9, hang=3.0,
                                    fold=0.12), "n": 16}
    dark = shade(stone, 0.5)
    for side, s in ((-1, 0.05), (1, 0.0)):      # one foot before the other
        loft(model, f, [(z, s + 0.05, side * 0.045, 0.06, 0.04),
                        (z + 0.05, s, side * 0.045, 0.04, 0.036),
                        (z + 0.3, s, side * 0.05, 0.05, 0.05),
                        (z + 0.45, s, side * 0.05, 0.06, 0.06)], stone)
    loft(model, f, [(z + 0.22, -0.02, 0.05, 0.06, 0.075),
                    (z + 0.4, 0.0, 0.01, 0.09, 0.105),
                    (z + 0.62, 0.0, 0.0, 0.1, 0.12),
                    (z + 0.8, 0.0, 0.0, 0.1, 0.13),
                    (z + 0.9, 0.0, 0.0, 0.07, 0.115),
                    (z + 0.95, 0.0, 0.0, 0.04, 0.05)], stone, **folds)
    for side in (-1, 1):        # an arm down, the other across
        way = [(0.0, side * 0.12, z + 0.86), (0.03, side * 0.14, z + 0.66),
               (0.12, -0.02 * side, z + 0.68 - 0.1 * (side > 0))]
        rod(model, f, way, 0.036, stone,
            shader=drapery(f, stone, fold=0.09, depth=0.5))
        limb(model, f, [(s + 0.03, p, q - 0.04) for s, p, q in way[1:]],
             0.02, dark)
        add_spheroid(model, f, *way[-1], 0.04, shade(stone, 1.1), rings=5,
                     n=8)
    head(model, f, 0.02, 0.0, z + 1.0, 0.07, stone, shade(stone, 0.66),
         beard=True, locks=0.09)


def bust(model, fr, look):
    """A golden bust between two standards."""
    white, red = (220, 214, 190), (176, 56, 48)
    mosaic(model, fr, look, ((158, 124, 108), (164, 140, 168),
                             (178, 172, 88), (150, 172, 100),
                             (124, 156, 156)), [
        (0.36 * a, 0.36 * b, r, c) for a, b in ((-1, -1), (1, 1))
        for r, c in ((0.2, red), (0.155, white))] + [
        (0.4, -0.4, 0.16, (176, 134, 50)), (0.4, -0.4, 0.11, (176, 160, 130))])
    for d in (-0.36, 0.36):
        f = viewer(fr, d, d)
        add_beam(model, f.world(0, 0, 0), f.world(0, 0, 0.5), 0.018,
                 (62, 80, 48))
        for side in (-1, 1):
            add_block(model, f, 0.02, 0.05, side * 0.045 - 0.033,
                      side * 0.045 + 0.033, 0.14, 0.38, (250, 20, 24))
        add_spheroid(model, f, 0.0, 0.0, 0.56, 0.12, (86, 88, 28), rings=6,
                     n=10, shader=foliage((86, 88, 28)))
    base, gold = (92, 92, 130), (182, 116, 26)
    add_block(model, fr, -0.155, 0.155, -0.155, 0.155, 0.0, 0.14, base,
              side_shader=weathered(base, (40, 40, 66), size=0.1))
    f = viewer(fr)
    loft(model, f, [(0.14, 0, 0, 0.09, 0.1), (0.2, 0, 0, 0.07, 0.07),
                    (0.24, 0, 0, 0.1, 0.12), (0.3, 0.0, 0.0, 0.16, 0.3),
                    (0.42, 0.0, 0.0, 0.17, 0.355), (0.52, 0, 0, 0.16, 0.33),
                    (0.61, 0, 0, 0.13, 0.23), (0.66, 0, 0, 0.1, 0.12)], gold,
         n=20, side_shader=drapery(f, gold, lean=0.4, hang=2.0,
                                    fold=0.1, depth=0.4))
    loft(model, f, [(0.62, 0, -0.02, 0.09, 0.09),
                    (0.84, 0, -0.03, 0.085, 0.085)], gold)
    f = along(f, 0.0, -0.03, -12)       # the head, turned a little
    loft(model, f, [(0.755, 0.05, 0, 0.07, 0.06), (0.79, 0.03, 0, 0.11, 0.1),
                    (0.87, 0.0, 0, 0.145, 0.125), (0.98, 0.0, 0, 0.145, 0.14),
                    (1.03, -0.01, 0, 0.13, 0.13), (1.07, -0.02, 0, 0.09, 0.1),
                    (1.09, -0.02, 0, 0.03, 0.03)],
         gold, n=20, side_shader=polished(f.world(0.0, 0, 0.94), 0.18,
                                          (255, 190, 40)))
    dark, light = shade(gold, 0.5), (255, 196, 70)
    for side in (-1, 1):        # brows, eyes, cheeks, ears
        for z, s, c in ((0.95, 0.145, shade(gold, 0.7)), (0.925, 0.145, dark)):
            limb(model, f, [(s, side * 0.025, z), (s - 0.025, side * 0.08, z)],
                 0.016, c)
        limb(model, f, [(0.12, side * 0.075, 0.89),
                        (0.12, side * 0.05, 0.82)], 0.014, shade(gold, 0.75))
        add_spheroid(model, f, -0.01, side * 0.14, 0.92, 0.035, gold, rings=5,
                     n=8)
    limb(model, f, [(0.15, 0.0, 0.95), (0.175, 0.0, 0.88)], 0.024, light)
    limb(model, f, [(0.165, -0.025, 0.865), (0.165, 0.025, 0.865)], 0.012,
         dark)
    limb(model, f, [(0.145, -0.04, 0.825), (0.145, 0.04, 0.825)], 0.014, dark)


def roundabout(model, fr, look):
    """A great tree in a round garden, lamps and posts outside its fence."""
    paved(model, fr, look, (156, 158, 144), grain=0.8, blotch=0.3, discs=[
        (0, 0, 0.6, (118, 128, 62)), (0, 0, 0.47, (118, 142, 14))])
    fence_ring(model, fr, 0, 0, 0.49, (112, 84, 58), 0.13)
    tree(model, fr, 0, 0, 1.26, 0.42, (82, 134, 34),
         ((0.0, 0.55), (0.06, 1.0), (0.3, 0.84), (0.62, 0.74), (0.8, 0.52),
          (0.93, 0.26), (1.0, 0.04)), foot=0.28, snow=look.snow,
         bark=(40, 38, 26))
    for s, p, r in ((-0.14, -0.2, 0.15), (0.3, -0.1, 0.15),
                    (-0.02, 0.18, 0.11)):
        shrub(model, fr, s, p, r, colour=(102, 146, 108), snow=look.snow)
    bloom = look.lawn((118, 142, 14))
    for k in range(10):         # flowers along the fence
        a = math.tau * k / 10
        add_spheroid(model, fr, 0.4 * math.cos(a), 0.4 * math.sin(a), 0.02,
                     0.03, bloom if look.snow else BLOOMS[k % 3], rings=3,
                     n=6)
    grey, head = (204, 204, 204), (160, 170, 180)
    for s, p in ((0.0, -0.59), (0.59, 0.0), (-0.59, 0.0), (0.0, 0.59)):
        f = viewer(fr, s, p)
        out = -1 if s + p < 0 else 1
        add_beam(model, f.world(0, 0, 0), f.world(0, 0, 0.38), 0.018, grey)
        limb(model, f, [(0, 0, 0.38), (0, out * 0.09, 0.38)], 0.025, head)
    white = (300, 300, 300)
    for a, b in ((0.585, 0.315), (0.315, 0.585)):
        for m, n in CORNERS:
            for z, c in ((0.0, white), (0.06, DARK_STONE), (0.1, white)):
                add_beam(model, fr.world(a * m, b * n, z),
                         fr.world(a * m, b * n, z + 0.05), 0.02, c)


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
