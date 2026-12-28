"""The landmarks of `special_buildings/city`: churches, a mosque, old
houses, an arch, the Atomium."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.laid import (
    blocks, hipped, slates, stones)
from tools.threed.panes import SomeLit
from tools.threed.plot import (
    COBBLE, CORNERS, DARK_STONE, GOLD, LEAF, PLOT, RED, TRUNK, WHITE, arches,
    bays, bed_square, cobbled, gabled, lathe, limb, loft, on_wall, palings,
    paved, plate, polished, pyramid, railing, rod, slab, spire, viewer)
from tools.threed.props import (
    along, fir, hedge, lantern, leafy, palm, pitched, rect, shade,
    shrub)
from tools.threed.shaders import everywhere, speckle_shader
from tools.threed.sights import arch_curve, arch_door, archway, cross
from tools.threed.snow import Swept, kept_clear, patched
from tools.threed.solids import (
    Frame, add_block, add_face, add_frustum, add_post, add_prism, add_roof,
    add_solid, add_spheroid, ngon)
from tools.threed.special_colours import (
    LAMP_GREEN, LAMP_RED, LAMP_WHITE, LAMP_YELLOW, WINDOW)
from tools.threed.textures import (
    flowers, foliage, render_coat, sheeting, streaked, trail, windows, yard)
from tools.threed.trees import poplar, tree
from tools.threed.words import built

from .parts import plan

STONE = (196, 190, 176)


def crescent(model, f: Frame, z, h, colour):
    """A new moon on a pole, `h` tall in all, seen from `+s` and open to
    the upper right."""
    r = 0.028
    mid = z + h - r
    limb(model, f, [(0, 0, z), (0, 0, mid - r)], 0.012, colour)
    limb(model, f, [(0, r * math.cos(a), mid + r * math.sin(a)) for a in
                    (math.radians(80 + 32 * k) for k in range(9))], 0.016,
         colour)


def onion(model, fr: Frame, s, p, z, r, colour, finial=GOLD, *, rise=1.0,
          **kw):
    """An onion dome; `rise` scales its height."""
    rings = [(z + r * rise * q, max(r * k, 0.004), colour) for q, k in
             ((0.0, 1.0), (0.35, 1.15), (0.7, 1.0), (1.05, 0.6), (1.35, 0.15),
              (1.5, 0.0))]
    kept_clear(lathe)(model, fr, s, p, rings[:3], n=12, **kw)
    lathe(model, fr, s, p, rings[2:], n=12, **kw)
    top = z + r * rise * 1.5
    add_frustum(model, fr, s, p, 0.008, 0.0, top, top + 0.07, finial, n=4)


def swirl(fr: Frame, s, p, z, r, a, b, *, turns=9, twist=5.0):
    """Stripes of `a` and, faint on it, `b` winding up round an onion dome
    of radius `r` on `(s, p, z)`, with the sheen of its gilt."""
    a = np.array(a, float)
    b = 0.55 * a + 0.45 * np.array(b, float)
    sheen = polished(fr.world(s, p, z + 0.6 * r), 1.3 * r, (1.2, 1.2, 1.2))

    def shader(wx, wy, sx, sy, wz):
        ds, dp = fr.local(wx, wy)
        t = turns * np.arctan2(dp - p, ds - s) / (2 * math.pi) + twist * wz
        light, keep = sheen(wx, wy, sx, sy, wz)
        return np.where((t % 1.0 < 0.5)[:, None], a, b) * light, keep
    return shader


def pilastered(fr: Frame, s, p, base, trim, tiers, *, n=16):
    """The wall of a round tower about `(s, p)`: `n` white strips up each
    of the `tiers` `(z0, z1)` and a line round its head and foot."""
    base, trim = np.array(base, float), np.array(trim, float)

    def shader(wx, wy, sx, sy, wz):
        ds, dp = fr.local(wx, wy)
        t = n * np.arctan2(dp - p, ds - s) / (2 * math.pi) % 1.0 < 0.34
        white = np.zeros(len(wx), bool)
        for z0, z1 in tiers:
            white |= (wz > z0) & (wz < z1) & t
            for z in (z0, z1):
                white |= np.abs(wz - z) < 0.009
        return everywhere(np.where(white[:, None], trim, base))
    return shader


def tent(fr: Frame, brick, trim, green):
    """The middle tower of St Basil's: rows of little gables, a chequered
    band, a tent with dotted ribs."""
    brick, trim, green = (np.array(c, float) for c in (brick, trim, green))

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        a = np.arctan2(p, s) * 8 / math.pi      # sixteen to the round
        gable = (wz / 0.1 + 0.5 * np.abs(a % 2.0 - 1.0)) % 1.0 < 0.3
        odd = (np.floor(a * 2) + np.floor(wz / 0.03)) % 2 > 0
        rgb = np.where(gable[:, None], trim, brick)
        band = wz > 1.28
        rgb[band] = np.where(odd[:, None], trim, green)[band]
        up = wz > 1.4
        dots = (np.abs(a % 2.0 - 1.0) < 0.3) & (wz / 0.045 % 1.0 < 0.55)
        dot = np.where((wz > 1.52)[:, None], trim, green)
        rgb[up] = np.where(dots[:, None], dot, brick)[up]
        return everywhere(rgb)
    return shader


def church(model, fr, *, paints, **parts):
    """In a churchyard behind a low wall, a red path and a kerb of cobbles
    along the right side.  Each hall is a gabled house, and the tower has a
    parapet round its roof and a cross on it."""
    a, b = parts["tower"]["at"]
    top = parts["tower"]["high"]
    cross = dict(paint="iron", foot=top)
    built(
        model, fr, facing="left", paints=dict(
            grass=(92, 112, 56), path=(136, 72, 66), brown=(110, 60, 36),
            leaf=(92, 146, 40), hedge=(80, 136, 32), iron=(75, 80, 84),
            louvre=(70, 50, 32), green=LAMP_GREEN, red=LAMP_RED,
            yellow=LAMP_YELLOW) | paints,
        cobbles=dict(at=[30.2, 0], wide=3.6, deep=64),
        lawn=dict(at=[-5, 0], wide=54, deep=64),
        yard=dict(at=[25, 0], wide=7, deep=64, paint="path"),
        yard_front=dict(at=[13.5, 29], wide=17, deep=5.5, paint="path"),
        wall=dict(at=[-30, 0], wide=2, deep=62, high=8, sides=["left"],
                  laid="bricks", paint="yard_wall"),
        wall_front=dict(at=[-22, 30], wide=16, deep=2, high=8,
                        sides=["front"], laid="bricks", paint="yard_wall"),
        cross=cross | dict(kind="post", at=[a, b], wide=1.2, high=14),
        cross_arm=cross | dict(kind="beam", at=[a, b], wide=1.2, deep=5,
                               foot=top + 9, high=1.2),
        **parts)


# The parts of a church.  Its lights are narrow under round heads.
MASONRY = dict(paint="wall", brick=dict(paint="joint", share=0.2))
LIGHT = dict(wide=2.4, arch=True, rim="reveal")
WEST = dict(front=1, wide=5, low=13, high=31, arch=True, paint="green",
            rim="brown")
SQUARE_TOWER = MASONRY | dict(
    wide=10.5, deep=10.5, deck="reveal", corners=dict(wide=1.3, paint="pale"),
    parapet=dict(high=3, paint="pale"))


def church_02(model, fr):
    """Sandstone under teal roofs: a nave crossed by two gabled halls, a
    chapel towards the front left and a square tower before it."""
    blue, teal = dict(paint="blue", eaves=1), dict(paint="teal", eaves=1)
    church(
        model, fr, paints=dict(
            wall=(204, 172, 122), joint=(155, 126, 86), pale=(240, 208, 150),
            reveal=(128, 109, 78), yard_wall=(230, 196, 140),
            blue=(82, 146, 158), teal=(116, 186, 168)),
        chapel=MASONRY | dict(
            at=[-5.2, 15.7], wide=17.5, deep=31.5, high=25,
            windows=LIGHT | dict(right=[3], low=8, high=18),
            windows_west=WEST | dict(goods=["lilac", "yellow", "yellow"]),
            roof=blue | dict(along="deep", high=15)),
        nave=MASONRY | dict(at=[0.8, 0.8], wide=19, deep=29.4, high=28.5,
                            roof=blue | dict(along="deep", high=22)),
        choir=MASONRY | dict(at=[0, -21.4], wide=14.5, deep=15, high=29,
                             roof=blue | dict(along="deep", high=16.5)),
        transept_left=MASONRY | dict(at=[-9.3, -2.3], wide=18.6, deep=15,
                                     high=27, roof=teal | dict(high=24)),
        transept=MASONRY | dict(
            at=[11.9, -5.2], wide=23.7, deep=14.5, high=28,
            windows=LIGHT | dict(right=1, low=21, high=35),
            windows_low=LIGHT | dict(front=[20.5], low=13, high=23),
            roof=teal | dict(high=19)),
        aisle=MASONRY | dict(
            at=[10.8, 9.3], wide=11.4, deep=18.6, high=21,
            windows=LIGHT | dict(right=[4.6, 11.4], low=11, high=19),
            roof=blue | dict(kind="shed", side="right", high=12)),
        tower=SQUARE_TOWER | dict(
            at=[14.5, 22.2], high=54.5,
            windows=dict(all=1, abreast=2, wide=1.4, low=33, high=50,
                         paint="louvre"),
            windows_sill=dict(all=1, wide=4.6, low=26, high=30.5,
                              paint="brown"),
            door=dict(front=1, wide=4, high=13, arch=True, paint="wood",
                      rim="stone")),
        post=dict(at=[-18, -2.3], foot=50, high=7, wide=0.9, paint="iron"),
        post_nave=dict(at=[0, -13.5], foot=50, high=6, wide=0.9,
                       paint="iron"),
        post_choir=dict(at=[0, -28.5], foot=45, high=6, wide=0.9,
                        paint="iron"),
        post_transept=dict(at=[23, -5.2], foot=46, high=6, wide=0.9,
                           paint="iron"),
        fir=dict(at=[18.6, -28], high=43, wide=14.5, paint="leaf"),
        fir_low=dict(at=[[14.5, -26], [-27, 23.7]], high=33, wide=12,
                     paint="leaf"),
        bush=dict(at=[[4, 25], [26, -20]], high=12, wide=11, paint="hedge"),
        shrub=dict(at=[19.5, 7], wide=6, deep=16, high=9),
        lamps=dict(at=[[22.2, 30], [26.8, -9.8]], high=13))


def church_03(model, fr):
    """The dark church: a hall across the front of its nave and a chapel
    before that, two gabled porches on the right side, the tower behind."""
    slate, light = dict(eaves=1), dict(paint="light", eaves=1)
    church(
        model, fr, paints=dict(
            wall=(104, 85, 63), joint=(80, 64, 46), pale=(120, 98, 72),
            reveal=(62, 51, 38), yard_wall=(150, 120, 84),
            roof=(88, 80, 92), light=(140, 128, 118)),
        chapel=MASONRY | dict(
            at=[1, 23.5], wide=16.5, deep=16, high=26.5,
            windows_west=WEST | dict(goods=["yellow", "red"]),
            roof=slate | dict(along="deep", high=18)),
        hall=MASONRY | dict(at=[1.5, 22.2], wide=19.6, deep=15.5, high=33,
                            roof=light | dict(high=24)),
        nave=MASONRY | dict(at=[2.6, -0.5], wide=19.6, deep=36, high=28.5,
                            roof=slate | dict(along="deep", high=20)),
        choir=MASONRY | dict(at=[2, -24.5], wide=14.5, deep=12, high=28.5,
                             roof=slate | dict(along="deep", high=16)),
        transept_front=MASONRY | dict(
            at=[9.3, 4.6], wide=18.6, deep=12.4, high=24,
            windows=LIGHT | dict(right=1, low=13, high=27),
            roof=light | dict(high=15)),
        transept_back=MASONRY | dict(
            at=[11.1, -15.5], wide=22.2, deep=10.3, high=26.5,
            windows=LIGHT | dict(right=1, low=18, high=29),
            roof=light | dict(high=12.5)),
        aisle=MASONRY | dict(
            at=[13.7, -3], wide=6.7, deep=37, high=23,
            windows=LIGHT | dict(front=[4.6], right=[4, 19.6, 24.3], low=11,
                                 high=20),
            roof=light | dict(kind="shed", side="right", high=9)),
        tower=SQUARE_TOWER | dict(
            at=[-9.3, -16], high=59,
            windows=dict(all=1, abreast=2, wide=1.4, low=37, high=53,
                         paint="louvre")),
        post=dict(at=[-7.8, 22.2], foot=56, high=5, wide=0.9, paint="wall"),
        post_choir=dict(at=[2, -30], foot=44, high=5, wide=0.9,
                        paint="wall"),
        post_transept=dict(at=[18.3, 4.6], foot=38, high=5, wide=0.9,
                           paint="wall"),
        tree=dict(at=[-23.7, 20.6], high=29, wide=20.6, paint="hedge"),
        tree_low=dict(at=[22.7, 22.7], high=18, wide=14.5, paint="hedge"),
        shrub=dict(at=[20, -10.8], wide=3, deep=20, high=8),
        lamps=dict(at=[[15.5, 29], [25.8, -21.7]], high=13))


def church_04(model, fr):
    """A mosque: a stone cube under a wide dome, two gates in its left
    wall, a round minaret behind it and a garden along the right one."""
    wall, leaf = (156, 134, 115), (84, 146, 52)
    stone, copper = (153, 139, 122), (119, 150, 140)
    paved(model, fr, (147, 135, 117))

    s0, s1, p0, p1, h = -0.59, 0.31, -0.52, 0.31, 0.84
    add_block(model, fr, s0, s1, p0, p1, 0.0, h, stone,
              side_shader=render_coat(fr, wall))
    s, p = (s0 + s1) / 2, (p0 + p1) / 2
    add_frustum(model, fr, s, p, 0.41, 0.41, h, h + 0.02, stone, n=24)
    add_spheroid(model, fr, s, p, h + 0.02, 0.39, copper, dome=True)
    for gate, post in ((s0 + 0.23, s0 + 0.03), (s1 - 0.23, s1 - 0.03)):
        arch_door(model, fr, (gate - 0.13, p0), (gate + 0.13, p0), (0, 1),
                  0.55, (186, 130, 58), (62, 46, 36))
        lantern(model, fr, post, p0 - 0.06, 0.24)

    s, p = 0.3, 0.44
    for r, z0, z1 in ((0.145, 0.0, 0.95), (0.175, 0.95, 1.07),
                      (0.11, 1.07, 1.24)):
        add_frustum(model, fr, s, p, r, r, z0, z1, stone, n=16,
                    side_shader=render_coat(fr, wall))
    add_spheroid(model, fr, s, p, 1.24, 0.1, copper, dome=True)
    f = along(fr, s, p, -25)
    on_wall(model, f, "s", 0.145, (0.0,), 0.045, 0.52, 0.65, (62, 46, 36))

    for edge in ((0.39, 0.61, -0.5, -0.47), (0.58, 0.61, -0.5, 0.6),
                 (0.39, 0.61, 0.57, 0.6)):
        add_block(model, fr, *edge, 0.0, 0.05, (57, 58, 30))
    for p in np.linspace(-0.4, 0.45, 5):
        shrub(model, fr, 0.5, p, 0.085, colour=leaf)
        palm(model, fr, 0.44, p + 0.06, 0.24, 0.17, (56, 118, 26), fronds=11,
             trunk=TRUNK)


def traceried(model, f, side, c, at, w, z0, z1):
    """A window of three lights under a pierced round, in a shadow."""
    dark, stone = (44, 46, 50), (150, 146, 140)
    head = z1 - 0.9 * w
    for d in (-0.32, 0.0, 0.32):
        on_wall(model, f, side, c, (at + d * w,), 0.2 * w, z0, head, dark,
                0.008)
    plate(model, f, side, c, [(at + 0.5 * w * a, head + w * (0.4 + 0.45 * b))
                              for a, b in ngon(0, 0, 1.0, 8)], stone,
          off=0.006)
    for a, b in ((0.0, 0.75), (-0.27, 0.42), (0.27, 0.42), (0.0, 0.14)):
        on_wall(model, f, side, c, (at + a * w,), 0.17 * w, head + b * w,
                head + (b + 0.17) * w, dark, 0.012)


def church_06(model, fr):
    """A white church, its stone weathered, under black roofs: the tower
    before the gable on the left, dormers round the foot of its spire; a
    tree at the corner, a garden behind a fence along the right."""
    white, dark = (250, 246, 240), (38, 31, 24)
    rib, door = shade(white, 1.12), (112, 66, 48)
    lawn = (104, 116, 48)
    paved(model, fr, COBBLE, laid=stones, zones=[
        (0.36, 0.6, -0.5, 0.6, lawn), (0.02, 0.36, -0.62, -0.5, lawn)])
    f = along(fr, -0.11, 0.0, -90)      # `s` towards the tower
    coat = streaked(f, render_coat(f, white), (110, 106, 98), length=0.4,
                    h=0.25, share=0.7)
    pitched(model, f, -0.49, 0.3, -0.48, 0.48, 0.53, 0.84, coat, dark,
            wall_colour=white)
    for s in (-0.33, -0.05):
        traceried(model, f, "back p", 0.48, s, 0.11, 0.17, 0.5)
    for s in (-0.47, -0.19, 0.09, 0.28):        # buttresses
        add_block(model, f, s - 0.018, s + 0.018, 0.48, 0.505, 0.0, 0.46,
                  shade(white, 0.8))
    for p in (-0.33, 0.33):
        arches(model, f, "s", 0.3, (p,), 0.11, 0.3, door, STONE)
        on_wall(model, f, "s", 0.3, (p,), 0.05, 0.38, 0.48, (70, 78, 86))
        slab(model, f, (0.32, 0.5, p - 0.07, p + 0.07), (170, 172, 172))

    s = 0.36
    for w, z0, z1 in ((0.115, 0.0, 1.27), (0.095, 1.27, 1.64)):
        add_post(model, f, s, 0.0, w, z0, z1, white, side_shader=coat)
        for a, b in ((1, -1), (1, 1), (-1, 1)):
            add_post(model, f, s + a * w, b * w, 0.022, z0, z1 - 0.02, rib,
                     side_shader=coat)
        for side, c, at in (("s", s + w, 0.0), ("back p", w, s)):
            for d in (0.022 - w, w - 0.022):    # the shadow beside each
                on_wall(model, f, side, c, (at + d * 0.9,), 0.03, z0,
                        z1 - 0.02, shade(white, 0.6), 0.004)
        pyramid(model, f, s, 0.0, ((z1 - 0.015, w + 0.035), (z1, w + 0.035)),
                (110, 62, 48))
        pyramid(model, f, s, 0.0, ((z1, w + 0.035), (z1 + 0.13, 0.08)), dark)
    traceried(model, f, "s", s + 0.115, 0.0, 0.11, 0.55, 0.9)
    traceried(model, f, "s", s + 0.115, 0.0, 0.1, 1.08, 1.17)
    for side, c, at in (("s", s + 0.095, 0.0), ("back p", 0.095, s)):
        traceried(model, f, side, c, at, 0.11, 1.35, 1.57)
    arches(model, f, "s", s + 0.115, (0.0,), 0.1, 0.33, door, STONE)
    slab(model, f, (s + 0.13, 0.62, -0.08, 0.08), (170, 172, 172))
    patched(lathe)(model, f, s, 0.0, [(1.7, 0.1, dark), (1.86, 0.105, dark),
                             (1.94, 0.085, dark), (2.12, 0.05, dark),
                             (2.5, 0.0, dark)], n=8)
    for k in range(8):          # the dormers, each under a pointed gable
        g = along(f, s, 0.0, 22.5 + 45 * k)
        on_wall(model, g, "s", 0.112, (0.0,), 0.06, 1.7, 1.83, white)
        plate(model, g, "s", 0.112, [(-0.038, 1.83), (0.038, 1.83),
                                     (0.0, 1.93)], white)
        on_wall(model, g, "s", 0.112, (0.0,), 0.032, 1.72, 1.83,
                (60, 66, 76), 0.012)

    leafy(model, fr, 0.5, -0.5, 0.6, r=0.17, colour=(100, 120, 34))
    for s, p, r in ((0.45, -0.18, 0.09), (0.47, 0.1, 0.07), (0.46, 0.3, 0.08),
                    (0.44, 0.5, 0.07), (0.2, -0.56, 0.08)):
        shrub(model, fr, s, p, r, colour=(108, 124, 36))
    palings(model, fr, [(0.3, -0.6), (0.6, -0.4), (0.6, 0.6)], 0.0, 0.16,
            (40, 40, 40), pitch=0.05, rails=(0.35, 0.95))


def st_peter(model, fr):
    """A white basilica, its ribs and arches picked out in brown: a nave
    between aisles, a transept across the back under an octagonal
    lantern with a tall spire, a small one over the front."""
    white, brown = (320, 317, 313), (156, 92, 56)
    slate, dark = (56, 86, 108), (44, 34, 30)
    paved(model, fr, COBBLE, laid=stones)

    def coat(z, h=0.6):
        return windows(fr, white, dark, brown, t=0.19, z=z, w=0.24, h=h)
    add_block(model, fr, -0.5, 0.56, -0.56, 0.56, 0.0, 0.31, white,
              side_shader=coat(0.31, 0.3))
    # Blind arcades: two courses of bricks set like teeth.
    for side, c, ends in (("p", -0.56, (-0.18, 0.54)),
                          ("back p", 0.56, (-0.18, 0.54)),
                          ("s", 0.56, (-0.54, 0.54))):
        for k in range(int((ends[1] - ends[0]) / 0.05)):
            at = ends[0] + 0.05 * k
            on_wall(model, fr, side, c, (at,), 0.022, 0.245, 0.27, brown)
            on_wall(model, fr, side, c, (at + 0.025,), 0.022, 0.215, 0.24,
                    brown)
    for side in (-1, 1):
        add_roof(model, fr, -0.5, 0.59, side * 0.59, side * 0.24, 0.3, 0.44,
                 0.02, slate)
        add_face(model, [fr.world(0.56, side * p, z) for p, z in
                         ((0.56, 0.31), (0.25, 0.31), (0.25, 0.43))], white,
                 outward=fr.world(0, 0, 0.3))
    gabled(model, fr, -0.4, 0.56, -0.25, 0.25, 0.64, 0.83, white, slate,
           over=0.015)
    gabled(model, fr, -0.57, -0.2, -0.57, 0.57, 0.62, 0.79, white, slate,
           ridge_on="p", coat=coat(0.22))
    for side, c in (("p", -0.25), ("back p", 0.25)):
        arches(model, fr, side, c, (0.03, 0.29), 0.17, 0.62, dark, brown,
               z0=0.48)
    arches(model, fr, "s", 0.56, (0.0,), 0.15, 0.27, white, brown)
    arches(model, fr, "s", 0.57, (0.0,), 0.08, 0.2, (130, 84, 60), brown)
    for q in (-0.12, 0.0, 0.12):
        on_wall(model, fr, "s", 0.56, (q,), 0.075, 0.42, 0.6, brown)
        on_wall(model, fr, "s", 0.56, (q,), 0.055, 0.43, 0.59, dark, 0.012)
    for s, p, z in ((0.56, -0.56, 0.31), (0.56, 0.56, 0.31),
                    (0.56, -0.25, 0.64),
                    (0.56, 0.25, 0.64), (-0.2, -0.57, 0.63),
                    (-0.57, -0.57, 0.63), (-0.2, 0.57, 0.63),
                    (-0.57, 0.57, 0.63)):
        add_post(model, fr, s, p, 0.012, 0.0, z, brown)
    for z, p in ((0.3, 0.56), (0.64, 0.25)):
        add_block(model, fr, 0.0, 0.572, -p - 0.012, p + 0.012, z - 0.02, z,
                  brown)

    # The rose and the lancets of the transept, lines across both fronts.
    lines = [("s", 0.56, 0.0, 0.48)]
    for side, c in (("p", -0.57), ("back p", 0.57)):
        lines.append((side, c, -0.385, 0.35))
        for a, b, colour, off in ((0.055, 0.065, brown, 0.008),
                                  (0.04, 0.05, dark, 0.012)):
            plate(model, fr, side, c, [(-0.385 + a * x, 0.52 + b * z)
                                       for x, z in ngon(0, 0, 1.0, 10)],
                  colour, off=off)
        on_wall(model, fr, side, c, (-0.435, -0.385, -0.335), 0.025, 0.65,
                0.69, dark)
    for side, c, at, w in lines:
        for z in (0.32, 0.42, 0.62):
            on_wall(model, fr, side, c, (at,), w, z, z + 0.012, brown)

    s, r = -0.45, 0.2
    add_frustum(model, fr, s, 0.0, r, r, 0.7, 1.05, white, n=8)
    for k in range(8):
        f = along(fr, s, 0.0, 22.5 + 45 * k)
        c = r * math.cos(math.pi / 8)
        on_wall(model, f, "s", c, (0.0,), 0.1, 0.8, 1.03, brown)
        on_wall(model, f, "s", c, (0.0,), 0.07, 0.83, 1.0, dark, 0.012)
        add_face(model, [f.world(c + 0.01, -0.08, 1.03),
                         f.world(c + 0.01, 0.08, 1.03),
                         f.world(c - 0.03, 0.0, 1.13)], white,
                 outward=f.world(0, 0, 1))
    add_frustum(model, fr, s, 0.0, r + 0.01, 0.0, 1.05, 1.69, slate, n=8)
    cross(model, fr, s, 0.0, 1.67, 0.2, (88, 112, 134), w=0.018)
    lathe(model, fr, 0.42, 0.0, [
        (0.74, 0.055, slate), (0.86, 0.055, slate), (0.86, 0.066, slate),
        (1.1, 0.0, slate)], n=8)
    for k in range(8):
        on_wall(model, along(fr, 0.42, 0.0, 45 * k), "s", 0.052, (0.0,),
                0.018, 0.77, 0.84, (20, 24, 30), 0.004)
    cross(model, fr, 0.42, 0.0, 1.08, 0.1, (88, 112, 134))


def st_benedict(model, fr):
    """Sandstone under green copper: a cross of gabled halls, its front
    between two slim towers, and over the crossing a great drum and dome
    with an angel on top."""
    wall, copper = (240, 186, 104), (50, 104, 72)
    brick = (190, 112, 92)
    pale, glass = (252, 222, 160), (132, 128, 176)
    hall = dict(paint="wall", brick=dict(paint="mortar", share=0.06),
                corners=dict(wide=1.5, paint="pale"))
    slits = dict(wide=2.5, arch=True, paint="stained", rim="pale")
    green = dict(laid="tiles", eaves=1.5)
    built(
        model, fr, facing="left", ground="cobbles", paints=dict(
            wall=(222, 172, 98), mortar=(190, 138, 74), pale=(244, 212, 150),
            roof=(58, 112, 78), stained=(125, 122, 170), red=(180, 28, 30)),
        transept=hall | dict(
            at=[-9, 2], wide=26, deep=56, high=52,
            windows=slits | dict(front=[4, 22], right=[4], back=2, left=4,
                                 low=28, high=40),
            windows_low=slits | dict(front=[7, 19], back=2, left=4, wide=1.5,
                                     abreast=2, low=6, high=15),
            roof=green | dict(along="deep", high=17)),
        nave=hall | dict(
            at=[0.5, -2], wide=53, deep=29, high=48,
            windows=slits | dict(back=4, left=2, right=[5, 24], low=28,
                                 high=40),
            door=dict(right=[7.5, 14.5, 21.5], wide=5, high=20, arch=True,
                      paint="red", rim="pale", deep=1),
            roof=green | dict(high=15)),
        aisle=hall | dict(
            at=[12, 12], wide=24, deep=24, high=38,
            windows=slits | dict(front=[7, 17], low=5, high=33),
            roof=green | dict(kind="shed", side="front", high=19)),
        tower=hall | dict(
            at=[[25, 16.5], [25, -20.5]], wide=8.5, deep=8.5, high=55,
            windows=slits | dict(all=1, low=8, high=19),
            windows_high=slits | dict(all=1, low=30, high=44)))
    for side, c, at in (("p", -0.58, -0.17), ("s", 0.52, 0.04)):
        f = Frame(fr.v if side == "s" else fr.u, origin=fr.world(
            *((c + 0.012, at) if side == "s" else (at, c - 0.012)), 0)[:2])
        for r, colour, d in ((0.1, pale, 0.0), (0.08, glass, 0.004)):
            n = -d if side == "p" else d
            pts = [f.world(q, -n if side == "s" else n, 0.72 + z)
                   for q, z in ngon(0, 0, r, 12)]
            for i in range(1, 11, 2):
                add_face(model, [pts[0], pts[i], pts[i + 1],
                                 pts[min(i + 2, 11)]], colour,
                         outward=fr.world(0, 0, 0.6))
    for p, h in ((-0.32, 1.2), (0.4, 1.32)):
        lathe(model, fr, 0.48, p, [
            (0.86, 0.1, pale), (0.9, 0.05, (96, 70, 50)), (h, 0.05, pale),
            (h, 0.09, pale), (h + 0.04, 0.09, pale)], n=8)
        for k in range(8):
            a = math.pi * k / 4
            limb(model, fr,
                 [(0.48 + 0.07 * math.cos(a), p + 0.07 * math.sin(a), z)
                             for z in (0.9, h)], 0.022, pale)
        onion(model, fr, 0.48, p, h + 0.04, 0.09, copper, rise=1.3)
        cross(model, fr, 0.48, p, h + 0.22, 0.2, pale, w=0.018)
    s, p = -0.13, -0.04
    lathe(model, fr, s, p, [
        (0.8, 0.15, wall), (1.04, 0.24, pale), (1.09, 0.24, pale),
        (1.11, 0.205, (196, 140, 76)), (1.38, 0.205, pale),
        (1.38, 0.245, pale), (1.46, 0.245, pale)], n=20)
    for k in range(16):
        a = math.pi * k / 8
        limb(model, fr, [(s + 0.21 * math.cos(a), p + 0.21 * math.sin(a), z)
                         for z in (1.11, 1.38)], 0.034, pale)
    add_spheroid(model, fr, s, p, 1.46, 0.23, copper, rise=1.1, dome=True)
    lathe(model, fr, s, p, [(1.68, 0.04, pale), (1.77, 0.04, copper),
                            (1.77, 0.05, copper), (1.82, 0.02, copper),
                            (1.86, 0.0, copper)], n=8)
    f, stone = viewer(fr, s, p), (150, 170, 196)
    loft(model, f, [(1.84, 0, 0.0, 0.035, 0.05), (1.9, 0, 0.0, 0.02, 0.025),
                    (1.99, 0, 0.0, 0.02, 0.035), (2.01, 0, 0, 0.01,
                                                  0.01)], stone)
    add_spheroid(model, f, 0, 0, 2.03, 0.025, stone)
    for side in (-1, 1):
        limb(model, f, [(0, side * 0.03, 1.96), (-0.02, side * 0.07, 2.1)],
             0.035, stone)
    for s, p, z in ((-0.42, -0.58, 0.82), (0.08, -0.58, 0.82),
                    (0.52, -0.24, 0.8), (0.52, 0.32, 0.8),
                    (-0.17, -0.24, 0.98),
                    (0.1, 0.32, 0.9)):
        lathe(model, fr, s, p, [(0.0, 0.03, pale), (z, 0.03, brick),
                                (z, 0.022, brick), (z + 0.12, 0.022, pale),
                                (z + 0.12, 0.034, copper),
                                (z + 0.17, 0.026, copper),
                                (z + 0.2, 0.0, copper)], n=6)
    for side, c, ends in (("p", -0.58, (-0.4, 0.06)), ("s", 0.52, (-0.22,
                                                                   0.3))):
        # A balustrade across each front, its shadow under it.
        at, w = sum(ends) / 2, ends[1] - ends[0]
        on_wall(model, fr, side, c, (at,), w, 0.4, 0.42, (150, 104, 54), 0.01)
        for k in range(int(w / 0.045)):
            on_wall(model, fr, side, c, (ends[0] + 0.045 * k + 0.02,), 0.02,
                    0.42, 0.48, pale, 0.012)
        on_wall(model, fr, side, c, (at,), w, 0.48, 0.5, pale, 0.014)
        plate(model, fr, side, c, [(at + 0.022 * a, 0.96 + 0.045 * b)
                                   for a, b in ngon(0, 0, 1.0, 8)],
              WINDOW, off=0.01)
    cross(model, fr, -0.17, -0.59, 1.06, 0.14, pale, w=0.018)
    cross(model, fr, 0.53, 0.04, 1.04, 0.14, pale, w=0.018)
    for s, p in ((-0.17, -0.6), (0.52, -0.5)):      # little apses
        lathe(model, fr, s, p, [(0.0, 0.055, wall), (0.13, 0.06, copper),
                                (0.13, 0.085, copper), (0.2, 0.065, copper),
                                (0.32, 0.0, copper)], n=10)


def mosque(model, fr):
    """Golden domes over pale walls under battlements, two minarets
    behind them."""
    wall, pale = (246, 218, 164), (250, 214, 150)
    gold = (276, 238, 60)
    paved(model, fr, COBBLE, laid=stones, zones=[
        (0.32, PLOT, -PLOT, -0.24, (96, 110, 48))])
    coat = streaked(fr, render_coat(fr, wall),
                    (190, 130, 92), length=0.2, h=0.15, share=0.35)
    for s0, s1, p0, p1 in ((-0.34, 0.28, -0.53, -0.2),
                           (-0.34, 0.5, -0.24, 0.54)):
        add_block(model, fr, s0, s1, p0, p1, 0.0, 0.7, wall, side_shader=coat,
                  top_shader=speckle_shader((190, 150, 70)))
        for a in ((s0 - 0.02, s1 + 0.02, p0 - 0.02, p0 + 0.02),
                  (s1 - 0.02, s1 + 0.02, p0 - 0.02, p1 + 0.02),
                  (s0 - 0.02, s0 + 0.02, p0 - 0.02, p1 + 0.02)):
            add_block(model, fr, *a, 0.66, 0.79, pale,
                      side_shader=windows(fr, pale, (164, 108, 74), pale,
                                          t=0.05, z=0.13, z0=0.66, w=0.4,
                                          h=0.5))
    rose = (176, 104, 74)
    for side, c, at in (("p", -0.53, (-0.27, 0.2)), ("s", 0.28, (-0.38,)),
                        ("s", 0.5, (-0.1, 0.36))):
        on_wall(model, fr, side, c, at, 0.13, 0.1, 0.64, pale, 0.004)
        for z in (0.12, 0.32, 0.5):
            on_wall(model, fr, side, c, at, 0.055, z, z + 0.12, rose, 0.008)
            on_wall(model, fr, side, c, at, 0.025, z + 0.02, z + 0.1,
                    (96, 70, 56), 0.012)
    for side, c, at in (("p", -0.53, -0.03), ("s", 0.5, 0.13)):
        arches(model, fr, side, c, (at,), 0.2, 0.44, pale, rose)
        for a, b, inward in bays(side, c, (at,), 0.11):
            arch_door(model, fr, a, b, inward, 0.3, (116, 76, 56), rose,
                      off=0.018)
    for f in (along(fr, -0.03, -0.58, -90), along(fr, 0.55, 0.13)):
        for w, h, c in ((0.0, 0.01, (236, 190, 30)), (0.022, 0.014,
                                                      (160, 16, 20))):
            add_block(model, f, -0.055 + w, 0.055 - w, -0.08 + w, 0.08 - w,
                      0.0, h, c)
    spike = (84, 50, 38)

    def finial(s, p, z, h=0.17):
        crescent(model, viewer(fr, s, p), z, h, spike)

    def domed(s, p, r, z0, z1):
        lathe(model, fr, s, p, [
            (z0, r, wall), (z1 - 0.05, r, pale), (z1 - 0.05, r * 1.04, pale),
            (z1, r * 1.04, pale)], n=16)
        for k in range(16):
            on_wall(model, along(fr, s, p, 22.5 * k), "s", r, (0.0,), 0.024,
                    z1 - 0.15, z1 - 0.07, rose, 0.002)
        add_spheroid(model, fr, s, p, z1 + 0.9 * r, 1.06 * r, gold)
        lathe(model, fr, s, p, [(z1, 0.98 * r, gold), (z1 + 0.9 * r, 1.05 * r,
                                                       gold)], n=20)
        finial(s, p, z1 + 1.9 * r)
    # The roof behind the domes, and the domes.
    add_solid(model, [fr.world(a, b, 0.76) for a, b in rect(-0.3, 0.42, 0.2,
                                                           0.5)],
              [fr.world(a, b, 0.96) for a, b in rect(-0.1, 0.05, 0.33, 0.36)],
              (176, 98, 76))
    domed(0.02, -0.02, 0.2, 0.7, 0.98)
    for s, p, z in ((-0.22, -0.4, 0.84), (0.2, -0.36, 0.82), (0.4, 0.05, 0.84),
                    (-0.28, 0.02, 0.92)):
        domed(s, p, 0.11, 0.68, z)
    for s, p, top in ((-0.3, 0.2, 1.88), (0.46, 0.5, 1.64)):
        add_post(model, fr, s, p, 0.085, 0.0, top - 0.88, wall,
                 side_shader=coat)
        rings = [(top - 0.88, 0.075, wall)]
        for z, r in ((0.74, 0.092), (0.56, 0.09), (0.4, 0.086)):
            rings += [(top - z, 0.068, pale), (top - z + 0.01, r, pale),
                      (top - z + 0.09, r, wall), (top - z + 0.1, 0.068, wall)]
        rings += [(top - 0.24, 0.066, pale), (top - 0.19, 0.095, pale),
                  (top - 0.11, 0.09, pale), (top - 0.05, 0.05, pale),
                  (top - 0.02, 0.035, pale), (top, 0.0, pale)]
        lathe(model, fr, s, p, rings, n=14)
        finial(s, p, top - 0.02)
    # A red bench under the right wall.
    for q in (0.36, 0.54):
        limb(model, fr, [(0.6, q, 0.0), (0.6, q, 0.13)], 0.018, (150, 14, 14))
    add_block(model, fr, 0.54, 0.61, 0.34, 0.56, 0.06, 0.08, (196, 16, 16))
    add_block(model, fr, 0.52, 0.54, 0.34, 0.56, 0.1, 0.17, (196, 16, 16))
    limb(model, fr, [(0.5, -0.5, 0.0), (0.5, -0.5, 0.2)], 0.016, TRUNK)
    for z, r in ((0.13, 0.06), (0.24, 0.045)):
        add_spheroid(model, fr, 0.5, -0.5, z, r, LEAF,
                     shader=foliage((40, 120, 36)))


def russian_cathedral(model, fr):
    """St Basil's: a tent tower among eight domes, the larger four on the
    corners and the smaller on the sides, over a green roof."""
    brick, green = (206, 106, 70), (10, 96, 14)
    white, stone = (212, 208, 208), (122, 122, 124)
    cream = (222, 206, 176)
    paved(model, fr, COBBLE, to_hex=True, laid=stones)
    teal = (78, 116, 118)
    add_frustum(model, fr, 0.0, 0.0, 0.6, 0.6, 0.0, 0.012, teal, n=24,
                top_shader=yard(fr, teal, laid=stones))
    w = 0.37
    add_post(model, fr, 0.0, 0.0, w, 0.0, 0.38, brick)
    pyramid(model, fr, 0.0, 0.0, ((0.38, w + 0.05), (0.52, 0.2)), green)
    for side, c, at in (("p", -w, 0.0), ("s", w, 0.0)):
        for z0, z1, inner in ((0.02, 0.18, (190, 116, 50)),
                              (0.21, 0.36, WINDOW)):
            on_wall(model, fr, side, c, (at,), 0.17, z0, z1, cream)
            on_wall(model, fr, side, c, (at,), 0.11, z0, z1 - 0.025, brick,
                    0.01)
            on_wall(model, fr, side, c, (at,), 0.07, z0, z1 - 0.04, inner,
                    0.014)
    for s in (-0.12, 0.08):     # the rails of the steps
        limb(model, fr, [(s, -0.42, 0.13), (s, -0.52, 0.06)], 0.014,
             (140, 10, 16))
        for p in (-0.42, -0.47, -0.52):
            limb(model, fr, [(s, p, 0.0), (s, p, 0.1)], 0.012, (140, 10, 16))

    def spike(s, p, z, h):
        """A small cross at the top of a pole."""
        limb(model, fr, [(s, p, z), (s, p, z + h - 0.1)], 0.016, WHITE)
        cross(model, viewer(fr, s, p), 0.0, 0.0, z + h - 0.1, 0.1, WHITE,
              w=0.016)

    def domed(s, p, r, h, foot, tiers, a, b, tall):
        """A round tower on the rings `foot`, its dome `r` wide at `h`."""
        wall = pilastered(fr, s, p, brick, white, tiers)
        lathe(model, fr, s, p, [*foot, (h - 0.03, 0.9 * r, brick)], n=16,
              side_shader=wall)
        add_frustum(model, fr, s, p, r, r, h - 0.03, h + 0.01, (236, 214, 100),
                    n=16)
        onion(model, fr, s, p, h, r, a, rise=1.7,
              side_shader=swirl(fr, s, p, h, r, a, b))
        top = h + 2.55 * r
        lathe(model, fr, s, p, [(top, 0.012, GOLD), (top + 0.07, 0.022, GOLD),
                                (top + 0.1, 0.022, GOLD),
                                (top + 0.12, 0.006, GOLD)], n=6)
        spike(s, p, top + 0.1, tall)

    blue, red = (96, 110, 172), (112, 40, 38)
    pale, dark = (214, 220, 232), (44, 52, 30)
    foot = [(0.03, 0.17, brick), (0.39, 0.155, brick), (0.4, 0.13, brick),
            (0.64, 0.13, brick), (0.65, 0.145, brick), (0.7, 0.145, brick),
            (0.71, 0.115, brick), (0.8, 0.115, brick)]
    for s, p, a, b in ((0.3, -0.3, blue, pale),
                       (-0.3, -0.3, (196, 194, 162), dark),
                       (0.3, 0.3, red, dark),
                       (-0.3, 0.3, GOLD, dark)):
        lathe(model, fr, s, p, [(0.0, 0.2, stone), (0.03, 0.18, stone)], n=16)
        domed(s, p, 0.138, 0.94, foot, ((0.42, 0.62), (0.68, 0.68),
                                        (0.72, 0.79), (0.82, 0.9)), a, b, 0.17)
        on_wall(model, viewer(fr, s, p), "s", 0.13, (0.0,), 0.04, 0.44, 0.56,
                (92, 108, 130))
    for s, p, a, b in ((0.0, -0.27, (64, 58, 168), (120, 60, 110)),
                       (0.27, 0.0, (206, 132, 132), (120, 26, 34)),
                       (-0.27, 0.0, (206, 132, 132), (120, 26, 34)),
                       (0.0, 0.27, (64, 58, 168), (120, 60, 110))):
        domed(s, p, 0.105, 0.8, [(0.45, 0.11, brick), (0.56, 0.11, brick),
                                 (0.57, 0.085, brick)],
              ((0.55, 0.55), (0.62, 0.7)), a, b, 0.15)
    patched(lathe)(model, fr, 0.0, 0.0, [
        (0.5, 0.2, brick), (0.95, 0.19, brick), (1.28, 0.165, brick),
        (1.29, 0.175, brick), (1.4, 0.14, brick), (1.52, 0.085, brick),
        (1.68, 0.035, brick)],
        n=16, side_shader=tent(fr, brick, white, (20, 100, 24)))
    lathe(model, fr, 0.0, 0.0, [
        (1.68, 0.055, white), (1.73, 0.055, brick), (1.73, 0.035, brick),
        (1.76, 0.035, white), (1.77, 0.04, brick), (1.79, 0.045, white),
        (1.8, 0.048, brick), (1.82, 0.055, white), (1.83, 0.058, brick),
        (1.85, 0.062, brick)], n=12)
    onion(model, fr, 0.0, 0.0, 1.85, 0.08, GOLD, rise=1.5,
          side_shader=polished(fr.world(0, 0, 1.92), 0.1, (300, 270, 110)))
    spike(0.0, 0.0, 2.02, 0.25)


def justice(model, fr):
    """Two storeys of columns under a flat blue roof, on it a belfry with
    two deep arches and an eight-sided copper lantern under a spire."""
    cream, pale, brown = (226, 196, 142), (250, 222, 170), (84, 40, 24)
    blue, navy = (78, 124, 152), (36, 62, 92)
    paved(model, fr, (164, 170, 164), to_hex=True, laid=stones)
    w = 0.52
    for z0, z1, glass, share, high, sill in (
            (0.0, 0.225, (30, 26, 24), 0.5, 0.84, 0.02),
            (0.225, 0.47, WINDOW, 0.4, 0.45, 0.25)):
        add_post(model, fr, 0.0, 0.0, w, z0, z1, cream,
                 side_shader=windows(fr, cream, glass, shade(cream, 0.72),
                                     t=0.085, z=0.24, z0=z0, w=share, h=high,
                                     sill=sill))
    for z, d, h, c in ((0.215, 0.03, 0.02, cream), (0.235, 0.045, 0.025, pale),
                       (0.44, 0.03, 0.02, cream), (0.46, 0.05, 0.025, pale)):
        add_post(model, fr, 0.0, 0.0, w + d, z, z + h, c)
    add_post(model, fr, 0.0, 0.0, w, 0.48, 0.5, blue,
             top_shader=speckle_shader(blue))
    for a in ((-w - 0.02, w + 0.02, -w - 0.02, 0.01 - w),
              (-w - 0.02, w + 0.02, w - 0.01, w + 0.02),
              (-w - 0.02, 0.01 - w, -w, w), (w - 0.01, w + 0.02, -w, w)):
        add_block(model, fr, *a, 0.485, 0.535, brown)

    w = 0.205
    coat = render_coat(fr, cream)
    add_post(model, fr, 0.0, 0.0, w, 0.5, 1.16, cream, side_shader=coat)
    for s, p in ((w, -w), (-w, -w), (w, w)):
        add_post(model, fr, s, p, 0.03, 0.74, 1.14, navy)
        add_post(model, fr, s, p, 0.02, 0.5, 0.74, pale)
    belfry = SomeLit(0.5, (68, 84, 92))
    for side, c in (("s", w), ("p", -w)):
        for at, h, z0, colour, rim, off in (
                (0.3, 1.13, 0.52, shade(cream, 0.8), pale, 0.006),
                (0.2, 1.04, 0.6, (60, 66, 62), pale, 0.018),
                (0.13, 0.98, 0.64, belfry, (60, 58, 50), 0.03)):
            arches(model, fr, side, c, (0.0,), at, h, colour, rim, z0=z0,
                   off=off)
    for z, d, h, c in ((1.13, 0.03, 0.02, brown), (1.15, 0.055, 0.04, cream),
                       (1.19, 0.085, 0.05, pale)):
        add_post(model, fr, 0.0, 0.0, w + d, z, z + h, c)
    pyramid(model, fr, 0.0, 0.0, ((1.24, w + 0.04), (1.32, 0.12)), blue)
    built(model, fr, facing="left", paints=dict(
        copper=(188, 118, 102), shadow=(70, 45, 52)),
        lantern=dict(
            wide=17, deep=17, foot=78, high=20, paint="copper",
            cut={"front left": 5, "front right": 5,
                 "back right": 5, "back left": 5},
            windows=dict(all=1, wide=4, low=2, high=16, paint="shadow",
                         arch=True),
            roof=dict(kind="hip", slope=[[4, 9], [9, 27]], paint="copper",
                      eaves=1)))
    f = viewer(fr)
    limb(model, f, [(0.0, 0.0, 1.9), (0.0, 0.0, 2.2)], 0.016, brown)
    for z in (2.06, 2.21):
        cross(model, f, 0.0, 0.0, z, 0.09, brown, w=0.016)


def observatory(model, fr):
    """A white dome with its slit open on a round drum, in a garden."""
    wall, white = (132, 114, 84), (222, 222, 230)
    paved(model, fr, COBBLE, laid=stones, zones=[
        (-0.58, 0.58, -0.58, 0.58, (92, 112, 46)),
        (0.0, PLOT, 0.44, 0.56, (128, 62, 52))])
    r, z, c = 0.38, 0.4, -0.06
    add_frustum(model, fr, c, 0.0, r, r, 0.0, z - 0.03, wall, n=28,
                side_shader=render_coat(fr, wall))
    add_frustum(model, fr, c, 0.0, r + 0.02, r + 0.02, z - 0.03, z + 0.02,
                (196, 196, 206), n=28)
    add_spheroid(model, fr, c, 0.0, z + 0.02, r, white, dome=True)
    f = along(fr, c, 0.0, 12)
    arc = [(math.cos(a), math.sin(a)) for a in
           (math.radians(5 + 10.5 * k) for k in range(10))]
    for (e0, z0), (e1, z1) in zip(arc, arc[1:]):    # the slit and its rims
        for d, w, up, colour in ((0.0, 0.05, 0.006, (92, 88, 92)),
                                 (0.06, 0.012, 0.02, (186, 96, 92)),
                                 (-0.06, 0.012, 0.02, (186, 96, 92)),
                                 (-0.12, 0.008, 0.01, (120, 120, 134))):
            k = math.sqrt(max(r * r - d * d, 0.0)) + up
            kept_clear(add_face)(
                model, [f.world(k * e, d + q, z + 0.02 + k * h)
                        for e, h, q in ((e0, z0, -w), (e0, z0, w),
                                        (e1, z1, w), (e1, z1, -w))],
                colour, outward=fr.world(c, 0, z))
    f = along(fr, c, 0.0, 78)
    add_block(model, f, 0.36, 0.44, -0.06, 0.06, 0.0, 0.24, (170, 140, 100))
    on_wall(model, f, "s", 0.44, (0.0,), 0.08, 0.0, 0.2, (104, 44, 30))
    for s, p, h, q in ((0.46, -0.44, 0.46, 0.17), (-0.32, -0.5, 0.42, 0.17),
                       (-0.5, -0.36, 0.42, 0.15), (-0.46, 0.46, 0.46, 0.17)):
        leafy(model, fr, s, p, h, r=q, colour=(88, 124, 48))
    green = (78, 96, 44)
    hedge(model, fr, 0.5, 0.56, -0.3, 0.3, 0.07, green)
    hedge(model, fr, -0.2, 0.36, -0.56, -0.5, 0.07, green)
    shrub(model, fr, 0.42, 0.36, 0.09, colour=(104, 32, 100))
    for s, p in ((0.58, -0.54), (0.58, -0.05), (0.58, 0.34), (0.1, 0.6)):
        limb(model, fr, [(s, p, 0.0), (s, p, 0.15)], 0.014, (90, 90, 96))
        add_spheroid(model, fr, s, p, 0.17, 0.024, LAMP_WHITE)


def old_gate(model, fr):
    """A gate tower under a steep slate roof between corner turrets, a
    timber storey below it, the road running through; a stub of town wall
    with a stair, scaffolding in the corner."""
    stone, wood = (250, 236, 208), (92, 66, 58)
    slate, finial = (104, 128, 130), (222, 208, 170)
    s0, s1, p0, p1 = -0.2, 0.4, -0.03, 0.44
    ps, pp = (s0 + s1) / 2, (p0 + p1) / 2
    coat = blocks(fr, stone)
    a0, a1 = 0.06, 0.36         # the passage
    for q0, q1 in ((p0, a0), (a1, p1)):
        add_block(model, fr, s0, s1, q0, q1, 0.0, 0.8, stone,
                  side_shader=coat)
    archway(model, fr, s0, s1, arch_curve(a0, a1, 0.3, 0.46), 0.8, stone,
            shader=coat)
    on_wall(model, fr, "p", a1, (ps,), s1 - s0 - 0.02, 0.0, 0.31,
            (112, 98, 80), 0.002)       # in the shade
    brown, rim = (120, 100, 80), shade(stone, 1.1)
    arches(model, fr, "s", s1, (0.05, 0.17, 0.25, 0.37), 0.06, 0.72, brown,
           rim, z0=0.56)
    on_wall(model, fr, "p", p0, (-0.03,), 0.075, 0.34, 0.53, (90, 66, 60))
    for s in (-0.08, 0.1, 0.22):
        on_wall(model, fr, "p", p0, (s,), 0.02, 0.62, 0.7, brown)
        on_wall(model, fr, "p", p0, (s,), 0.045, 0.65, 0.67, brown)
    add_block(model, fr, s0 - 0.03, s1 + 0.03, p0 - 0.03, p1 + 0.03, 0.8,
              1.0, wood, side_shader=sheeting(fr, wood, pitch=0.058,
                                              depth=0.6))

    def ring(ds, dp, z):
        return [fr.world(ps + a * ds, pp + b * dp, z) for a, b in CORNERS]
    for low, high in ((ring(0.35, 0.31, 0.98), ring(0.27, 0.23, 1.06)),
                      (ring(0.27, 0.23, 1.06), ring(0.13, 0.01, 1.34))):
        hipped(model, low, high, slate, slates)
    for s, p in ((s0, p0), (s1, p0), (s1, p1)):
        lathe(model, fr, s, p, [
            (0.72, 0.03, stone), (0.82, 0.08, stone), (1.05, 0.08, slate),
            (1.05, 0.095, slate), (1.27, 0.0, slate)], n=8)
        limb(model, fr, [(s, p, 1.24), (s, p, 1.35)], 0.014, finial)
        for a in (-45, 0, -90):
            on_wall(model, along(fr, s, p, a), "s", 0.076, (0.0,), 0.03, 0.89,
                    1.0, (66, 58, 54))
    for k in range(6):
        s = ps - 0.13 + 0.052 * k
        limb(model, fr, [(s, pp, 1.32), (s, pp, 1.38 + 0.08 * (k in (0, 5)))],
             0.014, finial)
    # The town wall: steps up its end, a grassy walk behind a tiled
    # parapet along the top.
    moss = (118, 136, 48)
    for k in range(5):
        add_block(model, fr, -0.17, 0.02, -0.6 + 0.05 * k, -0.35, 0.0,
                  0.09 + 0.055 * k, stone, side_shader=coat,
                  top_shader=yard(fr, stone, blotch=0.5, grain=0.3,
                                  discs=[(-0.1, -0.57 + 0.05 * k, 0.03,
                                          moss)]))
    add_block(model, fr, -0.17, 0.02, -0.35, p0, 0.0, 0.33, stone,
              side_shader=coat, top_shader=yard(fr, moss, grain=0.4))
    add_block(model, fr, -0.17, -0.12, -0.36, p0, 0.33, 0.45, stone)
    add_block(model, fr, -0.18, -0.1, -0.37, p0, 0.45, 0.475,
              (146, 66, 58))
    crown = ((0.0, 0.8), (0.15, 1.0), (0.4, 0.95), (0.7, 0.75), (0.9, 0.4),
             (1.0, 0.05))
    for h, r, leaf, airy in ((0.8, 0.2, (26, 78, 14), True),
                             (0.7, 0.14, (22, 60, 14), False)):
        tree(model, fr, -0.38, -0.12, h, r, leaf, crown, foot=0.08, airy=airy)
    slab(model, fr, (s0 - 0.05, 0.6, a0, a1), (128, 144, 160))
    pole, plank = (110, 128, 140), (156, 136, 110)
    for s in (0.05, 0.2, 0.34):
        for q in (-0.07, -0.16):
            limb(model, fr, [(s, q, 0.0), (s, q, 0.42)], 0.014, pole)
        limb(model, fr, [(s, -0.16, 0.05), (s - 0.1, -0.16, 0.32)], 0.012,
             pole)
    for z in (0.17, 0.33):
        add_block(model, fr, 0.03, 0.36, -0.16, -0.07, z, z + 0.02, plank)


def old_house(model, fr):
    """Yellow town houses on an arcade, battlements round two steep red
    roofs, an oriel on the corner; a grey house joins the right."""
    built(model, fr, facing="left", ground="cobbles", paints=dict(
        yellow=(250, 225, 70), orange=(228, 172, 84), mortar=(176, 122, 58),
        roof=(88, 58, 54), tile=(208, 88, 98), tan=(170, 134, 100),
        stone=(135, 125, 115), pale=(205, 198, 180),
        grey=(118, 112, 114), soot=(92, 87, 90), brown=(165, 95, 60),
        glass=(70, 45, 55), shadow=(70, 62, 55)),
        arcade=dict(
            at=[2, 13], wide=42, deep=28, high=28, paint="orange",
            brick=dict(paint="mortar", share=0.2),
            door=dict(front=[7, 18, 30], wide=7, high=16, arch=True,
                      deep=3, rim="stone", paint="shadow"),
            door_wide=dict(right=[15], wide=17, high=24, arch=True, deep=3,
                           rim="stone", paint="shadow")),
        house=dict(
            at=[2, 13], wide=42, deep=28, on="arcade", storeys=2, storey=15,
            paint="yellow", deck="soot",
            stripe=dict(paint="stone", low=0, high=1),
            stripe_eaves=dict(paint="stone", low=14, high=15, floors="top"),
            windows=dict(front=[7, 18, 30], abreast=2, wide=3, low=3, high=12,
                         rim="brown"),
            windows_side=dict(right=[12], abreast=3, wide=3, low=3, high=12,
                              rim="brown"),
            parapet=dict(high=4, paint="tile"),
            chimney=dict(at=[[-19, -9], [0, -6], [0, -13]], high=20, wide=4,
                         paint="yellow")),
        cap=dict(kind="block", at=[[-17, 4], [2, 7], [2, 0]], foot=77, wide=5,
                 high=2, paint="stone"),
        roofs=dict(at=[[-9, 13], [12, 13]], wide=20, deep=26, high=0,
                   on="house", roof=dict(
                       kind="hip", gables=["back"], high=22, eaves=0,
                       slopes=dict(front="tile"), laid="tiles")),
        oriel=dict(
            at=[23, 26], askew=45, wide=7.5, foot=9, storeys=2, storey=17,
            paint="pale", stripe=dict(paint="stone", low=0, high=1),
            windows_panel=dict(all=1, wide=5.5, low=1, high=5,
                               paint="yellow"),
            windows=dict(all=1, wide=4, low=6, high=14, rim="brown"),
            roof=dict(kind="hip", high=7, paint="tile")),
        neighbour=dict(
            at=[2, -10], wide=42, deep=17, storeys=4, storey=14, paint="grey",
            windows=dict(right=3, wide=2, low=3, high=11, paint="shadow",
                         rim="soot", floors="upper"),
            door=dict(right=1, wide=9, high=16, arch=True, deep=2,
                      paint="shadow", rim="stone"),
            gable=dict(side="right", edge="tile", outline=[
                [8, 0], [8, 4], [2.5, 4], [2.5, 9]]),
            roof=dict(high=9, eaves=0, paint="tan")),
        merlons=dict(
            at=[[-16.5, 26], [-7, 26], [2, 26], [11, 26], [20.5, 26],
                [20.5, 14], [20.5, 3]],
            wide=5, deep=3, high=8, on="house", paint="yellow",
            windows=dict(front=1, wide=2, low=2, high=6, paint="pale"),
            roof=dict(high=3, eaves=0.5, paint="tile")))


def clock_tower(model, fr):
    """A white tower in three tiers with red railings, a golden clock
    storey and a red pointed roof."""
    white, red = (250, 247, 222), (150, 30, 50)
    paved(model, fr, (112, 130, 58), lines=[
        (0.0, 0.0, 0.6 * a, 0.6 * b, 0.13, cobbled(fr))
        for a, b in CORNERS], discs=[(0.0, 0.0, 0.38, cobbled(fr))],
        swept=[trail([(0.0, 0.0), (PLOT * a, PLOT * b)], 0.12, 0.9)
               for a, b in CORNERS])
    for r0, r1, z0, z1 in ((0.3, 0.28, 0.0, 0.21), (0.235, 0.21, 0.21, 0.56),
                           (0.205, 0.19, 0.56, 0.93)):
        add_frustum(model, fr, 0, 0, r0, r1, z0, z1, white, n=20)
        add_frustum(model, fr, 0, 0, r1, r1 + 0.03, z1 - 0.04, z1, white, n=20)
        railing(model, fr, 0, 0, r1 + 0.025, z1, 0.045, red, n=20)
    f = viewer(fr)
    for r, zs, w, h, at in (
            (0.292, (0.05,), 0.045, 0.11, (-64, -48, -40, 40, 48, 64)),
            (0.225, (0.27, 0.41), 0.045, 0.1, (-80, -28, 28, 80)),
            (0.2, (0.62, 0.77), 0.045, 0.1, (-80, -28, 28, 80))):
        for a in at:
            for z in zs:
                on_wall(model, along(f, 0, 0, a), "s", r, (0.0,), w, z, z + h,
                        WINDOW, 0.006)
    on_wall(model, f, "s", 0.298, (0.0,), 0.13, 0.0, 0.17, white, 0.012)
    on_wall(model, f, "s", 0.298, (0.0,), 0.08, 0.0, 0.14, (124, 36, 32), 0.02)
    for a in (-52, 52):
        limb(model, along(f, 0, 0, a), [(0.27, 0.0, 0.21), (0.27, 0.0, 0.38)],
             0.016, white)
        add_spheroid(model, along(f, 0, 0, a), 0.27, 0.0, 0.4, 0.042, RED)
    add_frustum(model, fr, 0, 0, 0.175, 0.195, 0.93, 1.1, white, n=20)
    for k in range(20):
        a = math.tau * k / 20
        limb(model, fr, [(0.19 * math.cos(a), 0.19 * math.sin(a), z)
                         for z in (0.97, 1.09)], 0.02, shade(white, 0.8))
    clock, gold = (224, 186, 62), (206, 160, 40)
    add_post(model, fr, 0.0, 0.0, 0.14, 1.08, 1.34, clock)
    add_post(model, fr, 0.0, 0.0, 0.155, 1.08, 1.12, gold)
    add_post(model, fr, 0.0, 0.0, 0.155, 1.31, 1.34, gold)
    for side in ("s", "p"):
        c = 0.14 if side == "s" else -0.14
        on_wall(model, fr, side, c, (0.0,), 0.12, 1.16, 1.28, WHITE)
        on_wall(model, fr, side, c, (0.0,), 0.085, 1.175, 1.265,
                (110, 140, 220), 0.012)
        on_wall(model, fr, side, c, (0.0,), 0.016, 1.21, 1.26, DARK_STONE,
                0.018)
    spire(model, fr, 0, 0, 1.34, 0.13, 0.4, (186, 22, 22))
    add_spheroid(model, fr, 0, 0, 1.75, 0.03, GOLD)
    for s, p in ((-0.5, -0.05), (0.05, 0.5), (-0.1, -0.56), (0.56, 0.1)):
        poplar(model, fr, s, p, 0.42, 0.075, (22, 116, 22))


def triumph(model, fr):
    """The triumphal arch: a wide passage through its long sides, a narrow
    one through its ends, an attic on a deep cornice."""
    stone = (214, 180, 122)
    bed_square(model, fr, (96, 150, 44), swept=[
        trail([(s, k * p) for s, p in way], 0.03, 0.45, gauge=0.1)
        for k in (-1, 1) for way in (
            ((-PLOT, -0.3), (-0.4, -0.08), (0.4, 0.08), (PLOT, 0.3)),
            ((-PLOT, 0.02), (0.0, -0.04), (PLOT, 0.06)))])
    s, p, a, b = 0.28, 0.53, 0.17, 0.115       # and half the passages
    coat = blocks(fr, stone)
    turned = along(fr, 0.0, 0.0, 90)
    for q in (-1, 1):
        ends = sorted((q * a, q * p))
        for r in (-1, 1):
            add_block(model, fr, *sorted((r * b, r * s)), *ends, 0.0, 0.9,
                      stone, side_shader=coat)
        archway(model, turned, *ends, arch_curve(-b, b, 0.36, 0.48), 0.9,
                stone, shader=coat)
    archway(model, fr, -s, s, arch_curve(-a, a, 0.54, 0.73), 0.9, stone,
            shader=coat)
    dark = (142, 114, 74)       # inside the passages
    for q in (-1, 1):
        on_wall(model, fr, "s", -b, (q * (a + p) / 2,), p - a - 0.02, 0.0,
                0.38, dark, 0.002)
        on_wall(model, fr, "p", a, (q * (b + s) / 2,), s - b, 0.0, 0.56,
                dark, 0.002)
    pale, floor = shade(stone, 1.3), speckle_shader(
        shade(stone, 0.95))
    for z, d, h in ((0.86, 0.03, 0.03), (0.9, 0.07, 0.05), (1.1, 0.02, 0.05)):
        add_block(model, fr, -s - d, s + d, -p - d, p + d, z, z + h, pale,
                  top_shader=floor)
    for z in (0.54, 0.5):       # the string course stops at the passage
        for q in (-1, 1):
            add_block(model, fr, -s - 0.02, s + 0.02, *sorted((
                q * a, q * (p + 0.02))), z, z + 0.018,
                pale if z > 0.52 else shade(stone, 0.7))
    add_block(model, fr, -s, s, -p, p, 0.95, 1.1, stone, side_shader=coat)
    add_block(model, fr, -0.17, 0.17, -0.3, 0.3, 1.15, 1.18, pale,
              top_shader=speckle_shader((236, 208, 156)))
    for side, c, at, w in (("s", s, (-0.35, 0.35), 0.22), ("p", -p, (0.0,),
                                                           0.42)):
        on_wall(model, fr, side, c, at, w, 0.6, 0.84, shade(stone, 0.7))
        on_wall(model, fr, side, c, at, w - 0.03, 0.62, 0.83, stone, 0.01)
    for q in (-a - 0.035, a + 0.035):       # pilasters by the passage
        on_wall(model, fr, "s", s, (q,), 0.03, 0.0, 0.54, pale)
    for q, r, h, w in ((0.43, -0.43, 0.76, 0.13), (0.42, 0.32, 0.8, 0.15),
                       (-0.43, -0.44, 0.76, 0.13)):
        fir(model, fr, q, r, h, r=1.3 * w, colour=(84, 106, 52), foot=0.05)


def atomium(model, fr):
    """The iron crystal on its corner, leaning back so that all nine
    spheres show: tubes join them, over a round pavilion, two of the lower
    ones on legs."""
    steel, tube, dark = (184, 178, 180), (196, 186, 186), (94, 92, 92)
    bed_square(model, fr, swept=[
        trail([(-PLOT, 0.0), (PLOT, 0.0)], 0.2, 0.6),
        trail([(0.0, -PLOT), (0.0, PLOT)], 0.2, 0.6)])
    f = viewer(fr)
    brown, post = (188, 144, 116), (170, 104, 30)
    lathe(model, f, 0, 0, [(0.0, 0.31, dark), (0.15, 0.31, post),
                           (0.15, 0.335, post), (0.17, 0.335, brown),
                           (0.23, 0.12, brown)], n=24)
    for k in range(24):
        a = math.tau * k / 24
        limb(model, f, [(0.32 * math.cos(a), 0.32 * math.sin(a), z)
                        for z in (0.0, 0.15)], 0.016, post)
    # `(s, p, z, r)`, those farther from the axis of the drawing smaller.
    foot, top, mid = (0, 0, 0.22, 0.19), (0, 0, 1.97, 0.16), (0, 0, 1.05, 0.19)
    high = ((0.32, 0.0, 1.74, 0.2), (-0.22, 0.61, 1.16, 0.16),
            (-0.22, -0.61, 1.16, 0.16))
    low = ((-0.33, 0.0, 0.49, 0.16), (0.03, -0.69, 0.96, 0.2),
           (0.0, 0.69, 0.77, 0.2))
    w = 0.032
    for k, a in enumerate(high):
        rod(model, f, [top[:3], a[:3]], w, tube)
        for j, b in enumerate(low):
            if j != k:
                rod(model, f, [a[:3], b[:3]], w, tube)
    for b in low:
        rod(model, f, [foot[:3], b[:3]], w, tube)
    for a in (*high, *low, foot, top):
        rod(model, f, [mid[:3], a[:3]], w * 0.85, tube)
    for b in low[1:]:
        rod(model, f, [b[:3], (0.05, b[1] * 1.14, 0.0)], 0.055, tube)
    for s, p, z, r in (foot, top, mid, *high, *low):
        add_spheroid(model, f, s, p, z, r, steel,
                     shader=polished(f.world(s, p, z), r, steel))
    for s, p, z, r in (top, *low[1:]):
        for q in (-0.055, 0.055):
            c = math.sqrt(r * r - q * q)
            add_block(model, f, s + 0.9 * c, s + c + 0.004, p + q - 0.045,
                      p + q + 0.045, z + 0.03, z + 0.07, dark)


def french_park(model, fr):
    """Four clipped beds of flowers, those before and behind the statue the
    larger, on paths of sand under lamps."""
    sand, box = (244, 236, 206), (156, 138, 70)
    paved(model, fr, sand)
    h, rim, cut, side = 0.09, 0.09, 0.12, (132, 154, 72)
    blooms = (206, 58, 24), (216, 74, 24), (232, 214, 206), (190, 30, 30)
    for a, b in CORNERS:
        inner = 0.0 if a > 0 > b or a < 0 < b else 0.21

        def bed(d, c):
            """The outline `d` inside the hedge, the corner at the statue
            cut off by `c`."""
            lo, hi = inner + d, PLOT - d
            return [(a * q, b * r) for q, r in (
                (lo + c, lo), (hi, lo), (hi, hi), (lo, hi), (lo, lo + c))]
        c = 0.0 if inner else cut
        out, mid = bed(0.0, c), bed(rim, c * 0.6)
        # A corner that is not cut stands there twice.
        round_it = list(dict.fromkeys(out if a * b > 0 else out[::-1]))
        add_prism(model, fr, round_it, 0.0, h, box,
                  side_shader=speckle_shader(side),
                  top_shader=speckle_shader(box))
        # Under snow the green gap tells the bed from its hedge.
        for ring, z, colour, shader, material in (
                (mid, h + 0.004, (78, 100, 88), None, Swept()),
                (bed(rim + 0.035, c * 0.5), h + 0.008,
                 (34, 70, 24),
                 flowers((34, 70, 24), *blooms, share=0.6), None)):
            for corners in ((0, 1, 2, 3), (0, 3, 4)):
                add_face(model, [fr.world(*ring[k], z) for k in corners],
                         colour, outward=fr.world(0, 0, -1), shader=shader,
                         material=material)
    iron = (46, 48, 46)
    for x, y in ((-32, 14), (32, 14), (-12, 3), (12, 3), (-12, -7), (12, -7),
                 (-32, -15), (32, -15)):
        s, p = plan(x, y)
        limb(model, fr, [(s, p, 0.0), (s, p, 0.28)], 0.012, iron)
        add_post(model, fr, s, p, 0.015, 0.28, 0.34, iron)
        on_wall(model, viewer(fr, s, p), "s", 0.015, (0.0,), 0.015, 0.285,
                0.325, LAMP_YELLOW, 0.012)
    bronze = (96, 108, 130)
    lathe(model, fr, 0, 0, [
        (0.0, 0.07, STONE), (0.02, 0.07, STONE), (0.02, 0.05, (110, 104, 96)),
        (0.05, 0.03, bronze), (0.09, 0.045, bronze), (0.13, 0.04, bronze),
        (0.17, 0.05, bronze), (0.18, 0.02, bronze), (0.24, 0.0, bronze)],
        n=10)


LANDMARKS = {
    "CHURCH_02": church_02,
    "CHURCH_03": church_03,
    "CHURCH_04": church_04,
    "CHURCH_06": church_06,
    "CUR_01_128_JH": atomium,
    "french_park_1": french_park,
    "JUSTICE": justice,
    "OBSERVATORY": observatory,
    "Old_gate": old_gate,
    "OLD_HOUSE_0": old_house,
    "rmax_clock_tower": clock_tower,
    "rmax_mosque": mosque,
    "Russian_Cathedral": russian_cathedral,
    "st_benedict_church": st_benedict,
    "ST_PETER": st_peter,
    "TRIUMPH": triumph,
}
