"""The two country stations: the Victorian one on its platform and
Cunnersdorf with its goods shed.

`s` runs towards the platform, the lower left of the original's screen,
and `p` along it towards the lower right.  Two hexes are only half as
deep where they meet, 1.0 against the 1.24 of pak128's tile, so no
square plot fits: the ground goes to the edges of the hexes, and what
would stand in the notch moves along the platform.  With `square` it all
stays where pak128 has it.
"""
from __future__ import annotations

import math

import numpy as np

from tools.threed.building import SQRT3, footprint
from tools.threed.plot import (
    arches, gateway, lathe, limb, on_wall, sashes)
from tools.threed.props import (
    along, pitched, rect, ring_solid, shade, turned_frame, wheels)
from tools.threed.render import Model
from tools.threed.solids import (
    add_block, add_face, add_prism, add_roof, add_solid)
from tools.threed.special_colours import LAMP_YELLOW
from tools.threed.textures import masonry, roofing, sheeting, yard

from .slab import TILE, slab

PAIR = (2, 1)
PLOT = TILE / 2, TILE      # half of the original's


# --- Victorian station --------------------------------------------------------

DECK = 0.09
OCHRE = (240, 182, 116)
EAVES = (84, 44, 28)
CLAY = (178, 108, 72)
SPIRE = (166, 92, 56)
IRON = (34, 96, 92)
LEADED = dict(glass=(116, 116, 116), frame=(206, 206, 208))


def tiles(fr, colour):
    """Pantiles, no two alike."""
    return roofing(fr, colour, course=0.03, tab=0.02, vary=0.4)


def lamp(model, fr, s, p, z=DECK, h=0.24, *, cap=(16, 110, 148),
         post=(20, 48, 58)):
    limb(model, fr, [(s, p, z), (s, p, z + h - 0.05)], 0.018, post)
    lathe(model, fr, s, p, [
        (z + h - 0.075, 0.024, (232, 232, 232)), (z + h - 0.05, 0.034, cap),
        (z + h - 0.05, 0.047, cap), (z + h - 0.036, 0.05, cap),
        (z + h - 0.036, 0.036, LAMP_YELLOW), (z + h - 0.01, 0.034, cap),
        (z + h + 0.004, 0.012, cap)], n=8)


def seat(model, fr, s, p, z, colour, *, half=0.085):
    """A bench as long as pak128's, its back to the building."""
    for q in (p - half * 0.8, p + half * 0.8):
        add_block(model, fr, s - 0.03, s + 0.04, q - 0.012, q + 0.012, z,
                  z + 0.04, (44, 40, 40))
    add_block(model, fr, s - 0.025, s + 0.045, p - half, p + half, z + 0.04,
              z + 0.055, colour)
    for a, b in ((0.065, 0.085), (0.095, 0.115)):
        add_block(model, fr, s - 0.045, s - 0.03, p - half, p + half, z + a,
                  z + b, colour)


def archway(model, fr, half, z0, z1, *, pier, spring, crown, colour, coat,
            t=0.05):
    """The wall at `s = half` of a square tower, open under an arch."""
    n = 10
    ts = [-half, *(-(half - pier) + 2 * (half - pier) * k / n
                   for k in range(n + 1)), half]

    def low(q):
        r = q / (half - pier)
        return spring + (crown - spring) * math.sqrt(max(0.0, 1 - r * r))
    for a, b in zip(ts, ts[1:]):
        solid = abs(a + b) > 2 * (half - pier)
        za, zb = (z0, z0) if solid else (low(a), low(b))
        plan = ((half - t, a, za), (half, a, za), (half, b, zb),
                (half - t, b, zb))
        add_solid(model, [fr.world(*q) for q in plan],
                  [fr.world(s, p, z1) for s, p, _ in plan], colour,
                  side_shader=coat)


def goods_shed(model, fr, p0, p1, door_at):
    """The low boarded annexe at either end of the hall."""
    boards = sheeting(fr, OCHRE, pitch=0.1, depth=0.24)
    s0, s1, top = -0.37, 0.25, 0.26
    pitched(model, fr, s0, s1, p0, p1, top, top + 0.11, boards, CLAY, z0=DECK,
            wall_colour=OCHRE, over=0.035, tiles=tiles)
    gateway(model, fr, "s", s1, door_at, 0.075, 0.24,
            leaf=(62, 46, 36), frame=(120, 84, 52))
    on_wall(model, fr, "s", s1, [door_at + 0.075], 0.022, 0.21, 0.235,
            (240, 240, 236))
    gateway(model, fr, "back s", s0, door_at, 0.13, 0.24, leaf=(104, 66, 42),
            frame=EAVES)
    for side, wall in (("p", p0), ("back p", p1)):
        on_wall(model, fr, side, wall, (-0.24, 0.02), 0.07, 0.22, 0.245,
                LEADED["glass"])


def victorian(square=False):
    model = Model()
    platform = turned_frame(PAIR, 120)
    slab(model, platform, footprint(PAIR), DECK, (188, 186, 178), yard(
        platform, (164, 158, 164), setts=0.075, grain=0.06, blotch=0.1),
        plot=PLOT if square else None)
    fr = along(platform, 0.0, 0.0 if square else -0.25)
    coat = masonry(fr, OCHRE, h=0.055, w=0.05, vary=0.24, joint=0.96)
    kw = dict(z0=DECK, wall_colour=OCHRE, tiles=tiles)

    # The hall, its ridge along the platform, and the wing across it.
    s0, s1, p0, p1, eave, ridge = -0.44, 0.25, -0.86, 0.74, 0.49, 0.86
    side = along(fr, 0, 0, 90)      # its `s` is our `p`, its `p` our `-s`
    pitched(model, side, p0, p1, -s1, -s0, eave, ridge, coat, CLAY, over=0.04,
            **kw)
    back = -0.56 if square else -0.49
    w0, w1 = -0.225, 0.165
    pitched(model, fr, back, -0.05, w0, w1, eave, ridge, coat, CLAY,
            over=0.035, **kw)
    add_block(model, fr, s1, s1 + 0.012, p0, p1, 0.44, 0.47, EAVES)
    sashes(model, fr, "s", s1, (-0.62, 0.21, 0.51), 0.09, 0.15, 0.18, rows=4,
           **LEADED)
    sashes(model, fr, "s", s1, (-0.62, 0.21, 0.51), 0.09, 0.36, 0.07, rows=2,
           **LEADED)
    gateway(model, fr, "s", s1, -0.46, 0.09, 0.3, leaf=(126, 124, 96),
            frame=(150, 108, 66))
    arches(model, fr, "s", s1, (-0.075,), 0.15, 0.32, (62, 62, 44), EAVES)
    for wall, face in ((p1, "back p"), (p0, "p")):
        sashes(model, fr, face, wall, (0.04, -0.23), 0.08, 0.34, 0.2, rows=5,
               **LEADED)
        on_wall(model, fr, face, wall, (0.04, -0.23), 0.05, 0.54, 0.565,
                LEADED["frame"])
        sashes(model, fr, face, wall, (0.12, -0.33), 0.08, 0.13, 0.2, rows=5,
               **LEADED)
    # Nobody drew the street side.
    street = (-0.7, -0.5, -0.33, 0.27, 0.45, 0.63)
    sashes(model, fr, "back s", s0, street, 0.09, 0.15, 0.2, rows=4, **LEADED)
    gateway(model, fr, "back s", back, -0.03, 0.15, 0.32, leaf=(92, 58, 36),
            frame=EAVES, leaves=2)
    sashes(model, fr, "back s", back, (-0.1, 0.04), 0.08, 0.4, 0.18, rows=4,
           **LEADED)
    # The stone cowl on the ridge.
    stone = (170, 172, 140)
    add_block(model, fr, -0.14, -0.05, 0.12, 0.21, 0.8, 0.9, stone)
    add_block(model, fr, -0.15, -0.04, 0.11, 0.22, 0.9, 0.93, stone)
    on_wall(model, fr, "back p", 0.21, (-0.095,), 0.05, 0.86, 0.9,
            (40, 44, 32))

    goods_shed(model, fr, 0.91, 1.2, 1.0)
    goods_shed(model, fr, -1.195, -0.905, -1.05)

    # The clock tower on its four legs, over the platform.
    half, front = 0.18, 0.61 if square else 0.575
    t = along(fr, front - half, -0.076)
    band, wall = 0.51, 0.87
    for k in range(4):
        g = along(t, 0, 0, 90 * k)
        archway(model, g, half, DECK, band, pier=0.07, spring=0.24,
                crown=0.39, colour=OCHRE, coat=coat)
    q = half + 0.012
    add_block(model, t, -q, q, -q, q, band, band + 0.02, EAVES)
    add_block(model, t, -half, half, -half, half, band + 0.02, wall, OCHRE,
              side_shader=coat)
    for k in range(4):
        g = along(t, 0, 0, 90 * k)
        if k % 2:
            on_wall(model, g, "s", half, (-0.075, 0.0, 0.075), 0.045, 0.59,
                    0.8, LEADED["glass"])
            for z in np.arange(0.605, 0.8, 0.03):
                on_wall(model, g, "s", half, [0.0], 0.24, z, z + 0.012,
                        shade(OCHRE, 0.8), 0.009)
        else:
            on_wall(model, g, "s", half, (-0.06, 0.0, 0.06), 0.03, 0.57, 0.81,
                    LEADED["frame"])
            for z in (0.63, 0.69, 0.75):
                on_wall(model, g, "s", half, [0.0], 0.15, z, z + 0.012,
                        shade(OCHRE, 0.8), 0.009)
    clock = 0.45
    on_wall(model, t, "s", half, [0.0], 0.13, clock - 0.055, clock + 0.055,
            (226, 240, 240), 0.012)
    for a, b in ((0.0, 0.045), (0.032, 0.012)):
        limb(model, t, [(half + 0.02, 0.0, clock), (half + 0.02, a, clock + b)],
             0.012, (52, 70, 74))
    rings = ((0.195, wall), (0.16, 1.0), (0.13, 1.13), (0.105, 1.26))
    for (r0, z0), (r1, z1) in zip(rings, rings[1:]):
        ring_solid(model, t, rect(-r0, r0, -r0, r0), z0,
                   rect(-r1, r1, -r1, r1), z1, SPIRE,
                   side_shader=sheeting(fr, SPIRE, pitch=0.022, depth=0.2))
    # Its cresting: a post on each corner, lattice between.
    r, z = 0.1, 1.26
    for k in range(4):
        g = along(t, 0, 0, 90 * k)
        limb(model, g, [(r, r, z), (r, r, z + 0.19)], 0.02, IRON)
        for a in (0.05, 0.12):
            limb(model, g, [(r, -r, z + a), (r, r, z + a)], 0.013, IRON)
        for a in (-r, -r / 3, r / 3):
            b = a + 2 * r / 3
            limb(model, g, [(r, a, z + 0.05), (r, b, z + 0.12)], 0.01, IRON)
            limb(model, g, [(r, b, z + 0.05), (r, a, z + 0.12)], 0.01, IRON)

    for p in (-0.94, -0.46, 0.31, 0.91) if square else (
            -1.35, -0.86, 0.35, 1.35):
        lamp(model, platform, 0.52 if abs(p) > 0.3 else 0.46, p)
    lamp(model, platform, -0.42, 1.1 if square else 1.25)
    for p in (-0.7, 0.57) if square else (-1.1, 0.0, 0.7):
        seat(model, platform, 0.46 if abs(p) > 0.3 else 0.4, p, DECK,
             (156, 96, 72))
    return model


# --- Cunnersdorf --------------------------------------------------------------

STONE = (196, 190, 170)
SLATE = (166, 160, 164)
FASCIA = (120, 60, 24)
GREEN = (14, 92, 48)
SASH = dict(glass=(186, 196, 186), frame=(150, 74, 26))
POST = (134, 130, 112)


def slates(fr, colour):
    return roofing(fr, colour, course=0.045, tab=0.3, vary=0.1)


def trailer(model, fr, s, p, length, colour, *, cab):
    """A box trailer along `p` on red bogies, its engine towards `-p`."""
    f = along(fr, s, p, -90)        # drives towards `-p`
    half, w = length / 2, 0.095
    wheels(model, f, (-half + 0.05, -half + 0.13, half - 0.05), w * 0.9, 0.03)
    add_block(model, f, -half, half, -w, w, 0.035, 0.075, (206, 20, 6))
    ring_solid(model, f, rect(-half, half, -w, w), 0.075,
               rect(-half, half, -w, w), 0.19, colour)
    ring_solid(model, f, rect(-half, half, -w, w), 0.19,
               rect(-half, half, -w * 0.5, w * 0.5), 0.215, colour)
    c = along(f, half + 0.09, 0)
    wheels(model, c, (0.0,), w * 0.85, 0.032)
    add_block(model, c, -0.06, 0.06, -w * 0.9, w * 0.9, 0.035, 0.15, cab)
    add_block(model, c, 0.03, 0.062, -w * 0.8, w * 0.8, 0.09, 0.14,
              (92, 110, 130))


def cunnersdorf(square=False):
    model = Model()
    fr = turned_frame(PAIR, 120)
    slab(model, fr, footprint(PAIR), 0.0, (160, 155, 153), yard(
        fr, (160, 155, 153), setts=0.12, blotch=0.16, grain=0.12),
        plot=PLOT if square else None)
    # What stands on a tile of the original keeps its place on the hex.
    apart = 0.0 if square else SQRT3 / 2 - TILE / 2
    a, b = along(fr, 0, -apart), along(fr, 0, apart)

    # The station house.
    s0, s1, p0, p1 = -0.36, 0.13, -1.22, -0.48
    side = along(a, 0, 0, 90)
    walls = masonry(a, STONE, h=0.06, w=0.1, vary=0.14, joint=0.93)
    pitched(model, side, p0, p1, -s1, -s0, 0.33, 0.535, walls, SLATE,
            wall_colour=STONE, over=0.075, tiles=slates)
    add_block(model, a, s0 - 0.025, s1 + 0.035, p0 - 0.02, p1 + 0.02, 0.0,
              0.035, (130, 130, 124))
    for q in (p0 - 0.077, p1 + 0.077):      # the barge boards
        limb(model, a, [(s1 + 0.075, q, 0.275), (-0.115, q, 0.54),
                        (s0 - 0.075, q, 0.275)], 0.022, FASCIA)
    sashes(model, a, "s", s1, (-1.11, -0.88, -0.64), 0.085, 0.07, 0.18,
           **SASH)
    sashes(model, a, "back s", s0, (-1.08, -0.62), 0.085, 0.07, 0.18, **SASH)
    gateway(model, a, "back s", s0, -0.85, 0.12, 0.25, leaf=GREEN,
            frame=(150, 74, 26))
    for face, q in (("back p", p1), ("p", p0)):
        for z in (0.275, 0.3):
            on_wall(model, a, face, q, [(s0 + s1) / 2], s1 - s0, z, z + 0.012,
                    (200, 196, 176))
        on_wall(model, a, face, q, [(s0 + s1) / 2], s1 - s0, 0.287, 0.3,
                (56, 54, 46))
        on_wall(model, a, face, q, [-0.12], 0.06, 0.36, 0.42, (214, 210, 196))
    gateway(model, a, "back p", p1, -0.015, 0.125, 0.235, leaf=GREEN,
            frame=(10, 56, 32))
    gateway(model, a, "back p", p1, -0.17, 0.125, 0.235, leaf=GREEN,
            frame=(10, 56, 32))
    for s in (0.085, -0.29):
        on_wall(model, a, "back p", p1, [s], 0.035, 0.17, 0.23,
                (170, 172, 162), 0.02)
    sashes(model, a, "p", p0, (0.0, -0.23), 0.085, 0.07, 0.18, **SASH)
    # The dormer over the platform, two chimneys on the ridge.
    d = along(a, 0.155, -0.85)
    pitched(model, d, -0.22, 0.0, -0.055, 0.055, 0.43, 0.48, walls, SLATE,
            z0=0.26, wall_colour=STONE, over=0.022, thick=0.012, tiles=slates)
    sashes(model, d, "s", 0.0, [0.0], 0.07, 0.35, 0.075, rows=1, **SASH)
    for p in (-1.05, -0.73):
        add_block(model, a, -0.19, -0.13, p - 0.035, p + 0.035, 0.45, 0.58,
                  (244, 214, 224))
        add_block(model, a, -0.195, -0.125, p - 0.04, p + 0.04, 0.58, 0.592,
                  (120, 84, 62))

    # The goods shed: a low roof far over its loading platform.
    deck, q0, q1 = 0.07, 0.0, 1.24
    add_prism(model, b, [(-0.14, q0), (0.62, q0), (0.62, q1), (-0.14, q1)],
              0.0, deck, (92, 90, 92), top_shader=yard(
                  b, (122, 120, 118), setts=0.09, blotch=0.3, grain=0.2))
    add_block(model, b, 0.44, 0.625, q1 - 0.2, q1 + 0.006, deck, deck + 0.004,
              (150, 146, 144))
    t0, t1, u0, u1 = -0.12, 0.44, 0.05, 1.02
    mid, ridge, top, eave = 0.17, 0.4, 0.32, 0.27
    goods = masonry(b, STONE, h=0.06, w=0.1, vary=0.14, joint=0.93)
    add_block(model, b, t0, t1, u0, u1, deck, top, STONE, side_shader=goods)
    for u in (u0, u1):
        add_face(model, [b.world(t0, u, top), b.world(t1, u, top),
                         b.world(mid, u, ridge)], STONE,
                 outward=b.world(0.15, 0.5, 0.2), shader=goods)
    f = along(b, 0, 0, 90)
    over = (u0 - 0.03, u1 + 0.08)
    for q, z in ((-0.61, eave), (0.17, 0.32)):
        add_roof(model, f, *over, q, -mid, z, ridge, 0.018, SLATE,
                 shader=slates(along(f, 0, -mid), SLATE))
    for p in (0.07, 0.55, 1.06):
        add_block(model, b, 0.565, 0.595, p - 0.015, p + 0.015, deck, eave,
                  POST)
    add_block(model, b, 0.4, 0.43, 1.06, 1.09, deck, 0.32, POST)
    gateway(model, b, "s", t1, 0.27, 0.23, 0.285, leaf=GREEN,
            frame=(10, 56, 32))
    gateway(model, b, "s", t1, 0.84, 0.19, 0.285, leaf=GREEN,
            frame=(10, 56, 32))
    sashes(model, b, "s", t1, (0.48, 0.63), 0.08, 0.13, 0.15, **SASH)
    for face, u in (("back p", u1), ("p", u0)):
        sashes(model, b, face, u, (0.26, -0.045), 0.085, 0.12, 0.15, **SASH)
        gateway(model, b, face, u, 0.09, 0.12, 0.285, leaf=GREEN,
                frame=(10, 56, 32))
        for z in (0.295, 0.32):
            on_wall(model, b, face, u, [(t0 + t1) / 2], t1 - t0, z, z + 0.01,
                    (206, 202, 182))
    for p in (0.25, 0.8):
        gateway(model, b, "back s", t0, p, 0.22, 0.28, leaf=GREEN,
                frame=(10, 56, 32))

    # Lorries behind it.
    near = -0.51 if square else -0.42
    trailer(model, b, near, 0.085 if square else 0.24, 0.465, (255, 206, 100),
            cab=(150, 80, 160))
    trailer(model, b, near + 0.01, 0.8, 0.42, (236, 228, 190),
            cab=(188, 40, 30))
    # A low barrier between the two, and what stands on the platform.
    for s in (-0.12, 0.18):
        limb(model, a, [(s, -0.34, 0.0), (s, -0.34, 0.09)], 0.018,
             (150, 60, 24))
    for k in range(6):
        limb(model, a, [(-0.12 + 0.05 * k, -0.34, 0.075),
                        (-0.07 + 0.05 * k, -0.34, 0.075)], 0.022,
             (70, 66, 60) if k % 2 else (226, 222, 214))
    for s, p in ((0.4, -0.98), (0.4, -0.55)):
        seat(model, a, s, p, 0.0, (206, 126, 66))
    lamps = dict(z=0.0, h=0.27, cap=(40, 38, 36), post=(52, 54, 56))
    lamp(model, a, 0.44, -0.28, **lamps)
    lamp(model, a, -0.43, -0.43, **lamps)
    limb(model, a, [(0.42, -0.74, 0.0), (0.42, -0.74, 0.22)], 0.018,
         (120, 56, 24))
    f = along(a, 0.42, -0.74)
    add_block(model, f, -0.008, 0.008, -0.055, 0.055, 0.21, 0.32,
              (150, 168, 184))
    for z in (0.235, 0.265, 0.295):
        on_wall(model, f, "s", 0.008, (-0.028, 0.028), 0.03, z - 0.008,
                z + 0.008, (224, 236, 240), 0.004)
    for s in (0.28, 0.44):
        limb(model, a, [(s, -1.22, 0.0), (s, -1.22, 0.14)], 0.016,
             (30, 80, 84))
    add_block(model, a, 0.25, 0.47, -1.228, -1.212, 0.12, 0.2, (240, 218, 226))
    return model
