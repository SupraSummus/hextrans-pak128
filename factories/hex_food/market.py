"""The supermarket: its car park before the store, `s` towards the side the
original turned to the lower left of the screen, `p` towards the lower
right."""
from __future__ import annotations

import numpy as np

from tools.threed.building_kit import add_beam
from tools.threed.plot import on_wall
from tools.threed.props import (
    along, flat_block, hedge, motorcar, person, plot_ground, rect, shade, shrub,
    turned_frame, wall_sign)
from tools.threed.render import Model
from tools.threed.solids import add_block, add_face, add_frustum
from tools.threed.textures import roofing, sheeting, yard

MARKET_DIMS = (4, 4)
EDGE = 2.48
# The original's square; `Site.shrink` brings it inside the hexes.
MARKET_PLOT = (turned_frame(MARKET_DIMS, 120), EDGE, EDGE)
MARKET = MARKET_PLOT[0]

CREAM = (306, 291, 281)
NAVY = (4, 38, 122)
BLUE = (60, 106, 160)
TILES = (236, 144, 112)
FELT = (106, 114, 114)
TARMAC = (118, 110, 102)
PAVING = (168, 160, 164)
FRAME_BLUE = (24, 24, 230)
CAR_PARK = 0.31         # `s` where the paving ends
TOWER = 0.465           # a side of a corner tower
CLAD = sheeting(MARKET, CREAM, pitch=0.16, depth=0.09)


def car_park():
    """Tarmac with a double row of bays, dotted white, and paving before
    the store, a strip of grass along its side."""
    tarmac = yard(MARKET, TARMAC, blotch=0.4, grain=0.08)
    paving = yard(MARKET, PAVING, blotch=0.1, grain=0.08, setts=0.09)
    lawn = yard(MARKET, (100, 124, 44), blotch=0.3, grain=0.3)
    first, bay = -2.33, 0.31

    def shader(wx, wy, sx, sy):
        s, p = MARKET.local(wx, wy)
        rgb, keep = tarmac(wx, wy, sx, sy)
        store = s < CAR_PARK
        rgb[store] = paving(wx, wy, sx, sy)[0][store]
        grass = (s < -TOWER) & (p > 2.36)
        rgb[grass] = lawn(wx, wy, sx, sy)[0][grass]
        t = (p - first) / bay
        row = (t > -0.1) & (t < 15.1)
        side = row & (np.abs(t - np.round(t)) < 0.045) \
            & (np.abs(s - 1.56) < 0.46) & (s / 0.035 % 1.0 < 0.72)
        spine = row & (np.abs(s - 1.56) < 0.013) & (p / 0.035 % 1.0 < 0.8)
        rgb[side | spine] = (244, 244, 240)
        return rgb, keep
    return shader


def corner_tower(model, p0):
    """A clad tower on four piers under a tiled pyramid, from `p0`."""
    p1, top = p0 + TOWER, 1.03
    for a, b in rect(-TOWER, -0.13, p0, p1 - 0.13):
        add_block(model, MARKET, a, a + 0.13, b, b + 0.13, 0.0, 0.3, CREAM,
                  side_shader=CLAD)
    add_block(model, MARKET, -TOWER, 0.0, p0, p1, 0.28, top, CREAM,
              side_shader=CLAD)
    for z, h, out, colour in ((0.28, 0.12, 0.004, NAVY),
                              (0.56, 0.035, 0.012, (76, 66, 78)),
                              (0.82, 0.035, 0.012, (76, 66, 78))):
        add_block(model, MARKET, -TOWER - out, out, p0 - out, p1 + out, z,
                  z + h, colour)
    mid = (-TOWER / 2, (p0 + p1) / 2)
    ring = rect(-TOWER - 0.01, 0.01, p0 - 0.01, p1 + 0.01)
    for (a, b), (c, d) in zip(ring, ring[1:] + ring[:1]):
        face = along(MARKET, *mid, 0 if b == d else 90)
        add_face(model, [MARKET.world(a, b, top), MARKET.world(c, d, top),
                         MARKET.world(*mid, 1.19)], TILES,
                 outward=MARKET.world(*mid, 0.9), shader=roofing(face, TILES))


def arcade(model, p0, p1):
    """The covered walk between the entrance and a tower: a tiled eave
    over a fascia on piers."""
    add_face(model, [MARKET.world(s, p, z) for s, p, z in (
        (0.19, p0, 0.42), (0.19, p1, 0.42), (0.0, p1, 0.59), (0.0, p0, 0.59))],
        TILES, outward=MARKET.world(-0.2, (p0 + p1) / 2, 0),
        shader=roofing(ACROSS, TILES))
    add_block(model, MARKET, 0.13, 0.17, p0, p1, 0.31, 0.43, CREAM,
              side_shader=CLAD)
    for p in (p0 + 0.05, p1 - 0.05):
        add_block(model, MARKET, 0.05, 0.17, p - 0.06, p + 0.06, 0.0, 0.32,
                  CREAM, side_shader=CLAD)


# `s` of this one is `p` of the plot: for roofs whose eave runs along `p`.
ACROSS = along(MARKET, 0, 0, 90)


def entrance(model, mid, half):
    """The glazed front under its name, with a gable in the curves of a
    mission church."""
    s0, s1 = 0.06, 0.27
    steps = ((-1.0, 0.6), (-0.72, 0.63), (-0.58, 0.69), (-0.43, 0.85),
             (-0.24, 0.99), (-0.08, 1.06))
    profile = [(mid + half * x, z) for x, z in steps] + \
        [(mid - half * x, z) for x, z in reversed(steps)]
    add_block(model, MARKET, -0.42, s1, mid - half, mid + half, 0.0, 0.57,
              CREAM, side_shader=CLAD)
    inside = MARKET.world(0.16, mid, 0.3)
    blue = roofing(ACROSS, BLUE, vary=0.1)
    for (a, za), (b, zb) in zip(profile, profile[1:]):
        for s in (s0, s1):
            add_face(model, [MARKET.world(s, a, 0.59), MARKET.world(s, b, 0.59),
                             MARKET.world(s, b, zb), MARKET.world(s, a, za)],
                     CREAM, outward=inside, shader=CLAD)
        add_face(model, [MARKET.world(s1, a, za), MARKET.world(s1, b, zb),
                         MARKET.world(s0, b, zb), MARKET.world(s0, a, za)],
                 BLUE, outward=inside, shader=blue)
    on_wall(model, MARKET, "s", s1, (mid,), 0.1, 0.75, 0.91, (62, 56, 62))
    on_wall(model, MARKET, "s", s1, (mid,), 2 * half, 0.32, 0.58, (34, 92, 150))
    for k, letter in enumerate("SUPERMARKET"):      # set wide apart
        wall_sign(model, MARKET, letter, (mid + 0.176 * (k - 5), s1), "p", 1,
                  0.385, dot=0.032, board=None, ink=(284, 284, 284), pad=0,
                  bold=True, tall=0.62)
    on_wall(model, MARKET, "s", s1, (mid,), 2 * half - 0.12, 0.0, 0.31,
            (128, 116, 104))
    for q in np.linspace(-half + 0.07, half - 0.07, 11):
        on_wall(model, MARKET, "s", s1, (mid + q,), 0.018, 0.0, 0.31,
                FRAME_BLUE, 0.012)
    for z in (0.22, 0.29):
        on_wall(model, MARKET, "s", s1, (mid,), 2 * half - 0.12, z, z + 0.015,
                FRAME_BLUE, 0.012)
    hedge(model, MARKET, s1 + 0.05, s1 + 0.13, mid - half - 0.05,
          mid + half + 0.05, 0.08, colour=(56, 150, 40))


def cooler(model, s, p, z):
    """A roof unit on two feet, four fans in its top."""
    grey = (196, 196, 194)
    for ds in (-0.075, 0.075):
        add_block(model, MARKET, s + ds - 0.03, s + ds + 0.03, p - 0.11,
                  p + 0.11, z, z + 0.07, grey)
    add_block(model, MARKET, s - 0.105, s + 0.105, p - 0.11, p + 0.11, z + 0.06,
              z + 0.13, grey)
    for ds, dp in rect(-0.05, 0.05, -0.055, 0.055):
        add_frustum(model, MARKET, s + ds, p + dp, 0.03, 0.03, z + 0.13,
                    z + 0.133, (84, 84, 86), n=8)


def cactus(model, s, p, h):
    green = (112, 146, 62)
    add_beam(model, MARKET.world(s, p, 0), MARKET.world(s, p, h), 0.036, green)
    for side, z in ((-1, 0.4), (1, 0.52)):
        a = s + side * 0.075
        add_beam(model, MARKET.world(s, p, h * z), MARKET.world(a, p, h * z),
                 0.024, green)
        add_beam(model, MARKET.world(a, p, h * z),
                 MARKET.world(a, p, h * (z + 0.3)), 0.026, shade(green, 1.1))


def lamp(model, s, p, h=0.55):
    """A mast with a light over each row."""
    dark = (56, 58, 66)
    add_block(model, MARKET, s - 0.03, s + 0.03, p - 0.03, p + 0.03, 0.0, 0.04,
              (190, 188, 184))
    add_beam(model, MARKET.world(s, p, 0), MARKET.world(s, p, h), 0.018, dark)
    add_block(model, MARKET, s - 0.15, s + 0.15, p - 0.02, p + 0.02, h,
              h + 0.02, (92, 108, 160), side_color=dark)


def supermarket() -> Model:
    model = Model()
    plot_ground(model, MARKET_PLOT, MARKET_DIMS, car_park())
    back, front, top = -2.44, -0.42, 0.63
    p0, p1 = -2.21, 2.36
    flat_block(model, MARKET, back, front, p0, p1, top, CLAD, roof=FELT,
               parapet=0.055, trim=BLUE, wall_colour=CREAM)
    t = 0.04
    for run in ((back + 0.028, back + t, p0 + t, p1 - t),
                (back + t, front - t, p0 + 0.028, p0 + t)):
        add_block(model, MARKET, *run, top, top + 0.05, CREAM)
    for side, wall in (("p", p0), ("back p", p1)):
        on_wall(model, MARKET, side, wall, ((back + front) / 2,), front - back,
                0.27, 0.39, NAVY)
    on_wall(model, MARKET, "back s", back, ((p0 + p1) / 2,), p1 - p0, 0.27,
            0.39, NAVY)
    mid, half = -0.11, 1.04
    entrance(model, mid, half)
    # One blue roof runs behind the eaves and the gable to the parapet.
    a, b = -EDGE + TOWER, EDGE - TOWER
    add_face(model, [MARKET.world(s, p, z) for s, p, z in (
        (0.06, a, 0.6), (0.06, b, 0.6), (front, b, 0.69), (front, a, 0.69))],
        BLUE, outward=MARKET.world(-0.2, 0, 0), shader=roofing(ACROSS, BLUE,
                                                               vary=0.1))
    arcade(model, -EDGE + TOWER, mid - half)
    arcade(model, mid + half, EDGE - TOWER)
    for p in (-EDGE, EDGE - TOWER):
        corner_tower(model, p)

    for p in (-1.47, 0.0, 1.32):
        for s in (-1.78, -1.42):
            cooler(model, s, p, top)
    for p in (-1.5, -1.18, -0.25, -0.05, 1.47):
        add_block(model, MARKET, -0.64, -0.55, p - 0.05,
                  p + 0.05, top, top + 0.06, (240, 242, 214),
                  side_color=(120, 124, 110))
    for s in (-1.95, -2.1):
        add_beam(model, MARKET.world(s, 1.95, top), MARKET.world(s, 1.95, 0.78),
                 0.022, (196, 200, 216))

    # Before the store: a drinks machine, the trolleys, people.
    q = mid + half
    add_block(model, MARKET, 0.0, 0.09, q + 0.1, q + 0.17, 0.0, 0.16,
              (240, 24, 20))
    for ds in (-0.1, 0.1):
        for z in (0.03, 0.11):
            add_beam(model, MARKET.world(ds - 0.1, q + 0.28, z),
                     MARKET.world(ds - 0.1, q + 0.6, z), 0.016, FRAME_BLUE)
    for s, p, k in ((0.24, q + 0.24, 3), (0.22, EDGE - 0.35, 4),
                    (0.2, -EDGE + 0.72, 1), (0.13, -EDGE + 0.74, 5)):
        person(model, MARKET, s, p, k=k)
    for s, h in ((-0.68, 0.36), (-1.42, 0.36), (-2.2, 0.36)):
        cactus(model, s, p1 + 0.055, h)
    for s in (-0.85, -0.98, -1.12, -1.65, -1.8, -1.97):
        shrub(model, MARKET, s, p1 + 0.05, 0.04, colour=(104, 144, 70))

    for s, p, colour, kind in (
            (1.3, -1.06, (240, 226, 158), "estate"),
            (1.78, -0.3, (190, 96, 76), "saloon"),
            (1.29, 0.0, (190, 64, 154), "estate"),
            (1.79, 0.34, (36, 100, 126), "saloon"),
            (1.78, 0.78, (120, 190, 256), "old"),
            (1.72, 2.13, (176, 48, 130), "saloon")):
        motorcar(model, MARKET, s, p, colour, kind=kind)
    for p in (-1.6, -0.53, 0.55, 1.98):
        lamp(model, 1.59, p)
    return model
