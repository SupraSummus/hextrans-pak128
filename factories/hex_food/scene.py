"""3D models of pak128's grain mill and supermarket for the hex grid.

Each stands on the plot of its original: `s` runs towards the side the
original turned to the lower left of the screen, `p` towards the lower
right.  The grain mill is `Dims=1,3`, a column of three hexes along
`s` that is narrower than the original's plot, so the gravel is a narrower
strip and the middle of the mill stands over its edge.
The supermarket is `Dims=4,4`, its car park in front of the store.  The
rhombus of hexes is narrower than the original's square, and the store
with it: positions along `p` are
`NARROW` times those of the original, towers and cars keep their size.

    python3 -m factories.hex_food.scene
    python3 -m factories.hex_food.scene --preview sheet.png
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from tools.threed.building_kit import add_beam
from tools.threed.factory_kit import SOOT, brick_stack
from tools.threed.plot import gateway, on_wall, sashes
from tools.threed.props import (
    along, flat_block, hedge, motorcar, person, plot_ground, plot_of, poplar,
    rect, shade, shrub, turned_frame, wall_sign)
from tools.threed.render import LIT, Model
from tools.threed.sites import Site, main
from tools.threed.solids import (
    Frame, add_block, add_face, add_frustum, add_prism, add_solid,
    add_spheroid)
from tools.threed.special_colours import LAMPS
from tools.threed.textures import (
    cloud, felt, gravelled, masonry, roofing, sheeting, yard)

FACTORIES_DIR = Path(__file__).resolve().parent.parent


# --- Grain mill ---------------------------------------------------------------

MILL_DIMS = (1, 3)
MILL = turned_frame(MILL_DIMS, 90)
MILL_PLOT = (MILL, 1.86, 0.5)
SETTS = (188, 172, 146)
SLATE = (77, 77, 78)
MILL_PANES = (88, 74, 62)
MILL_SASH = (70, 60, 50)


def hood(model, fr: Frame, s, p, z):
    """A tall ventilator on a roof, its mouth cut slantwise."""
    pale = (206, 206, 206)
    add_frustum(model, fr, s, p, 0.075, 0.075, z, z + 0.14, pale, n=10)
    add_solid(model, [fr.world(a, b, z + 0.14) for a, b in
                      rect(s - 0.075, s + 0.075, p - 0.06, p + 0.06)],
              [fr.world(a, b, z + 0.29) for a, b in
               rect(s - 0.075, s + 0.06, p + 0.02, p + 0.09)], pale)
    add_face(model, [fr.world(s - 0.075, p + 0.064, z + 0.14),
                     fr.world(s + 0.075, p + 0.064, z + 0.14),
                     fr.world(s + 0.06, p + 0.094, z + 0.29),
                     fr.world(s - 0.075, p + 0.094, z + 0.29)], (52, 52, 54),
             outward=fr.world(s, p - 0.2, z + 0.2))


def forklift(model, fr: Frame, s, p):
    yellow = (255, 236, 40)
    add_block(model, fr, s - 0.1, s + 0.1, p - 0.065, p + 0.065, 0.03, 0.11,
              yellow)
    add_block(model, fr, s - 0.1, s - 0.03, p - 0.065, p + 0.065, 0.11, 0.14,
              yellow)
    for ds in (-0.065, 0.065):
        add_block(model, fr, s + ds - 0.028, s + ds + 0.028, p - 0.07,
                  p + 0.07, 0.0, 0.055, SOOT)
    for ds, dp in rect(-0.09, 0.09, -0.055, 0.055):
        add_beam(model, fr.world(s + ds, p + dp, 0.1),
                 fr.world(s + ds, p + dp, 0.21), 0.014, SOOT)
    add_block(model, fr, s - 0.1, s + 0.1, p - 0.065, p + 0.065, 0.21, 0.225,
              SOOT)
    for dp in (-0.035, 0.035):
        add_beam(model, fr.world(s + 0.11, p + dp, 0),
                 fr.world(s + 0.11, p + dp, 0.17), 0.014, SOOT)
        add_beam(model, fr.world(s + 0.11, p + dp, 0.015),
                 fr.world(s + 0.22, p + dp, 0.015), 0.014, SOOT)


def grain_mill() -> tuple[Model, tuple]:
    model = Model()
    fr = MILL
    pebbles = gravelled(MILL_PLOT, 0.02, [(0.86, 1.86, -0.42, -0.03)])
    lawn = yard(fr, (104, 122, 48), blotch=0.4, grain=0.3)

    def ground(wx, wy, sx, sy):
        rgb, keep = pebbles(wx, wy, sx, sy)
        s, p = fr.local(wx, wy)
        near = np.minimum(np.hypot(s - 1.6, (p - 0.4) * 1.3),
                          np.hypot(s + 1.62, (p - 0.4) * 1.1))
        r = 0.32 * (0.85 + 0.3 * cloud(s, p, 0.2))
        rgb[near < r] = (66, 60, 44)
        bed = near < r - 0.02
        rgb[bed] = lawn(wx, wy, sx, sy)[0][bed]
        return rgb, keep
    plot_ground(model, MILL_PLOT, MILL_DIMS, ground)

    # Three blocks of one height; the middle one stands forward.
    top = 0.84
    wall = masonry(fr, SETTS, h=0.05, w=0.075, vary=0.16, joint=0.8)
    p0, blocks = -0.39, ((0.2, 0.86, 0.43), (-0.65, 0.2, 0.61),
                         (-1.28, -0.65, 0.4))
    for s0, s1, p1 in blocks:
        add_prism(model, fr, rect(s0, s1, p0, p1), 0.0, top, SETTS,
                  side_shader=wall, top_shader=felt(fr, SLATE, patch=0.1))
    rim = [(0.86, p0)]
    for s0, s1, p1 in blocks:
        rim += [(s1, p1), (s0, p1)]
    rim.append((-1.28, p0))
    for (a, b), (c, d) in zip(rim, rim[1:] + rim[:1]):
        add_beam(model, fr.world(a, b, top + 0.012),
                 fr.world(c, d, top + 0.012), 0.028, (124, 122, 118))

    floors = (0.1, 0.41, 0.69)
    pane = dict(h=0.115, cols=1, rows=1, glass=MILL_PANES, frame=MILL_SASH)
    for k, z in enumerate(floors):
        front = ((0.15, 0.31), (-0.3, -0.15, 0.0, 0.15, 0.31),
                 (-0.3, -0.15, 0.15, 0.31))[k]
        sashes(model, fr, "s", 0.86, front, 0.095, z, **pane)
        sashes(model, fr, "s", 0.2, (0.52,), 0.095, z, **pane)
        sashes(model, fr, "back p", 0.43, (0.75, 0.58), 0.09, z, **pane)
        sashes(model, fr, "back p", 0.43, (0.385,), 0.18, z, **pane)
        middle = (-0.24, -0.395, -0.55) + ((0.08, -0.08) if k != 1 else ())
        sashes(model, fr, "back p", 0.61, middle, 0.095, z, **pane)
        sashes(model, fr, "back p", 0.4, (-0.8, -0.99, -1.18), 0.1, z, **pane)
        sashes(model, fr, "p", p0, np.linspace(-1.15, 0.72, 10), 0.095, z,
               **pane)
        sashes(model, fr, "back s", -1.28, (-0.25, -0.05, 0.15, 0.3), 0.095, z,
               **pane)
    # A few panes catch the light.
    lit = {**pane, "glass": (126, 132, 138)}
    for side, at, t, z in (("s", 0.86, -0.3, 0.69), ("s", 0.86, -0.3, 0.41),
                           ("s", 0.86, 0.31, 0.1), ("back p", 0.43, 0.58, 0.1),
                           ("back p", 0.61, -0.395, 0.69),
                           ("back p", 0.61, -0.395, 0.41),
                           ("back p", 0.4, -0.99, 0.1)):
        sashes(model, fr, side, at + 0.005, (t,), 0.095, z, **lit)
    for k in range(7):
        on_wall(model, fr, "back p", 0.61, (0.01,), 0.2, 0.33 + 0.042 * k,
                0.36 + 0.042 * k, (190, 190, 188))
    gateway(model, fr, "s", 0.86, -0.2, 0.31, 0.22, leaf=(188, 186, 140))

    hood(model, fr, -0.41, -0.05, top)
    hood(model, fr, -0.63, -0.05, top)
    add_block(model, fr, -0.32, 0.0, 0.22, 0.36, top, top + 0.09,
              (124, 132, 158), top_shader=grille(fr))
    add_frustum(model, fr, 0.675, 0.145, 0.03, 0.03, top, top + 0.25,
                (236, 234, 232), n=8)
    add_frustum(model, fr, 0.675, 0.145, 0.026, 0.026, top + 0.25, top + 0.28,
                SOOT, n=8)
    add_beam(model, fr.world(-0.78, 0.18, top), fr.world(-0.78, 0.18, 1.22),
             0.014, (240, 240, 240))
    add_spheroid(model, fr, -0.78, 0.18, 1.23, 0.013, LAMPS[3], rings=3, n=6,
                 material=LIT)

    brick_stack(model, fr, -1.42, -0.06, ((1.1, 0.082), (1.55, 0.068),
                                          (1.95, 0.055)))
    mouth = brick_stack(model, fr, -1.42, -0.35, ((1.11, 0.082), (1.56, 0.068),
                                                  (1.98, 0.055)))
    forklift(model, fr, 1.04, 0.14)
    poplar(model, fr, 1.68, 0.4, 0.62, colour=(84, 178, 44))
    poplar(model, fr, -1.54, 0.4, 0.62, colour=(84, 178, 44))
    shrub(model, fr, -1.4, 0.36, 0.09, colour=(20, 78, 32))
    return model, mouth


def grille(fr: Frame):
    """The grille of a cooler, dark slots both ways."""
    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        slot = (s / 0.04 % 1.0 < 0.5) & (p / 0.045 % 1.0 < 0.6)
        rgb = np.full((len(wx), 3), 140.0)
        rgb[slot] = (34, 36, 44)
        return rgb, np.ones(len(wx), bool)
    return shader


# --- Supermarket --------------------------------------------------------------

MARKET_DIMS = (4, 4)
MARKET_PLOT = plot_of(MARKET_DIMS, (120, 2.48, 2.165))
MARKET, _, EDGE = MARKET_PLOT
NARROW = EDGE / 2.48

CREAM = (255, 246, 236)
NAVY = (4, 38, 122)
BLUE = (60, 106, 160)
TILES = (214, 118, 78)
FELT = (94, 101, 101)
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
    first, bay = -2.28 * NARROW, 0.31 * NARROW

    def shader(wx, wy, sx, sy):
        s, p = MARKET.local(wx, wy)
        rgb, keep = tarmac(wx, wy, sx, sy)
        store = s < CAR_PARK
        rgb[store] = paving(wx, wy, sx, sy)[0][store]
        grass = (s < -TOWER) & (p > 2.36 * NARROW)
        rgb[grass] = lawn(wx, wy, sx, sy)[0][grass]
        t = (p - first) / bay
        row = (t > -0.1) & (t < 14.1)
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
    wall_sign(model, MARKET, "SUPERMARKET", (mid, s1), "p", 1, 0.355,
              dot=0.027, board=(34, 92, 150), ink=(255, 255, 255), pad=1)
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
    add_beam(model, MARKET.world(s, p, 0), MARKET.world(s, p, h), 0.05, green)
    for side, z in ((-1, 0.4), (1, 0.52)):
        a = s + side * 0.075
        add_beam(model, MARKET.world(s, p, h * z), MARKET.world(a, p, h * z),
                 0.032, green)
        add_beam(model, MARKET.world(a, p, h * z),
                 MARKET.world(a, p, h * (z + 0.3)), 0.032, shade(green, 1.1))


def parked_car(model, s, p, colour, kind="saloon", k=1.4):
    """`props.motorcar` at the size pak128 drew the cars here, `k` times."""
    own = Model()
    motorcar(own, MARKET, s, p, colour, kind=kind)
    x, y, _ = MARKET.world(s, p, 0)
    at = [(x + k * (a - x), y + k * (b - y), k * z) for a, b, z in own.verts]
    for q in own.quads:
        model.add_quad([at[i] for i in q[:4]], q[4], shader=q[7],
                       material=q[8], normals=q[9])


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
    p0, p1 = -2.21 * NARROW, 2.36 * NARROW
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
    mid, half = -0.11 * NARROW, 1.04 * NARROW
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
            cooler(model, s, p * NARROW, top)
    for p in (-1.5, -1.18, -0.25, -0.05, 1.47):
        add_block(model, MARKET, -0.62, -0.56, p * NARROW - 0.04,
                  p * NARROW + 0.04, top, top + 0.045, (214, 216, 190),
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

    bay = 0.31 * NARROW

    def stall(k):
        return -2.28 * NARROW + bay * (k + 0.5)
    for s, k, colour, kind in (
            (1.3, 3, (222, 208, 140), "estate"),
            (1.8, 5, (186, 92, 70), "saloon"),
            (1.3, 7, (176, 56, 140), "estate"),
            (1.8, 8, (30, 100, 124), "saloon"),
            (1.8, 9, (120, 180, 236), "old"),
            (1.8, 13, (160, 40, 116), "saloon")):
        parked_car(model, s, stall(k), colour, kind)
    for k in (2, 6, 9, 13):
        lamp(model, 1.56, -2.28 * NARROW + bay * (k + 0.2))
    return model


SITES = {
    "grain_mill": Site("grain_mill", MILL_DIMS, grain_mill, MILL_PLOT),
    "supermarket": Site("supermarket", MARKET_DIMS, supermarket, MARKET_PLOT),
}


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
