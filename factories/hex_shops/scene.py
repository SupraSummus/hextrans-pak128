"""3D models of pak128's shopping mall, car dealer, furniture store,
builders' yard, filling stations, fried chicken restaurant and waste
yard for the hex grid.

The `Dims=1,2` ones pave their whole footprint, two hexes in a column
(`COLUMN`): half as wide again as the rectangle that fits in it.

    python3 -m factories.hex_shops.scene
    python3 -m factories.hex_shops.scene --preview sheet.png
"""
from __future__ import annotations

import math
import random
from pathlib import Path

from tools.threed.building_kit import add_beam, ground, plot_corners, wall_quad
from tools.threed.props import (
    CAR_PAINT, along, cross_lines, digger, dock_door, fir, flat_block,
    forklift, hedge, lantern, leafy, lying_tank, motorcar, pallet, parked,
    person, pitched, plot_of, rect, ring_solid, roof_units, shade, shrub,
    street_lamp, terrain, truck, turned_frame, vaulted, wall_sign)
from tools.threed.render import GLASS as GLAZED
from tools.threed.render import Model
from tools.threed.sights import parasol, stall
from tools.threed.sites import Site, main
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_solid, add_spheroid)
from tools.threed.textures import (
    curtain, felt, masonry, render_coat, roofing, seams, sheeting, windows,
    yard)

FACTORIES_DIR = Path(__file__).resolve().parent.parent

GLASS = (70, 100, 140)
WHITE = (234, 232, 226)
LINE = (224, 222, 210)
YELLOW = (226, 186, 50)
ASPHALT = (82, 82, 86)
COBBLE = (160, 156, 146)
GRASS = (92, 128, 58)
KERB = (186, 182, 172)


def glazing(model, fr, a, b, z0, z1, inward, glass=GLASS, bar=(206, 206, 200),
            *, off=0.008, t=0.14, z=0.16):
    """A glazed front on the wall from plan point `a` to `b`."""
    ns, np_ = -inward[0] * off, -inward[1] * off
    pts = [(a[0] + ns, a[1] + np_), (b[0] + ns, b[1] + np_)]
    add_face(model, [fr.world(*pts[0], z0), fr.world(*pts[1], z0),
                     fr.world(*pts[1], z1), fr.world(*pts[0], z1)], glass,
             outward=fr.world(a[0] + inward[0], a[1] + inward[1], z0),
             shader=curtain(fr, glass, bar, t=t, z=z, z0=z0), material=GLAZED)


def planter(model, fr, s0, s1, p0, p1, h=0.03):
    """A kerbed bed of grass."""
    add_block(model, fr, s0, s1, p0, p1, 0.0, h, KERB,
              top_shader=yard(fr, GRASS))


# --- Shopping mall ------------------------------------------------------------

MALL_DIMS = (4, 4)
MALL = plot_of(MALL_DIMS)
OCHRE = (222, 196, 132)
SLATE_BLUE = (104, 130, 164)


def turret(model, fr, s, p, r, z0, h, colour=SLATE_BLUE):
    """A round turret under a witch's hat."""
    add_frustum(model, fr, s, p, r, r, z0, z0 + 0.14, OCHRE, n=12)
    add_frustum(model, fr, s, p, r * 1.25, 0.0, z0 + 0.14, z0 + 0.14 + h,
                colour, n=12)
    add_frustum(model, fr, s, p, 0.008, 0.0, z0 + 0.1 + h, z0 + 0.22 + h,
                YELLOW, n=5)


def shopping_mall():
    model = Model()
    fr, hs, hp = MALL
    lines = cross_lines(1.5, -2.0, 9, 0.22, 0.17) + cross_lines(
        2.35, -2.0, 9, 0.22, 0.17)
    ground(model, yard(fr, COBBLE, setts=0.08, lines=lines, zones=(
        (1.2, 2.68, -2.1, 0.1, ASPHALT),
        (-hs, -2.05, -hp, hp, GRASS), (-hs, -0.6, -hp, -1.8, GRASS),
        (-hs, 0.2, 1.85, hp, GRASS))), MALL_DIMS, plot_corners(fr, hs, hp))
    wall = windows(fr, render_coat(fr, OCHRE), GLASS, (120, 84, 56), t=0.2,
                   z=0.3, z0=0.02, w=0.5, h=0.5, sill=0.3)
    side = along(fr, 0, 0, 90)          # its `s` is `p`, its `p` is `-s`
    # Four wings round a court.
    eave, ridge = 0.6, 0.92
    s0, s1, p0, p1, w = -1.85, 0.75, -1.6, 1.4, 0.72
    for a in ((side, p0, p1, -s0 - w, -s0), (side, p0, p1, -s1, -s1 + w),
              (fr, s0, s1, p0, p0 + w), (fr, s0, s1, p1 - w, p1)):
        f, a0, a1, b0, b1 = a
        pitched(model, f, a0, a1, b0, b1, eave, ridge, wall, SLATE_BLUE,
                wall_colour=OCHRE, hip=w / 2, tiles=roofing)
    # Dormer gables over the fronts.
    for k in range(4):
        p = -1.05 + 0.62 * k
        pitched(model, fr, s1 - 0.3, s1 + 0.05, p - 0.13, p + 0.13, 0.7, 0.86,
                wall, SLATE_BLUE, z0=0.0, wall_colour=OCHRE, over=0.02)
    for k in range(3):
        s = -1.2 + 0.62 * k
        pitched(model, side, p0 - 0.05, p0 + 0.3, -s - 0.13, -s + 0.13, 0.7,
                0.86, wall, SLATE_BLUE, z0=0.0, wall_colour=OCHRE, over=0.02)
    # Turrets at the court's corners and the entrance.
    for s, p in ((s0 + w, p0 + w), (s0 + w, p1 - w), (s1 - w, p0 + w),
                 (s1 - w, p1 - w)):
        turret(model, fr, s, p, 0.14, 0.62, 0.42)
    turret(model, fr, -0.55, p0 + 0.36, 0.17, 0.82, 0.55)
    turret(model, fr, s0 + 0.36, -0.1, 0.17, 0.82, 0.55)
    for s, p in ((-1.5, -1.0), (-1.5, 0.9), (0.4, 1.0), (0.1, -1.24)):
        add_block(model, fr, s - 0.045, s + 0.045, p - 0.07, p + 0.07, 0.7,
                  1.06, (150, 96, 72), side_shader=masonry(fr, (150, 96, 72)))
    leafy(model, fr, -0.55, -0.1, 0.8)
    # Shop fronts: glass, awnings, the entrance signs.
    for k in range(4):
        p = -1.36 + 0.72 * k
        glazing(model, fr, (s1, p), (s1, p + 0.5), 0.03, 0.26, (-1, 0),
                bar=(120, 84, 56))
        c = ((196, 50, 44), (60, 120, 80), (206, 160, 50), (60, 90, 160))[k]
        ring_solid(model, fr, rect(s1, s1 + 0.16, p - 0.02, p + 0.52), 0.25,
                   rect(s1, s1 + 0.01, p - 0.02, p + 0.52), 0.33, c)
    wall_sign(model, fr, "MALL", (-0.75, s1 + 0.05), "p", 1, 0.36, dot=0.026,
              board=(170, 40, 34), ink=(246, 214, 90))
    wall_sign(model, fr, "MALL", (0.1, p0 - 0.05), "s", -1, 0.36, dot=0.026,
              board=(170, 40, 34), ink=(246, 214, 90))
    # The market in front of the right wing: stalls, a carousel, tables.
    bright = (((206, 50, 44), WHITE), ((60, 110, 180), WHITE),
              ((226, 180, 60), WHITE), ((80, 150, 90), WHITE))
    for k in range(4):
        stall(model, fr, 1.45 + 0.3 * k, 0.45, bright[k], a=90)
    for k in range(3):
        stall(model, fr, 1.2, 0.95 + 0.4 * k, bright[(k + 1) % 4])
    cf = along(fr, 1.8, 1.15)
    add_frustum(model, cf, 0, 0, 0.24, 0.24, 0.0, 0.03, (206, 60, 50), n=16)
    add_frustum(model, cf, 0, 0, 0.05, 0.05, 0.03, 0.26, YELLOW, n=8)
    for k in range(8):
        a = k * math.pi / 4
        s, p = 0.18 * math.cos(a), 0.18 * math.sin(a)
        add_beam(model, cf.world(s, p, 0.03), cf.world(s, p, 0.26), 0.01,
                 YELLOW)
        add_block(model, along(cf, s, p, 45 * k + 90), -0.03, 0.03, -0.01, 0.01,
                  0.07, 0.11, CAR_PAINT[k % 8])
    parasol(model, cf, 0, 0, ((200, 44, 40), WHITE), r=0.27, h=0.26)
    for s, p in ((2.4, 0.75), (2.4, 1.15), (2.4, 1.55), (2.05, 1.65)):
        parasol(model, fr, s, p, ((196, 44, 38), (196, 44, 38)), r=0.09,
                h=0.15)
        for a in range(3):
            q = 2.1 * a
            add_frustum(model, fr, s + 0.08 * math.cos(q),
                        p + 0.08 * math.sin(q), 0.016, 0.016, 0, 0.04,
                        (120, 80, 50), n=6)
    parked(model, fr, [(1.5, -1.89 + 0.22 * k) for k in (0, 2, 3, 5, 6, 8)],
           seed=1)
    parked(model, fr, [(2.35, -1.89 + 0.22 * k) for k in (1, 2, 4, 6, 7)],
           seed=4)
    for s, p in ((1.93, -1.6), (1.93, -0.7), (1.05, 0.15), (2.6, 0.25)):
        street_lamp(model, fr, s, p, 0.52, a=90)
    for s, p in ((1.0, -1.3), (1.0, 0.65), (1.5, 1.95), (2.55, 1.95)):
        lantern(model, fr, s, p)
    for k in range(9):
        person(model, fr, 1.0 + 0.19 * k, 0.72 + 0.1 * ((k * 5) % 7), k=k)
    for k in range(8):
        leafy(model, fr, -2.4, -1.85 + 0.53 * k, 0.68, seed=k,
              colour=((132, 148, 48), (96, 132, 46), (150, 142, 52))[k % 3])
    for k in range(3):
        leafy(model, fr, -1.85 + 0.55 * k, -1.97, 0.6, seed=20 + k)
        fir(model, fr, -1.5 + 0.62 * k, 1.98, 0.7, seed=k)
    fir(model, fr, 0.45, 1.9, 0.6)
    hedge(model, fr, 2.6, 2.68, -2.1, 0.05, h=0.05)
    return model


# --- Car dealer ---------------------------------------------------------------

DEALER = plot_of(MALL_DIMS)


def car_dealer():
    model = Model()
    fr, hs, hp = DEALER
    lines = cross_lines(2.35, -1.95, 17, 0.23, 0.16, YELLOW)
    lines += cross_lines(-0.42, -0.78, 7, 0.24, 0.17, YELLOW)
    lines += [(-0.05 + 0.24 * k, -0.62, -0.05 + 0.24 * k, -0.28, 0.014, YELLOW)
              for k in range(9)]
    ground(model, yard(fr, ASPHALT, blotch=0.35, zones=(
        (2.58, hs, -hp, hp, GRASS), (0.95, 1.6, -0.1, 0.75, (176, 168, 70)),
        (0.98, 1.57, -0.07, 0.72, (110, 110, 112))), lines=lines), MALL_DIMS,
        plot_corners(fr, hs, hp))
    pale = render_coat(fr, (218, 218, 214))
    roof = (110, 110, 108)

    def block(s0, s1, p0, p1, top, trim=WHITE):
        flat_block(model, fr, s0, s1, p0, p1, top, pale, roof=roof,
                   wall_colour=(218, 218, 214), trim=trim)
    # The showroom in the corner, sales left, service bays right.
    block(-2.6, -1.1, -2.05, -0.6, 0.98)
    block(-2.55, -0.75, -0.6, 2.0, 0.5)
    block(-1.1, 2.0, -2.0, -0.75, 0.5)
    for (s0, s1, p0, p1, top) in ((-0.75, -0.7, -0.6, 2.0, 0.44),
                                  (-0.75, 2.0, -0.75, -0.7, 0.44)):
        add_block(model, fr, s0, s1, p0, p1, top, top + 0.075, (214, 160, 40))
    glazing(model, fr, (-1.1, -0.75), (-1.1, -0.62), 0.06, 0.9, (-1, 0))
    glazing(model, fr, (-1.95, -0.6), (-1.15, -0.6), 0.52, 0.9, (0, -1))
    glazing(model, fr, (-0.65, -0.75), (1.9, -0.75), 0.05, 0.4, (0, -1),
            glass=(110, 150, 186))
    for k in range(4):
        p = 0.25 + 0.41 * k
        dock_door(model, fr, (-0.75, p), (-0.75, p + 0.33), (-1, 0), h=0.31,
                  colour=(176, 178, 176))
    glazing(model, fr, (-0.75, -0.55), (-0.75, 0.2), 0.05, 0.4, (-1, 0),
            glass=(110, 150, 186))
    # Boards along the roofs.
    for q in (0.35, 0.95):
        add_beam(model, fr.world(q, -0.84, 0.5), fr.world(q, -0.82, 0.72), 0.018,
                 (70, 70, 74))
    add_block(model, fr, 0.02, 1.36, -0.82, -0.79, 0.53, 0.82, (40, 40, 44))
    wall_sign(model, fr, "128 MOTORS", (0.69, -0.79), "s", 1, 0.59, dot=0.024,
              ink=(246, 206, 70), board=(40, 40, 44), off=0.006)
    add_block(model, fr, -0.78, -0.755, 0.52, 1.48, 0.5, 0.78, (150, 40, 36))
    wall_sign(model, fr, "SERVICE", (1.0, -0.75), "p", 1, 0.55, dot=0.026,
              ink=WHITE, board=(180, 40, 36), off=0.0)
    wall_sign(model, fr, "CARS", (-1.55, -0.6), "s", 1, 0.72, dot=0.03,
              ink=(246, 206, 70), board=(40, 40, 44))
    wall_sign(model, fr, "SALE", (-1.36, 2.0), "p", 1, 0.2, dot=0.028,
              ink=WHITE, board=(40, 110, 170))
    roof_units(model, fr, ((-2.1, -1.0), (-1.6, -1.6)), 0.98, size=0.12)
    roof_units(model, fr, ((-1.6, 1.4), (-1.9, 0.4), (0.0, -1.5),
                           (1.3, -1.4)), 0.5, size=0.09)
    # Cars: new ones by the front, two on the turntable island, some
    # waiting for service.
    parked(model, fr, [(2.35, -1.835 + 0.23 * k) for k in
                       (0, 1, 2, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16)], seed=0,
           kinds=("saloon", "estate", "old", "saloon"))
    parked(model, fr, [(-0.42, -0.66 + 0.24 * k) for k in (0, 2, 3, 5)],
           seed=2)
    parked(model, fr, [(0.07 + 0.24 * k, -0.45) for k in (0, 1, 3, 4, 6, 7)],
           a=90, seed=6)
    motorcar(model, fr, 1.27, 0.5, (206, 40, 36), a=30)
    motorcar(model, fr, 1.27, 0.12, (46, 110, 196), a=30)
    truck(model, fr, 0.35, 1.6, a=15, cab=WHITE, load="flat", length=0.44)
    motorcar(model, fr, 1.45, 1.55, (196, 150, 60), a=80)
    for s, p in ((0.95, 2.05), (2.62, -2.05), (2.62, -0.7), (2.62, 0.7),
                 (2.62, 2.05), (0.6, 0.35)):
        street_lamp(model, fr, s, p, 0.5, a=180)
    # Bunting between the front lamps.
    rng = random.Random(1)
    for p0 in (-2.05, -0.7, 0.7):
        w = 1.35
        for k in range(9):
            t = (k + 0.5) / 9
            z = 0.48 - 0.32 * t * (1 - t)
            p = p0 + w * t
            add_face(model, [fr.world(2.62, p - 0.035, z),
                             fr.world(2.62, p + 0.035, z),
                             fr.world(2.62, p, z - 0.06)],
                     rng.choice(CAR_PAINT[:6]), outward=fr.world(0, p, z))
            add_face(model, [fr.world(2.618, p - 0.035, z),
                             fr.world(2.618, p + 0.035, z),
                             fr.world(2.618, p, z - 0.06)],
                     rng.choice(CAR_PAINT[:6]), outward=fr.world(9, p, z))
    for k, p in enumerate((-1.7, -0.35, 1.2, 1.7)):
        shrub(model, fr, 2.66, p, 0.06)
    for k, (s, p) in enumerate(((0.9, 0.95), (1.75, -0.3), (-0.1, 0.3),
                                (2.05, 1.0))):
        person(model, fr, s, p, k=k)
    return model


# --- Furniture store ----------------------------------------------------------

STORE_DIMS = (3, 4)
STORE = plot_of(STORE_DIMS)
STORE_BLUE = (92, 100, 190)


def furniture_store():
    model = Model()
    fr, hs, hp = STORE
    ground(model, yard(fr, (212, 192, 148), setts=0.09, zones=(
        (1.25, 2.5, -1.92, 1.35, ASPHALT),), lines=(
            cross_lines(1.52, -1.7, 12, 0.22, 0.17)
            + cross_lines(2.25, -1.7, 12, 0.22, 0.17)
            + [(1.88, 0.7, 1.88, 1.2, 0.025, WHITE),
               (1.88, 1.2, 1.8, 1.1, 0.025, WHITE),
               (1.88, 1.2, 1.96, 1.1, 0.025, WHITE)])), STORE_DIMS,
        plot_corners(fr, hs, hp))
    # Hall with a front that bows out between two flat ends.
    top = 1.08
    b, w, f = -2.35, 1.7, 0.15
    n = 14
    front = [(f + 0.72 * math.cos(math.pi * (k / n - 0.5)) ** 0.8, w * (
        2 * k / n - 1)) for k in range(n + 1)]
    front[0], front[-1] = (f, -w), (f, w)
    poly = [(b, -w)] + front + [(b, w)]
    grey = (150, 150, 152)
    slab = sheeting(fr, grey, pitch=0.12, depth=0.06)
    mid = fr.world(-1.0, 0, 0.5)
    add_solid(model, [fr.world(s, p, 0) for s, p in poly],
              [fr.world(s, p, top) for s, p in poly], grey, side_shader=slab,
              top_shader=felt(fr, (158, 156, 160)))
    for (s0, p0), (s1, p1) in zip(front, front[1:]):
        d = math.dist((s0, p0), (s1, p1))
        a = math.degrees(math.atan2(p1 - p0, s1 - s0))
        g = along(fr, s0, p0, a)
        out = -0.01
        for z0, z1 in ((0.03, 0.3), (0.34, 0.62), (0.66, 0.92)):
            add_face(model, [g.world(0, out, z0), g.world(d, out, z0),
                             g.world(d, out, z1), g.world(0, out, z1)],
                     (90, 104, 168), outward=mid, material=GLAZED,
                     shader=curtain(g, (96, 116, 186), (214, 216, 226),
                                    t=d / 2, z=(z1 - z0) / 2, z0=z0, bar=0.12))
        add_face(model, [g.world(0, out * 1.6, top - 0.1),
                         g.world(d, out * 1.6, top - 0.1),
                         g.world(d, out * 1.6, top + 0.02),
                         g.world(0, out * 1.6, top + 0.02)], STORE_BLUE,
                 outward=mid)
    # Parapet, skylight spine, plant.
    ring = poly + poly[:1]
    for q, r in zip(ring, ring[1:]):
        add_beam(model, fr.world(*q, top + 0.03), fr.world(*r, top + 0.03),
                 0.05, (184, 184, 186))
    vaulted(model, fr, -2.1, 0.25, -0.12, 0.12, top, 0.1, None, (226, 230, 232),
            wall_colour=(226, 230, 232))
    for p in (-1.25, 1.25):
        add_block(model, fr, -2.0, 0.0, p - 0.05, p + 0.05, top, top + 0.07,
                  (206, 206, 206))
    add_block(model, fr, -1.6, -1.1, 0.4, 0.95, top, top + 0.12,
              (214, 206, 176), side_color=(160, 156, 140))
    roof_units(model, fr, ((-1.4, -0.7), (-0.6, -0.75), (-0.5, 0.7)), top,
               size=0.1)
    # Letters stand on the roof edge before the bow.
    e = f + 0.72
    for p in (-0.9, 0.0, 0.9):
        add_beam(model, fr.world(e - 0.14, p, top), fr.world(e - 0.14, p,
                                                             top + 0.2), 0.016,
                 (90, 92, 98))
    add_block(model, fr, e - 0.17, e - 0.135, -1.24, 1.24, top + 0.03,
              top + 0.36, (60, 66, 160))
    wall_sign(model, fr, "HOME MARKET", (0.0, e - 0.14), "p", 1, top + 0.08,
              dot=0.036, ink=(255, 255, 250), board=(60, 66, 160))
    # The entrance, sale boards on the flanks and in the car park.
    add_block(model, fr, e - 0.05, e + 0.18, -0.32, 0.32, 0.0, 0.3,
              (214, 216, 226), side_shader=curtain(
                  fr, (110, 130, 196), (226, 226, 232), t=0.1, z=0.15))
    add_block(model, fr, e - 0.05, e + 0.24, -0.36, 0.36, 0.3, 0.33, STORE_BLUE)
    for side in (-1, 1):
        q = side * w
        wall_quad(model, fr, (-1.55, q), (-0.35, q), 0.2, 0.95, 0.01,
                  (238, 238, 234), (0, -side))
        wall_sign(model, fr, "SALE", (-0.95, q), "s", side, 0.62, dot=0.04,
                  ink=(40, 40, 150), board=(238, 238, 234), off=0.02)
        for s0, s1, z0, z1 in ((-1.35, -0.55, 0.32, 0.42),
                               (-1.35, -1.22, 0.42, 0.55),
                               (-0.68, -0.55, 0.42, 0.55)):
            wall_quad(model, fr, (s0, q), (s1, q), z0, z1, 0.024,
                      (190, 40, 40), (0, -side))
        dock_door(model, fr, (-2.2, q), (-1.85, q), (0, -side), h=0.3)
    bb = along(fr, 2.44, 0.05)
    for q in (-0.2, 0.2):
        add_beam(model, bb.world(-0.02, q, 0), bb.world(-0.02, q, 0.2), 0.02,
                 (90, 92, 98))
    add_block(model, bb, -0.03, 0.0, -0.36, 0.36, 0.17, 0.46, (238, 238, 234))
    wall_sign(model, bb, "SALE", (0.0, 0.0), "p", 1, 0.22, dot=0.032,
              ink=(190, 40, 40), board=(238, 238, 234), off=0.004)
    parked(model, fr, [(1.52, -1.59 + 0.22 * k) for k in (0, 1, 3, 4, 7, 9, 11)],
           seed=3)
    parked(model, fr, [(2.25, -1.59 + 0.22 * k) for k in (1, 2, 5, 11)],
           seed=6)
    truck(model, fr, -2.0, 1.85, a=0, cab=STORE_BLUE, colour=WHITE)
    for s, p in ((1.88, -1.85), (1.88, -0.2), (1.2, 1.75), (2.45, 1.75)):
        street_lamp(model, fr, s, p, 0.5)
    for k in range(4):
        shrub(model, fr, 1.55 + 0.27 * k, 1.68, 0.09)
    for k, (s, p) in enumerate(((1.15, 0.2), (1.12, -0.5), (1.2, 0.9))):
        person(model, fr, s, p, k=k)
    return model


# --- Builders' yard -----------------------------------------------------------

YARD_DIMS = (3, 2)
YARD = plot_of(YARD_DIMS)


def materials_wholesale():
    model = Model()
    fr, hs, hp = YARD
    ground(model, yard(fr, (124, 108, 92), blotch=0.36, discs=(
        (0.3, 0.2, 0.6, (108, 94, 82)),)), YARD_DIMS,
        plot_corners(fr, hs, hp))
    pale = (206, 206, 202)
    ribs = sheeting(fr, pale, pitch=0.05, depth=0.08)
    # Shop at the left end, three open timber bays beside it, their
    # gables to the yard.
    for k in range(4):
        p0 = -2.05 + 0.74 * k
        if k == 0:
            pitched(model, fr, -1.15, 0.75, p0, p0 + 0.74, 0.44, 0.66, ribs,
                    (152, 154, 156), wall_colour=pale, tiles=seams, over=0.03)
            glazing(model, fr, (0.75, p0 + 0.08), (0.75, p0 + 0.3), 0.04, 0.25,
                    (-1, 0), bar=(60, 62, 66))
            glazing(model, fr, (0.75, p0 + 0.46), (0.75, p0 + 0.66), 0.04,
                    0.25, (-1, 0), bar=(60, 62, 66))
            wall_quad(model, fr, (0.75, p0 + 0.33), (0.75, p0 + 0.43), 0, 0.21,
                      0.01, (170, 46, 42), (-1, 0))
            continue
        # Back and side walls, roof, posts; racks of boards inside.
        pitched(model, fr, -1.15, -1.05, p0, p0 + 0.74, 0.44, 0.66, ribs,
                (152, 154, 156), wall_colour=pale, tiles=seams, over=0.0)
        vault = [(p0, 0.44), (p0 + 0.37, 0.66), (p0 + 0.74, 0.44)]
        rf = along(fr, 0, p0 + 0.37)
        for (a, za), (b, zb) in zip(vault, vault[1:]):
            for dz, sh in ((0.0, None), (0.022, seams(rf, (152, 154, 156)))):
                pts = [(-1.18, a, za + dz), (0.05, a, za + dz),
                       (0.05, b, zb + dz), (-1.18, b, zb + dz)]
                add_face(model, [fr.world(*q) for q in pts], (110, 112, 114),
                         outward=fr.world(-0.5, p0 + 0.37, 0.3 if dz else 0.9),
                         shader=sh)
        add_face(model, [fr.world(0.02, a, z) for a, z in vault], pale,
                 outward=fr.world(-1, p0 + 0.37, 0.5), shader=ribs)
        add_face(model, [fr.world(0.015, a, z) for a, z in vault], pale,
                 outward=fr.world(1, p0 + 0.37, 0.5))
        for q in (p0 + 0.02, p0 + 0.72):
            for s in (-0.55, 0.0):
                add_beam(model, fr.world(s, q, 0), fr.world(s, q, 0.45), 0.03,
                         (130, 132, 136))
        for z in (0.0, 0.17):
            for d in (0.14, 0.42):
                add_block(model, fr, -0.95, -0.08, p0 + d, p0 + d + 0.18,
                          z + 0.02, z + 0.13, (214, 172, 104),
                          side_shader=sheeting(fr, (206, 160, 92), pitch=0.03))
            add_block(model, fr, -0.98, -0.06, p0 + 0.08, p0 + 0.66, z + 0.005,
                      z + 0.02, (96, 98, 104))
    wall_sign(model, fr, "YARD", (-1.68, 0.75), "p", 1, 0.32, dot=0.022,
              ink=(176, 40, 36), board=(236, 236, 230))
    # Outside stock: brick, tile and slab pallets, pipes, sand bays.
    for i in range(3):
        for j in range(3):
            pallet(model, fr, -0.85 + 0.25 * i, 1.1 + 0.22 * j, (186, 104, 78),
                   h=0.24 if (i + j) % 3 else 0.13)
    for i in range(3):
        for j in range(4):
            pallet(model, fr, 0.55 + 0.25 * i, 0.25 + 0.21 * j,
                   ((206, 176, 160), (196, 190, 182))[i % 2],
                   h=0.12 + 0.05 * ((i * 2 + j) % 3))
    for i in range(2):
        for j in range(4):
            pallet(model, fr, 0.0 + 0.24 * i, 1.12 + 0.2 * j, (178, 180, 182),
                   h=0.09, w=0.1)
    for j in range(7):
        for z in range(1 + (j % 2 == 0)):
            add_beam(model, fr.world(0.55, 1.35 + 0.07 * j, 0.035 + 0.06 * z),
                     fr.world(1.1, 1.35 + 0.07 * j, 0.035 + 0.06 * z), 0.05,
                     (166, 170, 172))
    forklift(model, fr, 0.42, -0.35, 40)
    truck(model, fr, 0.62, -0.95, a=20, cab=(50, 100, 170), load="flat",
          length=0.46)
    pallet(model, along(fr, 0.62, -0.95, 20), -0.08, 0.0, (186, 104, 78),
           w=0.06, h=0.1)
    a, b = hs - 0.05, hp - 0.05
    iron = sheeting(fr, (190, 192, 194), pitch=0.04, depth=0.2)
    for q in ((-a, -a + 0.02, -b, b), (-a, a, b - 0.02, b),
              (-a, a, -b, -b + 0.02), (a - 0.02, a, -0.6, b),
              (a - 0.02, a, -b, -1.35)):
        add_block(model, fr, *q, 0.0, 0.13, (196, 198, 200), side_shader=iron)
    add_block(model, fr, 1.0, 1.14, -0.55, -0.41, 0.0, 0.16, WHITE,
              side_shader=windows(fr, WHITE, GLASS, (170, 46, 42), t=0.1,
                                  z=0.16, w=0.6, h=0.45, sill=0.35))
    for k in range(4):
        add_block(model, fr, 1.17, 1.19, -1.3 + 0.17 * k, -1.13 + 0.17 * k,
                  0.09, 0.11, ((206, 50, 44), WHITE)[k % 2])
    motorcar(model, fr, 1.0, -1.65, (120, 40, 60), a=90, kind="van")
    for k, (s, p) in enumerate(((0.95, -0.2), (0.15, -0.6), (0.9, -1.35))):
        person(model, fr, s, p, k=k)
    return model


# --- Filling stations ---------------------------------------------------------

FUEL_DIMS = (3, 3)
FUEL = plot_of(FUEL_DIMS)
GREEN = (30, 136, 62)


def pump(model, fr, s, p, colour=(214, 214, 210), band=(196, 44, 40)):
    add_block(model, fr, s - 0.028, s + 0.028, p - 0.04, p + 0.04, 0.02, 0.13,
              colour)
    add_block(model, fr, s - 0.03, s + 0.03, p - 0.042, p + 0.042, 0.1, 0.128,
              band)
    add_block(model, fr, s - 0.031, s + 0.031, p - 0.025, p + 0.025, 0.07, 0.092,
              (40, 44, 50))


def green_vault(model, fr, s0, s1, p0, p1, z, rise):
    """The stations' green barrel roof with its white ribs."""
    vaulted(model, fr, s0, s1, p0, p1, z, rise, None, GREEN, z0=z - 0.06,
            wall_colour=shade(GREEN, 0.8))
    n = max(2, round((s1 - s0) / 0.3))
    for k in range(n + 1):
        s = s0 + (s1 - s0) * k / n
        vaulted(model, fr, s - 0.008, s + 0.008, p0 - 0.012, p1 + 0.012, z,
                rise + 0.014, None, (176, 226, 180), z0=z,
                wall_colour=(176, 226, 180))


def tall_lamp(model, fr, s, p, a):
    f = along(fr, s, p, a)
    add_beam(model, f.world(0, 0, 0), f.world(0, 0, 0.95), 0.022,
             (222, 224, 224))
    add_beam(model, f.world(0, 0, 0.94), f.world(0.16, 0, 0.98), 0.018,
             (222, 224, 224))
    add_block(model, f, 0.12, 0.2, -0.025, 0.025, 0.965, 0.985, (250, 248, 220))


def modern_fuel_station():
    model = Model()
    fr, hs, hp = FUEL
    tarmac = (76, 76, 80)
    ground(model, yard(fr, tarmac, blotch=0.34, zones=(
        (-2.0, 2.0, -1.74, -1.68, KERB), (-2.0, 2.0, 1.68, 1.74, KERB),
        (-2.0, -1.94, -1.74, 1.74, KERB), (1.94, 2.0, -1.74, 1.74, KERB),
        (-0.68, -0.42, 0.2, 0.75, (60, 110, 170))),
        lines=cross_lines(-0.55, -1.1, 9, 0.24, 0.16)), FUEL_DIMS,
        plot_corners(fr, hs, hp))
    side = along(fr, 0, 0, 90)          # along the front
    white = render_coat(fr, (226, 228, 226))
    # The shop across the back.
    flat_block(model, fr, -1.6, -0.9, -1.25, 1.2, 0.36, white,
               wall_colour=(226, 228, 226))
    glazing(model, fr, (-0.9, -1.15), (-0.9, 1.1), 0.04, 0.29, (-1, 0),
            glass=(120, 160, 206))
    green_vault(model, side, -1.32, 1.27, 0.8, 1.68, 0.36, 0.2)
    for at, text in ((-0.92, "COFFEE"), (0.05, "SERTCO"), (0.9, "DELI")):
        wall_sign(model, fr, text, (at, -0.8), "p", 1, 0.315, dot=0.018,
                  ink=(24, 110, 50), board=(244, 246, 240), off=0.02, pad=1)
    # The pumps' roof before it, on fat columns.
    green_vault(model, side, -0.85, 1.35, -1.12, -0.38, 0.5, 0.17)
    wall_sign(model, fr, "ETHANOL", (0.75, 1.12), "p", 1, 0.45, dot=0.018,
              ink=(24, 110, 50), board=(244, 246, 240), off=0.02, pad=1)
    wall_sign(model, fr, "UNLEADED", (-0.3, 1.12), "p", 1, 0.45, dot=0.018,
              ink=(24, 110, 50), board=(244, 246, 240), off=0.02, pad=1)
    for p in (-0.6, 0.0, 0.6, 1.15):
        add_block(model, fr, 0.55, 0.95, p - 0.06, p + 0.06, 0.0, 0.022, KERB)
        add_frustum(model, fr, 0.75, p, 0.045, 0.045, 0.02, 0.45, WHITE, n=12)
        for s in (0.62, 0.88):
            pump(model, fr, s, p, band=GREEN)
    motorcar(model, fr, 0.72, -0.3, (206, 160, 40), kind="estate")
    motorcar(model, fr, 0.72, 0.32, (186, 40, 36))
    motorcar(model, fr, 0.75, 0.88, (190, 44, 40), a=180)
    parked(model, fr, [(-0.55, -0.98 + 0.24 * k) for k in (0, 1, 3, 4)],
           seed=1)
    truck(model, fr, 1.05, 1.45, cab=(70, 110, 160), load="tank", length=0.55,
          colour=(200, 204, 208))
    for k in range(4):
        add_frustum(model, fr, 0.55 + 0.3 * k, 1.27, 0.022, 0.0, 0.0, 0.06,
                    (232, 110, 30), n=7)
    # Price pylon and planted corners.
    planter(model, fr, 1.35, 1.9, -1.64, -0.6)
    planter(model, fr, -1.9, -1.72, -1.64, 1.64)
    planter(model, fr, 1.6, 1.9, 0.9, 1.64)
    py = along(fr, 1.55, -1.1)
    add_block(model, py, -0.05, 0.05, -0.15, 0.15, 0.0, 0.88, GREEN,
              side_color=GREEN)
    wall_sign(model, py, "SP", (0.0, 0.05), "p", 1, 0.66, dot=0.024,
              ink=WHITE, board=GREEN, off=0.006, pad=0)
    for k in range(4):
        wall_quad(model, py, (0.05, -0.11), (0.05, 0.11), 0.18 + 0.11 * k,
                  0.26 + 0.11 * k, 0.006, (30, 44, 34), (-1, 0))
        wall_quad(model, py, (0.05, -0.02), (0.05, 0.09), 0.2 + 0.11 * k,
                  0.235 + 0.11 * k, 0.009, (246, 214, 90), (-1, 0))
    for s, p, a in ((1.85, 0.3, 180), (1.8, -1.6, 180), (-1.8, 1.55, 0),
                    (0.2, 1.62, -90), (-0.2, -1.62, 90)):
        tall_lamp(model, fr, s, p, a)
    for k, (s, p) in enumerate(((-1.81, -1.35), (-1.81, -0.6), (-1.81, 0.4),
                                (-1.81, 1.1))):
        leafy(model, fr, s, p, 0.6, seed=k)
    for s, p in ((1.75, -0.75), (1.75, -1.45), (1.75, 1.1), (1.75, 1.45)):
        leafy(model, fr, s, p, 0.32, seed=9)
    add_block(model, fr, -1.65, -1.4, -1.6, -1.35, 0.0, 0.17, (40, 56, 110))
    for k, (s, p) in enumerate(((-0.8, -0.2), (0.35, 0.2), (0.4, -0.75))):
        person(model, fr, s, p, k=k)
    return model


COLUMN_DIMS = (1, 2)
COLUMN = turned_frame(COLUMN_DIMS, 90)


def canopy(model, fr, s0, s1, p0, p1, z, colour, band, *, t=0.08):
    """A flat forecourt roof on four posts, lights underneath."""
    for s in (s0 + 0.1, s1 - 0.1):
        for p in (p0 + 0.12, p1 - 0.12):
            add_block(model, fr, s - 0.02, s + 0.02, p - 0.02, p + 0.02, 0.0, z,
                      (206, 208, 206))
    add_block(model, fr, s0, s1, p0, p1, z, z + t, band,
              top_shader=felt(fr, colour))
    add_block(model, fr, s0 - 0.006, s1 + 0.006, p0 - 0.006, p1 + 0.006,
              z + t * 0.35, z + t * 0.65, WHITE)
    t2 = 0.025
    for a in ((s0, s1, p0, p0 + t2), (s0, s1, p1 - t2, p1),
              (s0, s0 + t2, p0, p1), (s1 - t2, s1, p0, p1)):
        add_block(model, fr, *a, z + t, z + t + 0.02, band)


def green_station():
    model = Model()
    fr = COLUMN
    ground(model, yard(fr, (104, 104, 104), blotch=0.34, discs=(
        (1.55, 0.35, 0.32, GRASS), (-1.55, -0.4, 0.3, GRASS)),
        zones=((0.27, 1.33, -0.64, 0.64, (134, 132, 128)),)), COLUMN_DIMS)
    brick = masonry(fr, (178, 122, 84))
    front = windows(fr, brick, GLASS, WHITE, t=0.26, z=0.36, z0=0.02, w=0.5,
                    h=0.46, sill=0.3, top=0.34)
    pitched(model, along(fr, 0, 0, 90), -0.62, 0.62, 0.45, 1.25, 0.36, 0.66,
            front, (44, 128, 58), wall_colour=(178, 122, 84), tiles=seams)
    glazing(model, fr, (-0.45, -0.3), (-0.45, 0.1), 0.02, 0.28, (-1, 0))
    dock_door(model, fr, (-0.45, 0.22), (-0.45, 0.54), (-1, 0), h=0.27)
    add_beam(model, fr.world(-1.05, 0.5, 0.5), fr.world(-1.05, 0.5, 1.0), 0.012,
             WHITE)
    canopy(model, fr, 0.27, 1.33, -0.64, 0.64, 0.42, (150, 152, 150),
           (60, 190, 60))
    for s in (0.47, 0.98):
        for p in (-0.35, 0.35):
            add_block(model, fr, s + 0.0, s + 0.12, p - 0.12, p + 0.12, 0.5,
                      0.515, (228, 230, 230))
    for p in (-0.3, 0.3):
        add_block(model, fr, 0.52, 1.08, p - 0.05, p + 0.05, 0.0, 0.022, KERB)
        for s in (0.66, 0.94):
            pump(model, along(fr, s, p, 90), 0, 0, band=(60, 190, 60))
    motorcar(model, fr, 0.8, 0.02, (60, 62, 68))
    motorcar(model, fr, 0.72, 0.52, (52, 92, 170))
    motorcar(model, fr, 0.84, -0.52, (206, 176, 62), a=180, kind="old")
    motorcar(model, fr, 0.0, 0.05, (230, 230, 226), a=80, kind="van")
    # Sign on two posts, the gas tank beside the shop.
    sf = along(fr, 1.5, -0.4)
    for q in (-0.13, 0.13):
        add_beam(model, sf.world(0, q, 0), sf.world(0, q, 0.62), 0.024, WHITE)
    add_block(model, sf, -0.02, 0.02, -0.17, 0.17, 0.3, 0.64, WHITE)
    wall_sign(model, sf, "GAS", (0.0, 0.02), "p", 1, 0.46, dot=0.02,
              ink=WHITE, board=(44, 150, 52), off=0.006, pad=1)
    for k in range(2):
        wall_quad(model, sf, (0.02, -0.12), (0.02, 0.12), 0.32 + 0.06 * k,
                  0.36 + 0.06 * k, 0.006, (50, 54, 52), (-1, 0))
    lying_tank(model, fr, -1.0, 0.77, 0.09, 0.22, 0.06, (232, 234, 234))
    for k in range(3):
        shrub(model, fr, 1.55, 0.18 + 0.17 * k, 0.07)
    shrub(model, fr, -1.55, -0.4, 0.09)
    street_lamp(model, fr, 0.95, 0.84, 0.5, a=180)
    street_lamp(model, fr, -0.3, -0.58, 0.5, a=0)
    person(model, fr, 1.1, 0.12, k=2)
    person(model, fr, -0.3, -0.1, k=0)
    return model


def red_station():
    model = Model()
    fr = COLUMN
    red = (206, 26, 24)
    ground(model, yard(fr, (100, 98, 98), blotch=0.4, zones=(
        (-0.42, 0.1, -0.66, 0.66, (146, 144, 140)),),
        lines=cross_lines(-0.15, -0.6, 5, 0.24, 0.16, WHITE)), COLUMN_DIMS)
    cream = render_coat(fr, (232, 226, 206))
    add_block(model, fr, -1.3, -0.5, -0.66, 0.66, 0.0, 0.42, (232, 226, 206),
              side_shader=cream)
    glazing(model, fr, (-0.5, -0.6), (-0.5, 0.6), 0.03, 0.27, (-1, 0),
            bar=(70, 72, 78))
    add_block(model, fr, -1.36, -0.42, -0.72, 0.72, 0.42, 0.56, red,
              top_shader=felt(fr, red))
    add_block(model, fr, -1.365, -0.415, -0.725, 0.725, 0.43, 0.45, YELLOW)
    roof_units(model, fr, ((-1.0, -0.3), (-1.1, 0.25)), 0.56, size=0.08)
    wall_sign(model, fr, "Q-MART", (0.0, -0.415), "p", 1, 0.437, dot=0.0145,
              ink=(40, 36, 36), board=WHITE, pad=1)
    # The forecourt roof, hipped shallow in red.
    z, s0, s1, p0, p1 = 0.4, 0.3, 1.25, -0.58, 0.58
    for s in (0.45, 1.1):
        for p in (-0.42, 0.42):
            add_block(model, fr, s - 0.02, s + 0.02, p - 0.02, p + 0.02, 0.0, z,
                      WHITE)
    add_block(model, fr, s0, s1, p0, p1, z, z + 0.08, red)
    add_block(model, fr, s0 - 0.005, s1 + 0.005, p0 - 0.005, p1 + 0.005, z,
              z + 0.022, YELLOW)
    ring_solid(model, fr, rect(s0, s1, p0, p1), z + 0.08,
               rect(s0 + 0.18, s1 - 0.18, p0 + 0.18, p1 - 0.18), z + 0.16, red,
               top_shader=felt(fr, red))
    for p in (-0.24, 0.24):
        add_block(model, fr, 0.5, 1.05, p - 0.05, p + 0.05, 0.0, 0.022, KERB)
        for s in (0.62, 0.92):
            pump(model, along(fr, s, p, 90), 0, 0)
    motorcar(model, fr, 0.8, 0.0, (52, 92, 170))
    motorcar(model, fr, 1.45, 0.18, (196, 44, 40), a=80)
    parked(model, fr, [(-0.15, -0.48 + 0.24 * k) for k in (0, 1, 3)], seed=2)
    # The tall sign at the road.
    sf = along(fr, 1.42, -0.42)
    for q in (-0.1, 0.1):
        add_beam(model, sf.world(0, q, 0), sf.world(0, q, 0.6), 0.024, WHITE)
    add_block(model, sf, -0.025, 0.025, -0.2, 0.2, 0.55, 0.83, YELLOW)
    wall_sign(model, sf, "GAS", (0.0, 0.025), "p", 1, 0.605, dot=0.024,
              ink=(250, 220, 90), board=red, off=0.006, pad=1)
    add_block(model, fr, -1.2, -1.0, 0.72, 0.82, 0.0, 0.13, (60, 96, 70))
    street_lamp(model, fr, 0.15, 0.52, 0.5, a=180)
    street_lamp(model, fr, 0.15, -0.52, 0.5, a=0)
    person(model, fr, -0.32, 0.1, k=0)
    person(model, fr, 1.0, 0.1, k=4)
    return model


# --- Fried chicken ------------------------------------------------------------

BUCKET_PHASES = 4


def fried_chicken(phase):
    model = Model()
    fr = COLUMN
    red = (196, 30, 34)
    beige = (206, 200, 180)
    ground(model, yard(fr, (98, 92, 84), blotch=0.3, lines=(
        cross_lines(0.98, -0.5, 5, 0.21, 0.17, YELLOW)
        + [(0.32, -0.45, 0.32, 0.45, 0.016, YELLOW)]), zones=(
            (-0.42, -0.25, -0.66, 0.66, COBBLE),)), COLUMN_DIMS)
    wall = render_coat(fr, beige)
    flat_block(model, fr, -1.42, -0.45, -0.62, 0.62, 0.4, wall,
               roof=(92, 80, 70), wall_colour=beige, trim=WHITE)
    flat_block(model, fr, -0.72, -0.36, -0.66, -0.26, 0.58, wall,
               roof=(92, 80, 70), wall_colour=beige, trim=WHITE)
    for s0, s1, p0, p1 in ((-1.426, -0.444, -0.626, 0.626),
                           (-0.726, -0.354, -0.666, -0.254)):
        add_block(model, fr, s0, s1, p0, p1, 0.0, 0.05, red)
    # A red awning all round the front, the letters over it.
    ring_solid(model, fr, rect(-0.45, -0.3, -0.26, 0.66), 0.27,
               rect(-0.45, -0.44, -0.26, 0.66), 0.37, red)
    for side in (-1, 1):
        q = side * 0.62
        ring_solid(model, fr, rect(-1.1, -0.42, min(q, q + side * 0.12),
                                   max(q, q + side * 0.12)), 0.27,
                   rect(-1.1, -0.42, min(q, q + side * 0.01),
                        max(q, q + side * 0.01)), 0.37, red)
        glazing(model, fr, (-1.05, q), (-0.75, q), 0.07, 0.26, (0, -side))
    glazing(model, fr, (-0.45, -0.22), (-0.45, 0.56), 0.07, 0.26, (-1, 0))
    wall_quad(model, fr, (-0.36, -0.54), (-0.36, -0.38), 0.0, 0.24, 0.01,
              (60, 90, 110), (-1, 0))
    wall_sign(model, fr, "SFC", (-0.46, -0.36), "p", 1, 0.42, dot=0.018,
              ink=red, board=WHITE)
    wall_sign(model, fr, "SFC", (-0.54, -0.66), "s", -1, 0.42, dot=0.018,
              ink=red, board=WHITE)
    roof_units(model, fr, ((-1.15, -0.25), (-1.0, 0.3)), 0.4, size=0.08)
    add_block(model, fr, -1.35, -1.12, 0.64, 0.78, 0.0, 0.14, (54, 60, 62))
    # The bucket turns on its pole.
    bf = along(fr, 0.32, 0.58)
    add_beam(model, bf.world(0, 0, 0), bf.world(0, 0, 0.62), 0.03,
             (150, 152, 156))
    n = 16
    for k in range(n):
        a0 = 2 * math.pi * (k / n + phase / BUCKET_PHASES)
        a1 = a0 + 2 * math.pi / n
        c = red if k % 4 < 2 else WHITE
        pts = [(0.1, a0, 0.62), (0.1, a1, 0.62), (0.135, a1, 0.84),
               (0.135, a0, 0.84)]
        add_face(model, [bf.world(r * math.cos(a), r * math.sin(a), z)
                         for r, a, z in pts], c, outward=bf.world(0, 0, 0.7))
    add_frustum(model, bf, 0, 0, 0.142, 0.142, 0.84, 0.86, WHITE, n=n)
    for k in range(5):
        a = 2 * math.pi * (k / 5 + phase / BUCKET_PHASES)
        add_spheroid(model, bf, 0.07 * math.cos(a), 0.07 * math.sin(a), 0.87,
                     0.05, (196, 124, 50), rings=4, n=8)
    motorcar(model, fr, 0.98, -0.395, (40, 80, 200))
    motorcar(model, fr, 0.98, -0.185, (206, 176, 50))
    motorcar(model, fr, 0.98, 0.235, (150, 154, 160), kind="estate")
    motorcar(model, fr, 0.55, 0.4, (186, 40, 36), a=90)
    for s, p in ((1.55, -0.45), (1.55, 0.0), (1.55, 0.45), (0.0, 0.38),
                 (0.0, 0.2)):
        shrub(model, fr, s, p, 0.06)
    hedge(model, fr, 1.6, 1.66, -0.5, 0.5, h=0.05)
    street_lamp(model, fr, 1.3, 0.72, 0.5, a=180)
    person(model, fr, -0.2, -0.45, k=3)
    person(model, fr, 0.7, -0.3, k=1)
    return model


# --- Waste yard ---------------------------------------------------------------

def waste_disposal():
    model = Model()
    fr = COLUMN
    concrete = (168, 164, 158)
    ground(model, yard(fr, (112, 104, 94), blotch=0.45, discs=(
        (0.75, 0.0, 0.6, (132, 108, 78)), (-0.7, 0.15, 0.4, (90, 92, 98)))),
        COLUMN_DIMS)
    rng = random.Random(7)
    # A mountain of scrap timber at the front.
    core = (0.72, -0.12)
    terrain(model, along(fr, *core), lambda s, p: 0.52 * max(
        0.0, 1 - math.hypot(s, p) / 0.62) ** 0.9, -0.62, 0.62, -0.62, 0.62, 10,
        10, yard(fr, (150, 118, 76), blotch=0.4, grain=0.4))
    for k in range(120):
        r, a = 0.56 * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
        z = 0.52 * (1 - r / 0.62) ** 0.9
        s, p = core[0] + r * math.cos(a), core[1] + r * math.sin(a)
        b, l = rng.uniform(0, math.pi), rng.uniform(0.07, 0.14)
        lean = rng.uniform(-0.05, 0.05)
        add_beam(model, fr.world(s - l * math.cos(b), p - l * math.sin(b),
                                 max(z - lean, 0.01)),
                 fr.world(s + l * math.cos(b), p + l * math.sin(b),
                          max(z + lean + 0.03, 0.02)), rng.uniform(0.018, 0.032),
                 shade((184, 144, 90), rng.uniform(0.7, 1.2)))
    # The shed at the back with scrap under it, bales, a skip.
    for s in (-1.5, -0.95):
        for p in (-0.5, 0.5):
            add_beam(model, fr.world(s, p, 0), fr.world(s, p, 0.42), 0.035,
                     (104, 100, 96))
    pts = [(-1.58, -0.62, 0.5), (-0.88, -0.62, 0.4), (-0.88, 0.62, 0.4),
           (-1.58, 0.62, 0.5)]
    add_solid(model, [fr.world(*q) for q in pts],
              [fr.world(s, p, z + 0.025) for s, p, z in pts], (190, 188, 184),
              top_shader=seams(along(fr, 0, 0, 90), (190, 188, 184)))
    add_block(model, fr, -1.6, -1.56, -0.6, 0.6, 0.0, 0.48, concrete,
              side_shader=sheeting(fr, concrete, rust=(140, 84, 54)))
    for k in range(16):
        s, p = rng.uniform(-1.4, -0.95), rng.uniform(-0.45, 0.45)
        c = rng.choice(((150, 50, 44), (120, 124, 130), (70, 100, 150),
                        (160, 110, 70)))
        f = along(fr, s, p, rng.uniform(0, 90))
        q = rng.uniform(0.04, 0.08)
        add_block(model, f, -q, q, -q * 0.7, q * 0.7, 0.0, rng.uniform(0.05, 0.16),
                  c)
    for i in range(2):
        for j in range(3):
            for k in range(2 - (j == 2)):
                add_block(model, fr, -0.8 + 0.17 * i, -0.65 + 0.17 * i,
                          0.35 + 0.16 * j, 0.5 + 0.16 * j, 0.13 * k,
                          0.13 * k + 0.125,
                          ((196, 190, 200), (176, 120, 120), (150, 170, 190))[
                              (i + j + k) % 3],
                          side_shader=masonry(fr, (186, 176, 184), h=0.03,
                                              w=0.03, vary=0.5))
    hut = sheeting(fr, (126, 104, 82), pitch=0.04, rust=(120, 72, 48))
    pitched(model, fr, -0.72, -0.35, -0.62, -0.3, 0.2, 0.29, hut,
            (110, 100, 92), wall_colour=(126, 104, 82), tiles=seams)
    for k in range(5):
        add_frustum(model, fr, -0.3 + 0.09 * (k % 3), -0.5 + 0.09 * (k // 3),
                    0.036, 0.036, 0, 0.1, ((60, 90, 140), (170, 60, 46),
                                           (90, 120, 80))[k % 3], n=9)
    digger(model, fr, -0.02, -0.12, a=-10)
    truck(model, fr, -0.2, 0.3, a=5, cab=(214, 120, 40), load="tipper",
          colour=(214, 120, 40), length=0.4)
    # Concrete wall along the outline but for the gate at the front.
    r3 = math.sqrt(3) / 2
    outline = [(2 * r3, 0.5), (r3, 1.0), (0.0, 0.5),
               (-r3, 1.0), (-2 * r3, 0.5), (-2 * r3, -0.5), (-r3, -1.0),
               (0.0, -0.5), (r3, -1.0), (2 * r3, -0.5)]
    face = render_coat(fr, concrete, stain=0.3)
    inset = 0.94
    pts = []
    for s, p in outline:
        if abs(s) < 1e-6:
            pts.append((s, p - 0.05 * (1 if p > 0 else -1)))
        else:
            c = r3 if s > 0 else -r3
            pts.append((c + (s - c) * inset, p * inset))
    for (a, b), (c, d) in zip(pts, pts[1:]):
        l = math.dist((a, b), (c, d))
        f = along(fr, a, b, math.degrees(math.atan2(d - b, c - a)))
        add_block(model, f, -0.018, l + 0.018, -0.018, 0.018, 0.0, 0.15,
                  concrete, side_shader=face)
    return model


SITES = {
    "shopping_mall": Site("shopping_mall", MALL_DIMS, shopping_mall, MALL),
    "car_dealer": Site("car_dealer", MALL_DIMS, car_dealer, DEALER),
    "Moebelhaus": Site("moebelhaus", STORE_DIMS, furniture_store, STORE),
    "MaterialsWholesales": Site("materialswholesales", YARD_DIMS,
                                materials_wholesale, YARD, winter=True),
    "modern_fuel_station": Site("modern_fuel_station", FUEL_DIMS,
                                modern_fuel_station, FUEL),
    "TANKE1": Site("tanke1", COLUMN_DIMS, green_station),
    "TANKE2": Site("tanke2", COLUMN_DIMS, red_station),
    "Simutrans_Fried_Chicken": Site(
        "simutrans_fried_chicken", COLUMN_DIMS, fried_chicken, winter=True,
        phases=BUCKET_PHASES, frame_ms=250),
    "waste_disposal": Site("waste_disposal", COLUMN_DIMS, waste_disposal),
}


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
