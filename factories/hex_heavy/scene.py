"""3D models of pak128's steel mill, car assembly plant, electronics
factory, classical goods factory and ethanol plant for the hex grid.

    python3 -m factories.hex_heavy.scene
    python3 -m factories.hex_heavy.scene --preview sheet.png
"""
from __future__ import annotations

import math
import random
from pathlib import Path

from tools.threed.building_kit import add_beam, ground, plot_corners, wall_quad
from tools.threed.factory_kit import (
    chimney, crate_stack, fence, fence_round, lattice_tower)
from tools.threed.props import (
    CAR_PAINT, along, cross_lines, dock_door, fir, flag, flat_block, leafy,
    motorcar, parked, person, pipe, pitched, plot_of, rect, ring_solid,
    roof_units, shade, shrub, silo, steel_tank, street_lamp, terrain, truck,
    vaulted, wall_sign)
from tools.threed.render import GLASS as GLAZED
from tools.threed.render import METAL, Model
from tools.threed.sites import Site, main
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_spheroid)
from tools.threed.textures import (
    curtain, felt, masonry, render_coat, seams, sheeting, weathered, windows,
    yard)

FACTORIES_DIR = Path(__file__).resolve().parent.parent

GLASS = (62, 80, 108)
WHITE = (232, 230, 222)
LINE = (224, 222, 210)
ASPHALT = (74, 74, 78)
GRASS = (92, 128, 58)
STEEL = (120, 124, 130)
SOOTY = (52, 46, 44)


# --- Steel mill ---------------------------------------------------------------

MILL_DIMS = (4, 4)
MILL = plot_of(MILL_DIMS)
IRON = (116, 88, 84)
RUST = (134, 72, 48)
GRIME = (76, 62, 62)
RAIL_RED = (150, 52, 48)


def furnace_steel(colour=IRON):
    return weathered(colour, shade(RUST, 0.85), size=0.16, share=0.4)


def drum(model, fr, s, p, r0, r1, z0, z1, colour=IRON, n=18):
    add_frustum(model, fr, s, p, r0, r1, z0, z1, colour, n=n,
                side_shader=furnace_steel(colour))


def hot_stove(model, fr, s, p, r, h):
    """A tall domed regenerator, hooped."""
    drum(model, fr, s, p, r, r, 0.0, h)
    add_spheroid(model, fr, s, p, h, r, shade(IRON, 1.1), rise=0.8, dome=True,
                 rings=5, n=18)
    for k in range(1, 5):
        z = h * k / 5
        add_frustum(model, fr, s, p, r * 1.03, r * 1.03, z - 0.01, z + 0.01,
                    GRIME, n=18)
    add_frustum(model, fr, s, p, 0.04, 0.04, h + r * 0.75, h + r * 0.95, GRIME,
                n=8)


def catwalk(model, fr, s, p, r, z):
    """A railed platform round a tank."""
    add_frustum(model, fr, s, p, r, r, z, z + 0.02, shade(GRIME, 1.2), n=16)
    ring = [(s + r * math.cos(k * math.pi / 6), p + r * math.sin(k * math.pi / 6))
            for k in range(12)]
    for a, b in zip(ring, ring[1:] + ring[:1]):
        add_beam(model, fr.world(*a, z), fr.world(*a, z + 0.08), 0.01, RAIL_RED)
        add_beam(model, fr.world(*a, z + 0.08), fr.world(*b, z + 0.08), 0.01,
                 RAIL_RED)


def track(model, fr, s0, s1, p):
    """A siding: sleepers and two rails."""
    n = round((s1 - s0) / 0.07)
    for k in range(n):
        s = s0 + (k + 0.5) * (s1 - s0) / n
        add_block(model, fr, s - 0.014, s + 0.014, p - 0.08, p + 0.08, 0.0,
                  0.012, (84, 66, 52))
    for q in (-0.047, 0.047):
        add_block(model, fr, s0, s1, p + q - 0.006, p + q + 0.006, 0.012,
                  0.026, (150, 146, 142))


def wagon(model, fr, s, p, colour, load=None, *, a=0.0, z=0.026):
    f = along(fr, s, p, a)
    for ds in (-0.09, 0.09):
        for q in (-0.05, 0.05):
            add_block(model, f, ds - 0.022, ds + 0.022, q - 0.008, q + 0.008, z,
                      z + 0.035, (44, 42, 42))
    ring_solid(model, f, rect(-0.13, 0.13, -0.055, 0.055), z + 0.035,
               rect(-0.15, 0.15, -0.068, 0.068), z + 0.13, load or colour,
               side_color=colour)


def heap_of(model, fr, s, p, r, h, colour):
    paint = yard(fr, colour, blotch=0.4, grain=0.3)
    terrain(model, along(fr, s, p),
            lambda a, b: h * max(0.0, 1 - math.hypot(a, b) / r) ** 0.8,
            -r, r, -r, r, 10, 10, paint)


def viaduct(model, fr, points, z0, z1, w=0.15):
    """The ore road: a ramp on red posts through frame `points`, rising
    from `z0` to `z1`, railed on both sides."""
    total = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    n, run = len(points), 0.0
    sides = []
    for k, (s, p) in enumerate(points):
        a, b = points[max(k - 1, 0)], points[min(k + 1, n - 1)]
        d = math.dist(a, b)
        ns, np_ = -(b[1] - a[1]) / d, (b[0] - a[0]) / d
        if k:
            run += math.dist(points[k - 1], (s, p))
        z = z0 + (z1 - z0) * run / total
        sides.append(((s + ns * w, p + np_ * w), (s - ns * w, p - np_ * w), z))
    deck = yard(fr, (148, 140, 130), blotch=0.3)
    for (l0, r0, za), (l1, r1, zb) in zip(sides, sides[1:]):
        below = fr.world(*l0, -1.0)
        add_face(model, [fr.world(*l0, za), fr.world(*r0, za),
                         fr.world(*r1, zb), fr.world(*l1, zb)], (148, 140, 130),
                 outward=below, shader=deck)
        mid = fr.world((l0[0] + r0[0]) / 2, (l0[1] + r0[1]) / 2, za)
        for a, b in ((l0, l1), (r0, r1)):
            add_face(model, [fr.world(*a, max(za - 0.07, 0)),
                             fr.world(*b, max(zb - 0.07, 0)),
                             fr.world(*b, zb), fr.world(*a, za)], RAIL_RED,
                     outward=mid)
            add_beam(model, fr.world(*a, za + 0.07), fr.world(*b, zb + 0.07),
                     0.012, RAIL_RED)
            add_beam(model, fr.world(*a, za), fr.world(*a, za + 0.07), 0.012,
                     RAIL_RED)
            if za > 0.12:
                add_beam(model, fr.world(*a, 0), fr.world(*a, za - 0.05), 0.035,
                         shade(RAIL_RED, 0.8))
    return sides


def steel_mill():
    model = Model()
    fr, hs, hp = MILL
    ground(model, yard(fr, (112, 100, 92), blotch=0.42, discs=(
        (-1.6, -1.6, 0.65, (62, 60, 60)), (0.2, -1.4, 0.6, (128, 92, 62)),
        (2.0, 0.8, 0.7, (92, 104, 66)), (-0.3, 0.3, 1.4, (92, 80, 76)),
        (2.45, -1.6, 0.4, (92, 104, 66)))), MILL_DIMS,
        plot_corners(fr, hs, hp))
    # Coal and ore, the elevated road that brings them round the front.
    heap_of(model, fr, -1.75, -1.6, 0.5, 0.42, (56, 54, 56))
    heap_of(model, fr, -1.15, -1.75, 0.34, 0.26, (56, 54, 56))
    heap_of(model, fr, 0.0, -1.0, 0.42, 0.34, (170, 112, 60))
    path = [(-1.05, -1.95), (-0.45, -1.95), (0.15, -1.95), (0.75, -1.93),
            (1.3, -1.8), (1.72, -1.5), (1.95, -1.05), (2.0, -0.5),
            (2.0, 0.1), (2.0, 0.7), (2.0, 1.3), (2.0, 1.95)]
    sides = viaduct(model, fr, path, 0.42, 0.02)
    for k, i in enumerate((1, 2, 3)):
        (l, r, z) = sides[i]
        wagon(model, fr, (l[0] + r[0]) / 2, (l[1] + r[1]) / 2,
              (156, 92, 50) if k else (70, 96, 150), (96, 62, 44), z=z)
    # Blast furnace: hearth, bosh, stack and throat, the skip hoist up
    # its flank, the downcomer to the dust catcher.
    fs, fp = -0.55, 0.05
    drum(model, fr, fs, fp, 0.5, 0.46, 0.0, 0.34, GRIME)
    drum(model, fr, fs, fp, 0.33, 0.42, 0.34, 0.6)
    drum(model, fr, fs, fp, 0.42, 0.24, 0.6, 1.4)
    drum(model, fr, fs, fp, 0.24, 0.24, 1.4, 1.52, GRIME)
    drum(model, fr, fs, fp, 0.2, 0.1, 1.52, 1.72)
    for z, r in ((0.62, 0.52), (1.0, 0.42), (1.4, 0.36)):
        catwalk(model, fr, fs, fp, r, z)
    for k in range(6):
        a = k * math.pi / 3 + 0.4
        s, p = fs + 0.5 * math.cos(a), fp + 0.5 * math.sin(a)
        add_beam(model, fr.world(s, p, 0), fr.world(s, p, 1.02), 0.035, GRIME)
    # Hoist: a lattice bridge from the stock house to the throat.
    foot, head = (0.72, -0.72, 0.1), (fs + 0.1, fp - 0.1, 1.62)
    for d in (-0.06, 0.06):
        a = (foot[0] + d, foot[1] + d, foot[2])
        b = (head[0] + d, head[1] + d, head[2])
        for dz in (0.0, 0.1):
            add_beam(model, fr.world(a[0], a[1], a[2] + dz),
                     fr.world(b[0], b[1], b[2] + dz), 0.025, RUST)
        for k in range(14):
            t, u = k / 14, (k + 1) / 14
            q = [x + (y - x) * t for x, y in zip(a, b)]
            w = [x + (y - x) * u for x, y in zip(a, b)]
            add_beam(model, fr.world(*q),
                     fr.world(w[0], w[1], w[2] + 0.1), 0.012, RUST)
    # Off-gas: up from the throat, over and down.
    pipe(model, fr, ((fs, fp, 1.7), (fs, fp, 1.98), (fs - 0.15, fp + 0.35, 2.05),
                     (fs - 0.3, fp + 0.85, 1.9), (fs - 0.3, fp + 0.95, 1.25)),
         0.12, IRON, material=None)
    ds, dp = fs - 0.3, fp + 0.95
    drum(model, fr, ds, dp, 0.08, 0.24, 1.05, 1.25)
    drum(model, fr, ds, dp, 0.24, 0.24, 0.55, 1.05)
    drum(model, fr, ds, dp, 0.24, 0.07, 0.25, 0.55)
    for k in range(4):
        a = k * math.pi / 2 + 0.6
        add_beam(model, fr.world(ds + 0.2 * math.cos(a), dp + 0.2 * math.sin(a), 0),
                 fr.world(ds + 0.22 * math.cos(a), dp + 0.22 * math.sin(a), 0.65),
                 0.03, GRIME)
    # Three hot stoves along the right, their main, the stack.
    for k in range(3):
        hot_stove(model, fr, -1.9 + 0.55 * k, 1.75, 0.22, 1.12)
    pipe(model, fr, ((-2.05, 1.42, 0.5), (0.15, 1.42, 0.5), (0.15, 0.4, 0.42),
                     (fs + 0.3, fp + 0.2, 0.42)), 0.09, IRON, material=None)
    for s in (-1.7, -0.9, -0.1):
        add_beam(model, fr.world(s, 1.42, 0), fr.world(s, 1.42, 0.5), 0.035,
                 GRIME)
    pipe(model, fr, ((ds, dp, 0.8), (-0.5, 1.75, 0.8), (-0.2, 1.75, 1.2),
                     (0.02, 1.75, 1.2), (0.02, 1.75, 0.8)), 0.075, IRON,
         material=None)
    drum(model, fr, 0.02, 1.75, 0.16, 0.16, 0.0, 0.8)
    add_spheroid(model, fr, 0.02, 1.75, 0.8, 0.16, IRON, dome=True, rings=4,
                 n=14)
    mouth = chimney(model, fr, -1.75, 0.35, 2.45, r0=0.12, r1=0.085,
                    color=(92, 74, 72))
    for z in (0.8, 1.4, 2.0):
        add_frustum(model, fr, -1.75, 0.35, 0.115, 0.112, z, z + 0.025, GRIME,
                    n=12)
    # Coal and coke silos before the hoist.
    for s, p in ((0.35, -0.95), (1.12, -0.62)):
        drum(model, fr, s, p, 0.21, 0.21, 0.0, 0.85)
        add_frustum(model, fr, s, p, 0.23, 0.05, 0.85, 1.0, GRIME, n=18)
        for z in (0.2, 0.4, 0.6, 0.8):
            add_frustum(model, fr, s, p, 0.218, 0.218, z, z + 0.015, GRIME,
                        n=18)
    # Cast house over the tap hole: grimy sheeting, open at the front
    # where the iron runs, glowing.
    wall = sheeting(fr, (134, 126, 124), pitch=0.06, rust=RUST)
    c0, c1, p0, p1 = -0.1, 1.15, 0.05, 1.05
    pitched(model, fr, c0, c1, p0, p1, 0.66, 0.92, wall, (92, 84, 84),
            wall_colour=(134, 126, 124), tiles=seams)
    wall_quad(model, fr, (c1, p0 + 0.12), (c1, p1 - 0.12), 0.0, 0.46, 0.008,
              (48, 36, 34), (-1, 0))
    wall_quad(model, fr, (c1, 0.38), (c1, 0.72), 0.0, 0.3, 0.012,
              (196, 74, 24), (-1, 0))
    wall_quad(model, fr, (c1, 0.46), (c1, 0.64), 0.0, 0.2, 0.016,
              (255, 196, 84), (-1, 0))
    add_block(model, fr, c1, c1 + 0.32, 0.52, 0.58, 0.0, 0.014, (255, 150, 40))
    add_frustum(model, fr, c1 + 0.38, 0.55, 0.07, 0.09, 0.0, 0.12, GRIME, n=12,
                top_shader=None)
    add_frustum(model, fr, c1 + 0.38, 0.55, 0.075, 0.075, 0.12, 0.124,
                (255, 176, 60), n=12)
    for p in (0.12, 0.98):
        add_beam(model, fr.world(c1 + 0.05, p, 0), fr.world(c1 + 0.05, p, 0.6),
                 0.03, GRIME)
    # Engine house in brick, a shed, the siding with its hoppers.
    pitched(model, fr, -2.45, -1.8, -0.85, -0.25, 0.72, 1.02,
            windows(fr, masonry(fr, (136, 96, 82)), GLASS, (170, 150, 136),
                    t=0.2, z=0.36, w=0.4, h=0.5, sill=0.3), (104, 92, 92),
            wall_colour=(136, 96, 82))
    pitched(model, fr, -2.5, -2.1, 0.75, 1.35, 0.3, 0.42,
            sheeting(fr, (168, 164, 158), rust=RUST), (150, 148, 146),
            wall_colour=(168, 164, 158), tiles=seams)
    track(model, fr, 0.4, 2.7, 1.55)
    track(model, fr, 0.4, 2.7, 1.86)
    for s, c in ((0.65, (62, 92, 150)), (1.0, (62, 92, 150))):
        wagon(model, fr, s, 1.55, c, (60, 56, 56))
    wagon(model, fr, 2.35, 1.86, (150, 90, 52), (150, 90, 52))
    truck(model, fr, 1.6, 1.05, a=90, cab=(60, 92, 150), load="tipper",
          colour=(110, 96, 88))
    for s, p, h in ((-2.45, 1.95, 0.6), (2.5, -1.95, 0.55), (2.5, 0.95, 0.5)):
        leafy(model, fr, s, p, h, colour=(112, 112, 54))
    for s, p in ((2.5, -0.9), (2.5, 0.25), (-0.9, -1.45), (-2.5, 0.2)):
        shrub(model, fr, s, p, 0.09, colour=(112, 116, 58))
    for s, p in ((1.6, -0.35), (1.62, 1.28), (-2.3, 0.45)):
        street_lamp(model, fr, s, p, 0.5)
    fence(model, [(fr.world(-hs + 0.06, -hp + 0.06, 0)[:2],
                   fr.world(-hs + 0.06, hp - 0.06, 0)[:2]),
                  (fr.world(-hs + 0.06, -hp + 0.06, 0)[:2],
                   fr.world(hs - 0.06, -hp + 0.06, 0)[:2])], (110, 90, 80),
          h=0.1)
    return model, mouth


# --- Car assembly plant -------------------------------------------------------

CARS_DIMS = (5, 5)
CARS = plot_of(CARS_DIMS)
CREAM = (226, 216, 158)
BLUE = (36, 82, 150)


def car_assembly_plant():
    model = Model()
    fr, hs, hp = CARS
    rows = [(1.35 + 0.28 * k, -1.35) for k in range(4)]
    lines = [(s, -3.2, s, 0.6, 0.016, LINE) for s, _ in rows]
    lines += cross_lines(0.78, -0.95, 9, 0.21, 0.13)
    lines += [(0.95, -3.35, 0.95, 1.2, 0.02, (200, 176, 70)),
              (1.0, 2.0, 2.5, 2.0, 0.02, (200, 176, 70))]
    lines += cross_lines(-0.2, 2.62, 3, 0.26, 0.4, (224, 184, 50))
    ground(model, yard(fr, ASPHALT, zones=(
        (0.3, 0.64, -1.1, 1.0, GRASS), (0.62, 0.95, 1.05, 1.75, GRASS)),
        lines=lines, blotch=0.35), CARS_DIMS, plot_corners(fr, hs, hp))
    fence_round(model, plot_corners(fr, hs, hp, 0.05), (178, 182, 186), h=0.1)
    ribs = sheeting(fr, CREAM, pitch=0.055, depth=0.12)
    glazed = windows(fr, ribs, (96, 130, 164), WHITE, t=0.16, z=0.34, z0=0.04,
                     w=0.8, h=0.5, sill=0.3, top=0.7)
    # The press shop across the back and its wing down the left, the
    # tall body shop, the offices before it.
    grey = (112, 112, 112)

    def shed(s0, s1, p0, p1, top, wall=ribs):
        flat_block(model, fr, s0, s1, p0, p1, top, wall, roof=grey,
                   wall_colour=CREAM, trim=(238, 232, 196))
        add_block(model, fr, s0 - 0.008, s1 + 0.008, p0 - 0.008, p1 + 0.008,
                  top - 0.1, top - 0.03, BLUE)
    shed(-2.45, -1.5, -3.3, 3.3, 0.52)
    shed(-1.5, 0.75, -3.3, -2.55, 0.46)
    shed(-1.5, 0.2, -0.95, 2.4, 0.66)
    shed(-1.35, -0.1, -0.35, 2.3, 1.05)
    shed(-0.1, 0.3, -1.1, 1.0, 0.66, glazed)
    for k in range(4):
        vaulted(model, fr, -1.2 + 0.46 * k, -0.85 + 0.46 * k, -3.02, -2.82, 0.5,
                0.06, None, (206, 210, 212), wall_colour=(206, 210, 212))
    for k in range(7):
        add_block(model, fr, -2.1, -1.85, -2.6 + 0.85 * k, -2.2 + 0.85 * k,
                  0.52, 0.58, (150, 176, 198), side_color=(190, 194, 196))
    wall_sign(model, fr, "SIMUCARS", (0.95, -0.1), "p", 1, 0.78, dot=0.03,
              ink=(30, 34, 44), board=(236, 228, 178), bold=True)
    wall_sign(model, fr, "ASSEMBLY PLANT", (-0.05, 0.3), "p", 1, 0.585,
              dot=0.014, ink=WHITE, board=BLUE, bold=True)
    roof_units(model, fr, ((-0.9, 0.3), (-0.6, 1.8), (-1.0, 1.4)), 1.05,
               size=0.1)
    roof_units(model, fr, ((-1.9, 2.9), (0.1, -0.6)), 0.66, size=0.08)
    for q in (0.6, 1.0):
        add_frustum(model, fr, -0.75, q, 0.05, 0.05, 1.05, 1.2, (96, 82, 64),
                    n=10)
    # Paint silos in the corner, a road tanker under them.
    for k in range(3):
        s = -1.2 + 0.32 * k
        for a, b in ((-0.08, 0.08), (0.08, 0.08), (0.08, -0.08), (-0.08, -0.08)):
            add_beam(model, fr.world(s + a, -2.3 + b, 0),
                     fr.world(s + a, -2.3 + b, 0.25), 0.018, (200, 170, 60))
        silo(model, fr, s, -2.3, 0.13, 0.78, (236, 236, 232), z0=0.22,
             cone=0.6, n=14, bands=2)
        add_frustum(model, fr, s, -2.3, 0.02, 0.13, 0.1, 0.22, (200, 200, 196),
                    n=14)
    truck(model, fr, -0.6, -1.95, cab=WHITE, load="tank", length=0.5)
    # Docks on the right with artics backed up to them.
    for k in range(3):
        p = 2.62 + 0.26 * k
        dock_door(model, fr, (-1.5, p - 0.0), (-1.5, p + 0.2), (-1, 0), h=0.24)
        if k != 1:
            truck(model, fr, -1.12, p + 0.1, a=0, length=0.62,
                  cab=((60, 110, 176), WHITE, (60, 110, 176))[k],
                  colour=(210, 214, 220))
    dock_door(model, fr, (0.75, -3.15), (0.75, -2.72), (-1, 0), h=0.3)
    # Flags of the export markets before the offices.
    nations = (((206, 40, 44), WHITE, (206, 40, 44)),
               ((40, 130, 70), WHITE, (206, 44, 50)),
               ((36, 34, 34), (206, 40, 44), (232, 190, 50)),
               (WHITE, (206, 40, 44), WHITE), ((40, 70, 150), WHITE),
               ((40, 70, 150), (232, 200, 60)), (WHITE, (206, 40, 44)),
               ((40, 70, 150), WHITE, (206, 40, 44)))
    for k, st in enumerate(nations):
        flag(model, fr, 0.42, -0.95 + 0.26 * k, 0.6, st, a=60, w=0.13, fh=0.08)
    for k, p in enumerate((-0.8, -0.25, 0.3, 0.85)):
        fir(model, fr, 0.54, p, 0.24, seed=k)
    for p in (1.15, 1.4, 1.65):
        fir(model, fr, 0.8, p, 0.3)
    parked(model, fr, [(0.8, -0.85 + 0.21 * k) for k in (0, 1, 3, 5, 6, 8)],
           seed=2)
    # New cars on the lot, row on row, a transporter loading.
    rng = random.Random(6)
    for i in range(2):
        for j in range(17):
            if rng.random() < 0.12:
                continue
            motorcar(model, fr, 1.46 + 0.43 * i, -3.15 + 0.215 * j,
                     CAR_PAINT[rng.randrange(len(CAR_PAINT))],
                     kind=("saloon", "estate")[i % 2])
    for j in range(15):
        motorcar(model, fr, 2.32, -3.15 + 0.215 * j,
                 CAR_PAINT[(j // 2) % len(CAR_PAINT)])
    f = along(fr, 1.5, 1.35, 180)
    truck(model, fr, 1.5, 1.35, a=180, cab=(60, 110, 176), load="flat",
          length=0.62)
    for x in (-0.29, 0.13):
        for q in (-0.066, 0.066):
            add_beam(model, f.world(x, q, 0.05), f.world(x, q, 0.17), 0.014,
                     BLUE)
    for q in (-0.066, 0.066):
        add_beam(model, f.world(-0.29, q, 0.165), f.world(0.13, q, 0.165),
                 0.018, BLUE)
    add_block(model, f, -0.29, 0.13, -0.06, 0.06, 0.155, 0.165, (120, 130, 150))
    for x, c in ((-0.18, (206, 60, 50)), (0.04, (58, 130, 76))):
        add_block(model, f, x - 0.095, x + 0.095, -0.05, 0.05, 0.175, 0.205, c)
        add_block(model, f, x - 0.055, x + 0.03, -0.043, 0.043, 0.205, 0.235,
                  (66, 84, 106))
        add_block(model, f, x - 0.05, x + 0.025, -0.043, 0.043, 0.235, 0.242, c)
    truck(model, fr, 0.55, 2.75, a=25, cab=WHITE, colour=(224, 224, 220))
    truck(model, fr, 1.5, 2.55, a=80, cab=(150, 154, 160),
          colour=(224, 224, 220))
    # Gate at the front right.
    flat_block(model, fr, 2.2, 2.4, 1.75, 1.95, 0.2, windows(
        fr, WHITE, GLASS, BLUE, t=0.12, z=0.22, w=0.6, h=0.4, sill=0.4),
        roof=(90, 92, 96))
    add_beam(model, fr.world(2.35, 2.0, 0.09), fr.world(2.35, 2.6, 0.09), 0.02,
             (210, 50, 44))
    for s, p in ((1.2, -2.2), (1.2, 0.2), (2.45, 1.4), (1.1, 3.2),
                 (0.95, 1.9)):
        street_lamp(model, fr, s, p, 0.5)
    return model, None


# --- Electronics factory ------------------------------------------------------

CHIPS_DIMS = (5, 5)
CHIPS = plot_of(CHIPS_DIMS)
PANEL = (206, 206, 202)


def panels(fr, colour=PANEL):
    """Precast concrete slabs, their joints showing."""
    coat = render_coat(fr, colour, stain=0.08)

    def shader(wx, wy, sx, sy, wz):
        rgb, keep = coat(wx, wy, sx, sy, wz)
        s, p = fr.local(wx, wy)
        joint = (((s + p) / 0.24) % 1.0 < 0.07) | ((wz / 0.24) % 1.0 < 0.07)
        rgb[joint] *= 0.84
        return rgb, keep
    shader.wants_z = True
    return shader


def solar(model, fr, s, p, rows, cols, z):
    for i in range(rows):
        for j in range(cols):
            a, b = s + 0.24 * i, p + 0.17 * j
            pts = [(a, b, z + 0.12), (a + 0.19, b, z + 0.03),
                   (a + 0.19, b + 0.155, z + 0.03), (a, b + 0.155, z + 0.12)]
            add_face(model, [fr.world(*q) for q in pts], (74, 122, 184),
                     outward=fr.world(a, b, z - 1))
            add_face(model, [fr.world(a, b, z), fr.world(a, b + 0.155, z),
                             fr.world(a, b + 0.155, z + 0.12),
                             fr.world(a, b, z + 0.12)], (110, 114, 120),
                     outward=fr.world(a + 1, b, z))


def electronics_factory():
    model = Model()
    fr, hs, hp = CHIPS
    bays = cross_lines(1.35, -2.75, 7, 0.22, 0.17)
    bays += cross_lines(2.0, -2.75, 7, 0.22, 0.17)
    ground(model, yard(fr, (128, 118, 104), blotch=0.3, zones=(
        (-hs, 0.2, 2.95, 3.5, (124, 140, 78)), (2.2, hs, -0.6, 3.5,
                                                (124, 140, 78)),
        (-hs, hs, -3.5, -3.1, (124, 140, 78))), lines=bays), CHIPS_DIMS,
        plot_corners(fr, hs, hp))
    wall = panels(fr)
    win = windows(fr, wall, (84, 108, 134), (150, 152, 154), t=0.22, z=0.3,
                  z0=0.05, w=0.74, h=0.42, sill=0.36)

    def block(s0, s1, p0, p1, top, paint, z0=0.0):
        flat_block(model, fr, s0, s1, p0, p1, top, paint, z0=z0,
                   roof=(116, 122, 120), wall_colour=PANEL, parapet=0.05)
    # The tower: a glazed corner notch and a glazed crown.
    glass = curtain(fr, (110, 144, 176), (196, 196, 192), t=0.13, z=0.15)
    block(-2.2, -0.9, -2.45, -1.15, 2.1, wall)
    crown = curtain(fr, (96, 130, 164), (196, 196, 192), t=0.13, z=0.13,
                    z0=1.66)
    for s, a, b in ((-0.9, -2.43, -1.17),):
        add_face(model, [fr.world(s + 0.008, a, 1.66), fr.world(s + 0.008, b, 1.66),
                         fr.world(s + 0.008, b, 2.06), fr.world(s + 0.008, a, 2.06)],
                 (96, 130, 164), outward=fr.world(-1.5, -1.8, 1.8),
                 shader=crown, material=GLAZED)
        add_face(model, [fr.world(s + 0.012, a + 0.1, 0.42),
                         fr.world(s + 0.012, a + 0.62, 0.42),
                         fr.world(s + 0.012, a + 0.62, 1.66),
                         fr.world(s + 0.012, a + 0.1, 1.66)], (96, 130, 164),
                 outward=fr.world(-1.5, -1.8, 1.0), shader=glass,
                 material=GLAZED)
    for p in (-2.45, -1.15):
        side = 1 if p > -2 else -1
        q = p + side * 0.008
        add_face(model, [fr.world(-2.18, q, 1.66), fr.world(-0.92, q, 1.66),
                         fr.world(-0.92, q, 2.06), fr.world(-2.18, q, 2.06)],
                 (96, 130, 164), outward=fr.world(-1.5, -1.8, 1.8),
                 shader=crown, material=GLAZED)
        add_face(model, [fr.world(-1.5, q, 0.1), fr.world(-0.98, q, 0.1),
                         fr.world(-0.98, q, 1.66), fr.world(-1.5, q, 1.66)],
                 (96, 130, 164), outward=fr.world(-1.5, -1.8, 1.0),
                 shader=glass, material=GLAZED)
    add_frustum(model, fr, -1.6, -1.8, 0.03, 0.012, 2.1, 2.95, (204, 206, 208),
                n=8)
    for z in (2.6, 2.75):
        add_beam(model, fr.world(-1.6, -1.92, z), fr.world(-1.6, -1.68, z),
                 0.014, (190, 60, 50))
        add_beam(model, fr.world(-1.72, -1.8, z), fr.world(-1.48, -1.8, z),
                 0.014, (190, 60, 50))
    roof_units(model, fr, ((-1.9, -2.1), (-1.2, -1.5)), 2.1)
    # Entrance hall and the low link to the works.
    block(-0.9, -0.55, -2.2, -1.4, 0.42, win)
    wall_quad(model, fr, (-0.55, -1.95), (-0.55, -1.65), 0.0, 0.26, 0.01,
              (70, 100, 130), (-1, 0))
    block(-1.7, -1.1, -1.15, -0.4, 0.5, win)
    # The works: a two-storey front block, the long hall behind it.
    block(0.75, 2.1, -0.4, 0.75, 0.92, win)
    block(-1.7, 0.75, -0.4, 0.75, 0.7, win)
    block(-1.7, 2.1, 0.75, 2.8, 0.52, win)
    for k in range(3):
        block(-1.45 + 1.2 * k, -0.7 + 1.2 * k, 1.3, 2.3, 0.62, wall, z0=0.5)
    solar(model, fr, 0.95, -0.25, 4, 5, 0.92)
    solar(model, fr, -1.4, -0.2, 4, 5, 0.7)
    solar(model, fr, -0.3, -0.2, 4, 5, 0.7)
    wall_sign(model, fr, "ELECTRONICS", (0.17, 2.1), "p", 1, 0.76, dot=0.019,
              ink=(196, 40, 36), board=PANEL, bold=True)
    # Ducts over the hall roof.
    for s in (-0.55, 0.65):
        pipe(model, fr, ((s, 0.9, 0.52), (s, 0.9, 0.7), (s, 2.62, 0.7),
                         (s, 2.62, 0.52)), 0.075, (196, 198, 198))
    pipe(model, fr, ((-1.6, 1.05, 0.62), (1.95, 1.05, 0.62)), 0.06,
         (196, 198, 198))
    for k in range(5):
        add_frustum(model, fr, 1.6, 1.35 + 0.2 * k, 0.06, 0.06, 0.5, 0.72,
                    (206, 208, 208), n=10)
    for p in (1.2, 1.6, 2.0):
        dock_door(model, fr, (2.1, p), (2.1, p + 0.28), (-1, 0), h=0.26)
    truck(model, fr, 2.36, 1.72, a=90, cab=(70, 130, 190), colour=WHITE)
    # Car park and lorry yard.
    spots = [(1.35, -2.64 + 0.22 * k) for k in (0, 1, 3, 4, 6)]
    spots += [(2.0, -2.64 + 0.22 * k) for k in (0, 2, 3, 5)]
    parked(model, fr, spots, seed=5)
    truck(model, fr, -2.1, 0.25, a=90, cab=(70, 130, 190), colour=WHITE,
          length=0.6)
    truck(model, fr, -2.1, 1.4, a=90, cab=(190, 50, 44), colour=WHITE,
          length=0.6)
    for s in (0.7, 1.68, 2.4):
        street_lamp(model, fr, s, -2.95, 0.5, a=90)
    for s, p in ((-2.2, -0.6), (-2.2, 2.2), (2.35, -0.6)):
        street_lamp(model, fr, s, p, 0.5)
    for k, (s, p) in enumerate(((0.3, -3.2), (-0.5, -3.25), (2.35, 0.1),
                                (2.35, 0.9), (-1.0, 3.15), (0.2, 3.2),
                                (1.4, 3.15), (-2.3, -3.2))):
        leafy(model, fr, s, p, 0.45, seed=k)
    flat_block(model, fr, 2.2, 2.42, -1.15, -0.92, 0.2, win, roof=(90, 92, 96))
    add_beam(model, fr.world(2.42, -1.2, 0.09), fr.world(2.42, -1.75, 0.09),
             0.02, (210, 50, 44))
    # Concrete wall round it all, a gap at the gate.
    w = 0.035
    conc = render_coat(fr, (208, 208, 204))
    a, b = hs - 0.04, hp - 0.04
    for q in ((-a, a, -b, -b + w), (-a, a, b - w, b), (-a, -a + w, -b, b),
              (a - w, a, -b, -1.8), (a - w, a, -0.85, b)):
        add_block(model, fr, *q, 0.0, 0.1, (218, 218, 214), side_shader=conc)
    return model, None


# --- Classical goods factory --------------------------------------------------

GOODS_DIMS = (3, 3)
GOODS = plot_of(GOODS_DIMS)
OLD_BRICK = (162, 100, 72)


def arched_door(model, fr, p, s, w, h, colour, surround=(186, 160, 134)):
    """A round-headed gate in the wall facing `+s` at `s`."""
    for k, c, off in ((w + 0.035, surround, 0.01), (w, colour, 0.018)):
        wall_quad(model, fr, (s, p - k), (s, p + k), 0.0, h, off, c, (-1, 0))
        n = 8
        pts = [(p + k * math.cos(math.pi * i / n), h + k * math.sin(
            math.pi * i / n)) for i in range(n + 1)]
        for i in range(0, n, 2):
            add_face(model, [fr.world(s + off, p, h),
                             *[fr.world(s + off, *q) for q in pts[i:i + 3]]], c,
                     outward=fr.world(s - 1, p, h))


def classical_goods():
    model = Model()
    fr, hs, hp = GOODS
    ground(model, yard(fr, (92, 90, 90), blotch=0.3, zones=(
        (-2.0, 2.0, -1.74, -1.55, (150, 146, 138)),
        (1.86, 2.0, -1.74, 1.74, (150, 146, 138))),
        lines=cross_lines(1.6, -1.35, 6, 0.21, 0.16)),
           GOODS_DIMS, plot_corners(fr, hs, hp))
    brick = masonry(fr, OLD_BRICK)
    front = windows(fr, brick, (132, 156, 190), (206, 196, 180), t=0.2, z=0.3,
                    z0=0.02, w=0.52, h=0.52, sill=0.28)
    # Four storeys round the yard corner; the front stands forward left.
    top = 1.24
    stone = (196, 182, 160)
    for s0, s1, p0, p1 in ((-1.8, 0.35, -1.45, 0.05), (-1.8, 0.05, 0.05, 1.55)):
        flat_block(model, fr, s0, s1, p0, p1, top, front, roof=(134, 126, 114),
                   wall_colour=OLD_BRICK, trim=stone, parapet=0.06)
        for z, h in ((0.3, 0.025), (top - 0.07, 0.04)):
            add_block(model, fr, s0 - 0.012, s1 + 0.012, p0 - 0.012, p1 + 0.012,
                      z, z + h, stone)
    for p in (-1.42, -0.7, 0.02):
        add_block(model, fr, 0.35, 0.385, p - 0.035, p + 0.035, 0, top + 0.12,
                  shade(OLD_BRICK, 0.9), side_shader=brick)
    # Saw-toothed penthouse with its red roof, sheds, three dust
    # collectors at the back.
    pitched(model, along(fr, 0, 0, 90), -1.15, -0.25, 0.1, 0.9, top + 0.3,
            top + 0.58, windows(fr, brick, (132, 156, 190), stone, t=0.18,
                                z=0.3, z0=top, w=0.5, h=0.5, sill=0.3),
            (158, 46, 42), z0=top, wall_colour=OLD_BRICK, tiles=seams)
    for k in range(3):
        p = 0.35 + 0.42 * k
        for a, b in ((-0.09, 0.09), (0.09, 0.09), (0.09, -0.09), (-0.09, -0.09)):
            add_beam(model, fr.world(-1.35 + a, p + b, top),
                     fr.world(-1.35 + a, p + b, top + 0.22), 0.02, GRIME)
        add_frustum(model, fr, -1.35, p, 0.04, 0.16, top + 0.08, top + 0.24,
                    (116, 74, 68), n=14, material=METAL)
        add_frustum(model, fr, -1.35, p, 0.16, 0.16, top + 0.24, top + 0.6,
                    (122, 78, 72), n=14,
                    side_shader=weathered((126, 82, 76), RUST, share=0.35))
        add_frustum(model, fr, -1.35, p, 0.17, 0.05, top + 0.6, top + 0.7,
                    (104, 66, 60), n=14)
        pipe(model, fr, ((-1.35, p, top + 0.7), (-1.35, p, top + 0.78),
                         (-1.05, p, top + 0.7), (-1.05, p, top)), 0.045,
             (150, 150, 148))
    for k in range(3):
        steel_tank(model, fr, -1.55, -1.2 + 0.26 * k, 0.1, top + 0.36,
                   (218, 218, 214), z0=top, ladder=False)
    roof_units(model, fr, ((-0.35, 0.6), (-0.25, 1.2)), top, size=0.08)
    add_block(model, fr, -0.5, -0.1, -1.3, -0.95, top, top + 0.16, stone,
              top_shader=felt(fr, (110, 106, 100)))
    wall_sign(model, fr, "KUBES & CO", (0.8, 0.05), "p", 1, 0.98, dot=0.024,
              ink=(240, 226, 200), board=(92, 54, 42), bold=True)
    # Gates in the re-entrant yard, an ornate front door.
    for p in (0.35, 0.78, 1.2):
        arched_door(model, fr, p, 0.05, 0.13, 0.2, (64, 54, 48))
    arched_door(model, fr, -1.06, 0.35, 0.09, 0.2, (110, 64, 40), stone)
    add_block(model, fr, 0.38, 0.52, -1.22, -0.9, 0.0, 0.035, stone)
    for p, c in ((0.78, (46, 104, 170)), (1.2, (46, 104, 170))):
        truck(model, fr, 0.4, p, cab=c, colour=(170, 40, 38), length=0.46)
    truck(model, fr, 0.95, 0.35, a=70, cab=(90, 130, 190), colour=(120, 150, 196),
          length=0.34)
    crate_stack(model, fr, 0.25, 0.32, n=2, size=0.05)
    crate_stack(model, fr, 0.22, 0.5, n=1, size=0.05)
    parked(model, fr, [(1.6, -1.25 + 0.21 * k) for k in (0, 1, 3, 5)], seed=2,
           kinds=("old", "saloon"))
    motorcar(model, fr, 1.1, 1.15, (120, 80, 180), a=60)
    motorcar(model, fr, 1.05, 1.5, (186, 40, 36), a=70)
    for s, p in ((1.25, -0.35), (1.8, 0.4), (1.75, 1.55), (0.7, 1.62),
                 (0.7, -0.55)):
        street_lamp(model, fr, s, p, 0.5)
    mouth = chimney(model, fr, -1.0, -1.62, 2.1, r0=0.1, r1=0.07,
                    color=(116, 66, 54))
    for k, (s, p) in enumerate(((0.75, -1.1), (0.6, 0.55), (1.35, -0.6))):
        person(model, fr, s, p, k=k)
    return model, mouth


# --- Ethanol plant ------------------------------------------------------------

ETHANOL_DIMS = (3, 3)
ETHANOL = plot_of(ETHANOL_DIMS)
YELLOW_SHEET = (206, 198, 108)
SILVER = (190, 194, 196)


def still(model, fr, s, p, r, h, trays):
    add_frustum(model, fr, s, p, r * 1.25, r * 1.1, 0, 0.12, (150, 150, 146),
                n=14)
    add_frustum(model, fr, s, p, r, r, 0.12, h, SILVER, n=14, material=METAL)
    add_spheroid(model, fr, s, p, h, r, SILVER, dome=True, rings=4, n=14,
                 rise=0.6, material=METAL)
    for k in range(trays):
        z = 0.24 + (h - 0.3) * k / trays
        add_frustum(model, fr, s, p, r * 1.14, r * 1.14, z, z + 0.014,
                    (120, 124, 128), n=14)
    add_beam(model, fr.world(s + r * 1.12, p, 0), fr.world(s + r * 1.12, p, h),
             0.014, (200, 170, 60))


def ethanol_plant():
    model = Model()
    fr, hs, hp = ETHANOL
    ground(model, yard(fr, (156, 154, 148), setts=0.09, zones=(
        (-1.8, 0.75, 0.15, 1.62, (128, 126, 122)),)), ETHANOL_DIMS,
        plot_corners(fr, hs, hp))
    sheet = windows(fr, sheeting(fr, YELLOW_SHEET, pitch=0.045, depth=0.14),
                    (66, 76, 84), (232, 228, 190), t=0.2, z=0.28, z0=0.02,
                    w=0.36, h=0.46, sill=0.34)
    # Mill at the left back, the fermenting house at the front.
    pitched(model, fr, -0.75, 0.15, -1.6, -0.95, 0.82, 1.08, sheet,
            (186, 180, 104), wall_colour=YELLOW_SHEET, tiles=seams)
    pitched(model, along(fr, 0, 0, 90), -0.55, 0.45, -1.75, -0.95, 0.66, 0.96,
            sheet, (186, 180, 104), wall_colour=YELLOW_SHEET, tiles=seams)
    # The sign stands on the front roof's foot.
    wall_sign(model, fr, "ETHANOL", (-0.05, 1.75), "p", 1, 0.44, dot=0.019,
              ink=(236, 238, 220), board=(48, 118, 62))
    for q, s in ((-1.28, -0.45), (-1.28, -0.1)):
        add_frustum(model, fr, s, q, 0.04, 0.04, 1.0, 1.2, (150, 152, 150), n=8)
    # The tank farm: a pump alley between two pairs of rows, in a bund.
    for i in range(4):
        for j in range(3):
            steel_tank(model, fr, -1.52 + 0.56 * i, 0.42 + 0.48 * j,
                       0.215, 0.62 + 0.12 * ((i + j) % 2), SILVER,
                       ladder=j == 0, bands=3, n=18)
    pipe(model, fr, ((-1.75, 0.13, 0.12), (0.75, 0.13, 0.12)), 0.035, SILVER)
    pipe(model, fr, ((-1.75, 0.08, 0.17), (0.75, 0.08, 0.17)), 0.03,
         (200, 170, 60))
    bund = masonry(fr, (156, 104, 78))
    for q in ((-1.9, 0.86, 1.62, 1.67), (0.81, 0.86, 0.5, 1.67),
              (-1.9, -1.85, 0.15, 1.67)):
        add_block(model, fr, *q, 0.0, 0.2, (186, 150, 124), side_shader=bund)
    # Stills and their pipes in front of the tanks.
    still(model, fr, -0.75, -0.42, 0.13, 1.65, 9)
    still(model, fr, -0.25, -0.35, 0.085, 1.35, 7)
    still(model, fr, -1.2, -0.45, 0.07, 1.1, 5)
    pipe(model, fr, ((-0.75, -0.42, 1.7), (-0.75, -0.42, 1.84),
                     (-0.5, -0.38, 1.84), (-0.5, -0.38, 0.7),
                     (-0.25, -0.35, 0.7)), 0.05, SILVER)
    pipe(model, fr, ((-0.25, -0.35, 1.38), (-0.25, -0.35, 1.5),
                     (-0.05, -0.05, 1.5), (-0.05, -0.05, 0.17)), 0.045, SILVER)
    pipe(model, fr, ((-1.2, -0.45, 1.12), (-1.2, -0.45, 1.24),
                     (-0.95, -0.44, 1.24), (-0.95, -0.44, 0.9),
                     (-0.86, -0.42, 0.9)), 0.04, SILVER)
    for z in (0.6, 1.1):
        add_block(model, fr, -0.95, -0.55, -0.62, -0.22, z, z + 0.018,
                  (110, 114, 118))
    for s, p in ((-0.95, -0.62), (-0.55, -0.62), (-0.55, -0.22), (-0.95, -0.22)):
        add_beam(model, fr.world(s, p, 0), fr.world(s, p, 1.12), 0.02,
                 (110, 114, 118))
    # Grain conveyor from the mill to the front house, on lattice legs.
    a, b = (0.05, -1.25, 0.98), (1.2, -0.45, 0.86)
    add_beam(model, fr.world(*a), fr.world(*b), 0.1, (196, 160, 70))
    for t in (0.3, 0.68):
        s, p, z = (x + (y - x) * t for x, y in zip(a, b))
        lattice_tower(model, fr, s, p, 0.08, 0.045, z - 0.03, (150, 154, 156),
                      w=0.018)
    mouth = chimney(model, fr, -1.55, -0.85, 2.0, r0=0.085, r1=0.06,
                    color=(112, 72, 64))
    for z in (0.7, 1.3):
        add_frustum(model, fr, -1.55, -0.85, 0.088, 0.086, z, z + 0.02, SOOTY,
                    n=12)
    # Loading: a road tanker, drums, the fence and gate.
    truck(model, fr, 0.55, -0.62, a=90, cab=(60, 120, 80), load="tank",
          colour=SILVER, length=0.5)
    truck(model, fr, 1.35, 1.1, a=90, cab=(200, 60, 50), load="tank",
          colour=SILVER, length=0.5)
    rng = random.Random(2)
    for k in range(10):
        add_frustum(model, fr, 0.4 + 0.08 * (k % 5), -1.35 + 0.08 * (k // 5),
                    0.034, 0.034, 0, 0.09, rng.choice(((40, 90, 150),
                                                       (196, 60, 48))), n=9)
    a, b = hs - 0.06, hp - 0.06

    def run(*pts):
        return [(fr.world(*q, 0)[:2], fr.world(*r, 0)[:2])
                for q, r in zip(pts, pts[1:])]
    fence(model, run((a, -0.7), (a, -b), (-a, -b), (-a, b), (a, b), (a, 1.0)),
          (214, 216, 214), h=0.12)
    for s, p in ((1.8, -0.75), (1.75, 0.75), (-1.0, -1.62), (1.1, 1.55)):
        street_lamp(model, fr, s, p, 0.45)
    for k, (s, p) in enumerate(((0.95, 0.2), (1.2, -1.1), (0.4, -0.9))):
        person(model, fr, s, p, k=k)
    for s, p in ((1.72, -1.5), (1.72, 1.5)):
        shrub(model, fr, s, p, 0.1)
    return model, mouth


SITES = {
    "steel_mill": Site("steel_mill", MILL_DIMS, steel_mill, MILL),
    "car_assembly_plant": Site("car_assembly_plant", CARS_DIMS,
                               car_assembly_plant, CARS),
    "electronics_factory_new": Site("electronics_factory_new", CHIPS_DIMS,
                                    electronics_factory, CHIPS, winter=True),
    "classical_goods_factory": Site("classical_goods_factory", GOODS_DIMS,
                                    classical_goods, GOODS),
    "ethanol_plant": Site("ethanol_plant", ETHANOL_DIMS, ethanol_plant,
                          ETHANOL),
}


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
