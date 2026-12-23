"""3D models of the pak128 oil field, refinery and oil power plant for
the hex grid, each on the plot of its original.

The oil field is `Dims=2,2`, `s` running towards the side the original
turned to the lower left of the screen and `p` towards the lower right.
The refinery and the power plant are `Dims=3,3`, `s` towards the lower
right and `p` towards the upper right; their coordinates are those of
the original's square plot, which `spot` and `area` fit to the hexes.

    python3 -m factories.hex_oil.scene
    python3 -m factories.hex_oil.scene --preview sheet.png
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from tools.threed.building_kit import add_beam, wall_quad
from tools.threed.factory_kit import (
    SOOT, STEEL, fence, heap, lattice_tower, log)
from tools.threed.props import (
    along, bench, fir, hedge, leafy, lying_tank, motorcar, pipe, plot_ground,
    plot_of, shade, truck, wheels)
from tools.threed.render import METAL, Model
from tools.threed.shaders import speckle_shader
from tools.threed.sites import Site, main
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_solid, add_spheroid)
from tools.threed.textures import (
    cloud, masonry, render_coat, seams, weathered, windows, yard)

FACTORIES_DIR = Path(__file__).resolve().parent.parent


# --- Oil field ----------------------------------------------------------------

FIELD_DIMS = (2, 2)
FIELD = plot_of(FIELD_DIMS)
FR = FIELD[0]
CURB = 0.16                 # height of the wall round the field
FLOOR = 0.09
TANK, TANK_ROOF = (18, 128, 80), (22, 160, 106)
WALKWAY = (104, 70, 60)
IRON = (66, 66, 70)
PAINT = (240, 226, 20)
VALVE = (206, 30, 34)


def oil_tank(model, s, p, r=0.59, h=1.08):
    """A green tank under a ribbed dome, a stair winding round its front."""
    add_frustum(model, FR, s, p, r, r, 0.0, h, TANK, n=32,
                side_shader=weathered(TANK, shade(TANK, 0.86), size=0.3))
    rings = ((1.01, 0.0), (0.8, 0.1), (0.46, 0.18), (0.0, 0.21))
    for (k0, z0), (k1, z1) in zip(rings, rings[1:]):
        add_frustum(model, FR, s, p, r * k0, r * k1, h + z0, h + z1, TANK_ROOF,
                    n=32, side_shader=speckle_shader(TANK_ROOF))

    def rim(k, a, z):
        return FR.world(s + r * k * math.cos(a), p + r * k * math.sin(a), h + z)
    for i in range(16):
        a = math.pi * i / 8
        add_beam(model, rim(1.0, a, 0.008), rim(0.8, a, 0.104), 0.014,
                 shade(TANK_ROOF, 0.8))
        add_beam(model, rim(0.8, a, 0.104), rim(0.46, a, 0.184), 0.014,
                 shade(TANK_ROOF, 0.8))
        add_beam(model, rim(0.44, a, 0.186), rim(0.44, a + math.pi / 8, 0.186),
                 0.016, (90, 200, 150))
    add_frustum(model, FR, s, p, 0.02, 0.02, h + 0.2, h + 0.23, IRON, n=6)
    # The stair, from the left of the front up to the eaves at its right.
    n = 26

    def step(k, i, z=0.0):
        a = math.radians(-60 + 210 * i / n)
        return rim(k, a, -0.42 + 0.2 * i / n + z)
    for i in range(n):
        for z, outward in ((0.0, -9.0), (-0.05, 9.0)):
            add_face(model, [step(1.0, i, z), step(1.15, i, z),
                             step(1.15, i + 1, z), step(1.0, i + 1, z)],
                     WALKWAY, outward=(*FR.world(s, p, 0)[:2], outward),
                     shader=speckle_shader(WALKWAY))
        add_face(model, [step(1.15, i, -0.05), step(1.15, i + 1, -0.05),
                         step(1.15, i + 1), step(1.15, i)], shade(WALKWAY, 0.8),
                 outward=FR.world(s, p, h - 0.4))
        add_beam(model, step(1.15, i, 0.07), step(1.15, i + 1, 0.07), 0.009,
                 WALKWAY)
        if i % 3 == 0:
            add_beam(model, step(1.15, i), step(1.15, i, 0.07), 0.009, WALKWAY)


def beam_pump(model, s, p):
    """A beam pump along `p`, larger than its yellow engine: the post at
    its back, the horse head over the well at its front."""
    f = along(FR, s, p, 90)

    def beam(a, b, w, colour=IRON):
        add_beam(model, f.world(*a), f.world(*b), w, colour)
    add_block(model, f, -0.45, 0.42, -0.2, 0.2, 0.0, FLOOR + 0.05, IRON)
    top = 0.95
    for q in (-0.07, 0.07):
        beam((-0.34, 2 * q, FLOOR), (-0.24, q * 0.5, top), 0.035)
        beam((0.02, 2 * q, FLOOR), (-0.24, q * 0.5, top), 0.035)
        beam((-0.36, q, 0.72), (-0.16, q, 0.72), 0.02)
        for x in (0.0, 0.26):
            beam((0.0 + x, 3 * q, FLOOR), (0.0 + x, 3 * q, 0.3), 0.014, PAINT)
    beam((-0.36, 0, top + 0.03), (0.52, 0, top - 0.05), 0.075)
    for q in (-0.05, 0.05):
        beam((0.12, q, 0.4), (0.05, q, top - 0.02), 0.022)
    # The horse head: a plate bent round the pivot.
    arc = [(0.5, 0.18), (0.56, 0.08), (0.585, -0.04), (0.57, -0.17),
           (0.51, -0.29), (0.46, -0.32)]
    for (x0, z0), (x1, z1) in zip(arc, arc[1:]):
        add_solid(model,
                  [f.world(x, q, top - 0.05 + z) for x, z, q in
                   ((0.44, z1, -0.03), (x1, z1, -0.03), (x1, z1, 0.03),
                    (0.44, z1, 0.03))],
                  [f.world(x, q, top - 0.05 + z) for x, z, q in
                   ((0.44, z0, -0.03), (x0, z0, -0.03), (x0, z0, 0.03),
                    (0.44, z0, 0.03))], IRON)
    beam((0.56, 0, 0.62), (0.56, 0, FLOOR), 0.012, (170, 170, 174))
    # The engine, its upright cylinder and the rails round it.
    add_block(model, f, -0.2, 0.12, -0.09, 0.09, 0.14, 0.24, PAINT)
    add_block(model, f, -0.18, -0.06, -0.07, 0.07, 0.24, 0.34, PAINT)
    lying_tank(model, along(f, 0.02, 0.0, 90), 0, 0, 0.26, 0.16, 0.085, PAINT,
               material=None)
    add_frustum(model, f, 0.18, 0.05, 0.06, 0.06, 0.12, 0.62, PAINT, n=14)
    for q in (-0.21, 0.21):
        for z in (0.23, 0.3):
            beam((-0.3, q, z), (0.42, q, z), 0.014, PAINT)
        for x in (-0.3, 0.42):
            beam((x, q, FLOOR), (x, q, 0.3), 0.018, PAINT)


def well_mast(model, p):
    """A yellow mast on the edge of the field, two raking legs behind it
    and a winch drum at its head."""
    s, z, top = 0.27, FLOOR, 2.04
    add_block(model, FR, s - 0.025, s + 0.025, p - 0.025, p + 0.025, z, top,
              PAINT)
    add_block(model, FR, s - 0.025, s + 0.025, p - 0.045, p - 0.025, z, top,
              (130, 130, 124))
    head = (s - 0.02, p, top - 0.04)
    for foot in ((-0.12, p - 0.75, z), (-0.16, p, z)):
        add_beam(model, FR.world(*head), FR.world(*foot), 0.03, PAINT)
    for t in (0.4, 0.66):
        a = [(h + (g - h) * t) for h, g in zip(head, (-0.12, p - 0.75, z))]
        b = [(h + (g - h) * t) for h, g in zip(head, (-0.16, p, z))]
        add_beam(model, FR.world(*a), FR.world(*b), 0.022, PAINT)
    for q in (-0.04, 0.0):
        add_beam(model, FR.world(s + q, p - 0.5, z + 0.02),
                 FR.world(s + q, p, z + 0.02), 0.025, PAINT)
    log(model, FR, s, p, top + 0.02, 0.13, 0.05, n=10, bark=(20, 130, 140),
        end=(16, 96, 104))
    add_beam(model, FR.world(s - 0.05, p, top + 0.08),
             FR.world(s + 0.05, p, top + 0.08), 0.03, (150, 30, 30))
    # The blowout preventer at its foot.
    vs, vp = -0.12, p - 0.3
    add_block(model, FR, vs - 0.08, vs + 0.08, vp - 0.07, vp + 0.07, 0.0, 0.17,
              (62, 52, 86))
    for z0, z1, r in ((0.17, 0.4, 0.045), (0.24, 0.28, 0.065), (0.34, 0.37, 0.06)):
        add_frustum(model, FR, vs, vp, r, r, z0, z1, VALVE, n=10)
    pipe(model, FR, ((vs, vp, 0.26), (vs + 0.2, vp - 0.12, 0.26),
                     (vs + 0.3, vp - 0.12, 0.1)), 0.025, (170, 128, 60),
         material=None)


def oelfeld():
    model = Model()
    curb = (124, 120, 112)
    hs, hp = FIELD[1] - 0.01, FIELD[2] - 0.01
    w = 0.09
    stone = masonry(FR, curb, h=0.04, w=0.07, vary=0.5, joint=0.7)
    for plan in ((hs - w, hs, -hp, hp), (-hs, -hs + w, -hp, hp),
                 (-hs, hs, hp - w, hp), (-hs, hs, -hp, -hp + w)):
        add_block(model, FR, *plan, 0.0, CURB, curb, side_shader=stone,
                  top_shader=yard(FR, (96, 98, 100), grain=0.6))
    add_face(model, [FR.world(a, b, FLOOR) for a, b in
                     ((-hs, -hp), (hs, -hp), (hs, hp), (-hs, hp))], curb,
             outward=FR.world(0, 0, -1), shader=yard(
                 FR, (134, 136, 136), grain=0.8, blotch=0.3, zones=[
                     (-hs, hs, 0.0, hp, (88, 88, 108))], lines=[
                     (-hs, 0.05 + 0.11 * k, hs, 0.05 + 0.11 * k, 0.04,
                      (52, 52, 72)) for k in range(11)]))
    oil_tank(model, 0.62, -0.58)
    oil_tank(model, -0.52, -0.5)
    wall_quad(model, along(FR, 0.62, -0.58, -10), (0.595, -0.1), (0.595, 0.1),
              0.4, 0.58, 0.0, (178, 196, 206), (-1, 0))
    wall_quad(model, along(FR, 0.62, -0.58, -10), (0.595, -0.08), (0.595, 0.08),
              0.42, 0.56, 0.006, (30, 74, 118), (-1, 0))
    beam_pump(model, 0.9, 0.66)
    beam_pump(model, -0.94, 0.61)
    for p in (0.59, 1.13):
        well_mast(model, p)
    return model


# --- Refinery -----------------------------------------------------------------

BIG_DIMS = (3, 3)
BIG = plot_of(BIG_DIMS)
CORE = BIG[0]
# The original's plot is a square 3.72 wide, the largest in the hexes a
# little longer than that and less wide.
LONG, WIDE = BIG[1] / 1.86, BIG[2] / 1.86


def spot(s, p):
    """A point of the original's square plot on that of the hexes."""
    return s * LONG, p * WIDE


def area(s0, s1, p0, p1):
    """Likewise a rectangle."""
    return s0 * LONG, s1 * LONG, p0 * WIDE, p1 * WIDE


def piping(model, points, w, colour):
    """A painted pipe through `(s, p, z)` points of the original's plot."""
    pipe(model, CORE, [(*spot(s, p), z) for s, p, z in points], w, colour,
         material=None)


STONE = (184, 178, 146)
STONEWORK = masonry(CORE, STONE, h=0.034, w=0.05, vary=0.34, joint=0.88)
TERRACOTTA = (164, 92, 66)
TIN = (206, 206, 206)
CYAN = (22, 158, 194)
NAVY = (28, 58, 128)
PANE = (92, 106, 116)
GREY = (164, 164, 168)
SILVER = (226, 226, 236)
ASPHALT = (70, 70, 70)
LEAF = (66, 106, 14)
PIPE_RED, PIPE_BLUE = (232, 20, 20), (16, 16, 216)
SOOTY = (104, 102, 108)


def stone_block(model, plan, z0, z1, *, wall=STONEWORK, roof=TERRACOTTA,
                parapet=0.05):
    """A stone building on `plan` of the original, its flat roof behind a
    parapet."""
    s0, s1, p0, p1 = area(*plan)
    add_block(model, CORE, s0, s1, p0, p1, z0, z1, STONE, side_shader=wall,
              top_shader=speckle_shader(roof))
    if parapet:
        t = 0.03
        for a in ((s0, s1, p0, p0 + t), (s0, s1, p1 - t, p1),
                  (s0, s0 + t, p0, p1), (s1 - t, s1, p0, p1)):
            add_block(model, CORE, *a, z1, z1 + parapet, STONE,
                      side_shader=STONEWORK)


def rusted(base, stain, z0, z1):
    """Steel with rust run down from its rim at `z1`."""
    base, stain = np.array(base, float), np.array(stain, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = CORE.local(wx, wy)
        run = cloud(s - p, wz * 0.12, 0.07)
        m = np.clip((run - 1.05 + 0.5 * (wz - z0) / (z1 - z0)) * 6, 0, 0.85)
        rgb = base * (1 - m[:, None]) + stain * m[:, None]
        return rgb, np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def tin_roof(model, plan, z, colour=TIN, *, over=0.03):
    s0, s1, p0, p1 = area(*plan)
    add_block(model, CORE, s0 - over, s1 + over, p0 - over, p1 + over, z,
              z + 0.022, colour, side_color=shade(colour, 0.7),
              top_shader=seams(CORE, colour, pitch=0.045))


def glazed(z, w=0.62, *, t=0.24, h=0.46, sill=0.36, frame=CYAN, z0=0.0):
    """The stone wall with a row of windows in each storey `z` high."""
    return windows(CORE, STONEWORK, PANE, frame, t=t, z=z, z0=z0, w=w, h=h,
                   sill=sill)


def wall_plate(model, side, at, centre, w, z0, z1, colour, off=0.006):
    """A door or a board, `w` wide, on the wall of the original's plot
    that faces `+s` or `-p` and stands at `at`."""
    s, p = spot(at, centre) if side == "s" else spot(centre, at)
    if side == "s":
        a, b, inward = (s, p - w / 2), (s, p + w / 2), (-1, 0)
    else:
        a, b, inward = (s - w / 2, p), (s + w / 2, p), (0, 1)
    wall_quad(model, CORE, a, b, z0, z1, off, colour, inward)


def vessel(model, s, p, r, z0, z1, colour, *, hoops=2, cap=None, stain=None,
           rise=0.12, material=METAL):
    """An upright steel tank or column at `(s, p)` of the original: hooped,
    under a flat cone."""
    s, p = spot(s, p)
    side = rusted(colour, stain, z0, z1) if stain else None
    add_frustum(model, CORE, s, p, r, r, z0, z1, colour, n=22,
                side_shader=side, material=None if stain else material)
    cap = cap or shade(colour, 1.05)
    add_frustum(model, CORE, s, p, r * 1.03, r * 0.15, z1, z1 + rise * r, cap,
                n=22, material=None if stain else material)
    for k in range(1, hoops + 1):
        z = z0 + (z1 - z0) * k / (hoops + 1)
        add_frustum(model, CORE, s, p, r * 1.025, r * 1.025, z - 0.008,
                    z + 0.008, shade(colour, 1.1), n=22, material=material)


def banded_chimney(model, s, p, r, z0, z1, colour):
    """A slender chimney, two yellow bands under its sooty head; returns
    the world point of its mouth."""
    s, p = spot(s, p)
    add_frustum(model, CORE, s, p, r * 1.15, r * 0.9, z0, z1, colour, n=10,
                side_shader=render_coat(CORE, colour))
    for z in (z1 - 0.18, z1 - 0.09):
        add_frustum(model, CORE, s, p, r * 1.08, r * 1.08, z - 0.012, z + 0.012,
                    (226, 208, 40), n=10)
    add_frustum(model, CORE, s, p, r * 1.2, r * 1.2, z1 - 0.045, z1,
                (74, 66, 62), n=10)
    return CORE.world(s, p, z1)


def gas_sphere(model, s, p):
    s, p = spot(s, p)
    z, r = 0.8, 0.24
    for k in range(8):
        a = math.pi * k / 4
        add_beam(model, CORE.world(s + r * math.cos(a), p + r * math.sin(a), 0),
                 CORE.world(s + r * math.cos(a), p + r * math.sin(a), z), 0.016,
                 (150, 100, 46))
    add_frustum(model, CORE, s, p, r * 1.03, r * 1.03, z - 0.012, z + 0.012,
                (190, 140, 74), n=20)
    add_spheroid(model, CORE, s, p, z, r, (150, 186, 208), n=20, rings=10,
                 material=METAL)
    add_frustum(model, CORE, s, p, 0.03, 0.03, 0.0, z - r, SOOT, n=6)


def offices(model):
    """The stone offices at the left corner: a low wing with a glazed room
    on its roof, a wing a storey higher behind it."""
    wall = glazed(0.23)
    stone_block(model, (-1.86, -0.87, -1.525, -0.2), 0.0, 0.73, wall=wall)
    s0, s1, p, _ = area(-1.86, -0.87, -0.5, 0)
    add_block(model, CORE, s0, s1, p, p + 0.03, 0.73, 0.79, STONE)
    stone_block(model, (-1.86, -0.87, -0.2, 0.52), 0.0, 0.93, wall=wall,
                parapet=0)
    tin_roof(model, (-1.86, -0.87, -0.2, 0.52), 0.93)
    room = (-1.6, -1.05, -1.33, -0.98)
    stone_block(model, room, 0.73, 0.9, parapet=0)
    tin_roof(model, room, 0.9)
    wall_plate(model, "p", -1.33, -1.325, 0.52, 0.735, 0.78, (0, 74, 70))
    for k in range(7):
        wall_plate(model, "p", -1.33, -1.52 + 0.065 * k, 0.05, 0.78, 0.88,
                   (240, 244, 130))
    wall_plate(model, "p", -0.2, -1.38, 0.1, 0.74, 0.9, NAVY)
    wall_plate(model, "p", -1.525, -1.72, 0.12, 0.0, 0.2, NAVY)
    # Dishes and a mast on the high roof.
    s, p = spot(-1.47, 0.23)
    for k in range(5):
        add_frustum(model, CORE, s, p, 0.02, 0.02, 0.95 + 0.06 * k,
                    1.01 + 0.06 * k, (206, 24, 24) if k % 2 == 0 else
                    (240, 240, 240), n=8)
    for ds, dp in ((-0.1, -0.15), (0.03, 0.13)):
        dish = along(CORE, s + ds, p + dp, -45)
        add_beam(model, dish.world(0, 0, 0.95), dish.world(0, 0, 1.03), 0.02,
                 STEEL)
        for a, b, w in ((0.0, 0.02, 0.08), (0.02, 0.04, 0.05)):
            add_beam(model, dish.world(a, 0, 1.04 + a / 2),
                     dish.world(b, 0, 1.04 + b / 2), w, (222, 222, 222))


def tank_yard(model):
    """Between the offices and the road: columns, tanks, rusty silos, the
    gas spheres and the two white tanks along the back."""
    for s, p, r, z in ((-0.585, -1.45, 0.078, 0.92), (-0.75, -1.2, 0.078, 0.95),
                       (-0.31, -1.52, 0.08, 0.59), (0.38, -0.94, 0.08, 1.07),
                       (0.3, -0.68, 0.078, 1.06)):
        vessel(model, s, p, r, 0.0, z, GREY, hoops=1)
    vessel(model, -0.226, -0.91, 0.36, 0.0, 0.79, (152, 152, 156), hoops=3,
           rise=0.05)
    for s, p, r, z in ((-0.1, 0.07, 0.11, 1.05), (-0.415, 0.075, 0.11, 1.05),
                       (-0.1, 0.39, 0.11, 1.05), (-0.395, 0.355, 0.11, 1.05),
                       (-0.62, -0.06, 0.1, 0.6), (-0.2, -0.2, 0.1, 0.6)):
        vessel(model, s, p, r, 0.0, z, (178, 176, 176), hoops=0, cap=SOOTY,
               stain=(140, 92, 70), rise=0.35)
    for s, p in ((-1.6, 1.2), (-1.0, 1.2)):
        gas_sphere(model, s, p)
    vessel(model, -0.47, 1.6, 0.235, 0.0, 0.92, SILVER)
    vessel(model, -0.32, 0.88, 0.215, 0.0, 0.76, SILVER)
    banded_chimney(model, -0.1, -1.29, 0.035, 0.0, 1.84, (118, 118, 120))
    banded_chimney(model, -0.22, -1.29, 0.032, 0.0, 1.2, (118, 118, 120))
    mouth = banded_chimney(model, -0.23, 1.4, 0.055, 0.0, 1.72, (184, 184, 170))
    # Red pipe racks between the columns, a lagged main round the silos.
    red = (176, 30, 34)
    for a, b in (((-0.5, -1.62), (-0.18, -1.62)), ((-0.18, -1.62), (-0.18, -1.35)),
                 ((0.42, -1.0), (0.42, -0.6))):
        (s0, p0), (s1, p1) = spot(*a), spot(*b)
        for s, p in ((s0, p0), (s1, p1)):
            add_beam(model, CORE.world(s, p, 0), CORE.world(s, p, 0.36), 0.03,
                     red)
        for z in (0.2, 0.32):
            add_beam(model, CORE.world(s0, p0, z), CORE.world(s1, p1, z), 0.022,
                     red)
    piping(model, ((0.14, 0.5, 0.0), (0.14, 0.5, 0.42), (0.02, 0.5, 0.45),
                   (0.06, -0.5, 0.3), (0.06, -0.5, 0.0)), 0.045,
           (172, 190, 188))
    s, p = spot(-1.45, 1.55)
    heap(model, CORE, s, p, 0.15, 0.13, (206, 176, 40))
    return mouth


def plant(model):
    """The pipe plant on the roof at the right corner, two white tanks on
    the taller block beside it."""
    z, roof = 0.285, (150, 148, 140)
    stone_block(model, (0.62, 1.86, 0.685, 1.86), 0.0, z, wall=STONEWORK,
                roof=roof, parapet=0.02)
    for s in (1.3, 1.52):
        wall_plate(model, "p", 0.685, s, 0.12, 0.08, 0.22, (222, 214, 236))
        for ds in (-0.03, 0.03):
            wall_plate(model, "p", 0.685, s + ds, 0.035, 0.08, 0.22, PANE, 0.01)
    wall_plate(model, "p", 0.685, 1.74, 0.09, 0.0, 0.2, NAVY)
    high = 0.4
    stone_block(model, (0.13, 0.68, 0.8, 1.6), 0.0, high, roof=(140, 138, 132))
    for q, w, colour in ((0.24, 0.08, PANE), (0.4, 0.09, NAVY), (0.56, 0.08, PANE)):
        wall_plate(model, "p", 0.8, q, w, 0.06, 0.26, colour)
    for s, p in ((0.46, 0.92), (0.42, 1.42)):
        for k in range(6):
            a = math.pi * k / 3
            x, y = spot(s, p)
            x, y = x + 0.12 * math.cos(a), y + 0.12 * math.sin(a)
            add_beam(model, CORE.world(x, y, high), CORE.world(x, y, high + 0.1),
                     0.016, SILVER)
        vessel(model, s, p, 0.15, high + 0.09, high + 0.11, SILVER, hoops=0,
               rise=0)
        vessel(model, s, p, 0.125, high + 0.1, high + 0.27, SILVER, hoops=0,
               rise=0.2)
    for s, p in ((0.33, 1.13), (0.43, 1.16), (0.54, 1.18)):
        vessel(model, s, p, 0.042, high, high + 0.13, PIPE_RED, hoops=0,
               material=None)
    # Vessels and hoods.
    s, p = spot(0.93, 1.22)
    lying_tank(model, CORE, s, p, z + 0.2, 0.3, 0.1, SILVER)
    for s, p in ((0.8, 1.22), (1.06, 1.22)):
        add_block(model, CORE, *area(s - 0.02, s + 0.02, p - 0.08, p + 0.08),
                  z, z + 0.12, GREY)
    s, p = spot(1.165, 1.6)
    for r0, r1, z0, z1 in ((0.1, 0.09, 0.0, 0.1), (0.09, 0.045, 0.1, 0.24),
                           (0.045, 0.045, 0.24, 0.45)):
        add_frustum(model, CORE, s, p, r0, r1, z + z0, z + z1, SILVER, n=14,
                    material=METAL)
    for s, p, h in ((1.38, 0.88, 0.22), (1.4, 1.62, 0.24), (1.63, 1.62, 0.24)):
        vessel(model, s, p, 0.045, z, z + h, SILVER, hoops=0)
    for s, p, a, b, h in ((1.52, 1.4, 0.13, 0.09, 0.1), (1.2, 1.18, 0.08, 0.13, 0.1),
                          (1.62, 1.0, 0.13, 0.09, 0.04), (1.42, 1.12, 0.07, 0.05, 0.08),
                          (0.95, 0.98, 0.1, 0.06, 0.08)):
        s0, s1, p0, p1 = area(s - a, s + a, p - b, p + b)
        add_block(model, CORE, s0, s1, p0, p1, z, z + h * 0.6, SILVER)
        add_block(model, CORE, s0 + 0.03, s1 - 0.03, p0 + 0.03, p1 - 0.03,
                  z + h * 0.6, z + h, SILVER)
    banded_chimney(model, 0.82, 1.7, 0.03, z, 1.05, (184, 184, 170))
    # Blue pipes round the vessels, red ones over them.
    y = z + 0.04
    for points in (((0.72, 0.76, y), (1.26, 0.76, y), (1.26, 1.0, y), (1.52, 1.0, y),
                    (1.52, 0.76, y), (1.26, 0.76, y)),
                   ((0.72, 0.84, y), (1.2, 0.84, y)),
                   ((1.8, 0.78, z - 0.1), (1.8, 0.78, y), (1.8, 1.8, y),
                    (1.8, 1.8, z - 0.05)),
                   ((1.0, 1.75, y), (1.8, 1.8, y)), ((1.0, 1.75, y), (1.0, 1.4, y)),
                   ((1.0, 1.4, y), (1.36, 1.4, y), (1.36, 1.0, y)),
                   ((1.36, 1.22, y), (1.8, 1.22, y))):
        piping(model, points, 0.034, PIPE_BLUE)
    for points in (((0.7, 0.7, z), (1.86, 0.68, z + 0.01)),
                   ((0.72, 1.0, z), (0.72, 1.0, z + 0.2), (1.05, 1.0, z + 0.2),
                    (1.05, 1.24, z + 0.26)),
                   ((0.86, 1.36, z), (0.86, 1.36, z + 0.36), (1.0, 1.36, z + 0.36),
                    (1.0, 1.1, z + 0.36), (1.0, 1.1, z)),
                   ((0.75, 0.9, z + 0.12), (0.98, 1.4, z + 0.12)),
                   ((1.16, 1.0, z), (1.16, 0.92, z + 0.22), (1.16, 1.18, z + 0.22),
                    (1.2, 1.2, z)),
                   ((1.1, 1.42, z), (1.1, 1.42, z + 0.3), (1.12, 1.56, z + 0.36)),
                   ((1.42, 1.66, z + 0.24), (1.42, 1.66, z + 0.3),
                    (1.42, 1.8, z + 0.3), (1.42, 1.8, z)),
                   ((1.66, 1.66, z + 0.22), (1.66, 1.66, z + 0.29),
                    (1.66, 1.82, z + 0.29), (1.66, 1.82, z))):
        piping(model, points, 0.024, PIPE_RED)


def tanker(model, s, p, colour):
    """A road tanker as pak128 draws it, larger than its cars, its cab
    towards `+s`."""
    f = along(CORE, *spot(s, p))
    add_block(model, f, -0.42, 0.42, -0.05, 0.05, 0.04, 0.07, SOOT)
    wheels(model, f, (-0.34, -0.24, -0.14, 0.2, 0.38), 0.075, 0.035)
    lying_tank(model, f, -0.1, 0.0, 0.16, 0.58, 0.085, colour, material=None)
    add_block(model, f, 0.27, 0.36, -0.08, 0.08, 0.06, 0.22, colour)
    add_block(model, f, 0.36, 0.45, -0.075, 0.075, 0.05, 0.14, colour)
    wall_quad(model, f, (0.36, -0.07), (0.36, 0.07), 0.15, 0.21, 0.004,
              (170, 200, 220), (-1, 0))


def lamp(model, s, p, h=0.3):
    s, p = spot(s, p)
    add_beam(model, CORE.world(s, p, 0), CORE.world(s, p, h), 0.018,
             (120, 164, 206))
    add_block(model, CORE, s - 0.01, s + 0.05, p - 0.02, p + 0.02, h, h + 0.02,
              (236, 236, 236))


def gate_house(model, s, p, door):
    """A cyan sentry box, its door towards `door`, a barrier beside it."""
    s, p = spot(s, p)
    add_block(model, CORE, s - 0.06, s + 0.06, p - 0.06, p + 0.06, 0.0, 0.21,
              CYAN)
    add_block(model, CORE, s - 0.065, s + 0.065, p - 0.065, p + 0.065, 0.21,
              0.235, (118, 112, 118))
    f = along(CORE, s, p, door)
    wall_quad(model, f, (0.06, -0.035), (0.06, 0.02), 0.0, 0.16, 0.005,
              (150, 84, 26), (-1, 0))
    wall_quad(model, along(f, 0, 0, 90), (0.06, -0.035), (0.06, 0.035), 0.09,
              0.17, 0.005, (222, 222, 250), (-1, 0))
    for k in range(5):
        z = 0.055 * k
        add_beam(model, f.world(0.02, 0.1, z), f.world(0.02, 0.1, z + 0.055),
                 0.018, (214, 20, 20) if k % 2 else (244, 244, 244))


def boundary(model):
    """The stone wall round the works, open for the two gates."""
    e, i = 1.86, 1.825      # outer and inner face
    for plan in ((-0.54, e, -e, -i), (i, e, -e, 0.2), (-e, e, i, e),
                 (-e, -i, 0.52, e)):
        add_block(model, CORE, *area(*plan), 0.0, 0.21, shade(STONE, 1.05),
                  side_shader=STONEWORK)


def raffinerie() -> tuple[Model, tuple]:
    model = Model()
    green, gravel = (90, 122, 28), (128, 126, 140)
    zones = [(*area(*z), colour) for *z, colour in (
        (-0.9, 1.86, 0.18, 0.7, ASPHALT), (0.6, 0.95, -1.2, 0.7, ASPHALT),
        (-0.88, -0.52, -1.86, 1.0, ASPHALT), (-1.86, -0.9, -1.86, -1.5, green),
        (-1.86, -1.5, -1.76, -1.66, (140, 74, 68)),
        (0.1, 0.62, -0.5, 0.52, green), (0.95, 1.86, -1.15, -0.5, TERRACOTTA),
        (-1.86, -0.2, 0.55, 1.86, (150, 146, 132)))]
    plot_ground(model, BIG, BIG_DIMS, yard(
        CORE, gravel, grain=0.4, blotch=0.4, zones=zones,
        discs=[(*spot(0.0, 0.8), 0.13, (96, 96, 112))]))
    boundary(model)
    offices(model)
    mouth = tank_yard(model)
    plant(model)
    # The corner store, windows over the wall.
    corner = (1.0, 1.82, -1.82, -1.17)
    stone_block(model, corner, 0.0, 0.43, wall=glazed(
        0.24, t=0.14, w=0.5, z0=0.19, sill=0.2, h=0.62, frame=NAVY), parapet=0)
    tin_roof(model, corner, 0.43)
    # The drum store under its green roof, doors open on the paved yard.
    store = (0.86, 1.78, -0.48, 0.1)
    stone_block(model, store, 0.0, 0.34, parapet=0)
    tin_roof(model, store, 0.34, (112, 184, 160), over=0.05)
    for s in (1.02, 1.32, 1.62):
        wall_plate(model, "p", -0.48, s, 0.24, 0.0, 0.27, NAVY)
        wall_plate(model, "p", -0.48, s, 0.18, 0.0, 0.25, (120, 64, 56), 0.01)
    for p in (-0.3, -0.12, 0.04):
        wall_plate(model, "s", 1.78, p, 0.08, 0.22, 0.3, NAVY)
    for s, p, colour in ((1.0, -0.72, (40, 140, 140)), (1.08, -0.66, (40, 140, 140)),
                         (1.08, -0.76, (40, 140, 140)), (1.4, -0.78, (84, 24, 30)),
                         (1.45, -0.7, (84, 24, 30)), (1.5, -0.78, (84, 24, 30)),
                         (1.7, -0.62, (224, 216, 206)), (0.9, -0.85, (130, 130, 134))):
        vessel(model, s, p, 0.045, 0.0, 0.11, colour, hoops=0, material=None)
    # Yellow drums behind the cyan gate.
    for i in range(6):
        for j in range(5):
            vessel(model, 0.42 + 0.09 * i, -1.7 + 0.085 * j, 0.04, 0.0, 0.13,
                   (255, 250, 118), hoops=0, material=None)
    for plan in ((0.32, 0.98, -1.27, -1.23), (0.3, 0.34, -1.86, -1.23)):
        add_block(model, CORE, *area(*plan), 0.0, 0.17, STONE,
                  side_shader=STONEWORK)
    wall_plate(model, "p", -1.86, 0.71, 0.36, 0.0, 0.215, CYAN)
    for s in (0.63, 0.79):
        wall_plate(model, "p", -1.86, s, 0.13, 0.03, 0.19, (196, 138, 92), 0.01)
        x, y = spot(s, -1.86)
        for d in (-1, 1):
            add_beam(model, CORE.world(x - 0.06 * d, y - 0.012, 0.035),
                     CORE.world(x + 0.06 * d, y - 0.012, 0.185), 0.014, CYAN)
    # The gardens: hedges, a fir, benches.
    for plan in ((-1.86, -1.5, -1.6, -1.53), (-1.55, -1.4, -1.84, -1.6),
                 (-1.86, -1.5, -1.86, -1.76), (0.08, 0.2, -0.5, 0.52),
                 (0.52, 0.62, -0.5, 0.0)):
        hedge(model, CORE, *area(*plan), h=0.09, colour=LEAF)
    fir(model, CORE, *spot(-1.28, -1.74), 0.5, r=0.11, colour=(30, 124, 10))
    for p in (-0.1, 0.2):
        bench(model, CORE, *spot(0.42, p), colour=(116, 50, 50))
    for s, p in ((-0.86, -1.5), (0.18, -1.35), (0.66, -0.55), (0.55, 0.62)):
        lamp(model, s, p)
    gate_house(model, -0.96, -1.74, 0)
    gate_house(model, 1.78, 0.25, 0)
    tanker(model, 1.32, 0.5, (70, 60, 244))
    truck(model, CORE, *spot(0.62, 0.62), cab=(24, 24, 230), load="tank",
          colour=(150, 150, 190), a=180)
    truck(model, CORE, *spot(1.1, 0.6), cab=(20, 230, 20), load="flat", a=90,
          length=0.3)
    return model, mouth


# --- Oil power plant ----------------------------------------------------------

GRASS = (96, 116, 34)
RUBBLE = (112, 106, 86)
SKY_BLUE = (142, 246, 318)
MAUVE = (164, 152, 158)
MAIN = (238, 226, 40)       # the yellow oil mains
PALE_ROOF = (218, 216, 208)
BEIGE = (222, 194, 176)
BROWN = (142, 118, 116)
FIN = (112, 62, 64)
PICKETS = (208, 208, 208)


def striped_stack(model, s, p):
    """A concrete stack, banded red and white from its gallery to the sooty
    head; returns the world point of its mouth."""
    s, p = spot(s, p)
    gallery, bands, mouth = 1.56, 2.45, 2.64
    concrete = (186, 186, 184)
    add_frustum(model, CORE, s, p, 0.105, 0.1, 0.0, gallery - 0.12, concrete,
                n=18, side_shader=render_coat(CORE, concrete))
    add_frustum(model, CORE, s, p, 0.1, 0.1, gallery - 0.12, gallery, concrete,
                n=18, side_shader=weathered(concrete, (176, 124, 40), size=0.06,
                                            share=0.6))
    add_frustum(model, CORE, s, p, 0.135, 0.12, gallery - 0.03, gallery + 0.03,
                (206, 206, 204), n=18)
    n = 7
    for k in range(n):
        z0, z1 = (gallery + (bands - gallery) * q / n for q in (k, k + 1))
        colour = shade((226, 40, 40) if k % 2 == 0 else (240, 240, 238),
                       1 - 0.07 * max(0, k - 2))
        add_frustum(model, CORE, s, p, 0.1, 0.1, z0, z1, colour, n=18)
    add_frustum(model, CORE, s, p, 0.1, 0.1, bands, mouth, (92, 92, 90), n=18,
                side_shader=weathered((92, 92, 90), (36, 36, 36), share=0.6))
    add_frustum(model, CORE, s, p, 0.075, 0.075, mouth, mouth + 0.03,
                (34, 34, 34), n=12)
    for z in (gallery, mouth):
        for a in (0.0, math.pi / 2, math.pi, 1.5 * math.pi):
            x, y = s + 0.125 * math.cos(a), p + 0.125 * math.sin(a)
            add_block(model, CORE, x - 0.012, x + 0.012, y - 0.012, y + 0.012,
                      z, z + 0.024, (250, 40, 40))
    return CORE.world(s, p, mouth)


def blue_tank(model, s, p, r, h):
    """A pale blue tank, the top of its side bare, two ladders up it."""
    s, p = spot(s, p)
    add_frustum(model, CORE, s, p, r, r, 0.0, h - 0.13, SKY_BLUE, n=26)
    add_frustum(model, CORE, s, p, r, r, h - 0.13, h, MAUVE, n=26,
                side_shader=weathered(MAUVE, (170, 130, 60), size=0.08,
                                      share=0.3))
    for k, z, c in ((1.0, 0.0, 1.0), (0.78, 0.008, 1.08), (0.5, 0.016, 1.0),
                    (0.28, 0.024, 1.08)):
        add_frustum(model, CORE, s, p, r * k, r * k, h + z - 0.008, h + z,
                    shade(MAUVE, c), n=26)
    for a in (-2.4, -2.15):
        x, y = s + r * 1.02 * math.cos(a), p + r * 1.02 * math.sin(a)
        add_beam(model, CORE.world(x, y, 0), CORE.world(x, y, h), 0.03,
                 (22, 26, 60))


def oil_store(model, phase):
    """The tanks at the left, the mains between them, the flare over
    them, its flame higher in the second phase.  The original has four
    flames, a few pixels apart, but each phase is a whole sheet."""
    for k, z in enumerate((0.47, 0.58, 0.74, 0.72, 0.71)):
        vessel(model, -1.62, -1.06 + 0.385 * k, 0.15, 0.0, z, (196, 196, 196),
               hoops=0, stain=(132, 84, 80), rise=0.35)
    blue_tank(model, -1.09, -1.09, 0.28, 0.4)
    blue_tank(model, -0.78, -0.12, 0.17, 0.55)
    for s, p, z in ((-1.02, -0.5, 0.4), (-1.14, -0.16, 0.4)):
        vessel(model, s, p, 0.095, 0.0, z, (124, 116, 112), hoops=0,
               cap=(92, 90, 96), stain=(60, 48, 44), rise=0.4)
    s, p = spot(-0.86, -0.3)
    lying_tank(model, along(CORE, s, p, 90), 0, 0, 0.1, 0.36, 0.09,
               (250, 250, 252), material=None)
    vessel(model, -1.0, -1.55, 0.1, 0.0, 0.14, (250, 250, 254), hoops=0,
           material=None)
    # The pump house by the fence.
    s0, s1, p0, p1 = area(-1.76, -1.26, -1.74, -1.44)
    concrete = (136, 136, 120)
    add_block(model, CORE, s0, s1, p0, p1, 0.0, 0.17, concrete,
              side_shader=masonry(CORE, concrete, h=0.045, w=0.3, joint=0.7),
              top_shader=speckle_shader((62, 62, 56)))
    lying_tank(model, CORE, (s0 + s1) / 2, (p0 + p1) / 2, 0.2, 0.3, 0.035,
               (176, 178, 174), material=None)
    for points in (
            ((-1.55, -1.6, 0.17), (-1.55, -1.6, 0.27), (-1.55, -1.36, 0.27),
             (-1.55, -1.36, 0.1)),
            ((-1.36, -1.3, 0.0), (-1.2, -1.42, 0.24), (-1.1, -1.42, 0.24),
             (-1.1, -1.42, 0.0)),
            ((-1.09, -1.09, 0.43), (-0.88, -0.86, 0.43), (-0.74, -0.86, 0.43),
             (-0.74, -0.86, 0.04), (-0.86, -0.62, 0.04)),
            ((-1.5, -0.4, 0.12), (-1.1, -0.4, 0.12)),
            ((-1.5, -0.02, 0.16), (-1.16, -0.02, 0.16)),
            ((-1.5, 0.38, 0.2), (-0.9, 0.1, 0.2))):
        piping(model, points, 0.034, MAIN)
    s, p = spot(-0.9, -0.56)
    top = 1.12
    add_frustum(model, CORE, s, p, 0.03, 0.025, 0.0, top, (150, 148, 156), n=8)
    flame = 0.07 + 0.04 * phase
    add_frustum(model, CORE, s, p, 0.03, 0.03, top, top + 0.03, (240, 60, 20),
                n=8)
    add_frustum(model, CORE, s, p, 0.032, 0.0, top + 0.03, top + 0.03 + flame,
                (255, 240, 40), n=8)
    # A grey line from tank to tank up to the last.
    piping(model, ((-1.3, -0.98, 0.42), (-1.44, -0.62, 0.5),
                   (-1.44, -0.4, 0.5), (-1.44, -0.3, 0.66),
                   (-1.44, 0.5, 0.72)), 0.02, (150, 150, 150))


def cooler_rows(model, plan, z, colour, *, rows=2, n=4):
    """Rows of slanting coolers on a flat roof."""
    s0, s1, p0, p1 = plan
    for i in range(rows):
        s = s0 + (s1 - s0) * (i + 0.5) / rows
        w = (s1 - s0) / rows * 0.34
        for k in range(n):
            p = p0 + (p1 - p0) * (k + 0.5) / n
            d = (p1 - p0) / n * 0.25
            add_block(model, CORE, s - w, s + w, p - d, p + d, z, z + 0.03,
                      colour)


def boiler_house(model):
    plan = (-0.625, 0.15, -0.15, 0.59)
    s0, s1, p0, p1 = area(*plan)
    top, wall = 0.965, render_coat(CORE, (178, 178, 178))
    add_block(model, CORE, s0, s1, p0, p1, 0.0, top, (178, 178, 178),
              side_shader=wall, top_shader=speckle_shader(PALE_ROOF))
    for k in range(4):
        z = 0.1 + 0.235 * k
        for i in range(6):
            p = -0.15 + 0.74 * (i + 0.65) / 6.4
            wall_plate(model, "s", 0.15, p, 0.045, z, z + 0.055, (22, 32, 40))
            wall_plate(model, "s", 0.15, p - 0.012, 0.022, z + 0.012, z + 0.045,
                       (92, 130, 150), 0.01)
    for a, b in ((-0.08, 0.2), (0.3, 0.52)):
        cooler_rows(model, area(-0.5, 0.05, a, b), top, (138, 136, 134), rows=4,
                    n=2)
    s, p = spot(0.02, 0.1)
    add_beam(model, CORE.world(s, p, top), CORE.world(s, p, top + 0.1), 0.03,
             (40, 40, 40))


def office(model):
    """The pink offices: two floors, and one floor with the entrance."""
    def wing(plan, storeys):
        s0, s1, p0, p1 = area(*plan)
        z = 0.29 * storeys
        add_block(model, CORE, s0, s1, p0, p1, 0.0, z, BEIGE, side_shader=windows(
            CORE, render_coat(CORE, BEIGE, stain=0.08), (110, 106, 132),
            (190, 184, 200), t=0.24, z=0.29, w=0.62, h=0.36, sill=0.4))
        for k, colour in ((0.015, (160, 142, 100)), (-0.025, PALE_ROOF)):
            add_block(model, CORE, s0 - k, s1 + k, p0 - k, p1 + k, z,
                      z + 0.02 - k * 0.2, colour,
                      top_shader=speckle_shader(colour))
    wing((-0.44, 0.45, -1.6, -1.33), 1)
    wing((-0.44, -0.15, -1.33, -1.05), 1)
    wing((-0.15, 0.45, -1.33, -0.49), 2)
    cooler_rows(model, area(-0.05, 0.35, -1.22, -0.6), 0.6, (150, 150, 148),
                rows=2, n=5)
    wall_plate(model, "p", -1.6, 0.0, 0.11, 0.0, 0.21, (62, 54, 38), 0.01)
    for s in (-0.12, 0.1):
        wall_plate(model, "p", -1.6, s, 0.05, 0.11, 0.18, (196, 40, 44), 0.01)


def transformer(model, s, p):
    """A brown transformer in the yard: fans and bushings on its lid, a
    bank of radiator fins before each side."""
    f = along(CORE, *spot(s, p))
    h = 0.42
    add_block(model, f, -0.2, 0.2, -0.19, 0.19, 0.0, h, BROWN,
              side_shader=weathered(BROWN, (74, 56, 56), size=0.09))
    add_block(model, f, -0.23, 0.23, -0.21, 0.21, h, h + 0.09, BROWN,
              side_color=shade(BROWN, 0.6))
    for side in (-1, 1):
        for k in range(5):
            x = -0.16 + 0.055 * k
            q0, q1 = sorted((side * 0.21, side * 0.33))
            add_block(model, f, x, x + 0.035, q0, q1, 0.02, 0.4, BROWN,
                      side_color=FIN)
            q = -0.02 + 0.045 * k
            x0, x1 = sorted((side * 0.22, side * 0.33))
            add_block(model, f, x0, x1, q, q + 0.028, 0.02, 0.4, BROWN,
                      side_color=FIN)
    for i in range(3):
        for j in range(2):
            add_frustum(model, f, -0.12 + 0.12 * i, 0.03 + 0.12 * j, 0.045, 0.045,
                        h + 0.09, h + 0.12, (84, 66, 52), n=8)
    for x in (-0.14, -0.02, 0.1):
        add_beam(model, f.world(x, -0.12, h + 0.09), f.world(x - 0.02, -0.16,
                                                            h + 0.2), 0.024,
                 (222, 220, 228))


def switchyard(model):
    """Two transformers, breakers along the back, white gantries over the
    lines between them."""
    for s, p in ((-0.02, 1.16), (1.12, 1.16)):
        transformer(model, s, p)
    steel = (226, 226, 236)
    for s, p in ((-0.42, 1.5), (0.5, 1.5), (0.84, 1.5)):
        s, p = spot(s, p)
        lattice_tower(model, CORE, s, p, 0.06, 0.04, 0.5, steel, levels=3,
                      w=0.018)
        add_beam(model, CORE.world(s, p - 0.25, 0.5), CORE.world(s, p + 0.2, 0.5),
                 0.026, steel)
    for dp in (-0.2, 0.0, 0.16):
        (s0, p), (s1, _) = spot(-0.42, 1.5), spot(0.84, 1.5)
        add_beam(model, CORE.world(s0, p + dp, 0.48), CORE.world(s1, p + dp, 0.48),
                 0.008, (120, 120, 126))
    for s, p in ((0.02, 1.68), (0.16, 1.68), (0.3, 1.68), (0.1, 1.5), (0.24, 1.5)):
        vessel(model, s, p, 0.045, 0.0, 0.3, (214, 214, 214), hoops=0,
               material=None)
    for s, p in ((1.02, 1.68), (1.4, 1.68), (-1.55, 1.15), (-1.55, 1.6),
                 (-1.1, 1.68), (-0.7, 1.68)):
        s, p = spot(s, p)
        for k, (z0, z1, c) in enumerate(((0.0, 0.06, 112), (0.06, 0.13, 206),
                                         (0.13, 0.17, 60))):
            w = 0.16 - 0.045 * k
            add_block(model, CORE, s - w, s + w, p - 0.7 * w, p + 0.7 * w, z0, z1,
                      (c, c, c + 4))


def pickets(model, *points, h=0.16):
    """A white picket fence through points of the original's plot."""
    points = [spot(*q) for q in points]
    for a, b in zip(points, points[1:]):
        fence(model, [(CORE.world(*a, 0)[:2], CORE.world(*b, 0)[:2])], PICKETS,
              h=h, post_every=0.06)


def oilkraftwerk(phase):
    model = Model()
    kerb = (206, 204, 194)
    edge = 1.83
    lot = [(0.93, -1.8), (0.93, -0.48), (1.34, -0.48), (1.34, 0.45),
           (1.83, 0.45), (1.83, 0.2), (1.74, 0.16), (1.74, -0.4), (1.8, -0.44),
           (1.8, -1.8)]
    plot_ground(model, BIG, BIG_DIMS, yard(
        CORE, GRASS, grain=0.45, blotch=0.3,
        zones=[(*area(*z), colour) for *z, colour in (
            (-1.86, 0.66, -1.86, 0.55, RUBBLE), (-1.86, -0.4, 0.5, 1.86, RUBBLE),
            (0.93, 1.8, -1.8, -0.46, ASPHALT), (1.34, 1.74, -0.5, 0.45, ASPHALT),
            (1.7, 1.86, 0.18, 0.45, ASPHALT))],
        lines=[(*spot(*a), *spot(*b), 0.024, kerb)
               for a, b in zip(lot, lot[1:] + lot[:1])]))
    pickets(model, (-edge, -edge), (0.617, -edge), (0.617, 0.7), (edge, 0.7),
            (edge, edge), (-edge, edge), (-edge, -edge))
    boiler_house(model)
    striped_stack(model, -0.95, 0.33)
    mouth = striped_stack(model, -0.97, 0.77)
    oil_store(model, phase)
    office(model)
    switchyard(model)
    # Before the fence: covered mains, a rail round the car park, trees.
    for p in (-1.7, -1.1, -0.5):
        s, q = spot(0.74, p)
        lying_tank(model, along(CORE, s, q, 90), 0, 0, 0.05, 0.22, 0.055,
                   (214, 200, 200), material=None)
    rail = [spot(*q) for q in ((0.86, -1.84), (0.86, -0.48), (1.3, -0.48))]
    fence(model, [(CORE.world(*a, 0)[:2], CORE.world(*b, 0)[:2])
                  for a, b in zip(rail, rail[1:])], (170, 170, 170), h=0.08)
    for s, p, h in ((1.13, -0.25, 0.7), (1.18, 0.2, 0.74), (0.8, 0.25, 0.72)):
        leafy(model, CORE, *spot(s, p), h, colour=(88, 112, 24))
    for s, p, colour, a in ((1.2, -1.22, (236, 240, 244), 180),
                            (1.17, -0.98, (232, 240, 248), 180),
                            (1.16, -0.72, (250, 182, 40), 180),
                            (1.54, -0.14, (30, 140, 106), 90)):
        motorcar(model, CORE, *spot(s, p), colour, a=a)
    return model, mouth


SITES = {
    "Oelfeld": Site("oelfeld", FIELD_DIMS, oelfeld, FIELD),
    "Raffinerie": Site("raffinerie", BIG_DIMS, raffinerie, BIG),
    "oilkraftwerk": Site("powerplants/oilkraftwerk", BIG_DIMS, oilkraftwerk,
                         BIG, phases=2, frame_ms=300),
}


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
