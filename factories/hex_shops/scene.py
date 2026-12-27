"""3D models of pak128's shopping mall, car dealer, furniture store,
builders' yard, filling stations, fried chicken restaurant and waste
yard for the hex grid.

The four `Dims=1,2` ones follow the shape of their originals: `s` runs
towards the side the original turned to the lower left of the screen, `p`
towards the lower right.

    python3 -m factories.hex_shops.scene
    python3 -m factories.hex_shops.scene --preview sheet.png
"""
from __future__ import annotations

import math
import random
from functools import partial
from pathlib import Path

import numpy as np

from factories.hex_shops import builders, dealer, fuel, mall, store, waste
from tools.threed.building_kit import apron, ground
from tools.threed.hex_synth import hash_noise01
from tools.threed.laid import gravel
from tools.threed.plot import (
    box, edges, gabled, gateway, lathe, limb, on_wall, plate, wall_sign)
from tools.threed.props import (
    along, cypress, hedge, lying_tank, motorcar, rect, shrub, turned_frame)
from tools.threed.render import LIT, Model
from tools.threed.shaders import speckle_shader
from tools.threed.sites import Site, main
from tools.threed.snow import bank, kept_clear, sweep
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_prism, add_solid, add_spheroid)
from tools.threed.special_colours import (
    LAMPS, LAMP_GREEN, LAMP_WHITE, LAMP_YELLOW, WINDOW)
from tools.threed.square_diff import sides
from tools.threed.textures import foliage, masonry, render_coat, seams, yard

FACTORIES_DIR = Path(__file__).resolve().parent.parent

WHITE = (234, 232, 226)
GRASS = (92, 128, 58)
KERB = (186, 182, 172)


# --- Two tiles in a column ----------------------------------------------------

# The column is only 1 wide where its two hexes meet, the plot of the
# original 1.24.  So the shops are paved to the edges of the hexes, and
# what they build keeps clear of the corners between the two.
COLUMN_DIMS = (1, 2)
FR = turned_frame(COLUMN_DIMS, 90)      # `p` to the right of `s`, the front
COLUMN = (FR, 1.24, 0.62)
OUT = 2.0       # past the edges, for what the paving carries on
PEBBLES = (128, 132, 114)
LEMON, LIME, TUBE = LAMP_YELLOW, LAMP_GREEN, LAMP_WHITE


def pebbled(paving, *beds):
    """`paving`, a shader, with pebbles on the plan rectangles `beds`."""
    stones = np.array(PEBBLES, float)

    def shader(wx, wy, sx, sy):
        rgb, keep = paving(wx, wy, sx, sy)
        s, p = FR.local(wx, wy)
        on = np.zeros(len(wx), bool)
        for s0, s1, p0, p1 in beds:
            on |= (s > s0) & (s < s1) & (p > p0) & (p < p1)
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
        rgb[on] = (stones * (0.5 + n)[:, None])[on]
        return rgb, keep
    return shader


def paved(model, shader):
    """The ground of the plot and past it."""
    ground(model, COLUMN, shader)
    apron(model, COLUMN_DIMS, shader)


def lit_panes(model, fr, side, wall, at, w, z0, z1, *, frame=None):
    """Windows `w` wide at each of `at` that light up at night."""
    for t in at:
        if frame:
            plate(model, fr, side, wall, box(
                t - w / 2 - 0.018, t + w / 2 + 0.018, z0 - 0.018, z1 + 0.018),
                frame)
        plate(model, fr, side, wall, box(t - w / 2, t + w / 2, z0, z1), WINDOW,
              off=0.01, material=LIT)


def pumps(model, s, p0, p1, colour, *, h=0.16, w=0.03):
    """A kerbed island along `p`, a pump at each end of it."""
    add_block(model, FR, s - 0.05, s + 0.05, p0, p1, 0.0, 0.015, KERB)
    for p in (p0 + 0.06, p1 - 0.06):
        add_block(model, FR, s - w, s + w, p - 0.045, p + 0.045, 0.015, h,
                  colour)
        for side, wall in (("s", s + w), ("back s", s - w)):
            on_wall(model, FR, side, wall, (p,), 0.055, h * 0.55, h * 0.85,
                    (40, 44, 50))


BRICK = (232, 146, 76)
TIN_GREEN = (22, 120, 14)


def green_station():
    model = Model()
    paved(model, GREEN_YARD)
    brick = masonry(FR, BRICK, h=0.024, w=0.05, vary=0.16, joint=0.92)
    # The shop, white gables on brick, under green tin.
    s0, s1, half, eave, ridge = -1.19, -0.6, 0.45, 0.31, 0.42
    gabled(model, FR, s0, s1, -half, half, eave, ridge, BRICK, TIN_GREEN,
           ridge_on="p", coat=brick, over=0.012,
           tiles=lambda fr, c: seams(fr, c, pitch=0.03))
    black = (12, 12, 14)
    for side, wall in (("p", -half), ("back p", half)):
        plate(model, FR, side, wall, [(s0, eave - 0.02), (s1, eave - 0.02),
              (s1, eave), ((s0 + s1) / 2, ridge), (s0, eave)],
              (255, 255, 255), shader=masonry(FR, (255, 255, 255), h=0.028,
                                              w=0.2, vary=0.02))
        lit_panes(model, FR, side, wall, (-0.7, -1.09), 0.12, 0.115, 0.245,
                  frame=black)
    lit_panes(model, FR, "back s", s0, (-0.25, 0.25), 0.13, 0.115, 0.245,
              frame=black)
    lit_panes(model, FR, "s", s1, (-0.27, 0.27), 0.2, 0.08, 0.24, frame=black)
    gateway(model, FR, "s", s1, 0.0, 0.16, 0.22, leaf=(92, 108, 118),
            frame=black)
    limb(model, FR, [(-0.9, 0.4, 0.4), (-0.9, 0.4, 0.7)], 0.016, WHITE)
    lying_tank(model, FR, -0.97, 0.54, 0.075, 0.3, 0.062, (250, 250, 250))
    # The forecourt roof, its rim lit green, lamps and their wires on it.
    c0, c1, low, top = s1, 0.455, 0.27, 0.315
    add_block(model, FR, c0, c1 - 0.004, -0.416, 0.416, low, top,
              (134, 134, 134), top_shader=gravel(FR, (134, 134, 134)))
    for off, z0, z1, colour in ((0.0, low, top, LIME),
                                (0.004, low + 0.014, top - 0.014, LEMON)):
        for side, wall, a, b in (("s", c1, -0.42, 0.42), ("p", -0.42, c0, c1),
                                 ("back p", 0.42, c0, c1)):
            plate(model, FR, side, wall, box(a, b, z0, z1), colour, off=off,
                  material=LIT)
    for s, p in ((-0.31, -0.2), (0.16, -0.2), (-0.31, 0.16), (0.16, 0.16)):
        add_block(model, FR, s - 0.045, s + 0.045, p - 0.06, p + 0.06, top,
                  top + 0.02, (214, 214, 218))
        add_block(model, FR, s - 0.04, s + 0.04, p - 0.055, p + 0.055,
                  top + 0.02, top + 0.022, TUBE, material=LIT)
        limb(model, FR, [(s, p, top), (s, math.copysign(0.41, p), top)], 0.012,
             (74, 78, 76))
    for s in (0.01, 0.43):
        for p in (-0.395, 0.395):
            limb(model, FR, [(s, p, 0.0), (s, p, low)], 0.032, (24, 98, 18))
    pumps(model, 0.13, -0.24, 0.24, (214, 214, 210))
    motorcar(model, FR, 0.29, -0.1, (176, 116, 30), a=90, kind="estate")
    motorcar(model, FR, -0.04, 0.165, (236, 236, 236), a=90, kind="van")
    motorcar(model, FR, -0.38, 0.14, (140, 140, 214), a=90, kind="old")
    # The price board on the lawn by the road.
    s0, s1, p = 1.02, 1.24, 0.06
    for s in (s0, s1):
        limb(model, FR, [(s, p, 0.0), (s, p, 0.5)], 0.026, (222, 222, 214))
    for z0, z1, colour in ((0.45, 0.52, (186, 186, 186)),
                           (0.52, 0.535, LEMON), (0.535, 0.59, LIME),
                           (0.59, 0.605, LEMON),
                           (0.605, 0.65, (186, 186, 186))):
        add_block(model, FR, s0 - 0.015, s1 + 0.015, p - 0.035, p + 0.035, z0,
                  z1, colour, material=LIT if colour in LAMPS else None)
    add_block(model, FR, s0, s1, p - 0.012, p + 0.012, 0.27, 0.38,
              (164, 164, 164))
    for side, wall in (("p", p - 0.012), ("back p", p + 0.012)):
        on_wall(model, FR, side, wall, (1.08, 1.13, 1.18), 0.022, 0.31, 0.335,
                (30, 32, 32))
    return model


GREEN_YARD = pebbled(
    yard(FR, (92, 96, 98), blotch=0.3, grain=0.16,
         zones=((0.64, OUT, -0.16, 0.16, GRASS),)),
    (-OUT, -0.6, -OUT, OUT), (0.58, 0.64, -0.22, 0.22),
    (0.64, OUT, -0.22, -0.16), (0.64, OUT, 0.16, 0.22))


RED = (222, 0, 0)
GOLD = (255, 226, 0)
CREAM = (312, 301, 278)


def red_slab(model, s0, s1, p0, p1, z0, z1):
    """A flat red roof, yellow along both edges of its rim."""
    add_block(model, FR, s0, s1, p0, p1, z0, z1, RED,
              top_shader=yard(FR, (206, 0, 0), blotch=0.1, grain=0.14))
    for z in (z0, z1 - 0.016):
        add_block(model, FR, s0 - 0.004, s1 + 0.004, p0 - 0.004, p1 + 0.004, z,
                  z + 0.016, GOLD, top_shader=yard(FR, (206, 0, 0), grain=0.14))


def red_station():
    model = Model()
    paved(model, RED_YARD)
    s0, s1, p0, p1 = -1.17, -0.63, -0.48, 0.51
    coat = render_coat(FR, CREAM)
    add_block(model, FR, s0, s1, p0, p1, 0.0, 0.26, CREAM, side_shader=coat)
    red_slab(model, s0 - 0.03, s1 + 0.03, p0 - 0.07, p1 + 0.03, 0.26, 0.355)
    for p in (-0.445, -0.3):
        add_block(model, FR, -1.06, -0.96, p - 0.05, p + 0.05, 0.355, 0.385,
                  (196, 196, 196))
        add_frustum(model, FR, -1.01, p, 0.04, 0.04, 0.385, 0.39,
                    (110, 112, 114), n=10)
    dark = (54, 52, 52)
    lit_panes(model, FR, "s", s1, (-0.27, 0.235), 0.215, 0.09, 0.26)
    on_wall(model, FR, "s", s1, (-0.02,), 0.115, 0.0, 0.235, (24, 24, 26))
    on_wall(model, FR, "s", s1, (-0.02,), 0.085, 0.01, 0.225, (92, 92, 92),
            0.01)
    # The name on the rim of the roof.
    front = s1 + 0.034
    for off, half, z0, z1, colour in (
            (0.006, 0.31, 0.24, 0.404, GOLD),
            (0.01, 0.296, 0.253, 0.391, (250, 250, 250))):
        add_block(model, FR, front - 0.02, front + off, 0.02 - half,
                  0.02 + half, z0, z1, colour)
    wall_sign(model, FR, "Q-MART", "s", front, 0.02, 0.255, dot=0.0185,
              ink=(20, 20, 20), board=(250, 250, 250), off=0.013, pad=0)
    # Air and a side door on the right, a store door and windows behind.
    on_wall(model, FR, "back p", p1, (-0.795,), 0.29, 0.115, 0.255,
            (250, 250, 250))
    wall_sign(model, FR, "AIR", "back p", p1, -0.795, 0.112, dot=0.0194,
              ink=(30, 20, 220), board=None, off=0.01)
    on_wall(model, FR, "back p", p1, (-0.86,), 0.045, 0.02, 0.09,
            (120, 120, 120))
    on_wall(model, FR, "back p", p1, (-1.03,), 0.13, 0.0, 0.235, dark)
    lit_panes(model, FR, "back s", s0, (-0.25, 0.25), 0.18, 0.11, 0.22)
    on_wall(model, FR, "back s", s0, (0.0,), 0.12, 0.0, 0.22, dark)
    lit_panes(model, FR, "p", p0, (-0.9,), 0.24, 0.11, 0.22)
    cypress(model, FR, -0.55, -0.53, 0.22, r=0.035)

    # The forecourt roof over a wall with a pump at each end.
    s, p0, p1 = 0.6, -0.15, 0.42
    red_slab(model, 0.29, 0.91, -0.31, 0.6, 0.36, 0.455)
    pumps(model, s, p0 - 0.08, p1 + 0.08, (206, 20, 16), h=0.17, w=0.035)
    add_block(model, FR, s - 0.02, s + 0.02, p0 + 0.05, p1 - 0.05, 0.015, 0.16,
              (190, 184, 130))
    for p in (0.0, 0.05, 0.22, 0.27):
        limb(model, FR, [(s, p, 0.0), (s, p, 0.37)], 0.026, (156, 154, 140))
    motorcar(model, FR, 0.83, 0.33, (226, 60, 74), a=90)
    motorcar(model, FR, -0.26, 0.11, (96, 176, 250), kind="old")
    limb(model, FR, [(-0.52, -0.24, 0.0), (-0.52, -0.24, 0.1)], 0.012,
         (170, 170, 170))
    add_block(model, FR, -0.525, -0.515, -0.27, -0.21, 0.1, 0.17,
              (10, 70, 190))
    # The tall sign on its flower bed.
    s, c, half = 1.1, -0.47, 0.155
    for p in (c - 0.1, c + 0.09):
        limb(model, FR, [(s, p, 0.0), (s, p, 0.46)], 0.034, (190, 190, 190))
    add_block(model, FR, s - 0.02, s + 0.02, c - half, c + half, 0.45, 0.69,
              RED)
    for r in ((c - half - 0.004, c - half + 0.014, 0.45, 0.69),
              (c + half - 0.014, c + half + 0.004, 0.45, 0.69),
              (c - half, c + half, 0.446, 0.464),
              (c - half, c + half, 0.676, 0.694)):
        add_block(model, FR, s - 0.024, s + 0.024, *r, GOLD)
    for side, wall in (("s", s + 0.02), ("back s", s - 0.02)):
        wall_sign(model, FR, "GAS", side, wall, c, 0.497,
                  dot=0.0185, ink=(16, 10, 10), board=None, off=0.006,
                  bold=True)
    rng = random.Random(3)
    for _ in range(26):
        q = (rng.uniform(1.04, 1.24), rng.uniform(-0.62, -0.33))
        add_spheroid(model, FR, *q, 0.02, 0.018, rng.choice(
            ((20, 200, 30), (60, 170, 40), (240, 30, 24), (250, 230, 60))),
            rings=3, n=6)
    return model


def bay_lines(lines, colour, w=0.019):
    return [(*line, w, colour) for line in lines]


RED_YARD = yard(FR, (124, 124, 124), blotch=0.5, grain=0.16, zones=(
    (-OUT, -0.5, -OUT, OUT, (92, 98, 86)),
    (1.0, OUT, -OUT, -0.33, (124, 128, 74)),
    (-0.4, -0.24, -0.25, -0.1, (6, 66, 186)),
    (-0.335, -0.305, -0.22, -0.13, WHITE), (-0.37, -0.27, -0.19, -0.16, WHITE)),
    lines=bay_lines([(-0.46, p, -0.06, p) for p in
                     (-0.56, -0.29, -0.02, 0.25, 0.51)], (255, 255, 255))
    + bay_lines([(-0.48, p, -0.48, p + 0.19) for p in
                 (-0.52, -0.25, 0.02, 0.29)], (250, 210, 20)))


# --- Fried chicken ------------------------------------------------------------

# "SFC" stands on two sides of the bucket, once in pak128: so half a turn
# in four steps of 45 degrees comes round to the first image.
BUCKET_PHASES = 4
PLASTER = (238, 234, 204)
AWNING = (212, 40, 40)
SOIL = (92, 78, 68)
GLYPHS = {"S": ("111", "100", "111", "001", "111"),
          "F": ("111", "100", "110", "100", "100"),
          "C": ("111", "100", "100", "100", "111")}


def name_dots():
    """The `(column, row)` of each dot of the name, 11 by 5, from its lower
    left."""
    return [(4 * i + col, 4 - row) for i, letter in enumerate("SFC")
            for row, bits in enumerate(GLYPHS[letter])
            for col, bit in enumerate(bits) if bit == "1"]


def along_edges(ring):
    """For each edge of a plan polygon that runs counterclockwise, a frame
    at its start, `s` along it and `p` inwards, and its length."""
    for (a, b), (c, d) in edges(ring):
        yield (along(FR, a, b, math.degrees(math.atan2(d - b, c - a))),
               math.dist((a, b), (c, d)))


def strip(model, ring, z0, z1, colour, out, inn=0.0):
    """A strip round a building on `ring`."""
    for f, l in along_edges(ring):
        add_block(model, f, -out, l + out, -out, inn, z0, z1, colour)


def bucket(model, s, p, z, phase):
    lathe(model, FR, s, p, [
        (z, 0.076, (250, 246, 248)), (z + 0.2, 0.098, (250, 246, 248))], n=24)
    add_frustum(model, FR, s, p, 0.106, 0.106, z + 0.19, z + 0.215,
                (238, 230, 196), n=20)
    add_spheroid(model, FR, s, p, z + 0.215, 0.1, (232, 222, 184), dome=True,
                 rise=0.35, rings=3, n=16,
                 shader=speckle_shader((236, 226, 188)))
    centre = FR.world(s, p, z)
    dot, step = 0.022, 0.2
    for side in (0, 1):
        for col, row in name_dots():
            a = math.pi * (side - phase / BUCKET_PHASES + 0.2) \
                + step * (col - 5.5)
            z0 = z + 0.068 + dot * row
            low = 0.08 + 0.11 * (z0 - z)
            add_face(model, [FR.world(
                s + r * math.cos(b), p + r * math.sin(b), h) for b, h, r in (
                    (a, z0, low), (a + step, z0, low),
                    (a + step, z0 + dot, low + 0.002),
                    (a, z0 + dot, low + 0.002))],
                     (240, 24, 20), outward=centre)


def planting(model, s, p0, p1, trees):
    """A kerbed hedge along `p` with a few small trees `(p, height)`."""
    add_block(model, FR, s - 0.04, s + 0.04, p0, p1, 0.0, 0.02,
              (120, 120, 122))
    hedge(model, FR, s - 0.022, s + 0.022, p0 + 0.02, p1 - 0.02, 0.045,
          (24, 74, 26))
    for p, h in trees:
        limb(model, FR, [(s, p, 0.0), (s, p, h * 0.6)], 0.014, (84, 60, 42))
        shrub(model, along(FR, s, p), 0.0, 0.0, 0.03, colour=(30, 128, 34))
        add_spheroid(model, FR, s, p, h * 0.72, 0.05, (30, 140, 36), rings=5,
                     n=9, rise=1.2, shader=foliage((34, 146, 40)))


def fried_chicken(phase, snow=False):
    model = Model()
    kept_clear(paved)(model, CHICKEN_YARD)
    s0, s1, p0, p1, cut, back = 0.475, 1.17, -0.55, 0.55, 0.21, 0.085
    corner = [(s1, p1 - cut), (s1 - cut, p1)]
    hall = [(s0, p0), (s1, p0), *corner, (s0, p1)]
    ell = [(s0, p0), (s1, p0), *corner, (back, p1), (back, 0.08), (s0, 0.08)]
    coat = render_coat(FR, PLASTER)
    for ring in (hall, rect(back, s0, 0.08, p1)):
        add_prism(model, FR, ring, 0.0, 0.27, PLASTER, side_shader=coat,
                  top_shader=gravel(FR, SOIL))
    strip(model, ell, 0.27, 0.3, PLASTER, 0.0, 0.03)
    strip(model, ell, 0.035, 0.055, (190, 22, 22), 0.005)
    strip(model, ell, 0.205, 0.265, (190, 22, 22), 0.005)
    # The tower at the corner, the founder on its front.
    t0, q0, top = 0.735, 0.1, 0.52
    tower = [(t0, q0), (s1, q0), *corner, (t0, p1)]
    add_prism(model, FR, tower, 0.27, top - 0.03, PLASTER, side_shader=coat,
              top_shader=gravel(FR, SOIL))
    strip(model, tower, top - 0.03, top, PLASTER, 0.0, 0.03)
    limb(model, FR, [(0.93, 0.32, top - 0.03), (0.93, 0.32, top + 0.03)], 0.03,
         (190, 190, 186))
    face = along(FR, s1 - cut / 2, p1 - cut / 2, 45)

    def disc(z, r, colour, off, *, squash=1.0, t=0.0):
        plate(model, face, "s", 0.0, [
            (t + r * math.cos(a), z + squash * r * math.sin(a))
            for a in (math.pi * k / 8 for k in range(16))], colour, off=off)
    plate(model, face, "s", 0.0, box(-0.148, 0.148, 0.275, 0.49),
          (255, 20, 10))
    white, skin = (250, 252, 252), (250, 184, 168)
    disc(0.4, 0.098, (56, 62, 62), 0.01, squash=0.85)
    disc(0.41, 0.086, white, 0.013, squash=0.8)
    disc(0.372, 0.074, skin, 0.016)
    disc(0.316, 0.042, white, 0.019, squash=0.9)
    plate(model, face, "s", 0.0, box(-0.045, 0.045, 0.342, 0.356), white,
          off=0.019)
    for t in (-0.034, 0.034):
        plate(model, face, "s", 0.0, box(t - 0.022, t + 0.022, 0.382, 0.398),
              (70, 70, 74), off=0.019)
    # The awning round the front, the name on both sides.
    inner = [(s1, p0 - 0.02), *corner, (0.17, p1)]
    outer = [(s1 + 0.05, p0 - 0.05), (s1 + 0.05, p1 - cut + 0.02),
             (s1 - cut + 0.02, p1 + 0.05), (0.2, p1 + 0.05)]
    foot, brow = 0.18, 0.29
    first = len(model.quads)
    for (a, b), (c, d) in zip(zip(inner, inner[1:]), zip(outer, outer[1:])):
        add_solid(model, [FR.world(*q, 0.165) for q in (a, b, d, c)],
                  [FR.world(*q, z) for q, z in ((a, brow), (b, brow),
                                                (d, foot), (c, foot))], AWNING)

    def on_awning(t, z, front):
        out = 0.004 + 0.05 * (brow - z) / (brow - foot)
        return FR.world(s1 + out, t, z) if front else FR.world(t, p1 + out, z)
    for start, step, front in ((-0.41, 0.0235, True), (0.47, -0.0235, False)):
        for col, row in name_dots():
            t, z = start + step * col, 0.187 + 0.019 * row
            add_face(model, [on_awning(*q, front) for q in (
                (t, z), (t + step, z), (t + step, z + 0.019),
                (t, z + 0.019))], (255, 255, 255),
                     outward=FR.world(0.8, 0.0, 0.0))
    sweep(model, first)
    # Windows under it, glass doors across the corner.
    for side, wall, a, n in (("s", s1, -0.44, 6), ("back p", p1, 0.46, 4)):
        lit_panes(model, FR, side, wall, [a + 0.128 * k for k in range(n)],
                  0.11, 0.065, 0.17, frame=(16, 44, 52))
    plate(model, face, "s", 0.0, box(-0.085, 0.085, 0.0, 0.17), (20, 104, 128))
    for t in (-0.038, 0.038):
        plate(model, face, "s", 0.0, box(t - 0.03, t + 0.03, 0.01, 0.17),
              (104, 116, 124), off=0.01)
    # The back: a staff door, a window, a hatch and the bin in the corner.
    gateway(model, FR, "p", 0.08, 0.26, 0.15, 0.2, leaf=(40, 40, 210))
    lit_panes(model, FR, "back s", back, (0.25,), 0.09, 0.1, 0.17,
              frame=(20, 24, 26))
    on_wall(model, FR, "p", p0, (0.8,), 0.11, 0.0, 0.07, (190, 186, 164))
    for wall, s in ((p0, 0.83), (0.08, 0.26)):
        on_wall(model, FR, "p", wall, (s,), 0.035, 0.22, 0.25,
                (255, 255, 255), off=0.012)
    add_block(model, FR, 0.31, 0.46, -0.5, -0.28, 0.0, 0.13, (62, 92, 72))
    add_block(model, FR, 0.3, 0.465, -0.51, -0.27, 0.13, 0.15, (48, 50, 48))
    # On the roof: two coolers, flues, and the bucket that turns.
    for s, p in ((0.9, -0.38), (0.4, 0.33)):
        add_block(model, FR, s - 0.06, s + 0.06, p - 0.045, p + 0.045, 0.27,
                  0.32, (186, 192, 180), side_color=(150, 156, 146))
        add_frustum(model, FR, s, p, 0.03, 0.03, 0.32, 0.325, (70, 76, 72),
                    n=10)
    for s, p, h in ((0.6, -0.42, 0.07), (0.6, -0.27, 0.04), (0.17, 0.2, 0.09),
                    (0.27, 0.42, 0.06), (0.17, 0.4, 0.04)):
        add_frustum(model, FR, s, p, 0.022, 0.022, 0.27, 0.27 + h,
                    (206, 206, 204), n=8)
    limb(model, FR, [(0.56, -0.06, 0.27), (0.56, -0.06, 0.41)], 0.04,
         (150, 150, 152))
    bucket(model, 0.56, -0.06, 0.4, phase)
    # The car park behind.
    planting(model, -0.24, -0.17, 0.55, ((-0.12, 0.16), (0.2, 0.09),
                                         (0.42, 0.11)))
    planting(model, 0.1, -0.35, 0.06, ((-0.31, 0.07), (0.02, 0.09)))
    planting(model, -1.18, -0.53, 0.2, ((-0.44, 0.13), (-0.12, 0.08),
                                        (0.12, 0.17)))
    for p in (-0.2, 0.52):
        limb(model, FR, [(-0.2, p, 0.0), (-0.2, p, 0.1)], 0.014,
             (110, 112, 118))
        add_block(model, FR, -0.206, -0.194, p - 0.03, p + 0.03, 0.08, 0.15,
                  (90, 96, 124))
    on_wall(model, FR, "back s", -0.206, (-0.2,), 0.05, 0.085, 0.145,
            (176, 204, 250))
    motorcar(model, FR, -0.49, 0.18, (24, 30, 224))
    motorcar(model, FR, -0.49, 0.43, (196, 180, 10))
    if snow:
        bank(model, FR, (-1.1, -0.43), (-1.1, -0.3), 0.14)
        bank(model, FR, (-1.13, -0.2), (-1.13, 0.2), 0.05)
    return model


CHICKEN_YARD = pebbled(yard(
    FR, (110, 102, 90), blotch=0.24, grain=0.14, lines=bay_lines(
        [(-0.3, p, -0.68, p) for p in (-0.145, 0.09, 0.31, 0.55)]
        + [(-1.11, -0.55, -1.11, 0.55), (0.04, -0.02, 0.04, 0.5)],
        (250, 250, 20))),
    (0.02, OUT, 0.5, OUT), (1.1, OUT, -OUT, OUT), (0.475, OUT, -OUT, -0.5))


SITES = {
    "shopping_mall": Site("shopping_mall", mall.DIMS, mall.shopping_mall,
                          mall.PLOT),
    "car_dealer": Site("car_dealer", dealer.DIMS, dealer.car_dealer,
                       dealer.PLOT),
    "Moebelhaus": Site("moebelhaus", store.DIMS, store.furniture_store,
                       store.PLOT),
    "MaterialsWholesales": Site("materialswholesales", builders.DIMS,
                                builders.builders_yard, builders.PLOT,
                                winter=True),
    "modern_fuel_station": Site("modern_fuel_station", fuel.DIMS,
                                fuel.modern_fuel_station, fuel.PLOT),
    "TANKE1": Site("tanke1", COLUMN_DIMS, green_station),
    "TANKE2": Site("tanke2", COLUMN_DIMS, red_station),
    "Simutrans_Fried_Chicken": Site(
        "simutrans_fried_chicken", COLUMN_DIMS, fried_chicken,
        winter=partial(fried_chicken, snow=True), phases=BUCKET_PHASES, frame_ms=250),
    "waste_disposal": Site("waste_disposal", waste.DIMS, waste.waste_disposal,
                           waste.PLOT),
}


def square_views():
    """Those of which pak128 drew all four sides."""
    for name, turn in (("Simutrans_Fried_Chicken", 0), ("Moebelhaus", 0),
                       ("MaterialsWholesales", 30)):
        yield from sides(__name__, name, turn)


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
