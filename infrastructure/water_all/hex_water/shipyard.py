"""The shipyard: a concrete hall with a curtain at either end, and beside
it a dry dock with a ship under two gantries.

The way runs along `p`, through the middle of the tile, between the two:
the hall on its `-s` side, the dock on the other.
"""
from __future__ import annotations

import numpy as np

from tools.threed.plot import PLOT, on_wall
from tools.threed.props import shade
from tools.threed.render import LIT
from tools.threed.shaders import cell_noise, everywhere
from tools.threed.solids import (
    Frame, add_block, add_face, add_frustum, add_solid, limb)
from tools.threed.special_colours import WINDOW
from tools.threed.textures import render_coat, weathered, yard

from .quay import LAMP, flat_lattice

CONCRETE, TAN, EDGE = (204, 204, 202), (226, 184, 124), (104, 14, 18)
CURB, FRAME = (204, 206, 206), (150, 150, 162)
SOOT = (24, 28, 32)
HULL, KEEL, DECK = (112, 72, 68), (190, 40, 28), (84, 36, 36)
WHITE = (196, 196, 222)
WALL = 0.525                    # the hall up to its lower roof
HALL = -PLOT, -0.05
UPPER = -0.5, -0.14, -0.6, 0.55, 0.65
DOCK = 0.53                     # the outer edge of the dry dock
WAY = 0.08                      # how far a ship on the way reaches


def yard_of(model, fr: Frame):
    hall(model, fr)
    basin(model, fr)
    ship(model, fr, 0.25)
    for p in (-0.32, 0.31):
        gantry(model, fr, p)


def curtain(fr: Frame):
    """Heavy strips of light blue sheet."""
    base = np.array((128, 200, 240), float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        t = s / 0.042
        k = 0.68 + 0.5 * cell_noise(t, t * 0 + 5) \
            + 0.14 * cell_noise(t, wz / 0.05)
        k = np.where(t % 1.0 < 0.25, k * 0.72, k)
        return everywhere(base * k[:, None])
    return shader


def hall(model, fr: Frame):
    s0, s1 = HALL
    coat = render_coat(fr, CONCRETE, stain=0.45)
    add_block(model, fr, s0, s1, -PLOT, PLOT, 0.0, WALL, CONCRETE,
              side_shader=coat)
    roof(model, fr, s0, s1, -PLOT, PLOT, WALL)
    a, b, c, d, z = UPPER
    add_block(model, fr, a, b, c, d, WALL, z, CONCRETE, side_shader=coat)
    roof(model, fr, a, b, c, d, z)
    for k in range(6):
        p = -0.5 + 0.2 * k
        for s, top in ((s1 - 0.045, WALL), (a + 0.07, z), (b - 0.07, z)):
            add_block(model, fr, s - 0.018, s + 0.018, p - 0.025, p + 0.025,
                      top, top + 0.02, SOOT)
        if k < 5:
            add_block(model, fr, -0.335, -0.305, p + 0.08, p + 0.12, z,
                      z + 0.02 + 0.02 * (k == 2), SOOT)
    strips = curtain(fr)
    for side, wall in (("p", -PLOT), ("back p", PLOT)):
        on_wall(model, fr, side, wall, (-0.32,), 0.31, 0.0, 0.5, SOOT)
        out = -0.012 if side == "p" else 0.012
        add_block(model, fr, -0.465, -0.175, *sorted((wall, wall + out)), 0.0,
                  0.495, (108, 172, 214), side_shader=strips)
    # Lamps and lit panes in no order, as in a yard that works at night.
    for k in range(6):
        on_wall(model, fr, "s", b, (-0.5 + 0.2 * k,), 0.018, 0.59, 0.608, LAMP,
                0.008)
    for p, z in ((-0.55, 0.46), (-0.55, 0.41), (-0.17, 0.44), (-0.17, 0.39),
                 (0.05, 0.45), (0.05, 0.4), (0.24, 0.45), (0.24, 0.4),
                 (0.47, 0.44), (0.47, 0.39)):
        lamp_on(model, fr, s1, p, z, LAMP)
        lamp_on(model, fr, s1, p + 0.05, z - 0.01, WINDOW)
    for side, wall in (("p", c), ("back p", d)):
        for k in range(4):
            on_wall(model, fr, side, wall, (-0.44 + 0.08 * k,), 0.018, 0.58,
                    0.598, LAMP, 0.008)


def lamp_on(model, fr: Frame, s, p, z, colour):
    add_block(model, fr, s, s + 0.008, p - 0.01, p + 0.01, z, z + 0.01,
              colour, material=LIT)


def roof(model, fr: Frame, s0, s1, p0, p1, z):
    """Tan felt inside a dark red rim."""
    add_block(model, fr, s0 - 0.015, s1 + 0.015, p0 - 0.015, p1 + 0.015,
              z - 0.006, z + 0.004, EDGE)
    add_face(model, [fr.world(s, p, z + 0.006) for s, p in
                     ((s0, p0), (s1, p0), (s1, p1), (s0, p1))], TAN,
             outward=fr.world(0, 0, 0),
             shader=yard(fr, TAN, blotch=0.14, grain=0.1))


def basin(model, fr: Frame):
    """The dry dock: a wet floor inside a low wall."""
    w = 0.055
    add_face(model, [fr.world(s, p, 0.004) for s, p in
                     ((HALL[1], -PLOT), (DOCK, -PLOT), (DOCK, PLOT),
                      (HALL[1], PLOT))], (58, 70, 78),
             outward=fr.world(0, 0, -1),
             shader=weathered((66, 78, 86), (38, 46, 54), size=0.07, share=0.6))
    for a in ((HALL[1], DOCK, -PLOT, -PLOT + w), (HALL[1], DOCK, PLOT - w, PLOT),
              (DOCK - w, DOCK, -PLOT + w, PLOT - w)):
        add_block(model, fr, *a, 0.0, 0.095, CURB,
                  top_shader=yard(fr, (212, 214, 212), blotch=0.2),
                  side_shader=render_coat(fr, CURB, stain=0.2))


def gantry(model, fr: Frame, p):
    a, b, z = 0.0, 0.43, 0.44
    for s in (a, b):
        for q in (-0.018, 0.018):
            limb(model, fr, [(s, p + q, 0.0), (s, p + q, z)], 0.014, FRAME)
        for k in range(7):
            sign = 1 if k % 2 else -1
            limb(model, fr, [(s, p - 0.018 * sign, z * k / 7),
                             (s, p + 0.018 * sign, z * (k + 1) / 7)], 0.01,
                 shade(FRAME, 0.8))
    for h in (0.0, 0.035):
        flat_lattice(model, fr.world(a - 0.05, p, z + h),
                     fr.world(b + 0.02, p, z + h), 0.04, FRAME, bar=0.014,
                     pitch=0.045)


# The hull at five heights: how far its ends and its sides reach.
LINES = ((0.02, -0.46, 0.4, 0.05, KEEL), (0.055, -0.5, 0.45, 0.1, KEEL),
         (0.09, -0.52, 0.48, 0.125, (30, 26, 30)),
         (0.102, -0.525, 0.485, 0.13, HULL), (0.14, -0.545, 0.5, 0.135, HULL))


def ship(model, fr: Frame, s):
    """A steamer with its bow at `-p`, on the blocks."""
    def ring(z, a, b, w):
        plan = ((a, 0.0), (a + 0.1, 0.55), (a + 0.22, 0.94), (0.1, 1.0),
                (b - 0.12, 0.92), (b, 0.5))
        rise = [0.07 * max(0.0, (abs(p + 0.02) - 0.3) / 0.2) * z / 0.14
                for p, _ in plan]
        half = [fr.world(s + w * q, p, z + r) for (p, q), r in zip(plan, rise)]
        other = [fr.world(s - w * q, p, z + r) for (p, q), r in
                 zip(plan, rise)]
        return half + other[:0:-1]
    rings = [ring(*line[:4]) for line in LINES]
    for low, high, line in zip(rings, rings[1:], LINES):
        add_solid(model, low, high, line[4], side_color=line[4])
    top = rings[-1]
    centre = fr.world(s, 0.0, 0.0)
    halves = [(top[k], top[k + 1], top[-k - 1], top[-k]) for k in range(1, 5)]
    for face in halves:
        add_face(model, [np.add(q, (0, 0, 0.004)) for q in face], DECK,
                 outward=centre)
    z = 0.14
    houses = ((-0.42, 0.05, 0.06, 0.05, WHITE), (-0.13, 0.08, 0.08, 0.06, WHITE),
              (-0.12, 0.05, 0.05, 0.11, (90, 38, 38)),
              (0.02, 0.05, 0.07, 0.05, (174, 176, 214)),
              (0.15, 0.08, 0.075, 0.075, WHITE), (0.3, 0.05, 0.05, 0.05, WHITE),
              (0.36, 0.05, 0.06, 0.09, (86, 34, 34)))
    for p, dp, ds, h, colour in houses:
        add_block(model, fr, s - ds, s + ds, p - dp, p + dp, z, z + h, colour,
                  side_color=shade(colour, 0.62))
    add_frustum(model, fr, s, 0.09, 0.032, 0.03, z, z + 0.17, (34, 26, 30), n=8)
    add_frustum(model, fr, s, 0.4, 0.02, 0.02, z, z + 0.16, (24, 20, 24), n=8)
    for p, h in ((-0.34, 0.16), (-0.2, 0.26), (0.24, 0.2), (0.44, 0.2)):
        limb(model, fr, [(s, p, z), (s, p, z + h)], 0.014, (96, 26, 26))
        for q in (-0.07, 0.07):
            limb(model, fr, [(s, p, z + h * 0.35), (s + q, p + q, z + h * 0.7)],
                 0.01, (66, 30, 30))
    for side in (-1, 1):            # boats
        for p in (0.0, 0.15):
            add_block(model, fr, s + side * 0.1 - 0.018, s + side * 0.1 + 0.018,
                      p - 0.04, p + 0.04, z + 0.045, z + 0.07, WHITE)
