"""The oil refinery: offices of stone at the left, tanks and silos in the
middle, the pipe plant on its roof at the right."""
from __future__ import annotations

import math
import random

import numpy as np

from factories.hex_oil.parts import (
    ASPHALT, DIMS, FR, PLOT, piping, rusted, vessel, wall_plate)
from tools.threed.building_kit import wall_quad
from tools.threed.factory_kit import SOOT, STEEL
from tools.threed.plot import aerial, lathe, limb
from tools.threed.props import (
    along, bench, fir, hedge, lying_tank, pile, plot_ground, shade, truck,
    wheels)
from tools.threed.render import METAL, Model
from tools.threed.shaders import speckle_shader
from tools.threed.solids import add_block, add_frustum, add_spheroid, ngon
from tools.threed.textures import masonry, render_coat, seams, yard

STONE = (184, 178, 146)
STONEWORK = masonry(FR, STONE, h=0.034, w=0.05, vary=0.34, joint=0.88)
TERRACOTTA = (164, 92, 66)
WHITE = (280, 280, 280)
TIN = (206, 206, 206)
CYAN = (22, 158, 194)
NAVY = (28, 58, 128)
PANE = (104, 122, 134)
SILL = (20, 60, 150)
GREY = (164, 164, 168)
SILVER = (196, 196, 208)
LEAF = (66, 106, 14)
PIPE_RED, PIPE_BLUE = (290, 20, 20), (10, 10, 270)
SOOTY = (104, 102, 108)


def stone_block(model, plan, z0, z1, *, wall=STONEWORK, roof=TERRACOTTA,
                parapet=0.05):
    """A stone building on `plan` of the original, its flat roof behind a
    parapet."""
    s0, s1, p0, p1 = plan
    add_block(model, FR, s0, s1, p0, p1, z0, z1, STONE, side_shader=wall,
              top_shader=speckle_shader(roof))
    if parapet:
        t = 0.03
        for a in ((s0, s1, p0, p0 + t), (s0, s1, p1 - t, p1),
                  (s0, s0 + t, p0, p1), (s1 - t, s1, p0, p1)):
            add_block(model, FR, *a, z1, z1 + parapet, STONE,
                      side_shader=STONEWORK)


def tin_roof(model, plan, z, colour=TIN, *, over=0.03):
    s0, s1, p0, p1 = plan
    add_block(model, FR, s0 - over, s1 + over, p0 - over, p1 + over, z,
              z + 0.022, colour, side_color=shade(colour, 0.7),
              top_shader=seams(FR, colour, pitch=0.045))


def panes(model, side, at, centres, z, *, w=0.23, h=0.145):
    """Windows with cyan bars and a dark sill, `h` high from `z`."""
    for c in centres:
        wall_plate(model, side, at, c, w, z, z + h, CYAN)
        wall_plate(model, side, at, c + 0.008, w - 0.03, z, z + 0.018, SILL,
                   0.012)
        for q in (-0.25, 0.25):
            for z0, z1 in ((0.018, 0.5 * h - 0.004), (0.5 * h + 0.012, h)):
                wall_plate(model, side, at, c + q * w + 0.006, 0.5 * w - 0.022,
                           z + z0, z + z1, PANE, 0.012)


def banded_chimney(model, s, p, r, z0, z1, colour):
    """A slender chimney, two yellow bands under its sooty head; returns
    the world point of its mouth."""
    add_frustum(model, FR, s, p, r * 1.15, r * 0.9, z0, z1, colour, n=10,
                side_shader=render_coat(FR, colour))
    for z in (z1 - 0.18, z1 - 0.09):
        add_frustum(model, FR, s, p, r * 1.08, r * 1.08, z - 0.012, z + 0.012,
                    (226, 208, 40), n=10)
    add_frustum(model, FR, s, p, r * 1.2, r * 1.2, z1 - 0.045, z1,
                (74, 66, 62), n=10)
    return FR.world(s, p, z1)


def gas_sphere(model, s, p):
    """A gas holder on stilts, the sky on its upper half."""
    z, r = 0.8, 0.235
    for k in range(8):
        a = math.pi * k / 4
        q = (s + r * math.cos(a), p + r * math.sin(a))
        limb(model, FR, [(*q, 0.0), (*q, z)], 0.016, (150, 100, 46))
    add_frustum(model, FR, s, p, r * 1.03, r * 1.03, z - 0.012, z + 0.012,
                (220, 160, 84), n=20)
    low, high = np.array((26, 38, 42), float), np.array((180, 216, 240), float)

    def sky(wx, wy, sx, sy, wz):
        t = np.clip((wz - z + r) / (1.7 * r), 0, 1)
        return low + (high - low) * t[:, None], np.ones(len(wx), bool)
    sky.wants_z = True
    add_spheroid(model, FR, s, p, z, r, (150, 186, 208), n=24, rings=12,
                 shader=sky, material=METAL)
    add_frustum(model, FR, s, p, 0.03, 0.03, 0.0, z - r, SOOT, n=6)


def offices(model):
    """The stone offices at the left corner: a low wing with a glazed room
    on its roof, a wing a storey higher behind it."""
    left, right, front, step, back = -1.86, -0.87, -1.51, -0.2, 0.52
    stone_block(model, (left, right, front, step), 0.0, 0.75)
    add_block(model, FR, left, right, -0.5, -0.47, 0.75, 0.81, STONE)
    stone_block(model, (left, right, step, back), 0.0, 0.95, parapet=0)
    tin_roof(model, (left, right, step, back), 0.95)
    room = (-1.6, -1.05, -1.33, -0.98)
    stone_block(model, room, 0.75, 0.92, parapet=0)
    tin_roof(model, room, 0.92)
    wall_plate(model, "-p", -1.33, -1.325, 0.52, 0.755, 0.8, (0, 84, 80))
    for k in range(7):
        wall_plate(model, "-p", -1.33, -1.52 + 0.065 * k, 0.05, 0.8, 0.9,
                   (255, 255, 140))
    for k in range(4):
        z = 0.03 + 0.235 * k
        panes(model, "+p", back, (-1.6, -1.13), z, h=0.13)
        panes(model, "-s", left, (0.02, 0.32) if k == 3 else
              (-1.2, -0.7, -0.3, 0.02, 0.32), z, h=0.13)
        if k < 3:
            panes(model, "-p", front, (-1.39, -1.08), z, w=0.25)
            panes(model, "+s", right, (-1.34, -1.05, -0.76), z)
        if k in (1, 2):
            panes(model, "-p", front, (-1.68,), z, w=0.18)
        panes(model, "+s", right, (0.02, 0.32) if k == 3 else
              (-0.3, 0.02, 0.32), z, h=0.13)
    panes(model, "-p", step, (-1.68, -1.525, -1.157, -0.98), 0.8, w=0.085,
          h=0.13)
    wall_plate(model, "-p", step, -1.36, 0.1, 0.76, 0.93, NAVY)
    wall_plate(model, "-p", front, -1.72, 0.12, 0.0, 0.2, NAVY)
    # Dishes and a mast on the high roof.
    s, p, z = -1.47, 0.23, 0.97
    for k in range(5):
        lathe(model, FR, s, p, [
            (z + 0.06 * k, 0.02, (222, 24, 24) if k % 2 == 0 else WHITE),
            (z + 0.06 * (k + 1), 0.02, WHITE)], n=8)
    for ds, dp in ((-0.1, -0.17), (0.02, 0.15)):
        limb(model, FR, [(s + ds, p + dp, z), (s + ds, p + dp, z + 0.09)], 0.02,
             STEEL)
        aerial(model, FR, s + ds, p + dp, z + 0.11, 0.085, -45,
               (250, 250, 250))


def tank_yard(model):
    """Between the offices and the road: columns, tanks, rusty silos, the
    gas spheres and the two white tanks along the back."""
    for s, p, r, z in ((-0.585, -1.45, 0.076, 0.92), (-0.75, -1.2, 0.076, 0.95),
                       (-0.31, -1.52, 0.078, 0.59), (0.38, -0.94, 0.078, 1.07),
                       (0.3, -0.68, 0.076, 1.06)):
        vessel(model, s, p, r, 0.0, z, GREY, hoops=1)
    s, p = -0.226, -0.91
    vessel(model, s, p, 0.36, 0.0, 0.79, GREY, hoops=1, rise=0.05)
    limb(model, FR, [(s + 0.03, p - 0.32, 0.815), (s + 0.03, p + 0.32, 0.815)],
         0.035, (156, 156, 200))
    # The silos, rusty under black domes.
    for s, p, r, h in ((-0.37, 0.0, 0.112, 0.98), (-0.385, 0.29, 0.112, 0.98),
                       (-0.07, 0.03, 0.112, 0.98), (-0.06, 0.31, 0.112, 0.98),
                       (-0.49, -0.145, 0.104, 0.55),
                       (-0.17, -0.08, 0.104, 0.55)):
        add_frustum(model, FR, s, p, r, r, 0.0, h, (188, 186, 184), n=22,
                    side_shader=rusted((188, 186, 184), (150, 84, 52), h,
                                       length=0.8, share=0.45))
        lathe(model, FR, s, p, [
            (h, r * 1.08, SOOTY), (h + 0.06, r * 1.08, SOOTY),
            (h + 0.1, r * 0.8, SOOTY), (h + 0.12, r * 0.4, SOOTY),
            (h + 0.125, 0.0, SOOTY)])
    for s, p in ((-1.6, 1.2), (-1.0, 1.2)):
        gas_sphere(model, s, p)
    vessel(model, -0.445, 1.625, 0.24, 0.0, 0.92, SILVER)
    vessel(model, -0.35, 0.89, 0.225, 0.0, 0.76, SILVER)
    banded_chimney(model, -0.1, -1.29, 0.035, 0.0, 1.84, (118, 118, 120))
    banded_chimney(model, -0.22, -1.29, 0.032, 0.0, 1.2, (140, 140, 142))
    mouth = banded_chimney(model, -0.23, 1.4, 0.055, 0.0, 1.72, (204, 204, 188))
    # Red racks by the columns, a lagged main from a silo to the big tank.
    red = (196, 30, 34)
    for s, p, run in ((-0.5, -1.62, 0.21), (-0.18, -1.62, 0.21),
                      (0.42, -0.86, -0.2)):
        limb(model, FR, [(s, p, 0.0), (s, p, 0.36)], 0.036, red)
        for z in (0.17, 0.31):
            limb(model, FR, [(s, p, z), (s, p + run, z)], 0.03, red)
    piping(model, ((0.0, 0.25, 0.56), (0.14, 0.25, 0.56), (0.14, 0.25, 0.29),
                   (0.14, -0.35, 0.29), (0.14, -0.35, 0.0)), 0.055,
           (200, 216, 214))
    pile(model, FR, -1.7, 1.62, 0.17, 0.2, (226, 186, 36))
    return mouth


def plant(model):
    """The pipe plant on the roof at the right corner, lorries under a part
    of it, two white tanks on the block behind."""
    z, roof, front = 0.285, (196, 190, 168), 0.99
    for plan in ((1.39, 1.86, 0.685, 1.86), (0.51, 1.39, front, 1.86)):
        stone_block(model, plan, 0.0, z, roof=roof, parapet=0)
    add_block(model, FR, 0.56, 1.39, 0.74, front, z - 0.03, z, STONE,
              top_shader=speckle_shader(roof))
    for s in (1.46, 1.6):
        wall_plate(model, "-p", 0.685, s, 0.08, 0.08, 0.23, PANE)
        for ds in (-0.022, 0.022):
            wall_plate(model, "-p", 0.685, s + ds, 0.024, 0.08, 0.23,
                       (232, 222, 246), 0.01)
    wall_plate(model, "-p", 0.685, 1.74, 0.1, 0.0, 0.22, NAVY)
    stone_block(model, (-0.05, 0.51, front, 1.83), 0.0, 0.27,
                roof=(196, 192, 184), parapet=0.03)
    for s, w, z0, z1, colour in ((0.076, 0.08, 0.05, 0.18, PANE),
                                 (0.22, 0.1, 0.0, 0.19, NAVY),
                                 (0.386, 0.08, 0.05, 0.18, PANE)):
        wall_plate(model, "-p", front, s, w, z0, z1, colour)
    for s, p in ((0.3, 1.09), (0.33, 1.54)):
        for q in ngon(s, p, 0.12, 6):
            limb(model, FR, [(*q, 0.27), (*q, 0.44)], 0.016, SILVER)
        vessel(model, s, p, 0.14, 0.43, 0.45, SILVER, hoops=0, rise=0)
        vessel(model, s, p, 0.113, 0.45, 0.6, SILVER, hoops=0, rise=0.2,
               cap=(255, 255, 255))
    for s, p in ((0.126, 1.4), (0.27, 1.37), (0.42, 1.35)):
        vessel(model, s, p, 0.045, 0.27, 0.41, PIPE_RED, hoops=0, material=None)
    # Vessels and hoods.
    s, p = (0.79, 1.44)
    lying_tank(model, FR, s, p, z + 0.17, 0.36, 0.09, SILVER)
    for s, p in ((0.66, 1.44), (0.92, 1.44)):
        add_block(model, FR, s - 0.02, s + 0.02, p - 0.08, p + 0.08,
                  z, z + 0.12, GREY)
    s, p = (1.19, 1.54)
    for r0, r1, z0, z1 in ((0.1, 0.09, 0.0, 0.1), (0.09, 0.045, 0.1, 0.24),
                           (0.045, 0.045, 0.24, 0.45)):
        add_frustum(model, FR, s, p, r0, r1, z + z0, z + z1, SILVER, n=14,
                    material=METAL)
    for s, p, h in ((1.405, 0.862, 0.28), (1.327, 1.676, 0.2),
                    (1.62, 1.62, 0.22)):
        vessel(model, s, p, 0.045, z, z + h, SILVER, hoops=0)
    for s, p, a, b, h in ((1.52, 1.44, 0.18, 0.08, 0.11),
                          (1.33, 1.13, 0.08, 0.06, 0.09),
                          (1.62, 1.06, 0.18, 0.07, 0.04),
                          (1.0, 1.2, 0.14, 0.09, 0.1),
                          (0.72, 1.16, 0.12, 0.06, 0.06)):
        s0, s1, p0, p1 = (s - a, s + a, p - b, p + b)
        add_block(model, FR, s0, s1, p0, p1, z, z + h * 0.6, SILVER)
        add_block(model, FR, s0 + 0.03, s1 - 0.03, p0 + 0.03, p1 - 0.03,
                  z + h * 0.6, z + h, SILVER)
    banded_chimney(model, 0.82, 1.7, 0.03, z, 1.05, (184, 184, 170))
    # Blue pipes round the vessels, red ones over them.
    y = z + 0.04
    for points in (((1.29, 0.76, y), (1.54, 0.76, y), (1.54, 1.0, y),
                    (1.29, 1.0, y), (1.29, 0.76, y)),
                   ((0.58, 0.97, y), (1.16, 0.97, y)),
                   ((0.73, 0.85, y), (1.24, 0.85, y)),
                   ((1.8, 0.78, z - 0.1), (1.8, 0.78, y), (1.8, 1.8, y),
                    (1.8, 1.8, z - 0.05)),
                   ((1.0, 1.75, y), (1.8, 1.8, y)),
                   ((1.0, 1.75, y), (1.0, 1.4, y)),
                   ((1.0, 1.4, y), (1.36, 1.4, y), (1.36, 1.0, y)),
                   ((1.36, 1.22, y), (1.8, 1.22, y))):
        piping(model, points, 0.034, PIPE_BLUE)
    for points in (((0.8, 0.735, z + 0.01), (1.39, 0.735, z + 0.01),
                    (1.83, 0.7, z + 0.01)),
                   ((0.72, 1.0, z), (0.72, 1.0, z + 0.2), (1.05, 1.0, z + 0.2),
                    (1.05, 1.24, z + 0.26)),
                   ((0.86, 1.36, z), (0.86, 1.36, z + 0.36),
                    (1.0, 1.36, z + 0.36),
                    (1.0, 1.1, z + 0.36), (1.0, 1.1, z)),
                   ((0.75, 0.9, z + 0.12), (0.98, 1.4, z + 0.12)),
                   ((1.16, 1.0, z), (1.16, 0.92, z + 0.22),
                    (1.16, 1.18, z + 0.22),
                    (1.2, 1.2, z)),
                   ((1.1, 1.42, z), (1.1, 1.42, z + 0.3),
                    (1.12, 1.56, z + 0.36)),
                   ((1.42, 1.66, z + 0.24), (1.42, 1.66, z + 0.3),
                    (1.42, 1.8, z + 0.3), (1.42, 1.8, z)),
                   ((1.66, 1.66, z + 0.22), (1.66, 1.66, z + 0.29),
                    (1.66, 1.82, z + 0.29), (1.66, 1.82, z))):
        piping(model, points, 0.03, PIPE_RED)


def tanker(model, s, p, colour):
    """A road tanker as pak128 draws it, larger than its cars, its cab
    towards `+s`."""
    f = along(FR, s, p)
    add_block(model, f, -0.42, 0.42, -0.05, 0.05, 0.04, 0.07, SOOT)
    wheels(model, f, (-0.34, -0.24, -0.14, 0.2, 0.38), 0.075, 0.035)
    lying_tank(model, f, -0.1, 0.0, 0.16, 0.58, 0.085, colour, material=None)
    add_block(model, f, 0.27, 0.36, -0.08, 0.08, 0.06, 0.22, colour)
    add_block(model, f, 0.36, 0.45, -0.075, 0.075, 0.05, 0.14, colour)
    wall_quad(model, f, (0.36, -0.07), (0.36, 0.07), 0.15, 0.21, 0.004,
              (170, 200, 220), (-1, 0))


def lamp(model, s, p, h=0.27):
    limb(model, FR, [(s, p, 0.0), (s, p, h)], 0.026, (136, 176, 220))
    for z, colour in ((h, WHITE), (h + 0.025, SOOT)):
        add_block(model, FR, s - 0.01, s + 0.06, p - 0.03, p + 0.03, z,
                  z + 0.025, colour)


def gate_house(model, s, p, door):
    """A cyan sentry box, its door towards `door`, a barrier beside it."""
    add_block(model, FR, s - 0.08, s + 0.08, p - 0.08, p + 0.08, 0.0, 0.23,
              CYAN)
    add_block(model, FR, s - 0.085, s + 0.085, p - 0.085, p + 0.085, 0.23,
              0.255, (118, 112, 118))
    f = along(FR, s, p, door)
    wall_quad(model, f, (0.08, -0.045), (0.08, 0.025), 0.0, 0.16, 0.005,
              (150, 84, 26), (-1, 0))
    wall_quad(model, along(f, 0, 0, 90), (0.08, -0.045), (0.08, 0.045), 0.09,
              0.17, 0.005, (222, 222, 250), (-1, 0))
    for k in range(5):
        z = 0.055 * k
        limb(model, f, [(0.02, 0.13, z), (0.02, 0.13, z + 0.055)], 0.02,
             (214, 20, 20) if k % 2 else (244, 244, 244))


def boundary(model):
    """The stone wall round the works, open for the two gates."""
    e, i = 1.86, 1.825      # outer and inner face
    for plan in ((-0.54, e, -e, -i), (i, e, -e, 0.2), (-e, e, i, e),
                 (-e, -i, 0.52, e)):
        add_block(model, FR, *plan, 0.0, 0.21, shade(STONE, 1.05),
                  side_shader=STONEWORK)


def raffinerie() -> tuple[Model, tuple]:
    model = Model()
    green, gravel = (90, 122, 28), (128, 126, 140)
    zones = [
        (-0.9, 1.86, 0.18, 0.7, ASPHALT), (0.6, 0.95, -1.2, 0.7, ASPHALT),
        (-0.88, -0.52, -1.86, 1.0, ASPHALT), (-1.86, -0.9, -1.86, -1.5, green),
        (-1.86, -1.5, -1.76, -1.66, (140, 74, 68)),
        (0.1, 0.62, -0.5, 0.52, green), (0.95, 1.86, -1.15, -0.5, TERRACOTTA),
        (-1.86, -0.2, 0.55, 1.86, (150, 146, 132))]
    plot_ground(model, PLOT, DIMS, yard(
        FR, gravel, grain=0.4, blotch=0.4, zones=zones,
        discs=[(0.33, 0.78, 0.2, (138, 138, 156)),
               (0.0, 0.8, 0.13, (96, 96, 112))]))
    boundary(model)
    offices(model)
    mouth = tank_yard(model)
    plant(model)
    # The corner store, windows over the wall.
    s0, s1, p0, p1 = 0.93, 1.8, -1.8, -1.16
    stone_block(model, (s0, s1, p0, p1), 0.0, 0.41, parapet=0)
    tin_roof(model, (s0, s1, p0, p1), 0.41)
    for side, at, first, n in (("-p", p0, 1.005, 6), ("+s", s1, -1.684, 4)):
        for k in range(n):
            c = first + 0.137 * k
            wall_plate(model, side, at, c, 0.08, 0.205, 0.385, NAVY)
            for z in (0.22, 0.31):
                wall_plate(model, side, at, c + 0.008, 0.045, z, z + 0.07,
                           PANE, 0.01)
    # The drum store under its green roof, doors open on the paved yard.
    s0, s1, p0, p1 = 0.79, 1.72, -0.48, 0.14
    stone_block(model, (s0, s1, p0, p1), 0.0, 0.32, parapet=0)
    add_block(model, FR, s0 - 0.05, s1 + 0.05, p0 - 0.05, p1 + 0.05, 0.32,
              0.345, (0, 170, 166), top_shader=speckle_shader((102, 166, 146)))
    for s, inside in ((0.965, (70, 58, 46)), (1.245, (134, 70, 60)),
                      (1.536, (134, 70, 60))):
        wall_plate(model, "-p", p0, s, 0.23, 0.0, 0.29, NAVY)
        wall_plate(model, "-p", p0, s, 0.16, 0.0, 0.26, inside, 0.01)
    for p in (-0.305, -0.15, 0.024):
        wall_plate(model, "+s", s1, p, 0.075, 0.18, 0.26, NAVY)
        wall_plate(model, "+s", s1, p - 0.012, 0.045, 0.195, 0.26, PANE, 0.01)
    for colour, *spots in (
            ((52, 160, 160), (1.03, -0.6), (1.1, -0.56), (1.1, -0.66)),
            ((90, 24, 30), (1.33, -0.62), (1.4, -0.58), (1.42, -0.66)),
            ((224, 216, 206), (1.58, -0.56)), ((140, 140, 144), (0.83, -0.56))):
        for s, p in spots:
            vessel(model, s, p, 0.05, 0.0, 0.13, colour, hoops=0,
                   material=None)
    # Yellow bags behind the cyan gate.
    yellow = (255, 255, 120)
    add_block(model, FR, 0.24, 0.86, -1.8, -1.44, 0.0, 0.12, yellow)
    rng = random.Random(4)
    for i in range(7):
        for j in range(5):
            z = 0.12 + rng.uniform(0.0, 0.05)
            s, p = 0.24 + 0.09 * i, -1.8 + 0.074 * j
            add_block(model, FR, s, s + 0.08, p, p + 0.064, 0.1, z,
                      shade(yellow, rng.uniform(0.9, 1.0)))
    for plan in ((0.12, 0.93, -1.4, -1.36), (0.12, 0.16, -1.86, -1.36)):
        add_block(model, FR, *plan, 0.0, 0.2, STONE, side_shader=STONEWORK)
    wall_plate(model, "-p", -1.86, 0.727, 0.33, 0.0, 0.23, CYAN)
    for s in (0.648, 0.806):
        wall_plate(model, "-p", -1.86, s, 0.125, 0.025, 0.205, (206, 146, 100),
                   0.01)
        for d in (-1, 1):
            limb(model, FR, [(s - 0.06 * d, -1.872, 0.03),
                             (s + 0.06 * d, -1.872, 0.2)], 0.016, CYAN)
    # The gardens: hedges, a fir, benches.
    for plan in ((-1.86, -1.5, -1.6, -1.53), (-1.55, -1.4, -1.84, -1.6),
                 (-1.86, -1.5, -1.86, -1.76), (0.08, 0.2, -0.5, 0.52),
                 (0.52, 0.62, -0.5, 0.0)):
        hedge(model, FR, *plan, h=0.09, colour=LEAF)
    fir(model, FR, -1.28, -1.74, 0.5, r=0.11, colour=(30, 124, 10))
    for p in (-0.08, 0.2):
        bench(model, FR, 0.27, p, colour=(150, 62, 64))
    for s, p in ((-0.83, -1.56), (0.0, -1.36), (0.67, -0.61), (0.24, 0.36)):
        lamp(model, s, p)
    gate_house(model, -0.99, -1.69, -90)
    gate_house(model, 1.76, 0.3, 0)
    tanker(model, 1.34, 0.56, (76, 66, 268))
    truck(model, FR, 0.72, 0.84, cab=(24, 24, 255), load="tank",
          colour=(150, 150, 190), a=-90)
    truck(model, FR, 1.1, 0.83, cab=(20, 255, 20), load="flat", a=-90,
          length=0.3)
    return model, mouth


