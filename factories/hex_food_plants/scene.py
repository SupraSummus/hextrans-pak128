"""3D models of pak128's bakery, brewery, canneries, meat packing plant
and chicken farm for the hex grid.

Each stands on the rectangle of its original, `s` towards the lower left
of the picture; those that the hexes have no room for are baked smaller
(`Site.shrink`).

    python3 -m factories.hex_food_plants.scene
    python3 -m factories.hex_food_plants.scene --preview sheet.png
"""
from __future__ import annotations

import math
from pathlib import Path

from factories.hex_food_plants import (
    bakery, brewery, cannery, chicken_farm)
from factories.hex_food_plants.parts import DIMS, PLOT
from tools.threed.building_kit import ground
from tools.threed.plot import (
    INWARD, box, gateway, guard, lathe, limb, on_wall, plate, sashes)
from tools.threed.props import (
    along, rect, shade, text_width, truck, turned_frame, wall_sign)
from tools.threed.render import Model
from tools.threed.sites import Site, main
from tools.threed.square_diff import all_sides
from tools.threed.solids import add_block, add_frustum, add_solid
from tools.threed.textures import felt, masonry, roofing, seams, yard

FACTORIES_DIR = Path(__file__).resolve().parent.parent


# --- The two in a fenced yard -------------------------------------------------

# Three square tiles by two; the originals stand the same way round.
YARD_DIMS = (3, 2)
FR = turned_frame(YARD_DIMS, 120)       # `p` to the right of `s`, the front
YARD = (FR, 1.24, 1.86)
BLACK = (20, 20, 22)
TAR = (40, 40, 42)


def painted(model, fr, shader, *rects):
    """Ground on plan rectangles `(s0, s1, p0, p1)`, the engine's own
    round them."""
    for r in rects:
        ground(model, shader, YARD_DIMS,
               [fr.world(s, p, 0.0)[:2] for s, p in rect(*r)])


def level_boards(fr, colour):
    """Weatherboarding."""
    return masonry(fr, colour, h=0.048, w=9.0, vary=0.02, joint=0.88)


def ridged(p0, p1, eave, ridge):
    """The section of a pitched roof, for `profiled`."""
    return [(p0, eave), ((p0 + p1) / 2, ridge), (p1, eave)]


def profiled(model, f, s0, s1, profile, wall, roof, coat, *, z0=0.0, over=0.02,
             tiles=seams):
    """A block along `s` of `f`, from `z0`, under the roof whose section is
    `profile`, `(p, z)` points from its low to its high `p`."""
    (p0, low), (p1, high) = profile[0], profile[-1]
    for side, at, z in (("p", p0, low), ("back p", p1, high)):
        plate(model, f, side, at, box(s0, s1, z0, z), wall, off=0.0,
              shader=coat)
    for side, at in (("back s", s0), ("s", s1)):
        plate(model, f, side, at, [(p0, z0), *profile, (p1, z0)], wall,
              off=0.0, shader=coat)
    for (a, za), (b, zb) in zip(profile, profile[1:]):
        # The eaves hang past the walls down the slope.
        slope = (zb - za) / (b - a)
        if a == p0:
            a, za = a - over, za - over * slope
        if b == p1:
            b, zb = b + over, zb + over * slope
        low, high = ([f.world(s, p, z + dz) for s, p, z in (
            (s0 - over, a, za), (s1 + over, a, za), (s1 + over, b, zb),
            (s0 - over, b, zb))] for dz in (0.0, 0.02))
        add_solid(model, low, high, roof, top_shader=tiles(f, roof))


def small_print(model, fr, side, wall, a, b, z0, z1):
    """A long sign in letters too small to read."""
    plate(model, fr, side, wall, box(a, b, z0, z1), (252, 252, 252))
    m, h = (z0 + z1) / 2, (z1 - z0) * 0.22
    n = round((b - a) / 0.045)
    t = (b - a) / (n + 1)
    for k in range(1, n + 1):
        if k % 5:
            plate(model, fr, side, wall, box(
                a + t * (k + 0.1), a + t * (k + 0.75), m - h, m + h), BLACK,
                off=0.01)


def canopy(model, fr, side, wall, a, b, z, depth=0.12, colour=TAR):
    """A small roof over a door, falling away from the wall."""
    ds, dp = INWARD[side]

    def at(t, d, h):
        return fr.world(t if dp else wall - ds * d, wall - dp * d if dp else t,
                        h)
    low, high = ([at(a, 0.0, z + dz), at(b, 0.0, z + dz),
                  at(b, depth, z - 0.45 * depth + dz),
                  at(a, depth, z - 0.45 * depth + dz)] for dz in (0.0, 0.016))
    add_solid(model, low, high, colour)


# --- Meat packing -------------------------------------------------------------

RED_BOARDS = (255, 122, 120)
SLATES = (92, 92, 88)
BLUE_TIN = (52, 60, 78)


def swift(model, side, wall, at, z0, dot=0.0194):
    """The packer's name in a white frame."""
    axis, facing = ("p", 1) if side == "s" else (
        "s", 1 if side == "back p" else -1)
    wall_sign(model, FR, "SWIFT", (at, wall), axis, facing, z0, dot=dot,
              ink=(255, 255, 255), board=None, off=0.008, bold=True)
    half, h, t = 0.03 + text_width("SWIFT", dot) / 2, 7.4 * dot, 0.014
    a, b, low, high = at - half, at + half, z0 - 0.03, z0 + h + 0.03
    for r in ((a, b, low, low + t), (a, b, high - t, high),
              (a, a + t, low, high), (b - t, b, low, high)):
        plate(model, FR, side, wall, box(*r), (255, 255, 255))


def meat_packing_plant():
    model = Model()
    painted(model, FR, yard(FR, (128, 128, 126), blotch=0.24, grain=0.14),
            (-0.92, 0.72, -0.83, 1.27), (-0.9, 0.55, -1.0, -0.83),
            (0.72, 1.24, 0.08, 0.36))
    e, q = 1.21, 1.83
    guard(model, FR, [(e, 0.03), (e, -q), (-e, -q), (-e, q), (e, q),
                      (e, 0.55), (0.95, 0.4)], 0.0, 0.15, (255, 192, 126),
          w=0.016, step=0.37, closed=False)
    boards = level_boards(FR, RED_BOARDS)
    white = (255, 255, 255)

    def panes(side, wall, at, z0, h=0.095):
        sashes(model, FR, side, wall, at, 0.075, z0, h, cols=1,
               glass=(46, 44, 50), frame=(255, 255, 255))
    # The barn behind, slated, its gable to the right.
    b0, b1, q0, q1 = -0.755, -0.155, -0.78, 1.13
    across = along(FR, 0.0, 0.0, 90)
    profiled(model, across, q0, q1, ridged(-b1, -b0, 0.52, 0.79), RED_BOARDS,
             SLATES, boards, tiles=lambda f, c: roofing(
                 f, c, course=0.03, tab=0.045, vary=0.5))
    panes("s", b1, (0.72, 0.94), 0.1)
    panes("s", b1, (0.72,), 0.36)
    panes("back p", q1, (-0.32, -0.475, -0.63), 0.37)
    panes("back p", q1, (-0.32, -0.63), 0.1)
    on_wall(model, FR, "back p", q1, (-0.475,), 0.11, 0.0, 0.2, white)
    small_print(model, FR, "back p", q1, -0.73, -0.21, 0.25, 0.315)
    panes("back s", b0, (0.93,), 0.1)
    panes("back s", b0, (0.7, 0.93), 0.37)
    on_wall(model, FR, "back s", b0, (0.715,), 0.11, 0.0, 0.17, white)
    slate = (84, 88, 88)
    on_wall(model, FR, "back s", b0, (-0.035, -0.54), 0.1, 0.0, 0.165, slate)
    canopy(model, FR, "back s", b0, -0.6, -0.16, 0.27, 0.1, slate)
    # The packing hall under a bowed roof of blue tin, the smokehouse and
    # the low stores against its left side.
    front, h0, h1 = 0.427, -0.27, 0.58
    profiled(model, across, h0, h1, [
        (-front, 0.425), (-0.36, 0.475), (-0.25, 0.525), (-0.1, 0.545),
        (0.16, 0.53)], RED_BOARDS, BLUE_TIN, boards)
    for s0, s1, z in ((b1, 0.115, 0.52), (0.115, front, 0.25)):
        add_block(model, FR, s0, s1, q0, h0, 0.0, z, RED_BOARDS,
                  side_shader=boards)
        add_block(model, FR, s0, s1 + 0.02, q0 - 0.02, h0, z, z + 0.02,
                  BLUE_TIN, top_shader=seams(FR, BLUE_TIN, across=True))
    swift(model, "s", front, 0.04, 0.135)
    swift(model, "back p", h1, 0.13, 0.245)
    swift(model, "p", q0, -0.25, 0.145)
    panes("s", front, (0.46,), 0.1)
    gateway(model, FR, "back p", h1, 0.125, 0.27, 0.18, leaf=(206, 202, 202),
            frame=(150, 140, 140))
    on_wall(model, FR, "p", q0, (0.335,), 0.085, 0.0, 0.145, white)
    clay = (232, 152, 112)
    for s, p, z0, z1 in ((0.013, 0.17, 0.5, 1.065), (0.04, -0.04, 0.5, 0.82)):
        lathe(model, FR, s, p, [
            (z0, 0.044, clay), (z1 - 0.06, 0.042, clay),
            (z1 - 0.06, 0.047, shade(clay, 0.8)), (z1, 0.047, clay)], n=12)
        add_frustum(model, FR, s, p, 0.03, 0.03, z1, z1 + 0.002, BLACK, n=10)
    # Crates by the doors.
    wood = (236, 164, 104)
    for s, p, w in ((0.5, 0.36, 0.03), (-0.06, 0.66, 0.03), (0.3, 0.72, 0.035),
                    (0.2, 0.7, 0.03), (-0.81, 0.65, 0.025)):
        add_block(model, FR, s - w, s + w, p - w, p + w, 0.0, 1.7 * w, wood)
    for s, p in ((0.24, 0.76), (-0.92, 0.16)):
        for k in range(4):
            limb(model, FR, [(s + 0.03 * k, p, 0.012 + 0.012 * (k % 2)),
                             (s + 0.06 + 0.03 * k, p + 0.14, 0.012)], 0.02,
                 shade(wood, 0.8 + 0.12 * (k % 3)))
    return model


# --- Old fish cannery ---------------------------------------------------------

BOARDS = (244, 240, 200)
RED_TRIM = (172, 66, 74)
VAT = (232, 186, 112)
LID = shade(VAT, 0.78)
DIRT = (116, 84, 58)


def quoins(model, fr, s0, s1, p0, p1, z):
    """The red posts at the corners of a boarded house."""
    for s, p in rect(s0, s1, p0, p1):
        limb(model, fr, [(s, p, 0.0), (s, p, z)], 0.036, RED_TRIM)


def barn_door(model, fr, side, wall, at, w, h):
    """A red door braced crosswise."""
    dark = shade(RED_TRIM, 0.62)
    a, b, t = at - w / 2, at + w / 2, 0.02
    plate(model, fr, side, wall, box(a, b, 0.0, h), RED_TRIM)
    for r in ([(a, 0.0), (a + t, 0.0), (b, h), (b - t, h)],
              [(b - t, 0.0), (b, 0.0), (a + t, h), (a, h)],
              box(a, b, h - t, h)):
        plate(model, fr, side, wall, r, dark, off=0.01)


def name_board(model, fr, text, s0, s1, p, z0, z1, dot, foot):
    """White letters on a black board along `s`, on posts from `foot`."""
    add_block(model, fr, s0, s1, p - 0.014, p + 0.014, z0, z1, BLACK)
    for s in (s0 + 0.04, s1 - 0.04):
        limb(model, fr, [(s, p, foot), (s, p, z0)], 0.03, (150, 112, 70))
    for side in (1, -1):
        wall_sign(model, fr, text, ((s0 + s1) / 2, p + side * 0.014), "s",
                  side, (z0 + z1) / 2 - 3.7 * dot, dot=dot,
                  ink=(250, 255, 255), board=None, off=0.005)


def old_fish_cannery():
    model = Model()
    fr = along(FR, 0.04, 0.05)
    # Trodden earth, all but a green corner behind the front house.
    painted(model, fr, yard(fr, DIRT, blotch=0.4, grain=0.2),
            (-0.28, 1.17, -1.7, 1.62), (-1.28, -0.28, -1.7, 0.38))
    # A gate stands open at the back.
    guard(model, fr, [(-1.08, -0.38), (-1.27, -0.57), (-1.27, -1.68),
                      (1.155, -1.68), (1.155, 1.6), (-1.27, 1.6),
                      (-1.27, 0.33), (-0.98, 0.04)], 0.0, 0.13,
          (170, 132, 80), w=0.015, step=0.33, closed=False)
    boards = level_boards(fr, BOARDS)
    tin = dict(tiles=lambda f, c: seams(f, c, pitch=0.14), over=0.03)

    def panes(side, wall, at, z0, h, w=0.09, **kw):
        kw = dict(dict(cols=2, rows=2, glass=(150, 142, 140), frame=RED_TRIM),
                  **kw)
        sashes(model, fr, side, wall, at, w, z0, h, **kw)

    def lintelled(side, wall, at, z0):
        panes(side, wall, at, z0, 0.15, 0.13)
        on_wall(model, fr, side, wall, at, 0.15, z0 + 0.15, z0 + 0.18,
                shade(RED_TRIM, 1.15))

    # The cannery: a gabled house behind, a wider front built on to it,
    # and a clerestory astride the ridge.
    s0, mid, s1, p0, p1, eave, top = -1.05, 0.14, 0.59, -1.5, -0.55, 0.58, 0.93
    profiled(model, fr, s0, mid, ridged(p0, p1, eave, top), BOARDS, TAR, boards,
             **tin)
    profiled(model, fr, mid, s1, [(p0, eave), (-1.02, top), (p1, top - 0.02)],
             BOARDS, TAR, boards, **tin)
    quoins(model, fr, s0, s1, p0, p1, eave)
    limb(model, fr, [(s1, p1, eave), (s1, p1, top - 0.03)], 0.036, RED_TRIM)
    limb(model, fr, [(mid, p1, eave), (mid, p1, top - 0.03)], 0.036, RED_TRIM)
    c0, c1, r0, r1 = -0.86, -0.05, -1.32, -0.72
    profiled(model, fr, c0, c1, ridged(r0, r1, 0.9, 1.0), BOARDS, TAR, boards,
             z0=0.6, **tin)
    for s in (c0, c1):
        for p in (r0, r1):
            limb(model, fr, [(s, p, 0.6), (s, p, 0.9)], 0.03, RED_TRIM)
    for side, wall in (("back p", r1), ("p", r0)):
        panes(side, wall, (-0.2, -0.455, -0.71), 0.74, 0.13, 0.18, cols=3)
    name_board(model, fr, "SIMUCANS CO", -1.1, 0.04, -1.02, 1.045, 1.205,
               0.0194, 0.93)
    lathe(model, fr, 0.1, -1.02, [(0.85, 0.036, BLACK), (1.5, 0.036, BLACK)],
          n=10)
    lathe(model, fr, 0.34, -1.02, [
        (0.9, 0.03, RED_TRIM), (0.98, 0.045, RED_TRIM), (1.0, 0.045, RED_TRIM),
        (1.04, 0.0, RED_TRIM)], n=10)
    for z in (0.35, 0.09):
        lintelled("back p", p1, (-0.07, -0.41, -0.75), z)
    barn_door(model, fr, "back p", p1, 0.39, 0.17, 0.21)
    # The gable behind: a barn door, a fish on a white oval, and the name
    # bent over it.
    barn_door(model, fr, "back s", s0, -1.01, 0.3, 0.29)
    for k, letter in enumerate("CANNERY"):
        wall_sign(model, fr, letter, (-0.71 - 0.1 * k, s0), "p", -1,
                  0.64 - 0.008 * (k - 3) ** 2, dot=0.017, ink=(150, 52, 58),
                  board=None, off=0.008)
    blue = (92, 122, 176)

    def swims(pts, colour, off):
        plate(model, fr, "back s", s0, [(-1.02 - t, 0.46 + z) for t, z in pts],
              colour, off=off)
    round_ = [(math.cos(a), math.sin(a))
              for a in (math.pi * k / 8 for k in range(16))]
    swims([(0.27 * a, 0.12 * b) for a, b in round_], (250, 250, 250), 0.008)
    swims([(0.03 + 0.13 * a, 0.045 * b) for a, b in round_], blue, 0.012)
    swims([(-0.06, 0.0), (-0.17, 0.045), (-0.17, -0.045)], blue, 0.012)
    # The loading dock, on legs, with steps at its end.
    plank = (178, 134, 84)
    dock, low, front = 0.2, 0.1, -1.66
    add_block(model, fr, -1.0, dock, front, p0, low - 0.02, low, plank)
    add_block(model, fr, -1.0, dock, front + 0.05, p0, 0.0, low - 0.02,
              (44, 34, 26))
    for k in range(9):
        s = -0.985 + 0.146 * k
        limb(model, fr, [(s, front + 0.02, 0.0), (s, front + 0.02, low)],
             0.02, plank)
    for k in range(4):
        add_block(model, fr, dock + 0.045 * k, dock + 0.045 * (k + 1), front,
                  p0, 0.0, low * (1 - (k + 1) / 5), plank)
    on_wall(model, fr, "p", p0, (-0.475,), 0.3, low, 0.34, RED_TRIM)
    canopy(model, fr, "p", p0, -0.65, -0.28, 0.49, 0.15)
    on_wall(model, fr, "p", p0, (0.04,), 0.1, low, 0.37, RED_TRIM)
    panes("p", p0, (0.04,), 0.27, 0.08, rows=1)
    canopy(model, fr, "p", p0, -0.05, 0.13, 0.45, 0.08)

    def barrel(s, p, z):
        lathe(model, fr, s, p, [(z, 0.04, plank), (z + 0.05, 0.047, plank),
                                (z + 0.1, 0.04, shade(plank, 0.8))], n=10)
    barrel(-0.17, -1.56, low)

    # Three vats at the front, piped into it.
    for p, z in ((-1.335, 0.535), (-1.035, 0.79), (-0.735, 0.645)):
        s = 0.73
        lathe(model, fr, s, p, [(0.0, 0.123, VAT), (z, 0.13, LID),
                                (z + 0.035, 0.02, VAT)], n=20)
        limb(model, fr, ((s, p, z), (s, p, z + 0.09), (s - 0.1, p, z + 0.12),
                         (s1, p, z)), 0.014, BLACK)

    # The gallery to the front house, over the cart way.
    across = along(fr, 0.0, 0.0, 90)
    profiled(model, across, p1, 0.2, ridged(-0.44, -0.2, 0.56, 0.65), BOARDS,
             TAR, boards, z0=0.32, **tin)
    for side, wall in (("s", 0.44), ("back s", 0.2)):
        panes(side, wall, (-0.41, -0.12), 0.4, 0.11, 0.075)
    small_print(model, fr, "s", 0.44, p1 + 0.02, 0.14, 0.325, 0.385)

    # The front house: gable and flat roof side by side.
    s0, s1, p0, mid, p1 = -0.12, 0.82, 0.16, 0.67, 1.24
    profiled(model, across, p0, mid, ridged(-s1, -s0, 0.53, 0.95), BOARDS,
             (88, 88, 88), boards,
             tiles=lambda f, c: seams(f, c, pitch=0.08))
    add_block(model, fr, s0, s1, mid, p1, 0.0, 0.63, BOARDS, side_shader=boards)
    add_block(model, fr, s0 - 0.025, s1 + 0.025, mid - 0.02, p1 + 0.025, 0.63,
              0.655, TAR, top_shader=felt(fr, TAR))
    quoins(model, fr, s0, s1, p0, p1, 0.53)
    for s in (s0, s1):
        limb(model, fr, [(s, mid, 0.0), (s, mid, 0.63)], 0.03, RED_TRIM)
        limb(model, fr, [(s, p1, 0.53), (s, p1, 0.63)], 0.036, RED_TRIM)
    panes("s", s1, (0.315, 0.53), 0.18, 0.17, 0.1)
    panes("s", s1, (1.03,), 0.38, 0.12)
    panes("s", s1, (0.8, 0.98), 0.08, 0.09, rows=1)
    on_wall(model, fr, "s", s1, (0.85,), 0.12, 0.32, 0.52, RED_TRIM)
    canopy(model, fr, "s", s1, 0.77, 0.93, 0.585, 0.09)
    panes("back p", p1, (0.7, 0.5, 0.31, 0.12), 0.51, 0.1)
    panes("back s", s0, (0.97,), 0.47, 0.15, 0.1)
    for at, w, a, b in ((0.96, 0.13, 0.85, 1.08), (0.42, 0.29, 0.27, 0.63)):
        on_wall(model, fr, "back s", s0, (at,), w, 0.0, 0.23, RED_TRIM)
        canopy(model, fr, "back s", s0, a, b, 0.39)
    on_wall(model, fr, "back s", s0, (0.8,), 0.07, 0.07, 0.17, (240, 196, 160))
    for p in (1.12, 0.77):
        barrel(-0.2, p, 0.0)
    panes("p", p0, (0.61,), 0.1, 0.1)
    on_wall(model, fr, "p", p0, (0.41,), 0.1, 0.0, 0.18, RED_TRIM)
    panes("p", p0, (0.41,), 0.09, 0.07, 0.08, rows=1)
    # The outside stair.
    red = shade(RED_TRIM, 0.8)
    f0, f1 = 0.88, 1.03
    add_block(model, fr, s1, f1, 0.71, 1.0, 0.3, 0.32, red)
    for s, p in ((f0, 0.72), (f1 - 0.01, 0.72), (f1 - 0.01, 0.86)):
        limb(model, fr, [(s, p, 0.0), (s, p, 0.42)], 0.024, red)
    guard(model, fr, [(f0, 0.72), (f1 - 0.01, 0.72), (f1 - 0.01, 0.86)], 0.32,
          0.1, red, w=0.014, closed=False)
    steps = 9
    for k in range(steps):
        a = 0.87 + 0.042 * k
        z = 0.32 * (1 - (k + 1) / (steps + 1))
        add_block(model, fr, f0, f1, a, a + 0.045, z - 0.012, z + 0.012,
                  red)
    for s in (f0, f1 - 0.01):
        for z in (0.0, 0.1):
            limb(model, fr, [(s, 0.86, 0.31 + z), (s, 1.26, 0.02 + z)], 0.02,
                 red)
        limb(model, fr, [(s, 1.26, 0.0), (s, 1.26, 0.12)], 0.02, red)
    # The porch over the barn door.
    low, high = ([fr.world(*q, z + dz) for q, z in zip(
        rect(0.05, 0.73, p1, 1.48), (0.43, 0.43, 0.3, 0.3))]
        for dz in (0.0, 0.018))
    add_solid(model, low, high, TAR, top_shader=seams(fr, TAR, pitch=0.16))
    for s in (0.07, 0.71):
        limb(model, fr, [(s, 1.46, 0.0), (s, 1.46, 0.3)], 0.03,
             (190, 146, 92))
    barn_door(model, fr, "back p", p1, 0.42, 0.21, 0.25)
    on_wall(model, fr, "back p", p1, (0.09,), 0.07, 0.17, 0.23, (52, 62, 112))
    on_wall(model, fr, "back p", p1, (0.09,), 0.07, 0.08, 0.12, (206, 214, 40))

    # On its roof: louvres round a flue, a cistern, the head of the stair.
    add_block(model, fr, 0.24, 0.47, 0.22, 0.57, 0.75, 1.12, (150, 150, 140))
    for side, wall in (("s", 0.47), ("back s", 0.24)):
        for k in range(6):
            on_wall(model, fr, side, wall, (0.395,), 0.3, 0.87 + 0.04 * k,
                    0.895 + 0.04 * k, (252, 252, 248))
    add_block(model, fr, 0.21, 0.5, 0.19, 0.6, 1.12, 1.145, TAR)
    lathe(model, fr, 0.36, 0.42, [(1.1, 0.034, BLACK), (1.48, 0.034, BLACK)],
          n=10)
    limb(model, fr, [(0.03, 0.355, 0.65), (0.03, 0.355, 1.3)], 0.024, BLACK)
    s, p, r = 0.24, 0.96, 0.165
    for q in (-0.1, 0.1):
        add_block(model, fr, s - 0.18, s + 0.18, p + q - 0.02, p + q + 0.02,
                  0.655, 0.69, (190, 146, 92))
    lathe(model, fr, s, p, [(0.69, r, VAT), (0.99, r, LID),
                            (1.02, 0.02, VAT)], n=20)
    limb(model, fr, ((0.57, 0.45, 0.72), (0.57, 0.45, 1.07), (0.3, 0.92, 1.07),
                     (0.3, 0.92, 1.0)), 0.022, BLACK)
    limb(model, fr, ((0.04, 0.58, 0.72), (0.04, 0.58, 1.09),
                     (0.17, 0.92, 1.12), (0.17, 0.92, 1.0)), 0.022, BLACK)
    a, b, q0, q1 = 0.42, 0.59, 0.8, 0.95
    add_solid(model, [fr.world(*q, 0.65) for q in rect(a - 0.1, b, q0, q1)],
              [fr.world(*q, 0.93) for q in rect(a + 0.05, b, q0, q1)], BOARDS)
    add_block(model, fr, a + 0.03, b + 0.02, q0 - 0.015, q1 + 0.015, 0.93, 0.95,
              TAR)
    on_wall(model, fr, "s", b, ((q0 + q1) / 2,), 0.07, 0.66, 0.86, RED_TRIM)
    name_board(model, fr, "SEAFOOD", 0.02, 0.72, 1.17, 0.71, 0.87, 0.0194,
               0.65)
    truck(model, fr, -0.69, 0.09, a=-98, cab=(92, 72, 56), load="tipper",
          length=0.38)
    return model


SITES = {
    "bakery": Site("bakery", DIMS, bakery.bakery, PLOT, shrink=True),
    "brewery": Site("brewery", brewery.DIMS, brewery.brewery, brewery.PLOT,
                    shrink=True),
    "cannery": Site("cannery", DIMS, cannery.cannery, PLOT, shrink=True),
    "old_fish_cannery": Site("old_fish_cannery", YARD_DIMS, old_fish_cannery,
                             YARD, winter=True),
    "meat_packing_plant": Site("meat_packing_plant", YARD_DIMS,
                               meat_packing_plant, YARD),
    "chicken_farm": Site(
        "chicken_farm", DIMS, chicken_farm.chicken_farm, PLOT,
        phases=chicken_farm.PHASES, frame_ms=250, shrink=True),
}


def square_views():
    """The two of which pak128 drew all four sides."""
    for name in ("old_fish_cannery", "meat_packing_plant"):
        yield from all_sides(__name__, name, f"factories/{name}.dat/{name}",
                             30)


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
