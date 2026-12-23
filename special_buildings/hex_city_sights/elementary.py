"""The two elementary schools: a low one of pink brick under a pale roof,
on an L, and a tall one of red brick with a second roof across its hipped
one, each with its playground."""
from __future__ import annotations

from tools.threed.building_kit import ground, plot_corners
from tools.threed.plot import (
    box, broadleaf, cypress, gabled, lathe, limb, Look, on_wall, palings,
    plate)
from tools.threed.props import (
    along, hedge, motorcar, plot_of, shrub)
from tools.threed.render import LIT, Model
from tools.threed.solids import (
    add_block, add_face, add_solid, add_spheroid)
from tools.threed.special_colours import LAMPS
from tools.threed.textures import (
    flowers, masonry, roofing, sheeting, weathered, yard)

PLOTS = {1: plot_of((3, 2), (120, 1.24, 1.86)),
         2: plot_of((2, 2), (120, 1.24, 1.24))}
LAWN = (112, 128, 44)
LOOK = Look()

# --- The low one --------------------------------------------------------------

LOW = PLOTS[1][0]
PINK = (218, 164, 150)
MINT = (190, 216, 210)
RUBBLE = (170, 150, 118)
PALE_PINK = (222, 200, 204)


def pane(model, side, wall, at, z=0.115, h=0.18, w=0.095, fr=LOW):
    for t in at:
        plate(model, fr, side, wall, box(t - w / 2 - 0.02, t + w / 2 + 0.02,
                                         z - 0.02, z + h + 0.02), (212, 164, 168),
              off=0.006)
        plate(model, fr, side, wall, box(t - w / 2, t + w / 2, z, z + h),
              (98, 114, 126), off=0.01)
        plate(model, fr, side, wall, box(t - w / 2, t + w / 2, z + h * 0.55,
                                         z + h * 0.62), (206, 160, 164), off=0.012)
        plate(model, fr, side, wall, box(t + w / 2 - 0.014, t + w / 2, z,
                                         z + h), (22, 20, 26), off=0.013)


def pink_house(model):
    brick = weathered(PINK, (192, 138, 124), size=0.05, share=0.45)

    def sheets(fr, colour):
        return weathered(colour, (206, 228, 224), size=0.3, share=0.4)
    for box_, on in (((-1.16, 0.78, -1.73, -0.78), "s"),
                     ((-1.1, -0.28, -1.255, 0.37), "p")):
        gabled(model, LOW, *box_, 0.385, 0.575, PINK, MINT, ridge_on=on,
               coat=brick, tiles=sheets)
    stones = weathered(RUBBLE, (120, 100, 76), size=0.04, share=0.5)
    for s0, s1, p0, p1 in ((-1.16, 0.78, -1.73, -0.78), (-1.1, -0.28, -0.78, 0.37)):
        add_block(model, LOW, s0 - 0.012, s1 + 0.012, p0 - 0.012, p1 + 0.012, 0,
                  0.055, RUBBLE, side_shader=stones)
    pane(model, "s", 0.78, (-1.62, -0.87))
    pane(model, "back p", -0.78, (0.635, 0.383, 0.11, -0.13))
    pane(model, "s", -0.28, (-0.64, -0.396, -0.125, 0.146))
    pane(model, "back p", 0.37, (-0.425,))
    # Behind, which pak128 never showed.
    pane(model, "p", -1.73, [0.55 - 0.3 * k for k in range(6)])
    pane(model, "back s", -1.16, [-1.5, -1.05])
    pane(model, "back s", -1.1, [-0.7, -0.35, 0.0, 0.2])
    steel = (150, 150, 162)
    plate(model, LOW, "s", 0.78, box(-1.42, -1.08, 0, 0.32), steel, off=0.008)
    for t in (-1.33, -1.17):
        plate(model, LOW, "s", 0.78, box(t - 0.065, t + 0.065, 0.02, 0.29),
              (92, 106, 118), off=0.014)
        plate(model, LOW, "s", 0.78, box(t + 0.055, t + 0.07, 0.02, 0.3),
              (16, 16, 20), off=0.018)
    wood = (150, 84, 14)
    plate(model, LOW, "back p", 0.37, box(-0.93, -0.58, 0.04, 0.31), wood,
          off=0.008)
    for t in (-0.835, -0.675):
        plate(model, LOW, "back p", 0.37, box(t - 0.06, t + 0.06, 0.05, 0.28),
              (76, 66, 48), off=0.014)
        plate(model, LOW, "back p", 0.37, box(t - 0.05, t + 0.05, 0.16, 0.19),
              (110, 96, 70), off=0.018)
    # The way in, between two beds with a cypress in each.
    add_block(model, LOW, 0.78, 1.06, -1.38, -1.07, 0, 0.035, (206, 204, 200),
              top_shader=weathered((214, 212, 208), (178, 176, 172), size=0.07))
    black = (24, 24, 26)
    for p in (-1.38, -1.07):
        limb(model, LOW, [(1.05, p, 0), (1.05, p, 0.09), (0.8, p, 0.14)], 0.014,
             black)
    soil = weathered((132, 66, 36), (96, 44, 24), size=0.05)
    for p0, p1, s, p in ((-1.7, -1.4, 0.92, -1.57), (-1.04, -0.76, 0.93, -0.9)):
        add_block(model, LOW, 0.8, 1.07, p0, p1, 0, 0.012, (132, 66, 36),
                  top_shader=soil)
        cypress(model, LOW, s, p, 0.07, 0.42, LOOK, (48, 152, 20))
    # Steps and rails at the other door.
    add_block(model, LOW, -0.95, -0.56, 0.37, 0.47, 0, 0.03, (150, 152, 150))
    add_block(model, LOW, -0.57, -0.51, 0.37, 0.5, 0, 0.06, (206, 206, 204))
    for z in (0.05, 0.09):
        limb(model, LOW, [(-0.95, 0.48, z), (-0.52, 0.48, z)], 0.014, black)
    limb(model, LOW, [(-0.67, -1.255, 0.56), (-0.67, -1.255, 0.95)], 0.014,
         (84, 86, 90))
    limb(model, LOW, [(0.45, -1.0, 0.44), (0.45, -1.0, 0.52)], 0.03,
         (110, 112, 114))


def steel_swing(model, s, p, a):
    """Two seats on teal ropes in a white frame."""
    f = along(LOW, s, p, a)
    white = (222, 222, 224)
    for q in (-0.14, 0.14):
        limb(model, f, [(-0.07, q, 0), (0, q, 0.2), (0.07, q, 0)], 0.018, white)
    limb(model, f, [(0, -0.14, 0.2), (0, 0.14, 0.2)], 0.02, white)
    for q in (-0.06, 0.06):
        for d in (-0.03, 0.03):
            limb(model, f, [(0, q + d, 0.2), (0, q + d, 0.05)], 0.012,
                 (124, 190, 178))
        add_block(model, f, -0.02, 0.02, q - 0.04, q + 0.04, 0.04, 0.055,
                  (20, 18, 16))


def chute(model, s, p, a):
    """A slide that runs along `s` from a red ladder into sand."""
    f = along(LOW, s, p, a)
    red = (116, 22, 14)
    for q in (-0.05, 0.05):
        limb(model, f, [(-0.2, q, 0), (-0.14, q, 0.16)], 0.018, red)
    for k in range(4):
        x, z = -0.19 + 0.015 * k, 0.03 + 0.037 * k
        limb(model, f, [(x, -0.05, z), (x, 0.05, z)], 0.016, red)
    a_, b = (-0.14, 0.16), (0.18, 0.02)
    ring = [(a_[0], -0.05, a_[1]), (b[0], -0.05, b[1]), (b[0], 0.05, b[1]),
            (a_[0], 0.05, a_[1])]
    add_solid(model, [f.world(*q) for q in ring],
              [f.world(x, y, z + 0.012) for x, y, z in ring], (142, 142, 142))
    for q in (-0.05, 0.05):
        limb(model, f, [(a_[0], q, a_[1] + 0.02), (b[0], q, b[1] + 0.02)], 0.018,
             (206, 204, 204))
    add_block(model, f, 0.18, 0.26, -0.05, 0.05, 0, 0.008, (164, 116, 20))


def elementary_1():
    model = Model()
    asphalt = (86, 90, 92)
    ground(model, yard(LOW, asphalt, blotch=0.12, grain=0.14, zones=(
        (-0.62, 1.24, 0.63, 1.86, LAWN), (-1.24, -0.62, 0.72, 1.86, LAWN)),
        ), (3, 2), plot_corners(LOW, 1.24, 1.86))
    pink_house(model)
    for p, c, s in ((-0.62, (238, 242, 244), 0.03), (-0.32, (30, 92, 128), 0.01),
                    (0.0, (176, 92, 78), 0.04), (0.27, (182, 56, 140), 0.04)):
        motorcar(model, LOW, s, p, c)
    palings(model, LOW, [(-0.38, 0.67), (1.2, 0.67), (1.2, 1.82), (-1.14, 1.82),
                         (-1.14, 0.95)], 0, 0.15, PALE_PINK, pitch=0.062, w=0.5,
            rails=(0.3, 0.8))
    for s, p, a in ((0.38, 0.82, 90), (0.1, 1.02, 0), (0.14, 1.44, 0)):
        steel_swing(model, s, p, a)
    chute(model, 0.85, 1.09, 90)
    chute(model, 0.8, 1.6, 0)
    broadleaf(model, LOW, -0.55, 1.26, 0.86, 0.33, LOOK, (74, 86, 10))
    return model


# --- The tall one -------------------------------------------------------------

TALL = PLOTS[2][0]
RED_BRICK = (164, 88, 54)
TILE = (170, 104, 72)
CREAM = (204, 172, 128)
WINE = (132, 86, 80)
SOOT = (112, 94, 98)
S0, S1, HALF = -0.84, 0.08, 0.95
EAVE, RIDGE = 0.85, 1.18
MID = (S0 + S1) / 2


def casement(model, side, wall, at, z, h, w=0.09):
    """A tall window of lilac panes on a red sill."""
    for t in at:
        plate(model, TALL, side, wall, box(t - w / 2, t + w / 2, z, z + h),
              (104, 72, 72), off=0.006)
        plate(model, TALL, side, wall, box(t - w / 2 - 0.01, t + w / 2 + 0.01,
                                           z - 0.016, z + 0.004), (170, 12, 16),
              off=0.012)
        n = max(3, round(h / 0.035))
        for d in (-1, 1):
            for k in range(n):
                a = z + 0.006 + (h - 0.012) * k / n
                plate(model, TALL, side, wall,
                      box(t + d * w * 0.24 - w * 0.17, t + d * w * 0.24 + w * 0.17,
                          a, a + h / n * 0.72), (214, 200, 232) if k > n // 2 - 1
                      else (134, 160, 160), off=0.01)


def tiled(model, ring, colour, fr=TALL):
    """One slope of the roof through `(s, p, z)` points."""
    under = fr.world(MID, 0, 0)
    tiles = roofing(fr, colour, course=0.03, tab=0.03, vary=0.45)
    q = [fr.world(*v) for v in ring]
    for i in range(1, len(q) - 1, 2):
        add_face(model, [q[0], q[i], q[i + 1], q[min(i + 2, len(q) - 1)]],
                 colour, outward=under, shader=tiles)


def red_house(model):
    fr = TALL
    brick = masonry(fr, RED_BRICK, h=0.028, w=0.06, vary=0.3)
    add_block(model, fr, S0, S1, -HALF, HALF, 0, EAVE, RED_BRICK,
              side_shader=brick)
    stone = weathered((172, 154, 148), (140, 116, 112), size=0.06)
    o = 0.01
    add_block(model, fr, S0 - o, S1 + o, -HALF - o, HALF + o, 0, 0.17,
              (172, 154, 148), side_shader=stone)
    add_block(model, fr, S0 - 0.02, S1 + 0.02, -HALF - 0.02, HALF + 0.02, 0.17,
              0.195, (190, 150, 106))
    piers = (-0.255, -0.095, 0.08, 0.25)
    columns = (-0.83, -0.66, -0.505, -0.35, 0.34, 0.515, 0.69, 0.855)
    inner = (-0.175, -0.008, 0.165)
    for side, wall in (("s", S1), ("back s", S0)):
        casement(model, side, wall, columns + inner, 0.51, 0.21)
        casement(model, side, wall, columns + inner, 0.23, 0.2)
        casement(model, side, wall, columns, 0.03, 0.12)
        on_wall(model, fr, side, wall, inner, 0.11, 0.0, 0.155, (196, 184, 212),
                0.016)
        on_wall(model, fr, side, wall, inner, 0.016, 0.0, 0.155, (112, 84, 78),
                0.02)
        on_wall(model, fr, side, wall, piers, 0.05, 0, 1.08, CREAM, 0.022)
        for p in (-HALF, HALF):
            on_wall(model, fr, side, wall, (p * 0.972,), 0.055, 0, EAVE, CREAM,
                    0.022)
    brown = (152, 118, 82)
    for side, wall in (("back p", HALF), ("p", -HALF)):
        at = (-0.04, -0.2, -0.56, -0.72)
        casement(model, side, wall, at, 0.51, 0.21)
        casement(model, side, wall, at, 0.23, 0.2)
        casement(model, side, wall, at, 0.03, 0.12)
        plate(model, fr, side, wall, box(-0.5, -0.27, 0, EAVE), brown, off=0.022,
              shader=sheeting(fr, brown, pitch=0.05, depth=0.3))
        for s in (S0 + 0.03, S1 - 0.03):
            on_wall(model, fr, side, wall, (s,), 0.055, 0, EAVE, CREAM, 0.022)
    # The hipped roof.
    g = 0.06
    a, b, c, d = S0 - g, S1 + g, -HALF - g, HALF + g
    e = 0.52
    low, high = EAVE - 0.01, RIDGE
    dark = (72, 44, 32)
    add_block(model, fr, a, b, c, d, low - 0.045, low, dark, side_color=dark)
    tiled(model, [(b, c, low), (b, d, low), (MID, e, high), (MID, -e, high)], TILE)
    tiled(model, [(a, d, low), (a, c, low), (MID, -e, high), (MID, e, high)], TILE)
    tiled(model, [(b, d, low), (a, d, low), (MID, e, high)], TILE)
    tiled(model, [(a, c, low), (b, c, low), (MID, -e, high)], TILE)
    ink = (70, 60, 58)
    limb(model, fr, [(MID, -e, high), (MID, e, high)], 0.02, ink)
    for s, p in ((a, c), (a, d), (b, c), (b, d)):
        limb(model, fr, [(s, p, low), (MID, e if p > 0 else -e, high)], 0.018, ink)
    # The storey across it under a flatter roof.
    q, top = 0.29, 1.09
    add_block(model, fr, S0, S1, -q, q, EAVE, top, (120, 60, 40),
              side_shader=masonry(fr, (120, 60, 40), h=0.028, w=0.06, vary=0.2))
    for side, wall in (("s", S1), ("back s", S0)):
        on_wall(model, fr, side, wall, inner, 0.1, 0.92, 1.05, (206, 184, 132),
                0.012)
        on_wall(model, fr, side, wall, inner, 0.012, 0.92, 1.05, (120, 84, 60),
                0.016)
        on_wall(model, fr, side, wall, (0.0,), 2 * q, 1.06, top, dark, 0.03)
    flat = (158, 90, 70)
    rust = weathered(flat, (136, 72, 52), size=0.2, share=0.4)
    for s in (b + 0.02, a - 0.02):
        ring = [(s, -q - 0.05, top), (s, q + 0.05, top), (MID, q + 0.05, top + 0.12),
                (MID, -q - 0.05, top + 0.12)]
        add_solid(model, [fr.world(*v) for v in ring],
                  [fr.world(x, y, z + 0.02) for x, y, z in ring], flat,
                  top_shader=rust, side_color=dark)
    limb(model, fr, [(MID, -q - 0.05, top + 0.14), (MID, q + 0.05, top + 0.14)],
         0.02, ink)
    for p, z1 in ((-0.48, 1.18), (0.62, 1.2)):
        add_block(model, fr, MID - 0.05, MID + 0.07, p - 0.08, p + 0.08, 1.05, z1,
                  SOOT, side_shader=weathered(SOOT, (84, 66, 70), size=0.04))
        add_block(model, fr, MID - 0.06, MID + 0.08, p - 0.09, p + 0.09, z1,
                  z1 + 0.03, (96, 90, 88))


def shelter(model):
    """The open shed for playing in the rain, on an L."""
    fr, z = TALL, 0.27
    red, wood = (172, 40, 42), (104, 84, 42)
    boards = sheeting(fr, wood, pitch=0.045, depth=0.3)
    for q in ((0.18, 0.59, -1.0, -0.53), (0.59, 0.95, -1.0, -0.77)):
        add_block(model, fr, *q, z, z + 0.025, red, side_color=(110, 24, 26),
                  top_shader=weathered(red, (150, 34, 36), size=0.05))
    for q in ((0.2, 0.57, -0.56, -0.545), (0.2, 0.215, -0.98, -0.55),
              (0.2, 0.93, -0.985, -0.97)):
        add_block(model, fr, *q, 0, z, wood, side_shader=boards)
    for s, p in ((0.93, -0.98), (0.93, -0.79), (0.61, -0.79), (0.57, -0.55)):
        limb(model, fr, [(s, p, 0), (s, p, z)], 0.024, (60, 48, 34))
    for q, c, h in (((0.25, 0.5, -0.95, -0.62), (196, 176, 120), 0.03),
                    ((0.65, 0.85, -0.95, -0.85), (190, 96, 44), 0.06),
                    ((0.3, 0.4, -0.75, -0.65), (70, 150, 90), 0.07),
                    ((0.78, 0.92, -0.72, -0.66), (212, 98, 40), 0.015)):
        add_block(model, fr, *q, 0, h, c)


def blue_lamp(model, s, p, h):
    limb(model, TALL, [(s, p, 0), (s, p, h)], 0.02, (34, 36, 40))
    add_spheroid(model, TALL, s, p, h - 0.01, 0.024, LAMPS[2], rings=4, n=8,
                 material=LIT)
    lathe(model, TALL, s, p, [(h, 0.042, (30, 124, 170)),
                              (h + 0.02, 0.036, (30, 124, 170)),
                              (h + 0.04, 0.01, (30, 124, 170))], n=10)


def playground(model):
    fr = TALL
    green = (140, 146, 20)
    f = along(fr, 0.62, 0.34, 90)
    for q in (-0.19, 0.19):
        limb(model, f, [(-0.09, q, 0), (0, q, 0.27), (0.09, q, 0)], 0.02, green)
        limb(model, f, [(-0.06, q, 0.09), (0.06, q, 0.09)], 0.014, green)
    limb(model, f, [(0, -0.19, 0.27), (0, 0.19, 0.27)], 0.02, green)
    for q in (-0.03, 0.03):
        limb(model, f, [(0, q, 0.27), (0, q, 0.08)], 0.008, (60, 44, 44))
    add_block(model, f, -0.03, 0.03, -0.04, 0.04, 0.07, 0.085, (214, 90, 40))
    add_block(model, f, -0.02, 0.02, -0.02, 0.02, 0.085, 0.14, (240, 236, 236))
    # The roundabout with its yellow lid.
    s, p, r, red = 0.57, 0.84, 0.14, (206, 10, 20)
    lathe(model, fr, s, p, [(0.0, r, (110, 14, 20)), (0.03, r, red),
                            (0.035, r * 0.9, WINE)], n=14)
    ring = [along(fr, s, p, 36 * k) for k in range(10)]
    for a, b in zip(ring, ring[1:] + ring[:1]):
        limb(model, a, [(r, 0, 0.03), (r, 0, 0.18)], 0.012, red)
        for z in (0.09, 0.17):
            u, v = fr.local(*a.world(r, 0, 0)[:2]), fr.local(*b.world(r, 0, 0)[:2])
            limb(model, fr, [(*u, z), (*v, z)], 0.012, red)
    add_spheroid(model, fr, s, p, 0.18, r * 1.03, (250, 206, 104), dome=True,
                 rise=1.0, rings=6, n=16)
    for s, p, h in ((0.25, -0.35, 0.21), (0.23, 0.32, 0.21), (0.95, -0.2, 0.22),
                    (0.95, 0.14, 0.21)):
        blue_lamp(model, s, p, h)
    bed = flowers((74, 116, 40), (238, 24, 20), (246, 40, 26), (240, 170, 40),
                  share=0.6)
    for p0, p1 in ((0.32, 0.98), (-0.48, -0.3)):
        add_block(model, fr, 0.1, 0.2, p0, p1, 0, 0.05, (120, 90, 40),
                  top_shader=bed, side_shader=bed)
        add_block(model, fr, 0.2, 0.26, p0, p1, 0, 0.006, (110, 144, 66))


def elementary_2():
    model = Model()
    fr = TALL
    cobble, rust = (150, 158, 142), (126, 82, 78)
    ground(model, yard(fr, cobble, blotch=0.12, grain=0.6, zones=(
        (-1.12, 1.03, -1.16, 1.12, (108, 152, 64)),
        (0.08, 1.0, -1.14, 1.04, rust), (-1.12, -0.84, -1.16, 1.12, (38, 74, 14)),
        (0.18, 0.95, -0.57, -0.5, (20, 62, 158)),
        (0.62, 0.95, -0.72, -0.66, (20, 62, 158)))),
        (2, 2), plot_corners(fr, 1.24, 1.24))
    red_house(model)
    shelter(model)
    playground(model)
    hedge(model, fr, -1.02, 0.98, 1.05, 1.12, 0.15, (48, 66, 32))
    hedge(model, fr, -1.02, 0.98, -1.17, -1.11, 0.15, (48, 66, 32))
    palings(model, fr, [(1.01, -1.15), (1.01, 1.1)], 0.02, 0.13, (112, 66, 44),
            pitch=0.045, w=0.75, rails=(0.3, 0.85))
    add_block(model, fr, 1.0, 1.03, -1.15, 1.1, 0, 0.02, (134, 120, 118))
    for k in range(11):
        p = -1.14 + 0.2245 * k
        add_block(model, fr, 0.99, 1.03, p - 0.02, p + 0.02, 0, 0.18,
                  (62, 60, 58))
    shrub(model, fr, -0.92, 1.0, 0.17, colour=(56, 78, 36))
    shrub(model, fr, -0.02, -1.08, 0.13, colour=(50, 70, 36))
    shrub(model, fr, 0.12, -1.06, 0.15, colour=(50, 70, 36))
    broadleaf(model, fr, -0.8, -1.06, 0.72, 0.24, LOOK, (70, 160, 30))
    return model
