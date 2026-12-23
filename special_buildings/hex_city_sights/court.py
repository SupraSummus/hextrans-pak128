"""The court house: three blocks of orange brick under grey parapets, the
middle one with a red dome on a drum, a loggia and a pediment in front and
a portico of columns at the side."""
from __future__ import annotations

import numpy as np

from tools.threed.building_kit import ground, plot_corners
from tools.threed.plot import (
    arches, box, broadleaf, cypress, ladder, lathe, limb, Look, on_wall, plate)
from tools.threed.props import along, bench, rect, shade, turned_frame
from tools.threed.render import LIT, Model
from tools.threed.sights import colonnade, picnic, steps
from tools.threed.solids import (
    add_block, add_frustum, add_solid, add_spheroid)
from tools.threed.special_colours import LAMPS
from tools.threed.textures import masonry, render_coat, weathered, yard

DIMS = (3, 3)
FR = turned_frame(DIMS, 120)
PLOT = (FR, 1.86, 1.86)

BRICK = (246, 146, 74)
STONE = (190, 178, 172)
GREY = (196, 196, 194)
ROOF = (138, 114, 92)
WHITE = (232, 230, 230)
LEAD = (124, 126, 130)
BRONZE = (122, 106, 24)
LAWN = (112, 128, 40)
SETTS = (138, 146, 128)
FLAGS = (128, 112, 100)
KERB = (226, 224, 218)
MAROON = (150, 88, 92)

BASE, BAND, RIM = 0.17, 1.13, 1.32
LEFT, RIGHT = (-1.42, -0.66), (0.27, 1.05)
FRONT, BACK = 1.28, -1.2
PORCH = (-0.33, 0.41)                   # the portico along `s`
MID, MID_BACK = 1.12, -1.05             # the middle block, a little behind
LOW = 0.98                              # its flat roof
FLAT = 1.18
FLOOR, RAIL = 0.58, 0.68                # the balcony over the side door


def bricks(colour=(255, 152, 80)):
    return masonry(FR, colour, h=0.028, w=0.06, vary=0.2)


def tall(model, side, wall, at, *, floors=((0.28, 0.63), (0.72, 1.09))):
    """Windows a storey high in a pale frame, a maroon blind in some."""
    pale = (190, 200, 172)
    for k, t in enumerate(at):
        for j, (z0, z1) in enumerate(floors):
            plate(model, FR, side, wall, box(t - 0.062, t + 0.062, z0, z1), pale,
                  off=0.006)
            n = max(3, round((z1 - z0) / 0.07))
            for i in range(n):
                z = z0 + 0.012 + (z1 - z0 - 0.02) * i / n
                h = (z1 - z0 - 0.02) / n - 0.012
                c = ((150, 74, 82) if i in (n - 1, n - 3) and (k + j) % 2 == 0
                     else (112, 134, 146) if (k * 3 + j) % 5 == 1
                     else (92, 92, 80))
                plate(model, FR, side, wall, box(t - 0.04, t + 0.04, z, z + h), c,
                      off=0.01)


def cellar(model, side, wall, at):
    for t in at:
        plate(model, FR, side, wall, box(t - 0.05, t + 0.05, 0.04, 0.13), WHITE)
        plate(model, FR, side, wall, box(t - 0.035, t + 0.035, 0.055, 0.115),
              (106, 122, 136), off=0.01)


def parapet(model, s0, s1, p0, p1, z=BAND, top=RIM, gap=None):
    """The wall round a roof, grey and dentilled, a ball on each corner;
    open over `gap`, a stretch of `s`, on the `+p` side."""
    stone = weathered(GREY, (156, 156, 156), size=0.12)
    t, o = 0.05, 0.02
    for q in ((s1 - t, s1 + o, p0 - o, p1 + o), (s0 - o, s0 + t, p0 - o, p1 + o),
              (s0 + t, s1 - t, p0 - o, p0 + t),
              *((a, b, p1 - t, p1 + o) for a, b in (
                  ((s0 + t, gap[0]), (gap[1], s1 - t)) if gap else
                  ((s0 + t, s1 - t),)))):
        add_block(model, FR, *q, z, top, GREY, side_shader=stone,
                  top_shader=weathered((176, 172, 170), (146, 142, 142),
                                       size=0.06))
    for side, wall, a, b in (("s", s1 + o, p0, p1), ("back s", s0 - o, p0, p1),
                             ("p", p0 - o, s0, s1), ("back p", p1 + o, s0, s1)):
        n = round((b - a) / 0.06)
        on_wall(model, FR, side, wall, [a + (b - a) * (k + 0.5) / n
                                        for k in range(n)
                                        if not (gap and side == "back p" and
                                                gap[0] < a + (b - a) * k / n
                                                < gap[1])], 0.022, z + 0.015,
                z + 0.075, (134, 134, 136), 0.004)
    for s in (s0, s1):
        for p in (p0, p1):
            add_block(model, FR, s - 0.03, s + 0.03, p - 0.03, p + 0.03, top,
                      top + 0.04, WHITE)
            add_spheroid(model, FR, s, p, top + 0.055, 0.032, WHITE, rings=4,
                         n=8)


def shell(model, s0, s1, p0, p1, top, colour=BRICK):
    add_block(model, FR, s0, s1, p0, p1, 0, top, colour, side_shader=bricks(),
              top_shader=yard(FR, ROOF, blotch=0.35, grain=0.2))
    stone = weathered(STONE, (150, 136, 132), size=0.08)
    o = 0.014
    add_block(model, FR, s0 - o, s1 + o, p0 - o, p1 + o, 0, BASE, STONE,
              side_shader=stone)


def pediment(model, s, p0, p1, z, h, *, frame=FR, depth=0.08):
    """A gable of stone on the wall at `s`, a paler triangle within."""
    m = (p0 + p1) / 2
    ring = [(p0, z), (p1, z), (m, z + h)]
    add_solid(model, [frame.world(s - depth, p, q) for p, q in ring],
              [frame.world(s, p, q) for p, q in ring], GREY)
    for a, b in ((ring[0], ring[2]), (ring[1], ring[2]), (ring[0], ring[1])):
        limb(model, frame, [(s + 0.01, *a), (s + 0.01, *b)], 0.045,
             (222, 222, 220))
    small = [(m + (p - m) * 0.62, z + (q - z) * 0.6 + 0.045) for p, q in ring]
    for off, side in ((0.014, "s"), (depth + 0.004, "back s")):
        plate(model, frame, side, s if side == "s" else s - depth,
              small if side == "s" else small[::-1], (166, 166, 166), off=0.012)


def copper(wx, wy, sx, sy, wz):
    """The dome, brighter towards its top."""
    k = np.clip((wz - 1.5) / 0.32, 0, 1)[:, None]
    low, high = np.array((132, 14, 18.0)), np.array((250, 104, 16.0))
    return low + (high - low) * k, np.ones(len(wx), bool)


copper.wants_z = True


def middle(model):
    p0, p1 = LEFT[1], RIGHT[0]
    m = (p0 + p1) / 2
    for s, back in ((MID, False), (MID_BACK, True)):
        side = "back s" if back else "s"
        d = -1 if back else 1
        a, b = sorted((s, s - 0.2 * d))
        # The ground floor, the loggia over it and the beam on top.
        shell(model, a, b, p0, p1, 0.56)
        wall = s - 0.18 * d
        plate(model, FR, side, wall, box(p0, p1, 0.56, 0.9), MAROON, off=0.004)
        plate(model, FR, side, wall, box(p0, p1, 0.56, 0.64), (118, 66, 72),
              off=0.006)
        add_block(model, FR, a, b, p0, p1, 0.87, LOW, BRICK, side_shader=bricks(),
                  top_shader=yard(FR, ROOF, blotch=0.35, grain=0.2))
        colonnade(model, FR, s - 0.035 * d, p0 + 0.13, p1 - 0.13, 5, 0.56, 0.87,
                  r=0.026, colour=WHITE)
        f = along(FR, 0, 0, 180) if back else FR
        q0, q1 = (-p1, -p0) if back else (p0, p1)
        pediment(model, abs(s) + 0.01, q0, q1, LOW - 0.02, 0.33, frame=f)
        tall(model, side, s, (p0 + 0.12, p1 - 0.12), floors=((0.22, 0.52),))
        arches(model, FR, side, s, (m,), 0.17, 0.4, (76, 92, 106), WHITE)
        plate(model, FR, side, s, box(m - 0.045, m - 0.03, 0.17, 0.34),
              (16, 18, 22), off=0.02)
        for t in (m - 0.2, m + 0.2):
            lamp(model, s, t, side)
        steps(model, f, abs(s), abs(s) + 0.28, (-m if back else m) - 0.17,
              (-m if back else m) + 0.17, BASE, (206, 202, 198))
        for t in (-0.21, 0.17):
            c = (-m if back else m) + t
            ring_wedge(model, f, abs(s), abs(s) + 0.3, c, c + 0.04)
        cellar(model, side, s, (p0 + 0.12, p1 - 0.12))
    add_block(model, FR, MID_BACK + 0.2, MID - 0.2, p0, p1, 0.6, LOW, BRICK,
              side_shader=bricks(), top_shader=yard(FR, ROOF, blotch=0.35,
                                                    grain=0.2))
    s, p = -0.02, m
    drum = render_coat(FR, (232, 232, 230))
    lathe(model, FR, s, p, [(LOW, 0.31, BRICK), (1.3, 0.31, BRICK)],
          side_shader=bricks(), n=24)
    lathe(model, FR, s, p, [(1.28, 0.34, GREY), (1.46, 0.34, GREY)],
          side_shader=drum, n=24)
    for k in range(24):
        f = along(FR, s, p, 15 * k)
        on_wall(model, f, "s", 0.34, (0.0,), 0.03, 1.31, 1.43, (150, 150, 152))
    add_spheroid(model, FR, s, p, 1.46, 0.345, (190, 40, 16), dome=True,
                 rise=1.12, rings=8, n=28, shader=copper)
    limb(model, FR, [(s, p, 1.83), (s, p, 2.13)], 0.016, (214, 206, 208))
    add_spheroid(model, FR, s, p, 2.14, 0.024, (244, 232, 92), rings=4, n=8)


def ring_wedge(model, f, s0, s1, p0, p1):
    """The cheek of a stair."""
    lo = [(s0, p0, 0), (s1, p0, 0), (s1, p1, 0), (s0, p1, 0)]
    hi = [(s0, p0, BASE + 0.03), (s1, p0, 0.05), (s1, p1, 0.05),
          (s0, p1, BASE + 0.03)]
    add_solid(model, [f.world(*q) for q in lo], [f.world(*q) for q in hi],
              (214, 212, 210))


def lamp(model, wall, t, side, z=0.36):
    d = -1 if side.startswith("back") else 1
    q = (wall + 0.05 * d, t) if not side.endswith("p") else (t, wall + 0.05 * d)
    if side == "p":
        q = (t, wall - 0.05)
    if side == "back p":
        q = (t, wall + 0.05)
    limb(model, FR, [(*q, z - 0.04), (*q, z)], 0.03, (30, 26, 40))
    add_spheroid(model, FR, *q, z + 0.04, 0.03, LAMPS[2], rings=4, n=6,
                 material=LIT)


def portico(model, wall, out, s0, s1):
    """Two storeys before a side wall: arches below, columns above."""
    d = 1 if out > wall else -1
    side = "back p" if d > 0 else "p"
    a, b = sorted((wall, out))
    m = (s0 + s1) / 2
    shell(model, s0, s1, a, b, 0.54)
    add_block(model, FR, s0 - 0.02, s1 + 0.02, a, b + 0.02 if d > 0 else b, 0.54,
              FLOOR, GREY)
    add_block(model, FR, s0, s1, *sorted((wall, wall + 0.02 * d)), FLOOR, 1.05,
              MAROON, side_shader=weathered(MAROON, (112, 60, 66), size=0.1))
    add_block(model, FR, s0, s1, a, b, 1.05, FLAT, BRICK, side_shader=bricks(),
              top_shader=yard(FR, ROOF, blotch=0.35, grain=0.2))
    lip = 0.04 * d
    spots = [(s0 + 0.04 + (s1 - s0 - 0.08) * k / 5, out - lip) for k in range(6)]
    spots += [(s, wall + (out - wall) * t) for t in (0.35, 0.68)
              for s in (s0 + 0.04, s1 - 0.04)]
    for s, p in spots:
        add_frustum(model, FR, s, p, 0.027, 0.024, FLOOR, 1.05, WHITE, n=8)
    # Balusters between them.
    n = 26
    for k in range(n):
        s = s0 + 0.04 + (s1 - s0 - 0.08) * k / (n - 1)
        limb(model, FR, [(s, out - lip, FLOOR), (s, out - lip, RAIL)], 0.012, WHITE)
    for s in (s0 + 0.04, s1 - 0.04):
        limb(model, FR, [(s, wall, RAIL), (s, out - lip, RAIL)], 0.02, WHITE)
        for k in range(12):
            p = wall + (out - lip - wall) * (k + 0.5) / 12
            limb(model, FR, [(s, p, FLOOR), (s, p, RAIL)], 0.012, WHITE)
    limb(model, FR, [(s0 + 0.04, out - lip, RAIL), (s1 - 0.04, out - lip, RAIL)],
         0.02, WHITE)
    # The pediment, over the front of it.
    f = along(FR, 0, 0, 90 if d > 0 else -90)
    q0, q1 = sorted((-s0 * d, -s1 * d))
    pediment(model, abs(out) + 0.012, q0, q1, FLAT - 0.06, 0.25, frame=f,
             depth=0.1)
    for s in (s0, s1):
        add_block(model, FR, s - 0.025, s + 0.025, a, b, BAND, RIM, GREY)
    for s in (s0, s1):
        add_block(model, FR, s - 0.035, s + 0.035, out - 0.035, out + 0.035, BAND,
                  RIM + 0.01, GREY)
        add_spheroid(model, FR, s, out, RIM + 0.03, 0.034, WHITE, rings=4, n=8)
    teal = (26, 118, 124)
    arches(model, FR, side, out, (s0 + 0.12, s1 - 0.12), 0.11, 0.42, teal, WHITE)
    for s in (s0 + 0.12, s1 - 0.12):
        plate(model, FR, side, out, box(s - 0.08, s + 0.08, 0.0, 0.17), STONE,
              off=0.018)
    plate(model, FR, side, out, box(m - 0.13, m + 0.13, BASE, 0.44), GREY,
          off=0.008)
    for t in (-0.055, 0.055):
        plate(model, FR, side, out, box(m + t - 0.05, m + t + 0.05, BASE, 0.41),
              (78, 82, 84), off=0.014)
        for z in (0.19, 0.27, 0.34):
            plate(model, FR, side, out, box(m + t - 0.035, m + t + 0.035, z,
                                            z + 0.055), (128, 130, 128), off=0.018)
    for t in (m - 0.2, m + 0.2):
        lamp(model, out, t, side)
    for s, face in ((s1, "s"), (s0, "back s")):
        arches(model, FR, face, s, ((a + b) / 2 + 0.03,), 0.11, 0.42, teal, WHITE)
        plate(model, FR, face, s, box((a + b) / 2 - 0.05, (a + b) / 2 + 0.11, 0,
                                      0.17), STONE, off=0.018)
    steps(model, f, abs(out), abs(out) + 0.24, -m * d - 0.2, -m * d + 0.2, BASE,
          (196, 190, 184))
    for t in (-0.24, 0.2):
        ring_wedge(model, f, abs(out), abs(out) + 0.26, -m * d + t,
                   -m * d + t + 0.04)


def chimney(model, s, p, z, top):
    add_block(model, FR, s - 0.065, s + 0.065, p - 0.065, p + 0.065, z, top,
              BRICK, side_shader=bricks((255, 162, 82)))
    add_block(model, FR, s - 0.085, s + 0.085, p - 0.085, p + 0.085, top - 0.1,
              top - 0.07, WHITE)
    add_block(model, FR, s - 0.04, s + 0.04, p - 0.04, p + 0.04, top, top + 0.005,
              (96, 92, 92))


def skylight(model, s, p, colour, w, d, h):
    add_block(model, FR, s - w - 0.015, s + w + 0.015, p - d - 0.015,
              p + d + 0.015, FLAT, FLAT + 0.015, (206, 206, 200))
    if h:
        add_solid(model, [FR.world(*q, FLAT + 0.015) for q in
                          rect(s - w, s + w, p - d, p + d)],
                  [FR.world(*q, FLAT + h) for q in
                   rect(s - w * 0.45, s + w * 0.45, p - d * 0.1, p + d * 0.1)],
                  colour, side_shader=weathered(colour, shade(colour, 1.5),
                                                size=0.03))
    else:
        add_block(model, FR, s - w, s + w, p - d, p + d, FLAT + 0.015,
                  FLAT + 0.02, colour, top_shader=weathered(
                      colour, (206, 226, 252), size=0.07))


def roofs(model):
    for s, p, z, top in ((-0.47, 0.6, FLAT, 1.62), (0.98, 0.4, FLAT, 1.52),
                         (0.86, -0.78, FLAT, 1.42), (-0.86, -0.8, FLAT, 1.42)):
        chimney(model, s, p, z, top)
    teal, sky = (52, 104, 106), (140, 180, 226)
    skylight(model, 0.2, -0.93, teal, 0.13, 0.12, 0.13)
    skylight(model, 0.22, 0.82, teal, 0.13, 0.12, 0.13)
    skylight(model, 0.74, 0.82, sky, 0.1, 0.1, 0)
    skylight(model, 0.68, -1.02, sky, 0.1, 0.08, 0)
    for s, p, z in ((-0.53, 0.82, FLAT), (0.8, -0.12, LOW), (-0.75, -0.95, FLAT)):
        lathe(model, FR, s, p, [(z, 0.05, (66, 80, 40)), (z + 0.05, 0.065,
                                                          (66, 80, 40)),
                                (z + 0.12, 0.05, (78, 92, 50)),
                                (z + 0.16, 0.01, (78, 92, 50))], n=9)
    for s, p in ((-0.36, 0.72), (0.91, 0.68), (0.87, -1.14), (-0.43, -1.13)):
        lathe(model, FR, s, p, [(FLAT, 0.045, LEAD), (FLAT + 0.05, 0.06, LEAD),
                                (FLAT + 0.1, 0.055, LEAD),
                                (FLAT + 0.12, 0.02, LEAD)], n=10)
    f = along(FR, 0.22, 0.5, 0)
    low = len(model.verts)
    bench(model, f, 0, 0, a=90, colour=MAROON)
    model.verts[low:] = [(x, y, z + FLAT) for x, y, z in model.verts[low:]]
    # Ladders down to the middle roof, and an aerial.
    ladder(model, FR, (0.65, RIGHT[0] - 0.03), (0.65, RIGHT[0] + 0.05), LOW,
           RIM + 0.1, (96, 96, 98), w=0.07)
    ladder(model, FR, (0.8, LEFT[1] + 0.03), (0.8, LEFT[1] - 0.05), LOW,
           RIM + 0.1, (96, 96, 98), w=0.07)
    limb(model, FR, [(0.05, 1.0, FLAT), (0.05, 1.0, 1.55)], 0.022, LEAD)
    for z, h in ((1.55, 0.1), (1.5, 0.06)):
        limb(model, FR, [(0.05 - h, 1.0, z), (0.05 + h, 1.0, z)], 0.016, GREY)


def statue(model, s, p, a):
    lathe(model, FR, s, p, [(0.0, 0.115, (190, 188, 188)), (0.1, 0.115, GREY),
                            (0.2, 0.09, GREY), (0.22, 0.065, GREY),
                            (0.6, 0.058, GREY), (0.63, 0.07, WHITE)], n=16)
    f = along(FR, s, p, a)
    plate(model, along(FR, s, p), "back p", 0.115, box(-0.04, 0.04, 0.06, 0.12),
          (178, 116, 20), off=0.01)
    for q in (-0.018, 0.018):
        limb(model, f, [(0, q, 0.62), (0, q, 0.73)], 0.024, BRONZE)
    limb(model, f, [(0, 0, 0.72), (0, 0, 0.83)], 0.062, BRONZE)
    limb(model, f, [(0, 0.03, 0.82), (0.03, 0.08, 0.79), (0.06, 0.13, 0.84)],
         0.022, BRONZE)
    limb(model, f, [(0, -0.03, 0.82), (0.0, -0.06, 0.73)], 0.022, BRONZE)
    add_spheroid(model, f, 0, 0, 0.865, 0.03, BRONZE, rings=5, n=8)


def grounds():
    k = 0.022
    def kerbed(*q, colour):
        s0, s1, p0, p1 = q
        return [(s0, s1, p0, p1, KERB), (s0 + k, s1 - k, p0 + k, p1 - k, colour)]
    zones = [*kerbed(-1.44, 1.44, -1.68, 1.68, colour=SETTS),
             *kerbed(0.54, 1.44, 1.05, 1.68, colour=FLAGS),
             *kerbed(-1.44, -0.52, 1.05, 1.68, colour=FLAGS),
             (1.4, 1.86, -0.38, -0.17, KERB),
             (1.38, 1.84, -0.38 + k, -0.17 - k, SETTS),
             (-0.24, 0.17, 1.6, 1.86, KERB),
             (-0.24 + k, 0.17 - k, 1.6, 1.86, SETTS)]
    return yard(FR, LAWN, blotch=0.25, grain=0.45, zones=zones)


def court_house():
    model = Model()
    ground(model, grounds(), DIMS, plot_corners(*PLOT))
    for p0, p1 in (LEFT, RIGHT):
        shell(model, BACK, FRONT, p0, p1, FLAT)
        parapet(model, BACK, FRONT, p0, p1,
                gap=PORCH if p1 == RIGHT[1] else None)
        at = [p0 + 0.095 + (p1 - p0 - 0.19) * k / 3 for k in range(4)]
        for side, wall in (("s", FRONT), ("back s", BACK)):
            tall(model, side, wall, at)
            cellar(model, side, wall, at[::2])
            on_wall(model, FR, side, wall, ((p0 + p1) / 2,), p1 - p0, 0.665, 0.69,
                    (206, 162, 128), 0.004)
    ends = ([1.147, 0.953, 0.76, 0.565], [-0.49, -0.683, -0.877, -1.07])
    for side, wall in (("back p", RIGHT[1]), ("p", LEFT[0])):
        for at in ends:
            tall(model, side, wall, at)
            cellar(model, side, wall, at[::2])
            on_wall(model, FR, side, wall, (sum(at) / 4,), 0.78, 0.665, 0.69,
                    (206, 162, 128), 0.004)
    middle(model)
    portico(model, RIGHT[1], 1.53, *PORCH)
    # The back of the left block, which pak128 never showed, has windows
    # where the other has its portico.
    tall(model, "p", LEFT[0], [0.32, 0.04, -0.24])
    roofs(model)
    look = Look()
    for s, p, h, r, c in ((1.63, 1.63, 0.98, 0.34, (112, 62, 62)),
                          (1.6, -1.6, 0.93, 0.35, (44, 62, 32)),
                          (-1.59, 1.59, 0.94, 0.35, (164, 130, 66))):
        broadleaf(model, FR, s, p, h, r, look, c)
    for s, p in ((1.66, -0.72), (1.69, 0.32), (0.61, 1.77), (-0.47, 1.77),
                 (-1.6, -0.6), (0.4, -1.76), (-0.6, -1.76)):
        cypress(model, FR, s, p, 0.085, 0.68, look, (52, 160, 34))
    picnic(model, FR, 1.62, -1.26, a=0, colour=(226, 46, 56))
    statue(model, 0.86, 1.32, 45)
    statue(model, -1.1, 1.3, 45)
    for s, p, a in ((1.36, 0.5, 0), (0.46, 1.25, 0), (-0.55, 1.3, 90)):
        bench(model, FR, s, p, a=a, colour=MAROON)
    return model
