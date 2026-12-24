"""The electronics works: a tower with a mast, a glazed bridge to the
two-storey end of a long flat hall, ducts and solar panels on the roofs, a
car park before and a yard for lorries behind.  pak128 drew it from all
four sides."""
from __future__ import annotations

import math

import numpy as np

from factories.hex_heavy.parts import artic, mast_lamp, strip
from tools.threed.building_kit import ground
from tools.threed.hex_synth import hash_noise01
from tools.threed.plot import (
    box, limb, on_wall, palings, plate)
from tools.threed.props import along, motorcar, rect, turned_frame
from tools.threed.render import LIT, Model
from tools.threed.shaders import speckle_shader
from tools.threed.sights import steps
from tools.threed.snow import SNOW, kept_clear
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_prism, add_solid, add_spheroid)
from tools.threed.textures import curtain, felt, lettering, sheeting, yard

DIMS = (5, 5)
FR = turned_frame(DIMS, 120)
PLOT = (FR, 3.1, 3.1)
E = 3.06

PANEL = (238, 238, 238)
JOINT = (212, 212, 212)
EDGE = (236, 236, 236)
FELT = (92, 95, 94)
TARMAC = (118, 108, 92)
LINE = (206, 204, 196)
DUCT = (190, 190, 190)
SOLAR = (124, 180, 246)
RED = (255, 20, 24)

T = 0.155                   # width of a panel, and of a pane
Q = 1.23                    # a quarter of the hall's length
HALL, UPPER, TOWER = 0.535, 0.88, 2.27


def walls(model, poly, z0, z1, roof=FELT):
    """Walls of slabs on a plan polygon, with a pale rim round the roof."""
    add_prism(model, FR, poly, z0, z1 - 0.012, PANEL,
              top_shader=felt(FR, roof, patch=0.5), side_shader=curtain(
                  FR, PANEL, JOINT, t=T, z=0.165, bar=0.12, lit=0.05))
    for (a, b), (c, d) in zip(poly, poly[1:] + poly[:1]):
        s0, s1, p0, p1 = min(a, c), max(a, c), min(b, d), max(b, d)
        w = 0.035               # inwards from the edge
        if a == c:
            s0, s1 = (a - w, a) if d > b else (a, a + w)
        else:
            p0, p1 = (b, b + w) if c > a else (b - w, b)
        add_block(model, FR, s0, s1, p0, p1, z1 - 0.02, z1 + 0.012, EDGE)


def grounds():
    lines = [(-2.36, -2.36, 3.02, -2.36, 0.03, LINE),
             (-2.36, -2.36, -2.36, -0.05, 0.03, LINE),
             (-0.12, -2.36, -0.12, -1.02, 0.03, LINE),
             (-0.12, -1.02, 0.1, -0.98, 0.03, LINE),
             (0.1, -0.98, 1.42, -0.98, 0.03, LINE),
             (1.42, -2.36, 1.42, -0.98, 0.03, LINE),
             (0.0, -0.2, 3.02, -0.2, 0.03, LINE)]
    for k in range(6):          # the middle of the lane
        s = 0.25 + 0.5 * k
        lines.append((s, -0.6, s + 0.2, -0.6, 0.03, LINE))
    for k in range(5):          # the bays
        p = -2.36 + 0.27 * k
        lines.append((1.42, p, 1.85, p, 0.025, LINE))
        lines.append((2.55, p, 3.0, p, 0.025, LINE))
    return yard(FR, TARMAC, blotch=0.4, grain=0.1, lines=lines)


def banks(model):
    """The snow cleared off the yard, in heaps along its edges."""
    for a, b, r in (((-2.42, -2.42), (0.2, -2.42), 0.07),
                    ((1.35, -2.42), (3.0, -2.42), 0.07),
                    ((-2.42, -2.42), (-2.42, -0.1), 0.09)):
        n = round(math.dist(a, b) / (1.3 * r))
        k = np.arange(n + 1, dtype=np.uint32)
        sizes = r * (0.7 + 0.6 * hash_noise01(k, k + n))
        for k, q in enumerate(sizes):
            s, p = (u + (v - u) * k / n for u, v in zip(a, b))
            add_spheroid(model, FR, s, p, 0.0, float(q), SNOW, rings=4, n=8,
                         rise=0.7)


def hall(model):
    walls(model, rect(-2 * Q, 2 * Q, 0.0, 2 * Q), 0.0, HALL)
    walls(model, rect(0.0, 2 * Q, 0.0, Q), HALL - 0.02, UPPER)
    low, high = (0.115, 0.325), (0.5, 0.7)
    d = T
    for k in range(4):
        a = -2 * Q + k * Q + d
        strip(model, FR, "back p", 2 * Q, a, a + 6 * T, *low, 6)
        if k < 2:
            strip(model, FR, "back s", -2 * Q, a + 2 * Q, a + 2 * Q + 6 * T,
                  *low, 6)
            strip(model, FR, "s", 2 * Q, a + 2 * Q, a + 2 * Q + 6 * T,
                  *low, 6)
        else:
            strip(model, FR, "back p", Q, a, a + 6 * T, *high, 6)
            strip(model, FR, "p", 0.0, a, a + 6 * T, *low, 6)
            strip(model, FR, "p", 0.0, a, a + 6 * T, *high, 6)
    strip(model, FR, "s", 2 * Q, d, d + 6 * T, *high, 6)
    strip(model, FR, "back s", 0.0, d, d + 6 * T, *high, 6)
    # A way in between the windows, the gate and the loading doors.
    strip(model, FR, "p", 0.0, Q + d, Q + d + 2 * T, 0.0, 0.34, 2,
          rows=2, off=0.012)
    grey = (128, 126, 134)
    plate(model, FR, "p", 0.0, box(-0.79, -0.18, 0.0, 0.33), grey,
          shader=sheeting(FR, grey, pitch=0.6, depth=0.06))
    for k, s in enumerate((-2.13, -1.84, -1.55, -1.22)):
        on_wall(model, FR, "p", 0.0, (s,), 0.13, 0.04, 0.27, grey)
        on_wall(model, FR, "p", 0.0, (s - 0.01,), 0.08, 0.35, 0.42,
                (246, 246, 246))
        on_wall(model, FR, "p", 0.0, (s - 0.01,), 0.02, 0.36, 0.41,
                (30, 30, 34), 0.01)
        if k > 1:
            steps(model, along(FR, s, 0.0, -90), 0.0, 0.12, -0.08, 0.08, 0.04,
                  (196, 180, 170), n=2)
    # The ladder to the upper roof.
    for p in (1.13, 1.19):
        limb(model, FR, [(-0.012, p, HALL), (-0.012, p, UPPER + 0.03)], 0.014,
             (52, 52, 54))
    for k in range(9):
        z = HALL + 0.03 + 0.038 * k
        limb(model, FR, [(-0.012, 1.13, z), (-0.012, 1.19, z)], 0.012,
             (52, 52, 54))
    letters(model)


def letters(model):
    """The name in red on the edge of the roof; from behind it reads
    backwards, as the original's does."""
    text, dot, z0 = "FG ELECTRONICS", 0.0172, UPPER + 0.015
    s = 2 * Q - 0.02
    face = [FR.world(s, p, z) for p, z in box(0.0, Q, z0, z0 + 0.125)]
    ink = lettering(FR, text, RED, None, along="p", start=0.02, z0=z0,
                    dot=dot)
    for side in (-1, 1):
        add_face(model, face, RED, outward=FR.world(s + side, 0, z0),
                 shader=ink, material=LIT)


def tower(model):
    s0, s1, p0, p1 = 0.0, Q, -2 * Q, -Q
    n_s, n_p = 0.93, -1.72              # the corner cut out of it
    walls(model, [(s0, p0), (s1, p0), (s1, n_p), (n_s, n_p), (n_s, p1),
                  (s0, p1)], 0.0, TOWER)
    walls(model, rect(n_s, s1, n_p, p1), 0.0, 0.48)
    top = (1.71, 2.23)
    # Glass all round the three top storeys, in slits below them.
    for side, wall, a, b in (("s", s1, p0, n_p), ("back p", n_p, n_s, s1),
                             ("s", n_s, n_p, p1), ("back p", p1, s0, n_s),
                             ("back s", s0, p0, p1), ("p", p0, s0, s1)):
        n = round((b - a) / T)
        strip(model, FR, side, wall, a, b, *top, n, rows=3)
    strip(model, FR, "s", s1, n_p - 3 * T, n_p, 0.38, 1.71, 3, rows=8)
    strip(model, FR, "back p", n_p, n_s, s1, 0.48, 1.71, 2, rows=7)
    strip(model, FR, "back s", s0, -2.0, -2.0 + 2 * T, 0.13, 1.71, 2, rows=9)
    strip(model, FR, "p", p0, 0.46, 0.46 + 2 * T, 0.13, 1.71, 2, rows=9)
    # The entrance.
    plate(model, FR, "s", s1, box(-2.13, -1.7, 0.0, 0.32), (74, 84, 92))
    strip(model, FR, "s", s1, -1.98, -1.7, 0.1, 0.27, 2, off=0.01)
    steps(model, FR, s1, s1 + 0.14, -2.13, -1.7, 0.1, (176, 176, 172), n=4)
    # The bridge to the hall.
    b0, b1, z0, z1 = 0.34, 0.92, 0.42, 0.7
    add_block(model, FR, b0, b1, p1, 0.0, z0, z1, PANEL,
              top_shader=yard(FR, (206, 206, 206), blotch=0.1, grain=0.04))
    for side, wall in (("s", b1), ("back s", b0)):
        strip(model, FR, side, wall, p1, 0.0, z0 + 0.065, z1 - 0.03, 8)
    # The mast, its aerials and a dish.
    s, p = 0.55, -2.02
    pale = (228, 226, 222)
    for z, z2, c in ((TOWER, 3.0, pale), (3.0, 3.02, RED), (3.02, 3.42, pale),
                     (3.42, 3.44, RED), (3.44, 3.65, pale), (3.65, 3.68, RED)):
        limb(model, FR, [(s, p, z), (s, p, z2)], 0.034, c)
    for a in (0, 120, 240):
        f = along(FR, s, p, a)
        limb(model, f, [(0, 0, 3.32), (0.09, 0, 3.26)], 0.03, pale)
        add_spheroid(model, f, 0.1, 0.0, 3.26, 0.042, (176, 176, 176), rings=4,
                     n=8)
    limb(model, FR, [(s + 0.09, p + 0.02, TOWER), (s + 0.09, p + 0.02, 2.36)],
         0.02, (60, 60, 60))
    add_spheroid(model, FR, s + 0.09, p + 0.02, 2.4, 0.062, (190, 190, 190),
                 rings=5, n=10)


@kept_clear
def solar(model, s, p, z):
    """Eight panels on a flat roof round `(s, p)`, leaning towards `s`."""
    cells = curtain(FR, SOLAR, (164, 208, 255), t=0.11, z=1.0, bar=0.1,
                    lit=0.16)

    def top(wx, wy, sx, sy):
        return cells(wx, wy, sx, sy, 0.5 + 0 * wx)
    for i in range(4):
        for j in range(2):
            a, b = s - 0.46 + 0.235 * i, p - 0.36 + 0.37 * j
            ring = rect(a, a + 0.2, b, b + 0.34)
            zs = (0.07, 0.03, 0.03, 0.07)
            add_solid(model, [FR.world(*q, z + h - 0.015)
                              for q, h in zip(ring, zs)],
                      [FR.world(*q, z + h) for q, h in zip(ring, zs)],
                      (70, 74, 80), top_shader=top)
            for q in (b + 0.05, b + 0.29):
                limb(model, FR, [(a + 0.01, q, z), (a + 0.01, q, z + 0.06)],
                     0.014, (70, 74, 80))


def duct(model, *points):
    limb(model, FR, points, 0.075, DUCT)


def roof(model):
    solar(model, 0.62, 0.61, UPPER)
    solar(model, -1.9, 0.61, HALL)
    z = HALL + 0.06
    for q in (1.88, 2.0):
        duct(model, (-2.12, q, z), (1.36, q, z))
    # Pairs of them over the edge of the roof, and from the upper storey.
    for s in (-1.42, -1.27, -0.18, -0.03):
        duct(model, (s, 1.85, z + 0.075), (s, 2 * Q + 0.035, z + 0.075),
             (s, 2 * Q + 0.035, HALL - 0.14))
    for s in (1.12, 1.27):
        duct(model, (s, Q, z + 0.075), (s, 2.04, z + 0.075))
    duct(model, (1.36, 1.94, z), (1.8, 1.94, z), (1.8, 2.12, z))
    add_block(model, FR, 1.58, 1.82, 2.05, 2.24, HALL, HALL + 0.14,
              (196, 198, 190), top_shader=speckle_shader((160, 164, 156)))
    for q in (2.1, 2.19):
        limb(model, FR, [(1.6, q, HALL + 0.15), (1.8, q, HALL + 0.15)], 0.03,
             (56, 58, 56))
    for k in range(6):
        s = 2 * Q - 0.06 - 0.165 * k
        duct(model, (s, 2.24, z), (s, 2 * Q + 0.035, z),
             (s, 2 * Q + 0.035, 0.34))
    # The cooler, louvred, its fans on top.
    s0, s1, p0, p1 = -2.34, -2.1, 1.68, 2.27
    louvre = curtain(FR, (150, 146, 130), (92, 90, 72), t=9.0, z=0.045,
                     bar=0.3, lit=0.05)
    add_block(model, FR, s0, s1, p0, p1, HALL, HALL + 0.27, (150, 146, 130),
              side_shader=louvre, top_shader=speckle_shader((70, 70, 64)))
    for k in range(4):
        add_frustum(model, FR, (s0 + s1) / 2, p0 + 0.1 + 0.13 * k, 0.05, 0.05,
                    HALL + 0.27, HALL + 0.29, (200, 200, 196), n=8)


def board(model, s, p, a):
    """The works' signpost, white with two strips of colour."""
    f = along(FR, s, p, a)
    for q in (-0.05, 0.05):
        limb(model, f, [(0, q, 0), (0, q, 0.1)], 0.018, (60, 60, 60))
    add_block(model, f, -0.01, 0.01, -0.085, 0.085, 0.07, 0.29, (250, 250, 250))
    for side, x in (("s", 0.01), ("back s", -0.01)):
        for q, z, c in ((-0.065, 0.2, (30, 130, 60)),
                        (-0.065, 0.13, (30, 60, 160)),
                        (-0.065, 0.07, (200, 40, 40))):
            plate(model, f, side, x, box(q - 0.02, q + 0.02, z, z + 0.065), c,
                  off=0.004)
        for k in range(4):
            z = 0.095 + 0.05 * k
            plate(model, f, side, x, box(-0.02 + 0.02 * (k % 2), 0.055, z,
                                         z + 0.018), (40, 40, 44), off=0.004)


def surrounds(model):
    pale, wall = (246, 244, 238), (222, 222, 220)
    # The low wall with its railing, open at the gate.
    ring = [(E, 0.0), (E, E), (-E, E), (-E, -E), (E, -E), (E, -2.86)]
    for (a, b), (c, d) in zip(ring, ring[1:]):
        w = 0.03
        add_block(model, FR, min(a, c) - w, max(a, c) + w, min(b, d) - w,
                  max(b, d) + w, 0.0, 0.07, wall)
    palings(model, FR, ring, 0.07, 0.19, pale, pitch=0.058, w=0.45)
    palings(model, FR, [(E, -2.86), (E, -0.98)], 0.0, 0.18, wall,
            pitch=0.058, w=0.6, rails=(0.1, 1.0))
    # The gatehouse.
    add_block(model, FR, 2.74, 3.03, -0.26, -0.01, 0.0, 0.25, PANEL)
    for side, wall_, a, b in (("p", -0.26, 2.78, 2.99),
                              ("s", 3.03, -0.23, -0.04),
                              ("back s", 2.74, -0.23, -0.04)):
        strip(model, FR, side, wall_, a, b, 0.09, 0.2, 2)
    for s, p, a in ((2.8, -2.47, 90), (2.2, -2.47, 90), (1.6, -2.47, 90),
                    (-0.3, -2.44, 90), (-0.95, -2.44, 90), (-1.55, -2.44, 90),
                    (-2.15, -2.44, 90), (2.75, 0.1, 180)):
        mast_lamp(model, FR, s, p, 0.44, a=a)
    board(model, 1.36, -1.42, 0)
    board(model, 2.62, -0.1, 0)
    board(model, 0.68, -0.12, -90)
    board(model, -0.02, -0.12, -90)
    for s, p, c in ((2.78, -2.22, (62, 62, 62)), (2.78, -1.95, (62, 62, 255)),
                    (2.78, -1.4, (48, 74, 160)), (2.78, -1.13, (246, 246, 246)),
                    (1.65, -2.22, (246, 246, 30)), (1.65, -1.95, (140, 26, 30)),
                    (1.65, -1.12, (62, 66, 62))):
        motorcar(model, FR, s, p, c, a=180 if s < 2 else 0)
    for s, p, a in ((-1.6, -2.12, 0), (-0.75, -2.12, 0), (-2.1, -0.52, -90),
                    (-1.8, -0.52, -90)):
        artic(model, FR, s, p, a=a, cab=(150, 196, 236))


def electronics_works(snow=False):
    model = Model()
    kept_clear(ground)(
        model, grounds(), DIMS,
        [FR.world(s, p, 0)[:2] for s, p in rect(-2.5, 3.1, -2.52, 0.03)])
    hall(model)
    tower(model)
    roof(model)
    surrounds(model)
    if snow:
        banks(model)
    return model
