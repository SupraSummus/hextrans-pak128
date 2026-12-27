"""The steel mill: a blast furnace that stands through the roof of its
casting hall, the hoist that feeds it from two bins, its gas pipe to a dust
catcher and the stoves behind; round it all, on red posts, the railway that
brings the ore."""
from __future__ import annotations

import math
import random

import numpy as np

from factories.hex_heavy.parts import plated, stack
from tools.threed.building_kit import ground
from tools.threed.factory_kit import lattice_tower
from tools.threed.panes import SomeLit, pane
from tools.threed.plot import (
    box, gabled, ladder, lathe, limb, on_wall, plate, rod)
from tools.threed.props import (
    along, pile, rect, shade, shrub, street_lamp, turned_frame, wheels)
from tools.threed.render import LIT, Model
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_solid, add_spheroid)
from tools.threed.special_colours import LAMP_YELLOW, WINDOW_LILAC
from tools.threed.textures import mesh, sheeting, weathered, yard
from tools.threed.trees import tree

DIMS = (4, 4)
FR = turned_frame(DIMS, 120)
PLOT = (FR, 2.48, 2.48)

PLATE = (134, 98, 98)
SOOT = (74, 50, 50)
SHEET = (168, 158, 152)
ROOF = (128, 100, 98)
CONCRETE = (204, 194, 172)
RED = (190, 62, 66)
BRICK = (170, 142, 136)
OLIVE = (98, 104, 34)
IRON = (96, 100, 100)
ORE = (150, 90, 24)
WAGON = (178, 96, 52)
BLUE = (112, 134, 222)

GRASS = (112, 128, 44)
GRAVEL = (132, 136, 118)
EARTH = (84, 76, 62)
RAIL = (222, 222, 220)

# Along the middle of the railway: plan points and the height of the deck.
DECK = 0.35
LINE = ((-0.75, -1.8), (0.1, -1.8), (0.62, -1.86), (1.12, -1.72),
        (1.52, -1.36), (1.84, -0.88), (2.0, -0.35), (2.04, 0.2), (2.04, 0.9),
        (2.02, 1.42), (1.86, 1.84), (1.52, 2.1), (1.1, 2.17), (0.55, 2.18),
        (-0.2, 2.18), (-1.0, 2.18))


def smooth(points, n=4):
    """A curve through `points` (Catmull and Rom's)."""
    pts = [points[0], *points, points[-1]]
    out = []
    for a, b, c, d in zip(pts, pts[1:], pts[2:], pts[3:]):
        for k in range(n):
            t = k / n
            out.append(tuple(
                0.5 * (2 * q + (r - p) * t + (2 * p - 5 * q + 4 * r - s) * t * t
                       + (3 * q - p - 3 * r + s) * t ** 3)
                for p, q, r, s in zip(a, b, c, d)))
    return [*out, points[-1]]


def rise(s, p):
    """The height of the deck, which comes down to the ground on the
    `+p` side."""
    return DECK * min(1.0, max(0.05, (s + 1.0) / 2.5)) if p > 2.0 else DECK


def offset(points, d):
    """The line `d` to its left."""
    out = []
    for i, (s, p) in enumerate(points):
        (a, b), (c, e) = points[max(i - 1, 0)], points[min(i + 1,
                                                           len(points) - 1)]
        w = math.hypot(c - a, e - b)
        out.append((s - (e - b) / w * d, p + (c - a) / w * d))
    return out


# --- Ground -------------------------------------------------------------------

def track_lines(p, s0, s1):
    ties = [(s0 + 0.07 * k, p - 0.11, s0 + 0.07 * k, p + 0.11, 0.032,
             (90, 40, 38)) for k in range(int((s1 - s0) / 0.07) + 1)]
    return ties + [(s0, p + d, s1, p + d, 0.022, RAIL) for d in (-0.06, 0.06)]


def grounds():
    lines = track_lines(1.62, -2.48, 0.3) + track_lines(2.2, -2.48, -1.0)
    lines += [(2.36, -1.0, 2.36, 1.5, 0.02, RAIL), (2.24, -1.0, 2.24, 1.5, 0.02,
                                                   RAIL),
              (2.36, -1.0, 2.05, -1.6, 0.02, RAIL),
              (2.24, -1.0, 1.93, -1.55, 0.02, RAIL)]
    # A siding that passes under the deck.
    lines += [(1.5, 1.56, 2.48, 1.56, 0.02, RAIL),
              (1.5, 1.7, 2.48, 1.7, 0.02, RAIL)]
    lines += [(1.52 + 0.07 * k, 1.5, 1.52 + 0.07 * k, 1.76, 0.03, (96, 44, 42))
              for k in range(14)]
    return yard(FR, GRAVEL, blotch=0.3, grain=0.5, lines=lines, zones=(
        (-2.48, 2.48, 2.36, 2.48, GRASS), (1.9, 2.48, 1.85, 2.48, GRASS),
        (-0.6, 2.0, 2.02, 2.48, GRASS), (-2.48, -0.8, -2.48, -2.2, GRASS),
        (2.0, 2.48, -2.48, -2.2, GRASS), (-0.8, 1.5, -2.48, -2.1, GRASS),
        (-2.48, -1.0, 1.88, 1.96, GRASS), (1.8, 2.3, -0.8, 1.45, (150, 132, 96))),
        discs=((1.1, -0.6, 0.95, (70, 60, 48)), (0.7, 0.9, 1.0, (58, 50, 46)),
               (-0.4, 0.0, 1.1, EARTH)))


# --- The railway --------------------------------------------------------------

def railway(model):
    middle = smooth(LINE)
    half = 0.27
    left, right = offset(middle, half), offset(middle, -half)
    zs = [rise(*q) for q in middle]
    paint = weathered(CONCRETE, (164, 146, 118), size=0.3, share=0.45)
    for i in range(len(middle) - 1):
        ring = [(*left[i], zs[i]), (*left[i + 1], zs[i + 1]),
                (*right[i + 1], zs[i + 1]), (*right[i], zs[i])]
        embanked = middle[i][0] < 0.6 and middle[i][1] > 2.0
        foot = [(s, p, 0.0 if embanked else z - 0.055) for s, p, z in ring]
        add_solid(model, [FR.world(*q) for q in foot],
                  [FR.world(*q) for q in ring], shade(CONCRETE, 0.8),
                  top_shader=paint, side_shader=paint if embanked else None)
    for d in (-0.065, 0.065):
        rail = [(s, p, z + 0.008) for (s, p), z in zip(offset(middle, d), zs)]
        limb(model, FR, rail, 0.02, (196, 198, 198))
    # The red railing and the posts on the outer side.
    outer = max((left, right), key=lambda q: sum(math.hypot(*v) for v in q))
    for i in range(2, len(outer) - 1):
        (a, b), (c, e) = outer[i], outer[i + 1]
        n = max(1, round(math.dist((a, b), (c, e)) / 0.062))
        za, zb = zs[i], zs[i + 1]
        for k in range(n):
            t = k / n
            s, p, z = a + (c - a) * t, b + (e - b) * t, za + (zb - za) * t
            limb(model, FR, [(s, p, z), (s, p, z + 0.1)], 0.018, RED)
        for up in (0.055, 0.1):
            limb(model, FR, [(a, b, za + up), (c, e, zb + up)], 0.016, RED)
    inner = offset(middle, half - 0.06) if outer is right \
        else offset(middle, 0.06 - half)
    rim = offset(middle, 0.05 - half) if outer is right \
        else offset(middle, half - 0.05)
    for i in range(1, len(middle), 3):
        for s, p in (rim[i], inner[i]):
            if p < 2.0 or s > 0.8:
                add_block(model, FR, s - 0.035, s + 0.035, p - 0.035, p + 0.035,
                          0, zs[i] - 0.05, RED)
    # The end of the line behind the house.
    add_block(model, FR, -0.76, -0.72, -2.02, -1.58, DECK, DECK + 0.1, RED)
    # A dark tank lies under the deck.
    add_block(model, FR, 1.84, 2.0, -0.1, 1.45, 0, 0.27, SOOT,
              side_shader=weathered((130, 84, 84), SOOT, size=0.2))


def locomotive(model, s, p, z=0.0, a=90.0):
    """A diesel shunter: a cab between two bonnets, a handrail round it."""
    f = along(FR, s, p, a)
    low = len(model.verts)
    wheels(model, f, (-0.14, -0.05, 0.05, 0.14), 0.07, 0.03)
    add_block(model, f, -0.2, 0.2, -0.08, 0.08, 0.045, 0.075, (92, 96, 108))
    for x0, x1, top in ((-0.18, -0.05, 0.165), (0.05, 0.18, 0.165),
                        (-0.05, 0.05, 0.215)):
        w = 0.055 if top < 0.2 else 0.075
        add_block(model, f, x0, x1, -w, w, 0.075, top, BLUE)
        for side in ("p", "back p"):
            wall = -w if side == "p" else w
            mid = (x0 + x1) / 2
            on_wall(model, f, side, wall, (mid - 0.03, mid + 0.03), 0.035,
                    top - 0.06, top - 0.02,
                    (222, 230, 244) if top > 0.2 else (66, 78, 128))
    for side, wall in (("back s", -0.05), ("s", 0.05)):
        on_wall(model, f, side, wall, (0.0,), 0.1, 0.172, 0.2, (222, 230, 244))
    add_block(model, f, -0.065, 0.065, -0.085, 0.085, 0.215, 0.232,
              (150, 156, 164))
    for x in (-0.12, 0.12):
        add_block(model, f, x - 0.035, x + 0.035, -0.03, 0.03, 0.165, 0.178,
                  (150, 156, 164))
    for q in (-0.078, 0.078):
        for x0, x1 in ((-0.195, -0.06), (0.06, 0.195)):
            limb(model, f, [(x0, q, 0.075), (x0, q, 0.13), (x1, q, 0.13)],
                 0.01, (176, 182, 196))
    raised(model, low, z)


def steam_engine(model, s, p, a):
    """A black tank engine, its chimney at the `s` end."""
    f = along(FR, s, p, a)
    black, edge = (46, 44, 46), (78, 78, 82)
    wheels(model, f, (-0.13, -0.02, 0.09), 0.07, 0.04)
    add_block(model, f, -0.21, 0.21, -0.08, 0.08, 0.055, 0.075, edge)
    add_block(model, f, -0.05, 0.12, -0.075, 0.075, 0.075, 0.15, black)
    rod(model, f, [(-0.05, 0, 0.14), (0.2, 0, 0.14)], 0.05, black)
    for x, r, top in ((0.16, 0.022, 0.255), (0.07, 0.024, 0.215)):
        lathe(model, f, x, 0.0, [(0.17, r, black), (top, r * 1.25, edge),
                                 (top + 0.002, 0.0, black)], n=8)
    add_block(model, f, -0.19, -0.05, -0.078, 0.078, 0.075, 0.225, black)
    for side, wall in (("p", -0.078), ("back p", 0.078)):
        on_wall(model, f, side, wall, (-0.12,), 0.06, 0.15, 0.2, (150, 132, 84))
    add_block(model, f, -0.205, -0.035, -0.09, 0.09, 0.225, 0.24, edge)
    add_block(model, f, 0.208, 0.214, -0.08, 0.08, 0.045, 0.075, (150, 40, 34))


def raised(model, start, z):
    model.verts[start:] = [(x, y, h + z) for x, y, h in model.verts[start:]]


def wagon(model, s, p, z=0.0, *, ore=False):
    """A short open wagon along `p`: planks between iron posts, heaped
    with ore or empty."""
    low = len(model.verts)
    f = along(FR, s, p, 90)
    half, w, floor, top = 0.115, 0.08, 0.06, 0.165
    wheels(model, f, (-0.07, 0.07), 0.065, 0.03)
    add_block(model, f, -half - 0.03, half + 0.03, -0.05, 0.05, 0.04, floor,
              (70, 72, 76))
    wood = sheeting(FR, WAGON, pitch=0.05, depth=0.22)
    for q in ((-half, half, -w, 0.015 - w), (-half, half, w - 0.015, w),
              (-half, 0.015 - half, -w, w), (half - 0.015, half, -w, w)):
        add_block(model, f, *q, floor, top, shade(WAGON, 1.15),
                  side_shader=wood)
    for x in (-half, 0.0, half):
        for q in (-w, w):
            add_block(model, f, x - 0.01, x + 0.01, q - 0.008, q + 0.008,
                      floor - 0.01, top, (72, 52, 48))
    x, q = half - 0.015, w - 0.015
    add_block(model, f, -x, x, -q, q, floor, floor + 0.02, (60, 62, 64))
    if ore:
        add_solid(model, [f.world(*c, top - 0.02) for c in rect(-x, x, -q, q)],
                  [f.world(*c, top + 0.075) for c in
                   rect(-0.05, 0.04, -0.02, 0.015)], ORE,
                  side_shader=weathered(ORE, (120, 66, 20), size=0.05))
    raised(model, low, z)


def ladle(model, s, p):
    """An iron tub that tips between the two stands of its wagon."""
    f = along(FR, s, p, 0)
    wheels(model, f, (-0.11, 0.11), 0.065, 0.026)
    add_block(model, f, -0.17, 0.17, -0.06, 0.06, 0.035, 0.06, SOOT)
    iron = (164, 112, 102)
    skin = weathered(iron, (98, 62, 56), size=0.09)
    lathe(model, f, 0, 0, [(0.065, 0.05, iron), (0.1, 0.095, iron),
                           (0.225, 0.118, iron), (0.24, 0.124, iron),
                           (0.241, 0.0, iron)], n=12, side_shader=skin)
    add_frustum(model, f, 0, 0, 0.07, 0.07, 0.241, 0.243, (84, 56, 52), n=12)
    for x in (-0.145, 0.145):
        add_solid(model, [f.world(x + a, q, 0.06) for a, q in
                          rect(-0.014, 0.014, -0.055, 0.055)],
                  [f.world(x + a, q, 0.2) for a, q in
                   rect(-0.014, 0.014, -0.02, 0.02)], iron)
        limb(model, f, [(x, 0, 0.18), (x * 0.7, 0, 0.18)], 0.03, SOOT)


def trains(model):
    z = DECK + 0.01
    locomotive(model, 1.98, -0.36, z, a=100)
    for p in (0.06, 0.41, 0.76, 1.11):
        wagon(model, 2.04, p, z, ore=True)
    for p in (0.03, 0.35, 0.67):
        wagon(model, 2.3, p)
    for s, p in ((-0.2, 1.62), (-0.58, 1.62), (-0.97, 1.62), (0.45, 1.4),
                 (0.95, 1.35)):
        ladle(model, s, p)
    locomotive(model, -1.42, 1.62, a=0)
    steam_engine(model, 2.14, -1.5, 0)


# --- Furnace, bins and pipes --------------------------------------------------

def coat(s, p, n=14, h=0.2, base=PLATE):
    return plated(FR, s, p, base, stain=SOOT, share=0.5, n=n, h=h, seam=0.8)


def bin_(model, s, p):
    """A bin of plates within grey ribs under a domed lid."""
    r, h = 0.245, 0.93
    add_frustum(model, FR, s, p, r, r, 0, h, PLATE, n=20,
                side_shader=coat(s, p, 20, 0.11, (182, 128, 124)))
    for k in range(8):
        a = math.pi * k / 4 + 0.2
        c, d = s + r * math.cos(a), p + r * math.sin(a)
        limb(model, FR, [(c, d, 0), (c, d, h)], 0.024, IRON)
    for k in range(1, 6):
        z = h * k / 6
        add_frustum(model, FR, s, p, r * 1.02, r * 1.02, z - 0.008, z + 0.008,
                    IRON, n=20)
    lathe(model, FR, s, p, [(h, r * 1.08, IRON), (h + 0.02, r * 1.08, PLATE),
                            (h + 0.09, r * 1.04, IRON),
                            (h + 0.11, r * 1.0, PLATE),
                            (h + 0.2, r * 0.8, PLATE), (h + 0.27, r * 0.5, PLATE),
                            (h + 0.31, r * 0.16, PLATE)],
          side_shader=coat(s, p, 20, 9.0))
    knob(model, s, p, h + 0.34)


def knob(model, s, p, z, r=0.055):
    lathe(model, FR, s, p, [(z - 0.03, r * 0.5, OLIVE), (z + 0.01, r, OLIVE),
                            (z + 0.06, r, OLIVE), (z + 0.09, r * 0.3, OLIVE)],
          n=9)


def tube(model, points, r, colour=PLATE):
    """A round pipe through `(s, p, z)` points, in eight facets, its
    joints closed by balls."""
    pts = [np.array(FR.world(*q)) for q in points]
    n = 8
    for a, b in zip(pts, pts[1:]):
        d = (b - a) / math.sqrt(float(((b - a) ** 2).sum()))
        side = np.array((d[1], -d[0], 0.0))
        w = math.hypot(side[0], side[1])
        side = side / w if w > 1e-6 else np.array((1.0, 0.0, 0.0))
        up = np.array((side[1] * d[2] - side[2] * d[1],
                       side[2] * d[0] - side[0] * d[2],
                       side[0] * d[1] - side[1] * d[0]))
        ring = [side * math.cos(2 * math.pi * k / n)
                + up * math.sin(2 * math.pi * k / n) for k in range(n)]
        for u, v in zip(ring, ring[1:] + ring[:1]):
            add_face(model, [tuple(a + u * r), tuple(b + u * r),
                             tuple(b + v * r), tuple(a + v * r)], colour,
                     outward=tuple(a), normals=[tuple(u), tuple(u), tuple(v),
                                                tuple(v)])
    for s, p, z in points[1:-1]:
        add_spheroid(model, FR, s, p, z, r, colour, rings=4, n=8)


def platform(model, s, p, r, z, w=0.07):
    """A round gallery with its railing."""
    n = 18
    add_frustum(model, FR, s, p, r + w, r + w, z - 0.03, z,
                (164, 112, 102), n=n)
    ring = [(s + (r + w) * math.cos(2 * math.pi * k / n),
             p + (r + w) * math.sin(2 * math.pi * k / n)) for k in range(n)]
    for (a, b), (c, d) in zip(ring, ring[1:] + ring[:1]):
        limb(model, FR, [(a, b, z), (a, b, z + 0.09)], 0.014, IRON)
        limb(model, FR, [(a, b, z + 0.09), (c, d, z + 0.09)], 0.014, IRON)


FURNACE = (0.2, 0.97)
CATCHER = (-0.79, 1.26)


def furnace(model):
    s, p = FURNACE
    lathe(model, FR, s, p, [(0.0, 0.2, PLATE), (0.9, 0.24, PLATE),
                            (1.3, 0.27, PLATE), (1.68, 0.25, PLATE),
                            (1.95, 0.2, PLATE), (2.22, 0.09, PLATE),
                            (2.3, 0.09, PLATE), (2.301, 0.0, PLATE)],
          side_shader=coat(s, p))
    platform(model, s, p, 0.25, 1.7)
    # Four uptakes that meet over the top, and a frame between them.
    d, top = 0.2, 2.66
    for a, b in ((d, -d), (-d, d), (0.15, 0.15), (-0.15, -0.15)):
        tube(model, [(s + a, p + b, 1.92), (s + a, p + b, top - 0.06),
                     (s + a * 0.7, p + b * 0.7, top), (s, p, top + 0.02)],
             0.04)
        lathe(model, FR, s + a, p + b, [(2.44, 0.052, IRON), (2.48, 0.052, IRON)],
              n=10)
    lattice_tower(model, FR, s, p, 0.14, 0.14, 0.42, (128, 58, 56), levels=3,
                  w=0.014, z0=2.2)
    # The gas main comes down to the dust catcher.
    grey = (164, 158, 162)
    c, e = CATCHER
    tube(model, [(s, p, top), (s - 0.05, p + 0.02, 2.9),
                 (s - 0.12, p + 0.05, 2.98), (c + 0.18, e - 0.04, 2.36),
                 (c + 0.03, e, 2.2), (c, e, 2.05), (c, e, 1.6)], 0.062, grey)
    pink = (206, 120, 118)
    tube(model, [(s - 0.12, p + 0.0, 2.92), (c + 0.3, e - 0.14, 2.52),
                 (c - 0.02, e - 0.12, 2.4), (c - 0.12, e, 2.24),
                 (c - 0.12, e, 1.8), (-1.75, 0.76, 1.35)], 0.022, pink)
    # The gallery between the two.
    a, b = (s - 0.3, p + 0.08, 1.68), (c + 0.12, e - 0.04, 1.58)
    limb(model, FR, [a, b], 0.07, (170, 118, 108))
    for q in (-0.05, 0.05):
        for up in (0.07, 0.12):
            limb(model, FR, [(a[0], a[1] + q, a[2] + up),
                             (b[0], b[1] + q, b[2] + up)], 0.014, IRON)
    ladder(model, FR, (s - 0.02, p + 0.27), (s - 0.2, p + 0.2), 1.25, 1.68, IRON)
    # The dust catcher on its legs.
    for z0, z1, r0, r1 in ((0.36, 0.62, 0.1, 0.3), (0.62, 1.15, 0.31, 0.31),
                           (1.15, 1.36, 0.31, 0.17), (1.36, 1.62, 0.165, 0.165)):
        add_frustum(model, FR, c, e, r0, r1, z0, z1, PLATE, n=20,
                    side_shader=coat(c, e))
    add_frustum(model, FR, c, e, 0.165, 0.06, 1.62, 1.72, PLATE, n=16)
    platform(model, c, e, 0.165, 1.52, 0.05)
    for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        limb(model, FR, [(c + 0.22 * i, e + 0.22 * j, 0),
                         (c + 0.22 * i, e + 0.22 * j, 0.68)], 0.034, (128, 72, 70))
        for z in (0.05, 0.6):
            limb(model, FR, [(c + 0.22 * i, e + 0.22 * j, z),
                             (c - 0.22 * j, e + 0.22 * i, 0.65 - z)], 0.02,
                 (110, 62, 60))


def stoves(model):
    for s, p, r, h in ((-1.87, 0.67, 0.255, 0.86), (-2.02, -0.3, 0.2, 0.75),
                       (-2.05, 0.12, 0.2, 1.1)):
        skin = coat(s, p, 16, 0.24)
        add_frustum(model, FR, s, p, r, r, 0, h, PLATE, n=18, side_shader=skin)
        lathe(model, FR, s, p, [(h, r, PLATE), (h + 0.12, r * 0.86, PLATE),
                                (h + 0.21, r * 0.55, PLATE),
                                (h + 0.25, r * 0.3, IRON),
                                (h + 0.36, r * 0.3, IRON),
                                (h + 0.361, 0.0, IRON)], side_shader=skin)
    s, p = -2.08, -0.67
    add_frustum(model, FR, s, p, 0.075, 0.075, 0, 1.3, PLATE, n=12,
                side_shader=coat(s, p, 8))
    knob(model, s, p, 1.34, 0.07)
    # The small one to the right and its pipes.
    s, p = -2.16, 1.1
    lathe(model, FR, s, p, [(0.0, 0.17, PLATE), (0.06, 0.19, PLATE),
                            (0.56, 0.19, PLATE), (0.74, 0.08, PLATE),
                            (0.84, 0.06, PLATE), (0.841, 0.0, PLATE)],
          side_shader=coat(s, p, 14))
    tube(model, [(-1.87, 0.67, 1.15), (-1.98, 0.86, 1.25), (-2.3, 1.12, 1.12),
                 (-2.36, 1.2, 0.95), (-2.16, 1.1, 0.8)], 0.05)
    tube(model, [(-1.72, 0.94, 0.72), (-1.68, 1.04, 0.72), (-1.68, 1.04, 0.2),
                 (-1.86, 1.12, 0.12), (-2.0, 1.14, 0.2)], 0.04)
    tube(model, [(-1.87, 0.67, 1.1), (-1.6, 0.8, 1.2), (-1.1, 1.1, 1.0)], 0.045)


def hoist(model):
    """The incline from the bins to the top of the furnace."""
    a = np.array((1.3, 0.4, 0.1))
    b = np.array((0.36, 0.9, 2.55))
    d = (b - a)[:2] / math.hypot(*(b - a)[:2])
    side = np.array((-d[1], d[0], 0.0)) * 0.1
    red, dark = (88, 38, 38), (40, 30, 30)
    n = 18
    rails = [(lift, sign) for lift in (0.0, 0.24) for sign in (-1, 1)]

    def at(t, lift, sign):
        q = a + (b - a) * t + side * sign
        return (q[0], q[1], q[2] + lift)
    for lift, sign in rails:
        limb(model, FR, [at(0, lift, sign), at(1, lift, sign)], 0.024,
             red if lift else dark)
    for k in range(n):
        t, u = k / n, (k + 1) / n
        for sign in (-1, 1):
            limb(model, FR, [at(t, 0, sign), at(t, 0.24, sign)], 0.014, dark)
            limb(model, FR, [at(t, 0, sign), at(u, 0.24, sign)], 0.014, dark)
        for lift in (0.0, 0.24):
            limb(model, FR, [at(t, lift, -1), at(t, lift, 1)], 0.014, dark)
            limb(model, FR, [at(t, lift, -1), at(u, lift, 1)], 0.012, dark)
        if k % 3 == 1:
            for sign in (-1, 1):
                q = at(t, 0.27, sign)
                add_spheroid(model, FR, *q, 0.013, LAMP_YELLOW, rings=3, n=5,
                             material=LIT)
    # What the lattice is too fine for: its sides and bed half closed.
    for u, v, colour in (((0.0, -1), (0.24, -1), red), ((0.0, 1), (0.24, 1), red),
                         ((0.0, -1), (0.0, 1), dark)):
        ring = [FR.world(*q) for q in (at(0, *u), at(1, *u), at(1, *v), at(0, *v))]
        for quad in (ring, ring[::-1]):
            model.add_quad(quad, colour, shader=mesh(colour))
    low, high = at(0.45, 0.0, -1), at(0.45, 0.0, 1)
    for q in (low, high):
        limb(model, FR, [(q[0], q[1], 0), q], 0.03, dark)
    q = at(0.35, 0.06, 0)
    add_block(model, along(FR, q[0], q[1], math.degrees(math.atan2(d[1], d[0]))),
              -0.05, 0.05, -0.05, 0.05, q[2], q[2] + 0.14, (150, 84, 50))


# --- Houses -------------------------------------------------------------------

PANES = SomeLit(0.3, (178, 176, 204), WINDOW_LILAC)
LOW_PANES = SomeLit(0.3, (112, 134, 156))


def mullioned(model, side, wall, at, z0, z1, *, w=0.09,
              glass=PANES, bar=(122, 122, 140)):
    """Tall windows of small panes."""
    for t in at:
        plate(model, FR, side, wall, box(t - w / 2, t + w / 2, z0, z1), bar,
              off=0.006)
        n = round((z1 - z0) / 0.05)
        colour = pane(glass, (t, wall), z0)
        for k in range(n):
            for d in (-1, 1):
                c = t + d * w / 4
                z = z0 + (z1 - z0) * (k + 0.5) / n
                plate(model, FR, side, wall, box(c - w * 0.17, c + w * 0.17,
                                                 z - 0.017, z + 0.017), colour,
                      off=0.01)


def framing(model, side, wall, at, z0, z1, levels):
    """Grey steel posts and rails on a wall."""
    on_wall(model, FR, side, wall, at, 0.026, z0, z1, (150, 154, 154), 0.012)
    m = (at[0] + at[-1]) / 2
    for z in levels:
        on_wall(model, FR, side, wall, (m,), at[-1] - at[0], z, z + 0.022,
                (142, 146, 146), 0.01)


def engine_house(model):
    s0, s1, p0, p1 = -0.06, 0.48, -1.5, -0.82
    brick = weathered(BRICK, (132, 104, 100), size=0.1, share=0.45)
    rust = weathered(ROOF, (92, 66, 62), size=0.1, share=0.5)

    def tiles(fr, colour):
        return lambda wx, wy, sx, sy: rust(wx, wy, sx, sy, 0 * wx)
    gabled(model, FR, s0, s1, p0, p1, 1.0, 1.33, BRICK, ROOF, ridge_on="p",
           coat=brick, tiles=tiles)
    third = (p1 - p0) / 3
    posts = [p0 + 0.015 + third * k * 0.985 for k in range(4)]
    for side, wall in (("s", s1), ("back s", s0)):
        framing(model, side, wall, posts, 0, 1.0, (0.3, 0.62, 0.94))
        mullioned(model, side, wall, [p0 + third * (k + 0.5) for k in range(3)],
                  0.42, 0.92)
        mullioned(model, side, wall, [p0 + third * (k + 0.5) for k in range(3)],
                  0.06, 0.26, glass=LOW_PANES)
    for side, wall in (("p", p0), ("back p", p1)):
        framing(model, side, wall, (s0 + 0.015, 0.21, s1 - 0.015), 0, 1.0,
                (0.3, 0.62, 0.94))
        mullioned(model, side, wall, (0.08, 0.34), 0.42, 0.88)
    pale = (208, 186, 156)
    add_block(model, FR, 0.17, 0.27, -1.45, -1.34, 1.2, 1.5, pale,
              side_shader=weathered(pale, (160, 134, 108), size=0.05))
    add_block(model, FR, 0.19, 0.25, -1.43, -1.36, 1.5, 1.505, (30, 26, 26))
    for p in (-1.2, -1.02):
        lathe(model, FR, 0.36, p, [(1.1, 0.02, (176, 172, 170)),
                                   (1.28, 0.02, IRON)], n=8)
    # The low wing beside it.
    a0, a1, b0, b1 = -0.1, 0.24, p1, -0.02
    gabled(model, FR, a0, a1, b0, b1, 0.66, 0.84, BRICK, ROOF, ridge_on="s"
           if a1 - a0 > b1 - b0 else "p", coat=brick, tiles=tiles)
    posts = [b0 + 0.02 + (b1 - b0 - 0.04) * k / 4 for k in range(5)]
    for side, wall in (("s", a1), ("back s", a0)):
        framing(model, side, wall, posts, 0, 0.66, (0.32, 0.62))
        mullioned(model, side, wall, [(u + v) / 2 for u, v in
                                      zip(posts, posts[1:])], 0.38, 0.6,
                  glass=LOW_PANES)
    framing(model, "back p", b1, (a0 + 0.02, a1 - 0.02), 0, 0.66, (0.32, 0.62))


def casting_hall(model):
    s0, s1, p0, p1 = -0.3, 0.73, 0.68, 1.51
    ridge_p, low, high, ridge = 0.95, 1.14, 1.3, 1.52
    sheet = sheeting(FR, SHEET, pitch=0.06, depth=0.16, rust=(120, 96, 88))
    inside = FR.world(0.2, 1.1, 0.5)
    ends = [(p0, 0), (p1, 0), (p1, low), (ridge_p, ridge), (p0, high)]

    def panel(pts, colour, shader, **kw):
        for i in range(1, len(pts) - 1, 2):
            add_face(model, [FR.world(*q) for q in
                             (pts[0], pts[i], pts[i + 1],
                              pts[min(i + 2, len(pts) - 1)])], colour,
                     shader=shader, **kw)
    # The glow of the iron on what stands round it.
    def glowing(base, at=(-0.08, 1.3, 0.34), reach=0.3):
        base = np.array(base, float)
        centre = np.array(FR.world(*at))

        def shader(wx, wy, sx, sy, wz):
            d2 = ((wx - centre[0]) ** 2 + (wy - centre[1]) ** 2
                  + (wz - centre[2]) ** 2)
            k = np.exp(-d2 / reach ** 2)[:, None]
            return np.clip(base + k * np.array((230.0, 80.0, 14.0)), 0,
                           255), np.ones(len(wx), bool)
        shader.wants_z = True
        return shader
    dark = (92, 78, 70)
    for s, out in ((s1, 1), (s0, -1)):
        panel([(s, p, z) for p, z in ends], SHEET, sheet, outward=inside)
        panel([(s - 0.02 * out, p, z) for p, z in ends], dark, glowing(dark),
              outward=FR.world(s + out, 1.1, 0.5))
    panel([(s0, p0, 0), (s1, p0, 0), (s1, p0, high), (s0, p0, high)], SHEET,
          sheet, outward=inside)
    panel([(s0, p0 + 0.02, 0), (s1, p0 + 0.02, 0), (s1, p0 + 0.02, high),
           (s0, p0 + 0.02, high)], dark, glowing(dark),
          outward=FR.world(0.2, 0, 0.5))
    rust = weathered(ROOF, (92, 66, 62), size=0.16, share=0.5)
    for (a, za), (b, zb) in (((p1 + 0.03, low - 0.02), (ridge_p, ridge)),
                             ((p0 - 0.03, high - 0.02), (ridge_p, ridge))):
        ring = [(s0 - 0.03, a, za), (s1 + 0.03, a, za), (s1 + 0.03, b, zb),
                (s0 - 0.03, b, zb)]
        add_solid(model, [FR.world(*q) for q in ring],
                  [FR.world(s, p, z + 0.03) for s, p, z in ring], ROOF,
                  top_shader=rust)
        add_face(model, [FR.world(*q) for q in ring], (66, 54, 50),
                 outward=FR.world(0.2, ridge_p, 3.0))
    lathe(model, FR, 0.55, 1.2, [(1.36, 0.02, (206, 196, 180)),
                                 (1.5, 0.02, IRON)], n=8)
    # Posts, and the crane gallery across the open side.
    steel = (170, 172, 170)
    for s in (s0 + 0.03, s1 - 0.03):
        limb(model, FR, [(s, p1, 0), (s, p1, low)], 0.06, steel)
    limb(model, FR, [(s0, p1, low - 0.03), (s1, p1, low - 0.03)], 0.04, steel)
    add_block(model, FR, s0, s1, 1.36, p1, 0.6, 0.66, (190, 166, 130))
    for k in range(13):
        s = s0 + (s1 - s0) * k / 12
        limb(model, FR, [(s, p1, 0.66), (s, p1, 0.75)], 0.014, IRON)
    limb(model, FR, [(s0, p1, 0.75), (s1, p1, 0.75)], 0.016, IRON)
    add_block(model, FR, -0.02, 0.2, 0.9, 1.45, 0.92, 0.99, (150, 62, 62))
    add_spheroid(model, FR, -0.08, 1.3, 0.31, 0.06, (255, 176, 60), rings=6,
                 n=12, material=LIT)
    add_spheroid(model, FR, -0.08, 1.3, 0.31, 0.08, (255, 116, 24), rings=6,
                 n=12, rise=0.6, material=LIT)
    lathe(model, FR, -0.08, 1.24, [(0.0, 0.1, SOOT), (0.12, 0.15, PLATE),
                                 (0.26, 0.15, PLATE), (0.3, 0.12, PLATE)])
    # Walls of sheet between posts, tall windows.
    posts = [p0 + 0.02 + (p1 - p0 - 0.04) * k / 4 for k in range(5)]
    for side, wall in (("s", s1), ("back s", s0)):
        framing(model, side, wall, posts, 0, 1.12, (0.02, 0.55, 1.1))
        mullioned(model, side, wall, (0.98, 1.09, 1.2), 0.68, 1.0, w=0.07)
        mullioned(model, side, wall, (0.98, 1.09, 1.2), 0.14, 0.44, w=0.07,
                  glass=LOW_PANES)
    plate(model, FR, "s", s1, box(1.32, 1.46, 0.6, 0.76), (40, 44, 46), off=0.02)
    plate(model, FR, "s", s1, box(1.345, 1.435, 0.65, 0.71), (170, 176, 176),
          off=0.024)
    framing(model, "p", p0, [s0 + 0.02 + 0.33 * k for k in range(4)], 0, 1.28,
            (0.02, 0.55, 1.1))
    mullioned(model, "p", p0, (-0.12, 0.2, 0.53), 0.65, 1.0)
    mullioned(model, "p", p0, (-0.12, 0.2, 0.53), 0.14, 0.44,
              glass=LOW_PANES)


def shed(model):
    pale = (178, 170, 150)
    s0, s1, p0, p1 = -2.02, -1.38, -2.26, -1.86
    gabled(model, FR, s0, s1, p0, p1, 0.26, 0.42, pale, (236, 234, 230),
           coat=sheeting(FR, pale, pitch=0.05, depth=0.12))
    plate(model, FR, "s", s1, box(-2.17, -1.95, 0, 0.27), (54, 48, 42))
    for side, wall in (("p", p0), ("back p", p1)):
        mullioned(model, side, wall, (-1.85, -1.7, -1.55), 0.1, 0.19,
                  glass=LOW_PANES)


def heaps(model):
    pile(model, FR, 1.83, -2.02, 0.46, 0.62, (62, 62, 62))
    pile(model, FR, 1.02, -0.95, 0.46, 0.62, ORE)


def green(model):
    red = (178, 52, 18)
    # Rust and scrap in the soot under the hoist.
    rng = random.Random(7)
    for _ in range(26):
        s, p, r = rng.uniform(0.75, 1.65), rng.uniform(-0.1, 0.7), 0.05
        add_block(model, along(FR, s, p, rng.uniform(0, 90)), -r, r, -r / 3, r / 3,
                  0, rng.uniform(0.02, 0.07), rng.choice((SOOT, PLATE, IRON,
                                                          (120, 60, 34))))
    for s, p, h in ((-2.26, -2.3, 0.72), (2.32, 2.28, 0.74)):
        tree(model, FR, s, p, h, 0.2, (116, 118, 38), bark=red, foot=0.42)
    shrub(model, FR, -1.28, 1.3, 0.17, colour=(128, 128, 18))
    for s, p, h in ((1.98, -1.4, 0.36), (-2.1, 1.66, 0.36), (2.3, -0.45, 0.3),
                    (2.32, 0.2, 0.28), (2.33, 0.85, 0.28), (2.33, 1.4, 0.28)):
        street_lamp(model, FR, s, p, h, a=-90 if p < 1.5 else 180)


def steel_mill():
    model = Model()
    ground(model, PLOT, grounds())
    railway(model)
    trains(model)
    bin_(model, 1.0, -0.17)
    bin_(model, 1.12, 0.93)
    furnace(model)
    stoves(model)
    hoist(model)
    engine_house(model)
    casting_hall(model)
    shed(model)
    heaps(model)
    green(model)
    s, p = -1.55, -1.43
    mouth = stack(model, FR, s, p, 0.078, 1.83)
    for q in ((s + 0.13, p - 0.06), (s + 0.06, p - 0.13)):
        limb(model, FR, [(*q, 0), (*q, 1.72)], 0.014, (24, 20, 20))
    for k in range(6):
        limb(model, FR, [(s + 0.1, p - 0.1, 0.2 + 0.28 * k),
                         (s, p, 0.2 + 0.28 * k)], 0.02, (24, 20, 20))
    return model, mouth
