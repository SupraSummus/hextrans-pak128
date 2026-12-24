"""Cross_Country_skiing_resort: a trail round a wood of old firs, a cabin
and its car park.  In summer cyclists and walkers use it, in winter it is
groomed for skiers and lined with red netting, and the snow groomer stands
behind the cabin.  pak128 drew it from all four sides."""
from __future__ import annotations

import math

from tools.threed.building_kit import add_beam, wall_quad
from tools.threed.drawn import area, band, drawn
from tools.threed.factory_kit import fence
from tools.threed.plot import limb
from tools.threed.props import (
    along, motorcar, person, pitched, rect, ring_solid, turned_frame)
from tools.threed.render import Model
from tools.threed.sights import netting
from tools.threed.snow import SNOW, kept_clear
from tools.threed.solids import add_block, add_frustum
from tools.threed.textures import felt, masonry, yard
from tools.threed.trees import SKIRTS, boughs, ragged, tree

DIMS = (4, 5)
# The original's square; `Site.shrink` brings it inside the hexes.
PLOT = (turned_frame(DIMS, 0), 2.48, 3.1)

LOOP = [(-1.94, -1.99), (-1.75, -2.35), (-1.35, -2.60), (-0.75, -2.72),
        (-0.30, -2.72), (0.20, -2.63), (0.61, -2.35), (0.79, -1.90), (0.81,
        -1.26), (0.77, -0.54), (0.76, -0.04), (0.97, 0.19), (1.43, 0.22),
        (1.79, 0.28), (2.05, 0.55), (2.11, 1.19), (2.13, 1.92), (1.97, 2.33),
        (1.65, 2.54), (1.06, 2.63), (0.34, 2.65), (-0.57, 2.63), (-1.30,
        2.55), (-1.75, 2.42), (-1.98, 2.15), (-2.03, 1.65), (-2.00, 1.01),
        (-1.95, 0.37), (-1.94, -0.35), (-1.94, -1.17)]
SHORT_CUT = [(0.79, 0.27), (-0.5, 0.31), (-1.95, 0.29)]
TO_LOT = [(0.8, -1.25), (1.3, -1.25)]
WIDE = 0.33

SPRUCE, OLIVE, BRIGHT, SEA, SLATE, KHAKI, RUST, GREY = (
    (28, 60, 10), (90, 92, 42), (20, 76, 14), (36, 80, 28), (60, 80, 48),
    (66, 66, 18), (74, 46, 14), (70, 88, 52))
# Where each fir stands, how tall and how wide it is.
FIRS = (
    (-2.28, -2.25, 0.63, 0.22, SPRUCE), (-2.31, -1.37, 0.67, 0.14, OLIVE),
    (-2.25, -0.84, 0.65, 0.2, SPRUCE), (-1.5, -1.1, 0.63, 0.22, SEA),
    (-1.27, -2.1, 1.16, 0.38, BRIGHT), (-0.38, -2.3, 0.89, 0.3, SPRUCE),
    (-0.43, -1.67, 0.65, 0.16, OLIVE), (-0.72, -1.24, 0.83, 0.29, SPRUCE),
    (-0.96, -0.41, 0.87, 0.26, SPRUCE), (-1.5, -0.14, 0.76, 0.16, GREY),
    (0.25, -1.93, 0.63, 0.22, SEA), (-0.11, -1.21, 0.65, 0.21, BRIGHT),
    (-0.15, -0.62, 0.7, 0.16, (104, 118, 20)),
    (-0.42, -0.19, 1.35, 0.28, SLATE), (0.2, -0.41, 1.36, 0.29, SLATE),
    (-1.09, 0.95, 1.51, 0.3, SLATE), (-2.3, 1.5, 0.91, 0.17, GREY),
    (-2.27, 1.08, 0.65, 0.15, OLIVE), (-2.16, 2.72, 0.61, 0.2, SPRUCE),
    (-1.1, 2.0, 1.16, 0.38, SPRUCE), (-1.46, 2.84, 0.65, 0.2, BRIGHT),
    (0.12, 1.78, 1.22, 0.3, KHAKI), (-0.11, 0.91, 1.23, 0.28, KHAKI),
    (0.41, 2.04, 1.47, 0.29, RUST), (0.89, 0.79, 0.85, 0.28, BRIGHT),
    (1.7, 1.09, 1.2, 0.29, KHAKI), (1.56, 1.8, 1.2, 0.35, SEA),
    (1.39, 2.92, 0.67, 0.14, OLIVE), (2.05, 2.72, 0.65, 0.2, SPRUCE),
    (2.25, 2.36, 0.63, 0.22, BRIGHT), (2.28, 0.54, 0.63, 0.22, SPRUCE))
TABLES = ((0.35, -1.22), (-1.57, -0.58), (-1.57, 0.63), (-0.76, 0.94))
WOOD = (92, 42, 24)


def grounds(model, snow):
    fr = PLOT[0]
    if snow:
        gravel = yard(fr, 1.06 * SNOW, blotch=0.04, grain=0.04)
        straw = tarmac = yard(fr, SNOW, blotch=0.06, grain=0.06)
        rut = yard(fr, 0.86 * SNOW, grain=0.0)
    else:
        gravel = yard(fr, (232, 224, 196), blotch=0.06, grain=0.14)
        straw = yard(fr, (156, 130, 66), blotch=0.3, grain=0.4)
        tarmac = yard(fr, (86, 88, 92), blotch=0.3, grain=0.16)
        rut = None
    trails = ((LOOP, True), (SHORT_CUT, False), (TO_LOT, False))
    layers = [(band([(a - 0.12, b - 0.05), (a + 0.12, b + 0.05)], 0.36),
               straw) for a, b in TABLES]
    # The two tracks of the groomer behind the cabin.
    layers += [(band([(0.72, -2.6 + d), (1.62, -2.72 + d)], 0.03), straw)
               for d in (0.0, 0.14)]
    # Groomed, the trail is five strips between ruts.
    for w, coat in ((WIDE, gravel),) + (
            tuple((k * 0.05 + d, c) for k in (4, 2) for d, c in
                  ((0.02, rut), (0.0, gravel))) if snow else ()):
        layers += [(band(line, w, closed=closed), coat)
                   for line, closed in trails]
    layers += [(area(rect(1.2, 2.38, -1.86, -0.64)), tarmac),
               (area(rect(1.83, 1.95, -2.5, -1.82)), gravel)]
    drawn(model, PLOT, DIMS, *layers)


def cabin(model, fr):
    s0, s1, p0, p1 = 1.36, 1.83, -2.42, -1.94
    log = (196, 140, 88)
    f = along(fr, 0.0, 0.0, 90)     # its ridge along `p`
    walls = masonry(fr, log, h=0.022, w=0.16, vary=0.3, joint=0.8)
    pitched(model, f, p0, p1, -s1, -s0, 0.23, 0.38, walls, (72, 72, 76),
            wall_colour=log, over=0.05, thick=0.02, tiles=felt)
    s, p = (s0 + s1) / 2, (p0 + p1) / 2

    def window(a, b, inward):
        def at(t):
            return tuple(u + (v - u) * t for u, v in zip(a, b))
        wall_quad(model, fr, a, b, 0.065, 0.175, 0.005, (66, 36, 24), inward)
        wall_quad(model, fr, at(0.26), at(0.74), 0.09, 0.165, 0.008,
                  (150, 160, 190), inward)
        wall_quad(model, fr, at(0.46), at(0.54), 0.09, 0.165, 0.01,
                  (236, 232, 228), inward)
        wall_quad(model, fr, at(0.22), at(0.78), 0.072, 0.1, 0.012,
                  (226, 84, 90), inward)
    w = 0.075
    window((s0 + 0.1 - w, p0), (s0 + 0.1 + w, p0), (0, 1))
    window((s1 - 0.12 - w, p0), (s1 - 0.12 + w, p0), (0, 1))
    window((s1, p1 - 0.1 - w), (s1, p1 - 0.1 + w), (-1, 0))
    window((s0, p1 - 0.1 - w), (s0, p1 - 0.1 + w), (1, 0))
    window((s1 - 0.12 - w, p1), (s1 - 0.12 + w, p1), (0, -1))
    wall_quad(model, fr, (s1, p0 + 0.02), (s1, p0 + 0.12), 0.0, 0.17, 0.008,
              (104, 44, 20), (-1, 0))
    add_beam(model, fr.world(s - 0.05, p + 0.05, 0.3),
             fr.world(s - 0.05, p + 0.05, 0.47), 0.03, (196, 198, 204))


def gate(model, fr):
    """The board of the resort between two posts."""
    a, b = (2.07, -1.9), (2.29, -1.9)
    for q in (a, b):
        limb(model, fr, [(*q, 0.0), (*q, 0.27)], 0.026, WOOD)
    s0, s1, p = a[0] - 0.02, b[0] + 0.02, a[1]
    add_block(model, fr, s0, s1, p - 0.01, p + 0.01, 0.17, 0.25,
              (206, 148, 140))
    add_block(model, fr, s0 - 0.03, s1 + 0.03, p - 0.035, p + 0.035, 0.26,
              0.285, (150, 78, 66))


def waymark(model, fr, s, p, a):
    f = along(fr, s, p, a)
    limb(model, f, [(0, 0, 0), (0, 0, 0.1)], 0.014, WOOD)
    add_block(model, f, -0.05, 0.05, -0.008, 0.008, 0.075, 0.115,
              (104, 60, 48))


def table(model, fr, s, p, a):
    f = along(fr, s, p, a)
    red = (232, 28, 40)
    add_block(model, f, -0.13, 0.13, -0.05, 0.05, 0.085, 0.1, red)
    for q in (-0.1, 0.1):
        add_block(model, f, -0.13, 0.13, q - 0.022, q + 0.022, 0.045, 0.058,
                  red)
    for d in (-0.11, 0.11):
        limb(model, f, [(d, -0.11, 0.0), (d, 0.0, 0.09), (d, 0.11, 0.0)],
             0.014, (90, 30, 26))


def cyclist(model, fr, s, p, a, shirt, trousers):
    f = along(fr, s, p, a)
    r = 0.036
    for d in (-0.055, 0.055):
        hoop = [(d + r * math.cos(k * math.pi / 4), 0.0,
                 r + r * math.sin(k * math.pi / 4)) for k in range(9)]
        limb(model, f, hoop, 0.009, (206, 210, 218))
    limb(model, f, [(-0.055, 0, r), (-0.015, 0, 0.08), (0.045, 0, 0.085),
                    (0.055, 0, r)], 0.01, (150, 152, 160))
    limb(model, f, [(-0.02, 0, 0.085), (0.005, 0, 0.03)], 0.026, trousers)
    limb(model, f, [(-0.02, 0, 0.085), (0.01, 0, 0.15)], 0.036, shirt)
    limb(model, f, [(0.01, 0, 0.14), (0.045, 0, 0.1)], 0.014, shirt)
    limb(model, f, [(0.015, 0, 0.155), (0.018, 0, 0.18)], 0.03,
         (206, 172, 60))


def skier(model, fr, s, p, a, k):
    f = along(fr, s, p, a)
    for q in (-0.02, 0.02):
        limb(model, f, [(-0.08, q, 0.006), (0.09, q, 0.006)], 0.009,
             (60, 60, 140))
        limb(model, f, [(-0.05, 2 * q, 0.0), (0.02, 1.6 * q, 0.1)], 0.007,
             (70, 74, 90))
    trousers, jacket = (((186, 26, 40), (30, 130, 220)),
                        ((90, 30, 200), (40, 90, 230)))[k % 2]
    limb(model, f, [(-0.02, 0, 0.0), (0, 0, 0.07)], 0.032, trousers)
    limb(model, f, [(0, 0, 0.065), (0.02, 0, 0.135)], 0.04, jacket)
    limb(model, f, [(0.022, 0, 0.14), (0.024, 0, 0.165)], 0.028,
         (214, 176, 90))


@kept_clear
def groomer(model, fr, s, p):
    """A red snow groomer on tracks, a blade before and a tiller behind."""
    f = along(fr, s, p)
    red = (214, 24, 34)
    for q in (-0.1, 0.1):
        add_block(model, f, -0.17, 0.16, q - 0.035, q + 0.035, 0.0, 0.05,
                  (120, 160, 160), side_color=(60, 74, 78))
    add_block(model, f, -0.17, 0.1, -0.08, 0.08, 0.05, 0.1, red)
    ring_solid(model, f, rect(-0.03, 0.13, -0.075, 0.075), 0.1,
               rect(-0.01, 0.08, -0.06, 0.06), 0.17, red,
               side_color=(150, 170, 190))
    for d, h in ((0.21, 0.07), (-0.23, 0.05)):
        add_block(model, f, d - 0.012, d + 0.012, -0.17, 0.17, 0.0, h,
                  (50, 74, 80))
    for d0, d1 in ((0.13, 0.21), (-0.15, -0.23)):
        limb(model, f, [(d0, 0, 0.06), (d1, 0, 0.03)], 0.03, (60, 66, 70))


def summer_life(model, fr):
    for s, p, a, shirt, trousers in (
            (-0.91, -2.72, 0, (30, 60, 230), (210, 30, 40)),
            (0.25, 0.32, 0, (40, 170, 110), (200, 170, 50)),
            (0.27, 2.65, 0, (40, 130, 230), (210, 30, 40)),
            (-1.96, -0.01, 90, (40, 180, 120), (210, 140, 50)),
            (1.43, -1.36, 100, (60, 210, 140), (220, 210, 120))):
        cyclist(model, fr, s, p, a, shirt, trousers)
    for k, (s, p) in enumerate((
            (0.4, -2.51), (0.42, -2.45), (0.84, -1.45), (0.88, -1.36),
            (1.6, -1.09), (0.81, 0.24), (0.84, 0.33), (-1.88, 2.36),
            (2.1, 1.49), (2.33, -1.8), (2.3, -1.75))):
        person(model, fr, s, p, k=k)
    # The dog of the one in the car park.
    add_block(model, fr, 1.66, 1.72, -1.05, -1.02, 0.025, 0.05,
              (170, 120, 50))
    motorcar(model, fr, 1.75, -1.68, (70, 140, 190), kind="estate", a=90)
    motorcar(model, fr, 1.95, -0.88, (186, 188, 194), kind="old", a=-90)
    motorcar(model, fr, 2.24, -0.88, (240, 76, 62), kind="estate", a=-90)


def winter_life(model, fr):
    net = (232, 72, 48)
    for line in ([(1.37, -1.18), (1.16, -1.08), (1.01, -0.41), (1.08, -0.09),
                  (1.47, 0.02)], [(1.12, -2.3), (1.26, -1.5)],
                 [(-2.17, -0.39), (-2.17, 0.56)], [(0.92, 2.85), (1.5, 2.8)]):
        for a, b in zip(line, line[1:]):
            netting(model, fr.world(*a, 0)[:2], fr.world(*b, 0)[:2], 0.1, net,
                    posts=0.2)
    for k, (s, p, a) in enumerate((
            (-0.91, -2.7, 180), (0.2, -2.56, 160), (0.8, -0.75, 90),
            (0.1, 0.33, 0), (-0.25, 0.36, 0), (-1.98, 0.9, 90),
            (-1.86, 2.42, 60), (2.04, 1.3, -90))):
        skier(model, fr, s, p, a, k)
    person(model, fr, 1.6, -1.2, k=1)
    groomer(model, fr, 1.45, -2.72)
    motorcar(model, fr, 1.45, -0.86, (40, 104, 160), kind="estate", a=90)
    motorcar(model, fr, 2.1, -1.22, (232, 226, 60), a=0)


def ski_resort(snow=False):
    model = Model()
    fr = PLOT[0]
    kept_clear(grounds)(model, snow)
    for s, p, h, r, colour in FIRS:
        ragged(model, fr, s, p, h, 1.3 * r, colour, SKIRTS, foot=0.05,
               evergreen=True)
    # A dead tree in the wood and a small one by the car park.
    s, p, h = 1.27, 0.82, 1.0
    dead = (46, 30, 22)
    add_frustum(model, fr, s, p, 0.03, 0.008, 0.0, h, dead, n=6)
    boughs(model, fr, s, p, 0.05, h, 0.32, 0.016, n=24)
    tree(model, fr, 1.95, -0.28, 0.58, 0.25, (36, 78, 26), foot=0.3,
         airy=True)
    cabin(model, fr)
    gate(model, fr)
    for a, b in (((1.2, -1.86), (1.2, -1.52)), ((1.2, -1.12), (1.2, -0.64)),
                 ((1.2, -0.64), (2.38, -0.64))):
        fence(model, [(fr.world(*a, 0)[:2], fr.world(*b, 0)[:2])],
              (134, 84, 40), h=0.075, post_every=0.09)
    for s, p, a in ((-2.17, 0.12, 60), (-2.17, 0.27, 60), (0.42, 0.52, -20),
                    (0.58, 0.55, -20), (1.12, -1.04, -20)):
        waymark(model, fr, s, p, a)
    for (s, p), a in zip(TABLES, (75, 75, 75, 15)):
        table(model, fr, s, p, a)
    (winter_life if snow else summer_life)(model, fr)
    return model
