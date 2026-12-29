"""The ore mine: a deep pit in benches, a road down its far wall, and
round it the headframe, the silos, a conveyor on to the tip and the
spoil heaps.

`s` runs towards the lower left of the original's screen and `p` towards
the lower right.
"""
from __future__ import annotations

import math

import numpy as np

from tools.threed.outline import depth, distance
from tools.threed.props import (
    PANE, along, rect, ring_solid, turned_frame, wheels)
from tools.threed.render import GLASS, Model
from tools.threed.shaders import everywhere, pixel_noise
from tools.threed.snow import kept_clear
from tools.threed.solids import Frame, add_block, add_frustum, add_post, limb
from tools.threed.special_colours import shade
from tools.threed.textures import cloud, lay, render_coat, windows

from .ground import blotches, land, place, smooth

DIMS = (5, 5)
HALF = 3.1
MINE = turned_frame(DIMS, 120)
PLOT = MINE, HALF, HALF

RIM = np.array(((1.88, -1.83), (1.09, -2.33), (0.09, -2.49), (-0.91, -2.46),
                (-1.49, -2.2), (-2.43, -1.525), (-2.62, -0.75), (-2.95, 0.025),
                (-3.0, 0.87), (-2.62, 1.64), (-2.1, 2.03), (-1.2, 2.29),
                (-0.33, 2.19), (0.74, 1.64), (1.9, 0.865), (2.5, -0.07),
                (2.5, -0.91)))
DEEP = 1.0
# The benches: the share of the way in, and down, at which each begins.
BENCHES = (0.0, 0.17, 0.32, 0.44, 0.62, 0.79, 1.0)
# Spoil heaps: `(s, p, r, h)`.
TIP = ((2.2, 1.85, 0.6, 0.36), (1.95, 2.25, 0.75, 0.42),
       (1.55, 2.6, 0.55, 0.36))
SPOIL = ((-2.6, -2.03, 0.45, 0.3), (-2.72, -2.55, 0.4, 0.28),
         (-2.78, 2.19, 0.42, 0.35), (-2.36, 2.2, 0.38, 0.33),
         (-2.0, 2.19, 0.32, 0.24))

ROCK = ((255, 214, 204), (232, 190, 188), (240, 172, 130), (232, 158, 116),
        (246, 176, 134), (240, 182, 146), (255, 216, 198))
LEDGE, FACE, YELLOW = (255, 232, 196), (150, 88, 62), (255, 226, 136)
UMBER, RUST = (76, 34, 30), (206, 140, 104)
ROAD, OCHRE = (240, 192, 140), (226, 150, 50)
GRASS, DARK = (124, 136, 64), (76, 98, 40)
SPOILED, CLAY = (222, 164, 132), (116, 66, 44)
TRACKS = (((2.75, -2.1), (2.4, -1.3), (2.62, -0.5), (2.62, 0.3), (2.3, 1.0),
           (2.85, 1.6), (2.7, 2.3), (2.1, 2.95), (1.2, 2.9)),
          ((2.4, -1.3), (1.9, -2.15), (0.6, -2.75), (-0.8, -2.75),
           (-2.0, -2.4)),
          ((2.2, 0.9), (1.2, 1.5), (0.0, 2.35), (-1.0, 2.6), (-1.9, 2.6)))


def dark_end(s, p):
    """1 on the wall towards `+s` and `-p`, of dark rock and less steep."""
    return smooth((s - p - 0.6) / 1.8)


def bench(s, p):
    """How many benches down the point is, with the share of the next."""
    ragged = 0.35 * (cloud(s, p, 1.1, 1) - 0.5) * smooth(depth(RIM, s, p) / 0.3)
    down = (depth(RIM, s, p) + ragged) / (1.2 + 0.55 * dark_end(s, p))
    return np.interp(down, BENCHES, range(len(BENCHES)))


def works(s, p):
    """Every bench is level for half of its width, then falls."""
    t = bench(s, p)
    k = np.floor(t)
    z = -DEEP * np.interp(k + smooth(2.2 * (t - k) - 1.2),
                          range(len(BENCHES)), BENCHES)
    outside = depth(RIM, s, p) < 0
    for cs, cp, r, h in TIP + SPOIL:
        k = 0.85 + 0.35 * cloud(s, p, 0.3, 3)
        d = np.clip(1 - np.hypot(s - cs, p - cp) / (r * k), 0, 1)
        z = np.where(outside, np.maximum(z, h * d * (1.2 - 0.2 * d)), z)
    edge = HALF - np.maximum(np.abs(s), np.abs(p))
    return np.where(z > 0, z * smooth(edge / 0.12), z)


def ore(wx, wy, sx, sy, wz):
    """Stained rock in beds, a light ledge along every bench; ochre
    earth, haul roads and a rim of grass round the pit."""
    s, p = MINE.local(wx, wy)
    n, b = pixel_noise(sx, sy), blotches(s, p)
    off = depth(RIM, s, p)
    edge = HALF - np.maximum(np.abs(s), np.abs(p))

    def plain(colour):
        return np.repeat(np.array(colour, float)[None], len(s), 0)
    rgb = lay(plain(GRASS), DARK, 0.3 + 2 * b)
    rgb = lay(rgb, OCHRE, (edge - 0.14) / 0.3 + 1.6 * b)
    rgb = lay(rgb, ROAD, 1.3 + off / 0.4 + b)
    for line in TRACKS:
        rgb = lay(rgb, ROAD, 1.6 - distance(line, s, p) / 0.13 + b)
    heap = np.min([np.hypot(s - cs, p - cp) / r
                   for cs, cp, r, _ in TIP + SPOIL], axis=0)
    loose = lay(plain(SPOILED), CLAY, 2.2 * cloud(s * 2, p, 0.16, 4) - 0.9)
    # The far half of the big tip is freshly dug.
    loose = lay(loose, CLAY, (s + p > 3) * (2 * (p - s) - 0.6) + 1.2 * b)
    rgb = np.where(((wz > 0.02) | (heap < 0.8 + 0.4 * b))[:, None], loose, rgb)

    t = bench(s, p)
    k = np.floor(t).astype(int).clip(0, len(ROCK) - 1)
    way, floor = t - k, k == len(ROCK) - 1
    streak = cloud(s * 5 + p * 4, wz * 2, 0.4, 1)
    rock = np.array(ROCK, float)[k]
    rock = lay(rock, FACE, np.where(floor, 2.6 * b - 0.3,
                                    0.25 + 1.6 * b + (way > 0.5) * streak))
    # The deeper, the darker.
    dark = dark_end(s, p) * ~floor * (0.3 + 0.14 * t)
    rock = lay(rock, lay(plain(UMBER), RUST, 4 * cloud(s, p, 0.3, 8) - 1.9),
               1.5 * dark + b * (dark > 0))
    rock = lay(rock, LEDGE, ((way > 0.38) & (way < 0.56))
               * (1.5 * cloud(s, p, 0.5, 6) + 0.2) * ~floor)
    # The sunlit end, and the road down to it across the far wall.
    rock = lay(rock, YELLOW, 1.2 - np.hypot(s + 1.6, p - 0.8) / 1.1 + b)
    road = np.abs(t - 5.2 + 2.2 * np.clip((p - s + 0.6) / 3.0, 0, 1)) < 0.22
    rock = np.where((road & (s < 0.3) & (p - s > -0.6) & (p - s < 3.0)
                     & (s + p < 0.2))[:, None], LEDGE, rock)
    rgb = np.where((off > 0)[:, None], rock, rgb)
    return everywhere(rgb * (0.92 + 0.16 * n)[:, None])


def headframe(model, s, p):
    """The winding tower: four legs leaning in to a wheel house."""
    h = 0.56
    mauve = (150, 70, 96)
    for ds in (-1, 1):
        for dp in (-1, 1):
            limb(model, MINE, [(s + 0.2 * ds, p + 0.14 * dp, 0),
                               (s + 0.07 * ds, p + 0.06 * dp, h)], 0.04, mauve)
    for z in (0.3, 0.6, 0.85):
        r, q = 0.2 - 0.13 * z, 0.14 - 0.08 * z
        ring = [(s + r, p + q, z * h), (s - r, p + q, z * h),
                (s - r, p - q, z * h), (s + r, p - q, z * h)]
        limb(model, MINE, ring + ring[:1], 0.022, mauve)
    add_block(model, MINE, s - 0.12, s + 0.12, p - 0.08, p + 0.08, h, h + 0.035,
              mauve)
    for q in (-0.05, 0.05):
        ring = [(s + 0.06 * math.cos(k * math.pi / 5), p + q,
                 h - 0.08 + 0.06 * math.sin(k * math.pi / 5))
                for k in range(11)]
        limb(model, MINE, ring, 0.016, (60, 44, 56))


def silos(model):
    """Two stained concrete silos, a loading house under the higher one
    and the lattice feed that swings round to the lorries."""
    tan, rim, dark = (188, 162, 130), (222, 206, 180), (96, 78, 60)
    coat = render_coat(MINE, tan, stain=0.7)
    s, p = 2.54, -2.5
    house = windows(MINE, render_coat(MINE, (128, 106, 84), stain=0.6),
                    (46, 36, 30), (150, 130, 106), t=0.11, z=0.12, w=0.5, h=0.5,
                    sill=0.25)
    add_post(model, MINE, s, p, 0.13, 0.0, 0.4, dark, side_shader=house)
    for q, r, w, z0, z1 in ((s, p, 0.155, 0.4, 0.9),
                            (1.91, p, 0.145, 0.0, 0.66)):
        add_frustum(model, MINE, q, r, w, w, z0, z1, tan, n=16,
                    side_shader=coat)
        add_frustum(model, MINE, q, r, w + 0.015, w + 0.015, z1 - 0.1, z1, rim,
                    n=16, side_shader=render_coat(MINE, rim, stain=0.5))
        add_frustum(model, MINE, q, r, w, 0.06, z1, z1 + 0.03, (140, 112, 88),
                    n=16)
    add_frustum(model, MINE, 2.2, -2.36, 0.05, 0.05, 0.0, 0.66, rim, n=10,
                side_shader=coat)
    limb(model, MINE, [(s, -2.42, 0.76), (2.2, -2.36, 0.7), (1.91, p, 0.7)],
         0.04, dark)
    for w in (-0.05, 0.05):
        limb(model, MINE, [(2.45 + w, -2.3, 0.3), (2.35 + w, -1.72, 0.1)],
             0.024, dark)
    for k in range(7):
        t = k / 6
        c = (2.45 - 0.1 * t, -2.3 + 0.58 * t, 0.3 - 0.2 * t)
        limb(model, MINE, [(c[0] - 0.05, *c[1:]), (c[0] + 0.05, *c[1:])], 0.02,
             dark)
    limb(model, MINE, [(2.38, -1.9, 0), (2.38, -1.9, 0.17)], 0.04, dark)
    limb(model, MINE, [(2.35, -1.72, 0.1), (2.35, -1.62, 0.2)], 0.03,
         (222, 130, 40))


def conveyor(model):
    """The black belt bridge from the loading place up to the tip."""
    iron = (40, 38, 40)
    a, b = (-1.12, -2.9, 0.07), (-2.67, -2.04, 0.45)

    def at(t, w=0.0, z=0.0):
        s, p, h = (x + (y - x) * t for x, y in zip(a, b))
        return s, p + w, h + z
    for w in (-0.05, 0.05):
        for z in (0.0, 0.08):
            limb(model, MINE, [at(0, w, z), at(1, w, z)], 0.02, iron)
        for k in range(16):
            limb(model, MINE, [at(k / 16, w), at((k + 1) / 16, w, 0.08)], 0.012,
                 iron)
    limb(model, MINE, [at(0, 0, 0.01), at(1, 0, 0.01)], 0.07, (96, 84, 80))
    s, p, z = at(0.5)
    for ds in (-0.11, 0.11):
        for w in (-0.12, 0.12):
            limb(model, MINE, [(s + ds, p + w, 0), (s + ds, p + w, z + 0.16),
                               (s, p + w, z + 0.27)], 0.022, iron)
    for w in (-0.12, 0.12):
        limb(model, MINE, [(s - 0.11, p + w, z + 0.16),
                           (s + 0.11, p + w, z + 0.16)], 0.018, iron)
    limb(model, MINE, [(s, p - 0.12, z + 0.27), (s, p + 0.12, z + 0.27)], 0.022,
         iron)


def lorry(model, f):
    """A long tipper, its red cab towards `+s`."""
    grey, red = (164, 176, 184), (214, 34, 30)
    wheels(model, f, (-0.27, -0.2, -0.13, 0.12, 0.26), 0.07, 0.032)
    add_block(model, f, -0.32, 0.31, -0.05, 0.05, 0.03, 0.05, (50, 50, 54))
    ring_solid(model, f, rect(-0.32, 0.15, -0.065, 0.065), 0.05,
               rect(-0.33, 0.16, -0.078, 0.078), 0.14, grey)
    ring_solid(model, f, rect(-0.31, 0.14, -0.06, 0.06), 0.141,
               rect(-0.2, 0.06, -0.02, 0.02), 0.165, (176, 122, 70))
    add_block(model, f, 0.18, 0.32, -0.072, 0.072, 0.05, 0.11, red)
    ring_solid(model, f, rect(0.18, 0.32, -0.07, 0.07), 0.11,
               rect(0.18, 0.3, -0.066, 0.066), 0.16, (90, 60, 64),
               material=GLASS)
    add_block(model, f, 0.17, 0.31, -0.07, 0.07, 0.16, 0.18, red)


def cabin(model, s, p):
    """A white site cabin with a mast beside it."""
    white = (240, 238, 226)
    paint = windows(MINE, render_coat(MINE, white, stain=0.3), (60, 62, 60),
                    (150, 150, 140), t=0.1, z=0.19, w=0.5, h=0.4, sill=0.4)
    add_block(model, MINE, s - 0.13, s + 0.13, p - 0.1, p + 0.1, 0.0, 0.17,
              white, side_shader=paint)
    add_block(model, MINE, s - 0.14, s + 0.14, p - 0.11, p + 0.11, 0.17, 0.19,
              (206, 204, 190))
    for k in (-0.07, 0.05):
        add_block(model, MINE, s + k - 0.025, s + k + 0.025, p - 0.04, p + 0.03,
                  0.19, 0.215, (120, 118, 108))
    limb(model, MINE, [(s + 0.02, p - 0.15, 0), (s + 0.02, p - 0.15, 0.32)],
         0.014, (40, 60, 86))


def rocks(model, s, p):
    """A stack of blasted blocks."""
    for k, (ds, dp, r, z) in enumerate((
            (-0.06, -0.05, 0.08, 0), (0.07, -0.03, 0.07, 0),
            (0.0, 0.08, 0.08, 0), (0.0, 0.0, 0.07, 0.06))):
        f = along(MINE, s + ds, p + dp, 37 * k)
        c = shade((196, 164, 148), 0.8 + 0.12 * k)
        add_frustum(model, f, 0, 0, r, 0.6 * r, z, z + 0.1, c, n=5)


@kept_clear
def digger(model, f: Frame, colour):
    """A tracked excavator, its arm along the frame."""
    for side in (-1, 1):
        add_block(model, f, -0.1, 0.1, side * 0.06 - 0.02, side * 0.06 + 0.02,
                  0.0, 0.045, (52, 50, 48))
    add_block(model, f, -0.09, 0.07, -0.06, 0.06, 0.05, 0.11, colour,
              side_color=shade(colour, 0.84))
    add_block(model, f, 0.01, 0.07, 0.0, 0.055, 0.11, 0.17, PANE)
    add_block(model, f, 0.005, 0.075, -0.004, 0.06, 0.17, 0.18, colour)
    limb(model, f, [(0.06, -0.02, 0.1), (0.17, -0.02, 0.24),
                    (0.29, -0.02, 0.15), (0.3, -0.02, 0.05)], 0.026, colour)
    add_block(model, f, 0.26, 0.33, -0.055, 0.015, 0.02, 0.07, (70, 66, 60))


def ore_mine():
    model = Model()
    land(model, PLOT, works, ore, step=0.065)
    headframe(model, 0.77, -2.55)
    silos(model)
    conveyor(model)
    for s, p, a in ((-0.85, -2.88, 0), (2.7, -0.25, -90), (2.95, 1.7, 90)):
        place(model, MINE, s, p, 0.0, lorry, a=a, size=0.75)
    cabin(model, 2.82, 0.53)
    cabin(model, -1.77, 2.74)
    for s, p in ((2.38, 1.02), (0.3, 2.32), (-1.43, 2.4)):
        rocks(model, s, p)
    for s, p, a, c in ((2.1, 1.8, 100, (96, 116, 84)),
                       (1.62, 2.88, -20, (150, 132, 96))):
        z = float(works(np.array([s]), np.array([p]))[0])
        place(model, MINE, s, p, z,
              lambda m, f: digger(m, f, c), a=a, size=0.85)
    return model
