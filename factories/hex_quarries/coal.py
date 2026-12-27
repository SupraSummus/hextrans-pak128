"""The open coal mine: a walking dragline on the edge of a pit, coal in
rounded heaps along the seam and round the floor, larches and firs in the
long grass about it.

`s` runs towards the lower left of the original's screen and `p` towards
the lower right.
"""
from __future__ import annotations

import math

import numpy as np

from tools.threed.building_kit import add_beam
from tools.threed.outline import depth, distance
from tools.threed.plot import fence, limb, on_wall
from tools.threed.props import (
    along, fir, motorcar, old_pine, rect, ring_solid, shade, turned_frame,
    wheels)
from tools.threed.render import GLASS, Model, unit
from tools.threed.solids import (
    add_block, add_face, add_frustum, add_spheroid)
from tools.threed.special_colours import LAMP_RED, LAMP_YELLOW, WINDOW
from tools.threed.textures import cloud, windows

from .ground import blotches, dozer, grain, land, lay, place, smooth

DIMS = (4, 4)
HALF = 2.48
MINE = turned_frame(DIMS, 120)
PLOT = MINE, HALF, HALF

RIM = np.array(((1.51, -1.57), (1.36, -1.01), (1.715, -0.075), (1.88, 0.54),
                (1.91, 1.35), (1.63, 1.84), (1.04, 1.9), (0.46, 1.96),
                (-0.27, 1.72), (-0.74, 1.35), (-1.47, 0.91), (-1.58, 0.18),
                (-1.255, 0.185), (-0.84, -0.3), (-1.03, -0.82), (-1.45, -1.3),
                (-1.6, -1.74), (-0.77, -1.59), (0.07, -1.79), (0.97, -1.53)))
FLOOR = -0.46
# Heaps of coal: `(s, p, r)`, a chain of lobes each, on the floor or, those
# of `BANK`, tipped down from the rim.
SEAM = ((-1.35, -1.38, 0.2), (-1.1, -1.18, 0.24), (-0.85, -1.05, 0.22),
        (-0.6, -0.95, 0.2), (-0.35, -0.85, 0.16))
HEAPS = ((-1.15, 0.85, 0.24), (-0.95, 0.95, 0.27), (-0.7, 1.05, 0.28),
         (-0.45, 1.12, 0.25), (-0.2, 1.22, 0.2),
         (0.12, -0.32, 0.17), (0.02, -0.14, 0.2), (-0.12, 0.05, 0.18),
         (0.28, -0.42, 0.13),
         (1.25, -1.18, 0.15), (1.15, -0.95, 0.18), (1.18, -0.7, 0.17),
         (1.28, -0.45, 0.17),
         (1.2, 0.55, 0.16))
BANK = ((1.36, 0.0, 0.2), (1.5, 0.25, 0.25), (1.6, 0.56, 0.27),
        (1.58, 0.9, 0.29), (1.46, 1.2, 0.27), (1.14, 1.38, 0.24),
        (0.86, 1.45, 0.2))

CLAY, ROCK, DUST = (156, 118, 106), (108, 88, 80), (92, 88, 88)
EARTH, SAND = (142, 122, 106), (150, 144, 112)
MEADOW, STRAW = (122, 130, 66), (172, 174, 92)
RUTS = (((2.05, 2.13), (1.98, 0.6), (1.75, -0.35), (1.55, -1.1), (2.1, -1.55),
         (2.48, -1.7)),
        ((1.98, 0.6), (1.86, 1.5), (1.2, 1.88), (0.0, 1.86), (-1.1, 1.62),
         (-1.7, 1.2), (-2.48, 0.9)))


def pit(s, p):
    ragged = 0.12 * (cloud(s, p, 0.3, 1) - 0.5)
    return FLOOR * smooth((depth(RIM, s, p) + ragged) / 0.42)


def workings(wx, wy, sx, sy, wz):
    """Long grass, bare ground round the rim, red clay on the walls and
    coal dust on the floor."""
    s, p = MINE.local(wx, wy)
    n, m = grain(sx, sy), grain(sx, sy, 1)
    b = blotches(s, p)
    off = depth(RIM, s, p) + 0.12 * (cloud(s, p, 0.3, 1) - 0.5)
    rgb = np.repeat(np.array(MEADOW, float)[None], len(s), 0)
    edge = HALF - np.maximum(np.abs(s), np.abs(p))
    rgb = lay(rgb, STRAW, (m > 0.72) * np.clip(1.1 - edge / 0.5, 0.1, 1))
    rgb = lay(rgb, SAND, edge / 0.6 + 0.8 * b - 0.6)
    rgb = lay(rgb, EARTH, 1.25 + off / 0.42 + 1.2 * b)
    for line in RUTS:
        track = np.abs(distance(line, s, p) - 0.07)
        rgb = lay(rgb, shade(EARTH, 0.72), 0.7 - track / 0.05 + 0.8 * b)
    down = np.clip(wz / FLOOR, 0, 1)
    wall = lay(np.repeat(np.array(CLAY, float)[None], len(s), 0), ROCK,
               0.4 + 2.4 * b + 0.5 * down)
    wall = lay(wall, DUST, (down - 0.82) / 0.14 + b)
    streak = cloud(s, p * 3, 0.22, 6)
    wall *= np.where(down > 0.9, 0.72 + 0.5 * streak, 1.0)[:, None]
    rgb = np.where((off > 0.02)[:, None], wall, rgb)
    rgb = lay(rgb, (60, 48, 46), 0.8 - np.abs(off - 0.02) / 0.025)
    return rgb * (0.86 + 0.28 * n)[:, None], np.ones(len(s), bool)


def lumps(wx, wy, sx, sy):
    """Black coal glinting."""
    n = grain(sx, sy)
    b = cloud(wx, wy, 0.1, 2)
    rgb = np.outer(54 + 50 * b, (1.0, 1.0, 1.04))
    rgb[n > 0.975] = 170
    rgb[n < 0.12] *= 0.45
    return rgb, np.ones(len(sx), bool)


def girder(model, a, b, w, colour, bays):
    """A lattice girder `w` square from world point `a` to `b`."""
    a, b = np.array(a, float), np.array(b, float)
    d = unit(b - a)
    side = unit(np.cross(d, (0, 0, 1)))
    lift = np.cross(side, d)
    ring = [(side * i + lift * j) * w / 2
            for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for c in ring:
        add_beam(model, a + c, b + c, 0.018, colour)
    for k in range(bays):
        q, r = a + (b - a) * k / bays, a + (b - a) * (k + 1) / bays
        for i in range(4):
            c0, c1 = ring[i], ring[(i + 1) % 4]
            add_beam(model, q + c0, r + c1, 0.009, shade(colour, 0.8))


def dragline(model, f):
    """The dragline on its walking feet, the boom towards `+s`: a cream
    engine house over a red base, a mast before it and an A-frame on it,
    the bucket on its hoist and drag ropes."""
    red, cream, rope = (214, 24, 28), (226, 222, 204), (22, 20, 22)
    add_frustum(model, f, 0, 0, 0.27, 0.27, 0.0, 0.05, (110, 20, 22), n=16)
    for q in (-0.27, 0.27):
        add_block(model, f, -0.27, 0.27, q - 0.06, q + 0.06, 0.0, 0.07, red)
    s0, s1, w = -0.4, 0.38, 0.22
    house = windows(f, cream, (54, 60, 70), (190, 186, 172), t=0.13, z=0.3,
                    z0=0.1, w=0.4, h=0.13, sill=0.72, top=0.4)
    add_block(model, f, s0, s1, -w, w, 0.07, 0.36, cream, side_shader=house)
    add_block(model, f, s0 - 0.004, s1 + 0.004, -w - 0.004, w + 0.004, 0.07,
              0.115, red)
    add_block(model, f, s0 - 0.004, s1 + 0.004, -w - 0.004, w + 0.004, 0.165,
              0.18, red)
    for side in (-1, 1):                # the maker's ring and door
        y = side * w
        for r, c in ((0.062, (74, 112, 148)), (0.042, cream)):
            ring = [(0.24 + r * math.cos(k * math.pi / 6),
                     0.24 + r * math.sin(k * math.pi / 6)) for k in range(12)]
            for k in range(1, 11, 2):
                pts = [ring[0], ring[k], ring[k + 1], ring[min(k + 2, 11)]]
                plate(model, f, pts, y + side * (0.007 if r > 0.05
                                                      else 0.01), c, side)
        on_wall(model, f, "p" if side < 0 else "back p", y, [0.02], 0.09, 0.07,
                0.17, (70, 14, 16), 0.012)
    # What stands on the roof, and the driver's cab beside the boom.
    ring_solid(model, f, rect(s0, 0.1, -0.2, 0.2), 0.36,
               rect(s0 + 0.04, 0.02, -0.12, 0.12), 0.46, cream)
    add_block(model, f, -0.36, -0.24, -0.1, 0.1, 0.44, 0.56, cream)
    add_block(model, f, 0.12, 0.3, -0.12, 0.05, 0.36, 0.45, cream)
    add_block(model, f, 0.36, 0.47, 0.08, 0.2, 0.18, 0.36, (92, 112, 130),
              material=GLASS)
    add_block(model, f, 0.35, 0.48, 0.07, 0.21, 0.36, 0.38, red)
    rail = [(s0 - 0.12, -0.18), (s0 - 0.12, 0.18)]
    for z in (0.24, 0.36, 0.42):
        limb(model, f, [(s0, -0.18, z), (*rail[0], z), (*rail[1], z),
                        (s0, 0.18, z)], 0.012, cream)
    for q in rail:
        limb(model, f, [(*q, 0.12), (*q, 0.42)], 0.014, cream)
    # What stands out carries a red light.
    for s, q, z in ((-0.3, 0.0, 0.56), (0.21, -0.03, 0.45),
                    *((*q, 0.42) for q in rail)):
        add_block(model, f, s - 0.01, s + 0.01, q - 0.01, q + 0.01, z,
                  z + 0.02, LAMP_RED)
    # Boom, mast and A-frame.
    tip, top = (2.12, 0.0, 1.5), (0.68, 0.0, 1.2)
    for q in (-0.12, 0.12):
        girder(model, f.world(0.36, q, 0.17), f.world(1.05, q * 0.3, 0.7),
               0.06, red, 6)
    girder(model, f.world(1.02, 0, 0.68), f.world(*tip), 0.085, red, 12)
    for q in (-0.1, 0.1):
        girder(model, f.world(0.4, q, 0.2), f.world(top[0], q * 0.3, top[2]),
               0.05, red, 9)
    apex = (-0.03, 0.0, 0.84)
    for ds in (-0.13, 0.15):
        for q in (-0.16, 0.16):
            limb(model, f, [(ds, q, 0.36), apex], 0.03, red)
    mid = (1.05, 0.0, 0.76)
    for a, b in ((top, tip), (top, (1.62, 0.0, 1.17)), (top, mid),
                 (apex, top), (mid, (0.38, 0.0, 0.36))):
        for q in (-0.025, 0.025):
            limb(model, f, [(a[0], a[1] + q, a[2]), (b[0], b[1] + q, b[2])],
                 0.011, rope)
    # The bucket, on the hoist rope and with the drag ropes slack.
    s, z = 1.9, 0.3
    ring_solid(model, f, rect(s - 0.1, s + 0.08, -0.08, 0.08), z,
               rect(s - 0.13, s + 0.1, -0.1, 0.1), z + 0.14, (178, 88, 58),
               top_shader=lumps)
    for q in (-0.07, 0.07):
        limb(model, f, [tip, (s + 0.02, q * 0.3, z + 0.5),
                        (s + 0.08, q, z + 0.14)], 0.011, rope)
        limb(model, f, [(s + 0.02, q * 0.3, z + 0.5), (s - 0.1, q, z + 0.14)],
             0.011, rope)
        chain = []
        for k in range(9):
            t = k / 8
            chain.append((s - 0.12 - (s - 0.5) * t, q * (1 - t) + 0.02,
                          (z + 0.1) * (1 - t) + 0.2 * t - 0.55 * t * (1 - t)))
        limb(model, f, [(a, b, max(0.02, c)) for a, b, c in chain], 0.012, rope)


def plate(model, f, pts, y, colour, side):
    """A plate of `(s, z)` points on the wall at `y`."""
    add_face(model, [f.world(s, y, z) for s, z in pts], colour,
             outward=f.world(0, y - side, 0))


def loader(model, f):
    """The orange excavator, its white arm bent over towards `+s`."""
    orange, white = (206, 110, 62), (232, 232, 232)
    for q in (-0.09, 0.09):
        add_block(model, f, -0.17, 0.15, q - 0.03, q + 0.03, 0.0, 0.06,
                  (60, 58, 60))
    add_block(model, f, -0.18, 0.14, -0.1, 0.1, 0.06, 0.19, orange)
    add_block(model, f, -0.16, -0.03, -0.09, 0.09, 0.19, 0.24, white)
    add_block(model, f, -0.02, 0.12, -0.08, 0.05, 0.19, 0.225, white)
    ring_solid(model, f, rect(-0.01, 0.11, -0.07, 0.04), 0.225,
               rect(-0.01, 0.09, -0.07, 0.04), 0.27, WINDOW)
    add_block(model, f, -0.02, 0.11, -0.085, 0.055, 0.27, 0.285, white)
    for q in (-0.08, 0.08):
        for s in (0.13, -0.19):
            block = s, s + 0.02, q - 0.01, q + 0.01
            add_block(model, f, *block, 0.13, 0.15, LAMP_YELLOW)
    limb(model, f, [(0.08, 0.06, 0.2), (0.24, 0.06, 0.29), (0.42, 0.06, 0.32)],
         0.05, white)
    limb(model, f, [(0.42, 0.06, 0.34), (0.43, 0.06, 0.13)], 0.045, white)
    add_block(model, f, 0.37, 0.49, 0.0, 0.12, 0.09, 0.15, (180, 184, 188))


def tipper(model, f, colour):
    """The bonneted coal truck of the original, larger than the cars."""
    w = 0.1
    wheels(model, f, (-0.24, -0.15, -0.06, 0.2), w, 0.036)
    add_block(model, f, -0.28, 0.27, -w * 0.7, w * 0.7, 0.035, 0.055,
              (40, 40, 44))
    ring_solid(model, f, rect(-0.28, 0.06, -w, w), 0.055,
               rect(-0.31, 0.08, -w * 1.1, w * 1.1), 0.17, colour,
               top_shader=lumps)
    for ds in (-0.24, -0.14, -0.04, 0.05):
        for q in (-1.08, 1.02):
            add_block(model, f, ds - 0.008, ds + 0.008, w * q, w * (q + 0.06),
                      0.06, 0.17, shade(colour, 0.7))
    add_block(model, f, 0.09, 0.19, -w * 0.9, w * 0.9, 0.05, 0.12, colour)
    ring_solid(model, f, rect(0.09, 0.19, -w * 0.88, w * 0.88), 0.12,
               rect(0.1, 0.17, -w * 0.8, w * 0.8), 0.18, (150, 186, 206),
               material=GLASS)
    add_block(model, f, 0.09, 0.175, -w * 0.85, w * 0.85, 0.18, 0.195, colour)
    ring_solid(model, f, rect(0.19, 0.29, -w * 0.75, w * 0.75), 0.045,
               rect(0.19, 0.28, -w * 0.6, w * 0.6), 0.115, shade(colour, 1.2))
    for q in (-0.07, 0.07):
        add_block(model, f, 0.28, 0.295, q - 0.012, q + 0.012, 0.06, 0.08,
                  (255, 246, 170))


def board(model, s, p, a):
    """A white notice on two posts, facing `a` degrees from `s`."""
    f = along(MINE, s, p, a)
    for q in (-0.08, 0.08):
        limb(model, f, [(0, q, 0), (0, q, 0.12)], 0.014, (200, 196, 190))
    add_block(model, f, -0.008, 0.008, -0.1, 0.1, 0.07, 0.15, (240, 234, 220))
    for z in (0.098, 0.12):
        add_block(model, f, 0.008, 0.01, -0.07, 0.07, z, z + 0.01,
                  (206, 110, 90))


def open_coal_mine():
    model = Model()
    land(model, PLOT, pit, workings, step=0.08)
    for s, p, r in SEAM + HEAPS + BANK:
        z = -0.14 if (s, p, r) in BANK else \
            float(pit(np.array([s]), np.array([p]))[0])
        add_spheroid(model, MINE, s, p, z, r, (60, 60, 62), rise=0.75,
                     rings=6, n=12, shader=lumps)
    place(model, MINE, -1.18, -0.35, 0.0, dragline, a=-45)
    place(model, MINE, 0.64, -0.82, FLOOR, dozer, a=90, size=1.1)
    place(model, MINE, 0.04, 0.24, FLOOR,
          lambda m, f: tipper(m, f, (26, 120, 186)), a=90, size=0.95)
    place(model, MINE, -0.49, 0.31, FLOOR, loader, a=90)
    place(model, MINE, -0.31, 0.9, FLOOR,
          lambda m, f: tipper(m, f, (24, 150, 38)), size=0.95)
    place(model, MINE, 2.1, -1.9, 0.0,
          lambda m, f: tipper(m, f, (20, 154, 34)), size=0.95)
    motorcar(model, MINE, -2.09, 1.08, (238, 226, 176), kind="estate")
    add_block(model, MINE, -1.86, -1.7, 1.86, 2.02, 0.0, 0.23, (100, 136, 172))
    on_wall(model, MINE, "s", -1.7, [1.94], 0.09, 0.02, 0.19, (74, 106, 142))
    on_wall(model, MINE, "s", -1.7, [1.92], 0.07, 0.1, 0.17, WINDOW, 0.01)
    on_wall(model, MINE, "s", -1.7, [1.94], 0.03, 0.2, 0.215, LAMP_YELLOW,
            0.01)
    add_block(model, MINE, -1.87, -1.69, 1.85, 2.03, 0.23, 0.25, (64, 62, 70))
    # The rails that close the two far corners.
    for rail in ((2.44, -2.44), (2.1, -2.3)), ((-2.08, 2.13), (-2.44, 2.44)):
        fence(model, MINE, rail, (120, 92, 30), h=0.11)
    for s, p, a in ((0.01, -2.05, 90), (2.38, 0.02, 0), (0.08, 2.05, 90)):
        board(model, s, p, a)
    green, gold = (80, 100, 64), (142, 96, 14)
    for s, p, h in ((2.11, -2.1, 0.55), (1.79, -2.1, 0.62), (2.35, -0.84, 0.74),
                    (-1.8, -2.05, 0.6), (-2.2, -2.0, 0.76), (-2.2, -1.72, 0.7),
                    (-2.3, 1.4, 0.6), (-2.1, 1.87, 0.66), (-1.3, 2.0, 0.68),
                    (-0.6, 2.0, 0.6)):
        fir(model, MINE, s, p, h, r=0.17, colour=green, seed=h)
    for s, p, h in ((1.0, -2.05, 0.5), (0.76, -2.0, 0.48), (0.44, -2.05, 0.5),
                    (-0.78, -2.05, 0.48), (-2.05, 0.4, 0.5),
                    (-1.24, 1.59, 0.48), (2.35, -0.28, 0.5), (2.3, 2.0, 0.5),
                    (1.78, 2.0, 0.5)):
        fir(model, MINE, s, p, h, r=0.13, colour=gold, seed=h)
    old_pine(model, MINE, -2.26, -1.07, 0.74, a=135)
    old_pine(model, MINE, 2.33, 1.06, 0.74, a=135)
    return model
