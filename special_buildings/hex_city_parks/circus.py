"""The circus: the big top under four cupolas, two round tents, the
gate, and the wagons, animals and turquoise lorries round it.

`s` runs towards the lower left of the original's screen, `p` towards the
lower right.
"""
from __future__ import annotations

import math

import numpy as np

from tools.threed.building_kit import ground
from tools.threed.factory_kit import fence
from tools.threed.plot import limb, loft, on_wall, sashes
from tools.threed.props import (
    along, pile, plot_of, rect, ring_solid, shade, wheels)
from tools.threed.render import Model
from tools.threed.solids import add_block, add_face, add_frustum, ngon
from tools.threed.textures import yard

from .lorry import pickup

DIMS = (2, 2)
PLOT = plot_of(DIMS)
FR = PLOT[0]

LAWN = (116, 128, 58)
RED, CREAM = (190, 6, 12), (250, 244, 244)
CLOTH, PALE = (190, 10, 10), (244, 200, 200)
CRIMSON = (176, 16, 26)
NAVY, GOLD = (46, 60, 130), (230, 160, 30)
CYAN, TEAL = (0, 246, 255), (0, 200, 212)
FENCE = (20, 74, 46)
GLASS = (54, 40, 40)

TOP = (-0.25, -0.22)        # the middle of the big top
EAVE = 0.46
ROOF = ((0.88, EAVE), (0.7, 0.62), (0.5, 0.74), (0.28, 0.83), (0.0, 0.88))


# --- Tents --------------------------------------------------------------------

def gores(s, p, a, b, pairs, twist=0.0):
    """Stripes that run up to the middle of a tent, bent round it
    by `twist`; every second one ends
    where they would get too narrow to see."""
    a, b = np.array(a, float), np.array(b, float)

    def shader(wx, wy, sx, sy):
        x, y = FR.local(wx, wy)
        r = np.maximum(np.hypot(x - s, y - p), 1e-6)
        n = pairs / 2 ** np.ceil(np.maximum(np.log2(0.52 / r), 0))
        t = (np.arctan2(y - p, x - s) / math.tau + twist * r * r) * n
        return np.where((t % 1.0 < 0.5)[:, None], a, b), np.ones(len(wx), bool)
    return shader


def skin(model, s, p, rings, colour, shader=None, n=40):
    """Cloth over circles `(radius, z)` round `(s, p)`."""
    for (r0, z0), (r1, z1) in zip(rings, rings[1:]):
        add_frustum(model, FR, s, p, r0, r1, z0, z1, colour, n=n,
                    side_shader=shader)


def flag(model, s, p, top, colour):
    """A pennant on a pole that ends at `top`."""
    limb(model, FR, [(s, p, top - 0.26), (s, p, top)], 0.014, (70, 10, 14))
    ends = [FR.world(s, p, top), FR.world(s, p, top - 0.08),
            FR.world(s - 0.06, p + 0.06, top - 0.04)]
    for face in (ends, ends[::-1]):
        add_face(model, face, colour)


def big_top(model):
    s, p = TOP
    n = 64
    ring = ngon(s, p, 0.86, n)
    for k, (a, b) in enumerate(zip(ring, ring[1:] + ring[:1])):
        add_face(model, [FR.world(*a, 0.0), FR.world(*b, 0.0),
                         FR.world(*b, EAVE), FR.world(*a, EAVE)],
                 CLOTH if k % 2 else PALE, outward=FR.world(s, p, 0.2))
    skin(model, s, p, ROOF, RED, gores(s, p, RED, CREAM, 96, twist=0.16))
    # Scallops hang from the eave.
    ring = ngon(s, p, 0.885, n)
    for k, (a, b) in enumerate(zip(ring, ring[1:] + ring[:1])):
        def at(t, z):
            return FR.world(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t,
                            EAVE - z)
        add_face(model, [at(0, 0), at(1, 0), at(0.8, 0.055), at(0.2, 0.055)],
                 NAVY if k % 2 else GOLD, outward=FR.world(s, p, 0.2))
    for ds, dp in ((0.31, 0), (-0.31, 0), (0, 0.31), (0, -0.31)):
        skin(model, s + ds, p + dp,
             ((0.25, 0.7), (0.17, 0.82), (0.1, 0.9), (0.055, 0.99),
              (0.025, 1.1), (0.008, 1.22)), CRIMSON, n=20)
        flag(model, s + ds, p + dp, 1.38,
             (250, 240, 30) if ds + dp > 0 else (255, 20, 24))


def round_tent(model, s, p):
    red = (240, 14, 16)
    skin(model, s, p, ((0.14, 0.0), (0.14, 0.21)), shade(red, 0.8), n=18)
    skin(model, s, p, ((0.16, 0.2), (0.08, 0.3), (0.012, 0.38)), red,
         gores(s, p, red, shade(red, 0.82), 20), n=18)


# --- Vehicles -----------------------------------------------------------------

def wagon(model, s, p, roof, *, a=90):
    """A show wagon: paintings under its awnings, spoked wheels."""
    f = along(FR, s, p, a)
    l, w, lo, hi = 0.21, 0.09, 0.065, 0.24
    blue, wall = (90, 200, 236), (250, 246, 244)
    add_block(model, f, -l, l, -w, w, lo, hi, wall)
    for side, wide in (("p", w), ("back p", w)):
        on_wall(model, f, side, -wide if side == "p" else wide,
                (-0.14, 0.0, 0.14), 0.1, lo + 0.035, hi - 0.03, (112, 70, 66))
        on_wall(model, f, side, -wide if side == "p" else wide,
                (-0.14, 0.0, 0.14), 0.1, hi - 0.06, hi - 0.03, (240, 40, 60),
                0.014)
    for side, wall_at in (("s", l), ("back s", -l)):
        on_wall(model, f, side, wall_at, [0.0], 0.09, lo + 0.04, hi - 0.04,
                (112, 70, 66))
    for x in (-l, l):
        for q in (-w, w):
            limb(model, f, [(x, q, lo), (x, q, hi)], 0.014, blue)
    for z in (lo, hi):
        for q in (-w, w):
            limb(model, f, [(-l, q, z), (l, q, z)], 0.014, blue)
    ring_solid(model, f, rect(-l - 0.02, l + 0.02, -w - 0.02, w + 0.02), hi,
               rect(-l - 0.02, l + 0.02, -0.02, 0.02), hi + 0.045, roof)
    for x in (-0.15, 0.15):
        for q in (-w - 0.004, w + 0.004):
            ring = [(x + 0.045 * math.cos(t), q, 0.045 + 0.045 * math.sin(t))
                    for t in (math.pi * k / 4 for k in range(9))]
            limb(model, f, ring, 0.014, (255, 214, 30))
            limb(model, f, [ring[0], ring[4]], 0.01, (255, 214, 30))
            limb(model, f, [ring[2], ring[6]], 0.01, (255, 214, 30))


def bus(model, s, p, length, wide, body, roof, *, a, panes, z=0.24, trim=None):
    """A long box on wheels with a rounded roof and a row of windows."""
    f = along(FR, s, p, a)
    l, w = length / 2, wide / 2
    add_block(model, f, -l, l, -w, w, 0.03, z - 0.03, body)
    ring_solid(model, f, rect(-l - 0.01, l + 0.01, -w - 0.01, w + 0.01),
               z - 0.03, rect(-l + 0.02, l - 0.02, -w + 0.03, w - 0.03), z, roof)
    n = round(length / 0.09)
    at = [-l + (k + 0.5) * length / n for k in range(n)]
    for side, wall in (("p", -w), ("back p", w)):
        if trim:
            on_wall(model, f, side, wall, [0.0], length - 0.02, 0.1, z - 0.035,
                    trim, 0.003)
        on_wall(model, f, side, wall, at, 0.06, 0.11, z - 0.05, panes)
    for side, wall in (("s", l), ("back s", -l)):
        on_wall(model, f, side, wall, [0.0], wide - 0.04, 0.11, z - 0.05, panes)
    wheels(model, f, (-l + 0.08, l - 0.08), w, 0.03)
    return f


def van(model, s, p, a):
    """A white van with a show wagon's box."""
    f = along(FR, s, p, a)
    w = 0.09
    add_block(model, f, -0.3, 0.07, -w, w, 0.06, 0.24, (214, 226, 240))
    for side, wall in (("p", -w), ("back p", w)):
        on_wall(model, f, side, wall, (-0.24, -0.12, 0.0), 0.09, 0.1, 0.2,
                (110, 176, 230))
    ring_solid(model, f, rect(-0.32, 0.08, -w - 0.01, w + 0.01), 0.24,
               rect(-0.3, 0.06, -0.03, 0.03), 0.275, (226, 66, 76))
    white = (255, 255, 255)
    loft(model, f, ((0.04, 0.18, 0, 0.12, w * 1.2), (0.13, 0.17, 0, 0.12, w * 1.2),
                    (0.15, 0.13, 0, 0.09, w * 1.1)), white, n=4)
    add_block(model, f, 0.07, 0.29, -w, w, 0.04, 0.12, white)
    ring_solid(model, f, rect(0.07, 0.24, -w, w), 0.12,
               rect(0.07, 0.16, -w + 0.012, w - 0.012), 0.22, white,
               side_color=(60, 66, 70))
    wheels(model, f, (-0.22, 0.2), w, 0.035)


# --- Animals ------------------------------------------------------------------

def torso(model, f, rings, colour, n=10):
    """A skin over upright ovals `(s, z, half p, half z)`, one behind
    another."""
    def oval(s, z, rp, rz):
        return [f.world(s, rp * math.cos(a), z + rz * math.sin(a))
                for a in (math.tau * k / n for k in range(n))]
    for u, v in zip(rings, rings[1:]):
        a, b = oval(*u), oval(*v)
        inside = f.world((u[0] + v[0]) / 2, 0, (u[1] + v[1]) / 2)
        for k in range(n):
            m = (k + 1) % n
            add_face(model, [a[k], a[m], b[m], b[k]], colour, outward=inside)


def elephant(model, s, p, a):
    f = along(FR, s, p, a)
    grey, dark = (134, 142, 184), (96, 102, 136)
    for x in (-0.1, 0.08):
        for q in (-0.04, 0.04):
            limb(model, f, [(x, q, 0.0), (x, q, 0.17)], 0.046,
                 grey if q > 0 else dark)
    # Rump, back and shoulders, then the head held high.
    torso(model, f, ((-0.17, 0.2, 0.01, 0.02), (-0.15, 0.2, 0.055, 0.075),
                     (-0.08, 0.2, 0.08, 0.1), (0.02, 0.2, 0.085, 0.095),
                     (0.1, 0.21, 0.07, 0.09), (0.14, 0.25, 0.04, 0.055)), grey)
    torso(model, f, ((0.1, 0.27, 0.02, 0.03), (0.14, 0.28, 0.046, 0.056),
                     (0.19, 0.27, 0.042, 0.052), (0.225, 0.24, 0.022, 0.028)),
          shade(grey, 1.1))
    limb(model, f, [(0.215, 0, 0.25), (0.25, 0, 0.18), (0.25, 0, 0.09)], 0.026,
         grey)
    limb(model, f, [(0.25, 0, 0.09), (0.275, 0, 0.03)], 0.018, grey)
    limb(model, f, [(-0.17, 0, 0.21), (-0.19, 0, 0.1)], 0.01, dark)
    for q in (-1, 1):
        ear = [f.world(0.15, q * 0.045, 0.32), f.world(0.09, q * 0.09, 0.31),
               f.world(0.06, q * 0.1, 0.24), f.world(0.09, q * 0.09, 0.17),
               f.world(0.14, q * 0.045, 0.22)]
        for face in (ear, ear[::-1]):
            add_face(model, face, dark)
        limb(model, f, [(0.2, q * 0.026, 0.21), (0.25, q * 0.034, 0.16),
                        (0.3, q * 0.034, 0.17)], 0.012, (250, 248, 236))


def camel(model, s, p, a):
    f = along(FR, s, p, a)
    tan = (244, 148, 40)
    for x in (-0.08, 0.07):
        for q in (-0.025, 0.025):
            limb(model, f, [(x, q, 0.0), (x, q, 0.15)], 0.02, tan)
    loft(model, f, ((0.13, 0, 0, 0.09, 0.03), (0.17, 0, 0, 0.12, 0.045),
                    (0.2, 0, 0, 0.1, 0.035), (0.25, 0, 0, 0.02, 0.012)), tan)
    limb(model, f, [(0.1, 0, 0.17), (0.17, 0, 0.16), (0.2, 0, 0.23)], 0.028, tan)
    limb(model, f, [(0.19, 0, 0.23), (0.25, 0, 0.215)], 0.026, tan)


# --- The ground ---------------------------------------------------------------

def gate(model):
    """Two turquoise panels, a board across them and pink steps."""
    s = 0.83
    for p in (-0.46, -0.16):
        add_block(model, FR, s - 0.012, s + 0.012, p - 0.08, p + 0.08, 0.0, 0.25,
                  CYAN)
        on_wall(model, FR, "s", s + 0.012, [p], 0.07, 0.05, 0.17, (240, 230, 90))
        on_wall(model, FR, "s", s + 0.012, [p], 0.05, 0.06, 0.16, TEAL, 0.012)
        on_wall(model, FR, "s", s + 0.012, [p], 0.16, 0.0, 0.03, (200, 10, 110))
    add_block(model, FR, s - 0.01, s + 0.01, -0.4, -0.2, 0.2, 0.25, CYAN)
    add_block(model, FR, s - 0.03, s + 0.12, -0.38, -0.24, 0.0, 0.03,
              (250, 10, 160))
    add_block(model, FR, s - 0.03, s + 0.04, -0.38, -0.24, 0.03, 0.09,
              (170, 70, 40), side_color=(214, 20, 120))


def circus():
    model = Model()
    ground(model, PLOT, yard(FR, LAWN, blotch=0.34, grain=0.34))
    big_top(model)
    round_tent(model, 0.7, -0.24)
    round_tent(model, -0.29, 0.68)
    gate(model)

    wagon(model, 0.88, -0.85, (176, 62, 122))
    wagon(model, -1.12, 0.36, (150, 44, 14))
    wagon(model, -1.12, 0.88, (150, 44, 14))
    f = bus(model, 0.8, 0.3, 0.56, 0.18, (0, 176, 190), (0, 160, 240), a=90,
            panes=(250, 60, 20), trim=(250, 230, 50))
    add_block(model, f, -0.2, 0.2, -0.04, 0.04, 0.24, 0.265, (0, 120, 180))
    bus(model, 0.2, -1.1, 0.42, 0.18, CYAN, CYAN, a=0, panes=GLASS)
    van(model, 0.36, 0.75, 90)
    pickup(model, along(FR, 0.83, 0.98), CYAN, TEAL)
    # Boards along the back and the sweets stall in the corner.
    for s0, s1, z in ((-0.3, 0.3, 0.12), (0.3, 1.0, 0.09)):
        add_block(model, FR, s0, s1, -1.23, -1.21, 0.0, z, (206, 190, 206))
    add_block(model, FR, 1.04, 1.22, -1.2, -1.06, 0.0, 0.13, (250, 224, 226))
    sashes(model, FR, "s", 1.22, [-1.13], 0.12, 0.03, 0.08, glass=(150, 50, 50))
    sashes(model, FR, "p", -1.06, [1.13], 0.14, 0.03, 0.08, glass=(150, 50, 50))
    pile(model, FR, 1.09, -0.82, 0.1, 0.06, (255, 250, 20))

    elephant(model, -0.36, 0.9, -45)
    elephant(model, -0.86, 1.0, -45)
    camel(model, -0.72, 0.56, 60)

    def at(s, p):
        return FR.world(s, p, 0)[:2]
    e = 1.215
    fence(model, [(at(e, -0.02), at(e, e)), (at(e, e), at(-e, e)),
                  (at(0.0, e), at(-0.1, 0.45))], FENCE, h=0.12,
          post_every=0.045)
    for s, p in ((e, -0.02), (e, e), (0.0, e), (-e, e)):
        limb(model, FR, [(s, p, 0.0), (s, p, 0.15)], 0.04, FENCE)
    return model
