"""What stands in the measured city buildings (`city.py`) and is not made
of boxes: cranes, statues, balloons, people, corn.

A spec lists them by hand under `things`, each a `kind` and its measures
in sides of pak128's tile: `at` is `(s, p)`, `z` the foot.
"""
from __future__ import annotations

import math

import numpy as np

from .building_kit import add_beam
from .hex_synth import hash_noise01
from .plot import pipe
from .props import (
    along, forklift, lying_tank, person, ring_solid, shade, steel_tank, truck)
from .render import METAL, SUN_DIR
from .shaders import plaster, speckle_shader
from .sculpture import both, sculpt
from .snow import sweep
from .solids import (
    Frame, add_block, add_face, add_frustum, add_solid, add_spheroid)
from .textures import stripes

IRON = (74, 74, 72)


def crane(model, fr: Frame, at, z, *, h, jib, back, turn, colour,
          hook=0.0, w=0.08):
    """A tower crane: a lattice mast to `h`, over it the cab, and a jib that
    points `turn` degrees from the front, a counterweight at its `back`.
    `hook` is how far the ropes hang from its tip."""
    f = along(fr, *at, turn)
    r, dark = w / 2, shade(colour, 0.55)

    def lattice(a, b, step, across):
        """Four beams from `a` to `b`, each a corner, and their braces."""
        n = max(2, round(abs(b - a) / step))
        for i, (u, v) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
            x, y = ((-1, -1), (1, -1), (1, 1), (-1, 1))[(i + 1) % 4]
            add_beam(model, across(a, u, v), across(b, u, v), 0.016, colour)
            for k in range(n):
                q0, q1 = (a + (b - a) * (k + j) / n for j in (0, 1))
                if (k + i) % 2:
                    q0, q1 = q1, q0
                add_beam(model, across(q0, u, v), across(q1, x, y), 0.012,
                         dark)
    lattice(z, h, 0.9 * w, lambda q, u, v: f.world(u * r, v * r, q))
    half = 0.34 * w
    low = h + 0.35 * w
    lattice(-back, jib, 0.8 * w, lambda q, u, v: f.world(
        q, u * half, low + (v + 1) * half))
    add_block(model, f, -0.7 * r, 1.3 * r, -2.4 * r, -0.4 * r, h - 0.6 * w,
              h + 0.5 * w, (222, 224, 226))
    # The head of the mast, and the stays from there to both ends.
    add_beam(model, f.world(0, 0, h), f.world(0, 0, h + 3 * w), 0.03, colour)
    for q in (-0.9 * back, 0.9 * jib):
        add_beam(model, f.world(0, 0, h + 3 * w),
                 f.world(q, 0, low + 2 * half), 0.012, colour)
    add_block(model, f, -back, -0.65 * back, -half, half, low - 0.5 * w,
              low + 1.5 * half, IRON)
    if hook:
        q = jib - 0.05
        add_block(model, f, q - 0.04, q + 0.04, -half, half, low - 0.03, low,
                  IRON)
        for k in (-0.025, 0.025):
            add_beam(model, f.world(q + k, 0, low - 0.03),
                     f.world(q + k, 0, low - hook), 0.009, IRON)
        add_block(model, f, q - 0.03, q + 0.03, -0.02, 0.02, low - hook - 0.04,
                  low - hook, IRON)


def carved(colour, depth=0.22):
    """Stone cut by hand: light and dark in patches of a few pixels."""
    colour = np.array(colour, float)

    def shader(wx, wy, sx, sy):
        x, y = sx.astype(np.uint32), sy.astype(np.uint32)
        k = 1 + depth * (0.65 * hash_noise01(x // 2, y // 2)
                         + 0.6 * hash_noise01(x // 3 + 7, y // 4) - 0.62)
        return colour * k[:, None], np.ones(len(x), bool)
    return shader


def boulder(model, fr: Frame, at, z, *, size, h, colour, top, turn=0.0):
    """A block of rough stone, `size` deep and long."""
    f = along(fr, *at, turn)
    a, b = (v / 2 for v in size)

    def ring(k, c):
        # The corners are cut, no two alike.
        return [(k * s * (a - i * c * a), k * p * (b - j * c * b))
                for s, p, i, j in (
                    (1, -1, 0, 1), (1, 1, 0, 0.6), (1, 1, 1, 0),
                    (-1, 1, 0.7, 0), (-1, 1, 0, 0.8), (-1, -1, 0, 0.5),
                    (-1, -1, 0.9, 0), (1, -1, 0.6, 0))]
    rings = (0.0, 0.94, 0.14), (0.3, 1.0, 0.16), (0.8, 0.97, 0.2), \
        (1.0, 0.8, 0.3)
    for (z0, *r0), (z1, *r1) in zip(rings, rings[1:]):
        c = top if z1 == 1 else colour
        ring_solid(model, f, ring(*r0), z + h * z0, ring(*r1), z + h * z1, c,
                   side_shader=carved(c), top_shader=carved(top, 0.1))


# The statues: `(paint, chains)` of `sculpture.sculpt`, in shares of their
# height.  A paint is a share of the colour of the stone, or "skin", "hair" or
# "gold".
STATUES = {
    # A god in a high crown, a cloak behind him, a sheaf on his shoulder.
    "standing": [
        (1.0, [*both([(0.03, 0.035, 0.02, 0.024), (0.0, 0.035, 0.05, 0.025),
                      (0.0, 0.035, 0.28, 0.03), (0.0, 0.03, 0.5, 0.042)],
                     [(0.0, 0.0, 0.79, 0.03), (0.0, 0.07, 0.765, 0.03)]),
               [(0.0, 0.0, 0.5, 0.055), (0.0, 0.0, 0.58, 0.045),
                (0.01, 0.0, 0.7, 0.062)],
               [(0.0, 0.0, 0.8, 0.026), (0.02, 0.0, 0.86, 0.035),
                (0.0, 0.0, 0.92, 0.032), (-0.01, 0.0, 0.985, 0.01)],
               [(0.0, -0.08, 0.75, 0.027), (0.0, -0.1, 0.61, 0.023),
                (0.07, -0.05, 0.54, 0.02)],
               [(0.0, 0.08, 0.75, 0.027), (0.03, 0.105, 0.65, 0.023),
                (0.07, 0.085, 0.76, 0.02)],
               [(0.03, 0.085, 0.7, 0.02), (0.02, 0.09, 0.84, 0.027),
                (0.02, 0.09, 0.93, 0.02)]]),
        (0.85, both([(-0.03, 0.07, 0.72, 0.027), (-0.03, 0.08, 0.5, 0.028),
                     (-0.03, 0.085, 0.24, 0.024)],
                    [(0.0, 0.037, 0.88, 0.018), (0.0, 0.045, 0.8, 0.021)])),
        (0.6, [[(0.045, -0.05, 0.53, 0.016), (0.062, 0.0, 0.5, 0.016),
                (0.045, 0.05, 0.53, 0.016)],
               [(0.05, 0.0, 0.5, 0.018), (0.035, 0.0, 0.22, 0.015)],
               [(0.055, -0.03, 0.66, 0.012), (0.065, 0.0, 0.63, 0.012),
                (0.055, 0.03, 0.66, 0.012)]])],
    # A woman whose robe winds about her, her torch held high.
    "torch": [
        (1.0, [[(0.0, 0.0, 0.0, 0.13), (0.0, 0.0, 0.25, 0.1),
                (0.0, 0.02, 0.48, 0.095), (0.0, 0.0, 0.6, 0.075),
                (0.0, 0.0, 0.7, 0.09)],
               [(0.0, -0.09, 0.73, 0.045), (0.0, 0.0, 0.77, 0.045),
                (0.0, 0.09, 0.73, 0.045)],
               [(0.0, 0.0, 0.78, 0.035), (0.02, 0.0, 0.87, 0.055)],
               [(-0.02, 0.0, 0.92, 0.045)],
               [(0.0, 0.1, 0.73, 0.04), (0.03, 0.14, 0.6, 0.035),
                (0.09, 0.05, 0.62, 0.03)],
               [(0.0, -0.1, 0.74, 0.04), (0.0, -0.18, 0.72, 0.035),
                (0.0, -0.16, 0.9, 0.028)]]),
        (0.82, [[(0.09, -0.06, 0.04, 0.03), (0.09, 0.05, 0.3, 0.025),
                 (0.04, 0.09, 0.48, 0.025)],
                [(0.02, -0.09, 0.2, 0.03), (0.08, -0.03, 0.45, 0.025),
                 (0.06, 0.06, 0.58, 0.025)]]),
        ("gold", [[(0.0, -0.16, 0.95, 0.035), (0.0, -0.16, 1.02, 0.055)]])],
    "sitting": [
        (1.0, [[(0.05, 0.0, 0.1, 0.13), (0.0, 0.0, 0.3, 0.14)],
               *both([(0.04, 0.12, 0.08, 0.1), (0.2, 0.1, 0.12, 0.08)],
                     [(0.0, 0.13, 0.6, 0.07), (0.05, 0.2, 0.42, 0.055),
                      (0.18, 0.1, 0.3, 0.05)]),
               [(0.0, 0.0, 0.35, 0.11), (0.0, 0.0, 0.58, 0.12)]]),
        ("skin", [[(0.0, 0.0, 0.65, 0.05), (0.03, 0.0, 0.82, 0.095)]]),
        ("hair", [[(-0.04, 0.0, 0.88, 0.1), (-0.06, 0.05, 0.72, 0.06)]])],
    # Shoulders in a cloak, a beard and wild hair.
    "bust": [
        (1.0, [[(0.0, 0.0, 0.05, 0.13), (0.02, 0.0, 0.26, 0.17)],
               *both([(0.0, 0.14, 0.06, 0.08), (0.02, 0.27, 0.27, 0.1)],
                     [(0.0, 0.22, 0.33, 0.09), (0.0, 0.0, 0.43, 0.1)]),
               [(0.0, 0.0, 0.42, 0.1), (0.05, 0.0, 0.62, 0.13),
                (0.06, 0.0, 0.76, 0.14)],
               [(0.19, 0.0, 0.73, 0.022), (0.22, 0.0, 0.66, 0.03)],
               [(0.1, -0.25, 0.4, 0.05), (0.18, -0.05, 0.28, 0.06),
                (0.17, 0.12, 0.12, 0.05)],
               [(0.12, 0.24, 0.4, 0.05), (0.18, 0.12, 0.2, 0.05)]]),
        ("hair", [[(0.15, -0.09, 0.79, 0.022), (0.17, -0.03, 0.78, 0.02)],
                  [(0.15, 0.09, 0.79, 0.022), (0.17, 0.03, 0.78, 0.02)],
                  [(0.16, -0.05, 0.58, 0.04), (0.16, 0.05, 0.58, 0.04),
                   (0.14, 0.0, 0.51, 0.045)],
                  *both([(0.1, 0.04, 0.89, 0.06), (0.05, 0.14, 0.85, 0.06),
                         (0.02, 0.17, 0.74, 0.06), (0.0, 0.14, 0.62, 0.06)],
                        [(-0.04, 0.05, 0.92, 0.09), (-0.05, 0.1, 0.7, 0.1)])]
         )],
    "rider": [
        (1.0, [[(-0.25, 0.0, 0.47, 0.11), (0.0, 0.0, 0.45, 0.1),
                (0.22, 0.0, 0.48, 0.11)],
               [(0.26, 0.0, 0.52, 0.08), (0.4, 0.0, 0.74, 0.05),
                (0.54, 0.0, 0.64, 0.035)],
               [(-0.32, 0.0, 0.52, 0.035), (-0.42, 0.0, 0.28, 0.025)],
               *([(0.8 * s, p, 0.42, 0.06), (s, p, 0.2 + up, 0.035),
                  (0.95 * s, p, up + 0.02, 0.025)] for s, p, up in (
                   (0.3, -0.07, 0.16), (0.25, 0.07, 0.0), (-0.24, -0.07, 0.0),
                   (-0.28, 0.07, 0.05)))]),
        (1.25, [[(-0.02, 0.0, 0.55, 0.08), (-0.02, 0.0, 0.8, 0.09)],
                [(-0.02, 0.0, 0.9, 0.06), (-0.02, 0.0, 0.97, 0.055)],
                *both([(0.0, 0.1, 0.56, 0.055), (0.1, 0.13, 0.4, 0.04),
                       (0.05, 0.13, 0.24, 0.035)]),
                [(0.0, -0.11, 0.8, 0.045), (0.14, -0.18, 0.68, 0.035)],
                [(0.0, 0.11, 0.8, 0.045), (0.2, 0.06, 0.62, 0.035)]]),
        (0.8, [[(0.05, -0.2, 0.42, 0.024), (0.34, -0.2, 1.5, 0.024)]])],
    # A table that the wind has worn away at the foot.
    "stone": [
        (0.9, [[(0.0, -0.05, 0.05, 0.13), (0.0, 0.06, 0.08, 0.13)],
               [(0.0, 0.0, 0.1, 0.12), (-0.02, 0.0, 0.34, 0.1),
                (0.0, 0.04, 0.45, 0.16), (0.0, 0.0, 0.6, 0.14)],
               *([(at, -0.36 - at / 3, 0.72, 0.045),
                  (at, -0.1, 0.77, 0.07), (at, 0.36 - at / 3, 0.7, 0.045)]
                 for at in (-0.16, -0.08, 0.0, 0.08, 0.16))]),
        (0.6, [[(0.13, -0.1, 0.34, 0.03), (0.13, 0.12, 0.4, 0.03)],
               [(0.17, -0.25, 0.66, 0.04), (0.2, 0.0, 0.66, 0.04),
                (0.16, 0.2, 0.64, 0.04)],
               [(0.0, -0.06, 0.835, 0.015), (0.16, 0.02, 0.835, 0.015)]])]}


def statue(model, fr: Frame, at, z, *, h, colour, pose="standing", turn=0.0,
           hair=None, skin=(228, 190, 160)):
    """One of the `STATUES`, `h` high, looking `turn` degrees from the front.
    Snow lies on the stone table only."""
    start = len(model.quads)
    paint = {"hair": hair or shade(colour, 0.8), "skin": skin,
             "gold": (236, 200, 90)}
    sculpt(model, along(fr, *at, turn), z, [
        (paint.get(c) or shade(colour, 1.2 * c),
         [[tuple(h * v for v in ball) for ball in chain] for chain in chains])
        for c, chains in STATUES[pose]], soft=0.04 * h, grain=0.3,
        cell=min(0.013, 0.045 * h), reach=min(0.04, 0.08 * h))
    if pose != "stone":
        sweep(model, start)


def bench(model, fr: Frame, at, z, *, size, colour, turn=0.0):
    """A seat `size` long with a back, looking `turn` degrees from the
    front."""
    f = along(fr, *at, turn)
    b = size / 2
    for p in (-0.8 * b, 0.8 * b):
        add_block(model, f, -0.03, 0.03, p - 0.01, p + 0.01, z, z + 0.04,
                  shade(colour, 0.6))
    add_block(model, f, -0.045, 0.045, -b, b, z + 0.04, z + 0.055, colour)
    add_block(model, f, -0.06, -0.035, -b, b, z + 0.04, z + 0.12, colour)


def bridge(model, fr: Frame, at, z, *, size, rise, colour, post, turn=0.0):
    """A humped footbridge, `size` long and wide, with a post at each end
    and in the middle of its rails."""
    f = along(fr, *at, turn)
    a, b, n = size[0] / 2, size[1] / 2, 10
    line = [(-a + 2 * a * k / n, z + 0.02 + rise * math.sin(math.pi * k / n))
            for k in range(n + 1)]
    for (s0, z0), (s1, z1) in zip(line, line[1:]):
        add_solid(model, [f.world(s, p, up - 0.03) for s, p, up in (
            (s0, -b, z0), (s1, -b, z1), (s1, b, z1), (s0, b, z0))],
            [f.world(s, p, up) for s, p, up in (
                (s0, -b, z0), (s1, -b, z1), (s1, b, z1), (s0, b, z0))],
            shade(colour, 1.0 if (s0 + a) // (4 * a / n) % 2 else 0.85))
        for p in (-b, b):
            for up in (0.06, 0.11):
                add_beam(model, f.world(s0, p, z0 + up),
                         f.world(s1, p, z1 + up), 0.014, shade(colour, 1.25))
    for s, up in (line[0], line[n // 2], line[-1]):
        for p in (-b, b):
            add_frustum(model, f, s, p, 0.026, 0.026, z, up + 0.16, post, n=6)


def balloon(model, fr: Frame, at, z, *, h, r, colours):
    """A hot-air balloon with gores of two colours over its basket."""
    f = along(fr, *at)
    n, rings = 24, 12
    # The outline of the envelope from its mouth up, `(out, up)`.
    line = []
    for k in range(rings + 1):
        t = k / rings
        a = math.pi * t
        wide = math.sin(a) ** 0.85 * (1 - 0.22 * math.cos(a)) \
            if 0 < k < rings else 0.0
        line.append((max(r * wide * 0.98, 0.18 * r * (k < 2)),
                     z + h * (0.17 + 0.83 * (0.5 - 0.5 * math.cos(a))
                              ** 0.9)))
    middle = f.world(0, 0, z + 0.6 * h)
    for (r0, z0), (r1, z1) in zip(line, line[1:]):
        for i in range(n):
            a, b = (2 * math.pi * (i + j) / n for j in (0, 1))
            add_face(model, [f.world(q * math.cos(t), q * math.sin(t), up)
                             for q, t, up in ((r0, a, z0), (r0, b, z0),
                                              (r1, b, z1), (r1, a, z1))],
                     colours[i % 2], outward=middle)
    w = 0.13 * r
    add_block(model, f, -w, w, -w, w, z, z + 0.09 * h, (142, 92, 58),
              side_shader=plaster((142, 92, 58)))
    for u in (-w, w):
        for v in (-w, w):
            add_beam(model, f.world(u, v, z + 0.08 * h),
                     f.world(1.2 * u, 1.2 * v, z + 0.18 * h), 0.008, IRON)


def awning(model, fr: Frame, at, z, *, size, rise, colours, turn=0.0):
    """A striped cloth, `size` deep and long, `rise` higher behind."""
    f = along(fr, *at, turn)
    s, p = (v / 2 for v in size)
    ring = [f.world(s, -p, z), f.world(s, p, z), f.world(-s, p, z + rise),
            f.world(-s, -p, z + rise)]
    paint = stripes(f, *colours, pitch=2 * p / 9, along="p")
    for k in (-1, 1):
        # Seen from above, and from below.
        add_face(model, ring, colours[0], outward=(
            ring[0][0], ring[0][1], ring[0][2] - 9 * k), shader=paint)


def crowd(model, fr: Frame, at, z, *, size, n):
    """`n` people in an area of `size`."""
    for k in range(n):
        a, b = (k * 0.618) % 1 - 0.5, (k * 0.382 + 0.17 * (k % 3)) % 1 - 0.5
        person(model, fr, at[0] + a * size[0], at[1] + b * size[1], k=k, z=z)


def flue(model, fr: Frame, at, z, *, h, r=0.03, colour=(226, 226, 228),
         taper=0.8, cowl=True):
    """A steel chimney, sooty at its mouth, a cowl over it."""
    k = z + h * (0.86 if cowl else 0.95)
    add_frustum(model, fr, *at, r, taper * r, z, k, colour, n=8)
    add_frustum(model, fr, *at, 0.7 * r, 0.7 * r, k, z + h, IRON, n=6)
    if cowl:
        add_frustum(model, fr, *at, r, 0.7 * r, z + 0.92 * h,
                    z + 0.96 * h, IRON, n=8)


def vent(model, fr: Frame, at, z, *, size=0.2, h=0.09, colour=(150, 150, 166),
         turn=0.0):
    """A ventilator on a roof: a box with cut corners, a grating on it."""
    f, b, grey = along(fr, *at, turn), size / 2, np.array(colour, float)
    c = 0.6 * b
    ring = [(b, -c), (b, c), (c, b), (-c, b), (-b, c), (-b, -c), (-c, -b),
            (c, -b)]

    def grating(wx, wy, sx, sy):
        s, p = f.local(wx, wy)
        hole = (np.maximum(np.abs(s), np.abs(p)) < 0.72 * b) \
            & (np.floor(s / 0.031 + 99) % 2 == np.floor(p / 0.031 + 99) % 2)
        return np.where(hole[:, None], 26.0, grey), np.ones(len(s), bool)
    ring_solid(model, f, ring, z, [(0.88 * s, 0.88 * p) for s, p in ring],
               z + h, colour, top_shader=grating)


def silo(model, fr: Frame, at, z, *, h, r, colour, stain=None, roof=0.3,
         bands=2, ladder=True, cap=None):
    """An upright steel tank of rolled plates, `stain` the rust that runs
    down from its rim, `cap` the colour of its roof."""
    steel_tank(model, fr, *at, r, z + h, colour, z0=z, roof=roof,
               bands=bands, ladder=ladder, cap=cap,
               side=streaked(fr, at, colour, stain, z + h, h))


def streaked(fr: Frame, at, colour, stain, top, deep):
    """Plates round a tank, some lighter and some darker, and rust in runs
    from the `top`."""
    colour = np.array(colour, float)
    rust = np.array(stain or colour, float)
    seed = int(abs(at[0]) * 97 + abs(at[1]) * 389)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        turn = np.arctan2(p - at[1], s - at[0]) / (2 * math.pi) + 0.5
        plate, run = (np.floor(turn * k).astype(np.uint32) for k in (15, 46))
        flat = np.zeros(len(s), np.uint32)
        k = 0.82 + 0.075 * ((plate * 7 + seed) % 5)
        far = hash_noise01(run + seed, flat + 5)
        m = np.where((stain is not None) & (far > 0.7), np.clip(
            1 - (top - wz) / (deep * (far - 0.62) * 2.2), 0, 0.75), 0)
        return (colour * k[:, None]) * (1 - m[:, None]) \
            + rust * m[:, None], np.ones(len(s), bool)
    shader.wants_z = True
    return shader


def ribbed(fr: Frame, at, colour, n, width, line):
    """Plates in uneven light between `n` upright ribs, `width` across."""
    colour, line = np.array(colour, float), np.array(line, float)

    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        s, p = s - at[0], p - at[1]
        off = np.arctan2(p, s) * n / (2 * np.pi) % 1 - 0.5
        rib = (0.5 - np.abs(off)) * 2 * np.pi / n * np.hypot(s, p) < width / 2
        k = 0.8 + 0.4 * hash_noise01(sx.astype(np.uint32),
                                     sy.astype(np.uint32))
        return np.where(rib[:, None], line, colour * k[:, None]), \
            np.ones(len(s), bool)
    return shader


def turned(model, fr: Frame, at, z, *, profile, colours, steel=False, n=20,
           ribs=None):
    """Round, as from a lathe: the rings `(r, z)` of its `profile`, from the
    foot up, and between each two a colour.  A step straight out or in is
    the underside of a part, or the top of one, which has it already.
    `ribs` are `(number, width, colour)`, over all of it."""
    for (r0, z0), (r1, z1), c in zip(profile, profile[1:], colours):
        if z0 == z1:
            continue
        add_frustum(model, fr, *at, r0, r1, z + z0, z + z1, c, n=n,
                    material=METAL if steel else None,
                    side_shader=ribs and ribbed(fr, at, c, *ribs))


def water_tower(model, fr: Frame, at, z, *, h, r, colour, leg, foot, floor,
                deck, legs, rise, shaft, roof=None, pit=None):
    """A tank `r` wide between `floor` and `h` and its conical roof on four
    splayed `legs`, `leg` thick and `foot` from the middle, a `deck` of
    `(r or half a side, colour, square, railing)` under it.  `shaft`, `(r,
    colour)`, runs up its middle, `pit` `(r, z)` is a narrower tank below."""
    steel_tank(model, fr, *at, r, z + h, colour, z0=z + floor, roof=0.01,
               ladder=False,
               side=streaked(fr, at, colour, None, z + h, h - floor))
    turned(model, fr, at, z + h, steel=True,
           profile=[(1.12 * r, 0), (0.1 * r, rise), (0.1 * r, rise + 0.03)],
           colours=[roof or colour, shade(colour, 0.6)])
    add_frustum(model, fr, *at, shaft[0], shaft[0], z, z + floor, shaft[1],
                n=8)
    if pit:
        add_frustum(model, fr, *at, *(pit[0],) * 2, z + pit[1], z + floor,
                    shade(colour, 0.8), n=16)
    wide, floor_colour, square, railing = deck
    low = z + floor - 0.045
    if square:
        s, p = at
        add_block(model, fr, s - wide, s + wide, p - wide, p + wide, low,
                  z + floor, floor_colour)
    else:
        add_frustum(model, fr, *at, wide, wide, low, z + floor, floor_colour,
                    n=20)
    if railing:
        n, up = 20, z + floor
        ring = [(at[0] + wide * math.cos(q), at[1] + wide * math.sin(q))
                for q in (2 * math.pi * k / n for k in range(n))]
        for a, b in zip(ring, ring[1:] + ring[:1]):
            for k in (0.09, 0.18):
                add_beam(model, fr.world(*a, up + k), fr.world(*b, up + k),
                         0.012, IRON)
            add_beam(model, fr.world(*a, up), fr.world(*a, up + 0.18), 0.012,
                     IRON)

    def corner(k, up):
        """Of the `k`th leg, `up` of its height."""
        q = foot + (0.52 * wide - foot) * up if not square \
            else foot + (0.9 * wide - foot) * up
        s, p = ((1, 1), (1, -1), (-1, -1), (-1, 1))[k % 4]
        return fr.world(at[0] + s * q, at[1] + p * q, z + (low - z) * up)
    for k in range(4):
        add_beam(model, corner(k, 0), corner(k, 1), leg, legs)
        for a, b in ((0.05, 0.5), (0.5, 0.96)):
            for one, two in ((a, b), (b, a)):
                add_beam(model, corner(k, one), corner(k + 1, two), 0.35 * leg,
                         legs)
        add_beam(model, corner(k, 0.5), corner(k + 1, 0.5), 0.5 * leg, legs)


def basin(model, fr: Frame, at, z, *, h, r, colour, water):
    """A round settling basin, open, a smaller one in its middle."""
    add_frustum(model, fr, *at, r, r, z, z + h, colour, n=20,
                material=METAL, top_shader=plaster(colour))
    for q, up, c in ((0.74, 0.002, shade(water, 0.45)), (0.7, 0.003, water),
                     (0.32, 0.004, shade(water, 0.3)),
                     (0.24, 0.02, shade(colour, 0.6))):
        add_frustum(model, fr, *at, q * r, q * r, z + h, z + h + up, c, n=20)
    n = 20
    for k in range(n):
        a, b = ((at[0] + 0.96 * r * math.cos(t), at[1] + 0.96 * r
                 * math.sin(t)) for t in (2 * math.pi * k / n,
                                          2 * math.pi * (k + 1) / n))
        add_beam(model, fr.world(*a, z + h), fr.world(*a, z + h + 0.04),
                 0.012, IRON)
        add_beam(model, fr.world(*a, z + h + 0.04),
                 fr.world(*b, z + h + 0.04), 0.012, colour)


def chimney(model, fr: Frame, at, z, *, h, r, colour, steps=3):
    """Of bricks, narrower in `steps`, black with soot at its mouth."""
    for k in range(steps):
        n = steps - 1 - k
        low, high = (h * (j / steps) ** 0.8 for j in (k, k + 1))
        q = r * (1 + 0.16 * n)
        add_frustum(model, fr, *at, q, 0.96 * q, z + low, z + high, colour,
                    n=10, side_shader=sooty(colour, z + h, 0.3 * h),
                    top_shader=speckle_shader(colour))
    add_frustum(model, fr, *at, 0.72 * r, 0.72 * r, z + h - 0.02,
                z + h + 0.004, (30, 28, 28), n=10)


def sooty(colour, top, deep):
    """Bricks blackened from the `top` down."""
    colour = np.array(colour, float)

    def shader(wx, wy, sx, sy, wz):
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32) // 2)
        soot = np.clip(1 - (top - wz) / deep, 0, 1) * (0.4 + 0.6 * n)
        return colour * ((0.88 + 0.2 * n) * (1 - 0.7 * soot))[:, None], \
            np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def piping(model, fr: Frame, at, z, *, points, w, colour):
    """A pipe from `at` through the `points`, `(s, p, z)` too."""
    pipe(model, fr, [(*at, z), *points], w, colour)


def lift_truck(model, fr: Frame, at, z, *, turn=0.0, colour=(236, 220, 40)):
    """A fork-lift truck."""
    forklift(model, fr, *at, turn, colour=colour)


def dish(model, fr: Frame, at, z, *, r=0.055, turn=45.0,
         colour=(232, 232, 230)):
    """A dish for satellites on its foot, looking up `turn` degrees from the
    front."""
    f = along(fr, *at, turn)
    lean, n = 0.6, 14
    add_beam(model, f.world(0, 0, z), f.world(0, 0, z + 1.3 * r), 0.012, IRON)

    def point(k, out, rad):
        a = 2 * math.pi * k / n
        up = rad * math.cos(a)
        return f.world(out * math.cos(lean) - up * math.sin(lean),
                       rad * math.sin(a),
                       z + 1.7 * r + up * math.cos(lean)
                       + out * math.sin(lean))
    rim, bowl, *behind = ([point(k, *q) for k in range(n)] for q in (
        (0.3 * r, r), (0.0, 0.3 * r), (0.24 * r, r), (-0.12 * r, 0.3 * r)))
    for k in range(n):
        j = (k + 1) % n
        for ring, back, c, out in ((rim, bowl, colour, -9),
                                   (*behind, shade(colour, 0.7), 9)):
            add_face(model, [ring[k], ring[j], back[j], back[k]], c,
                     outward=point(0, out, 0))
    # The middle of the bowl.
    for m in range(1, n - 2, 2):
        add_face(model, [bowl[0], *bowl[m:m + 3]], colour,
                 outward=point(0, -9, 0))
    add_beam(model, point(0, 0, 0), point(0, 0.8 * r, 0), 0.016, IRON)


def aerial(model, fr: Frame, at, z, *, h, turn=0.0, colour=(214, 214, 216)):
    """A lattice mast with the rods of an aerial on its top."""
    f, w = along(fr, *at, turn), 0.015
    for s, p in ((-w, -w), (w, -w), (w, w), (-w, w)):
        add_beam(model, f.world(s, p, z), f.world(s, p, z + h), 0.012, colour)
    n = round(h / 0.05)
    for k in range(1, n + 1):
        up = z + h * k / n
        for a, b in (((-w, -w), (w, -w)), ((w, -w), (w, w)),
                     ((w, w), (-w, w)), ((-w, w), (-w, -w))):
            add_beam(model, f.world(*a, up), f.world(*b, up), 0.01, colour)
    top, grey = z + h + 0.05, shade(colour, 0.7)
    add_beam(model, f.world(0, 0, z + h), f.world(0, 0, top + 0.02), 0.014,
             grey)
    add_beam(model, f.world(0, -0.11, top), f.world(0, 0.11, top), 0.016,
             grey)
    for p in (-0.11, -0.05, 0.05, 0.11):
        add_beam(model, f.world(0, p, top - 0.035),
                 f.world(0, p, top + 0.035), 0.014, grey)


def fence(model, fr: Frame, at, z, *, to, h, colour, pitch=0.045, rails=2,
          rail=None):
    """Palings from `at` to `to`, one sees through between them; the
    `rails` are of the colour `rail` where that is another."""
    o, d = np.array(at, float), np.subtract(to, at)
    n = max(1, round(math.hypot(*d) / pitch))
    w = min(0.15 * pitch, 0.01)
    for k in range(rails):
        up = z + h * (0.85 - 0.9 * k / rails)
        add_beam(model, fr.world(*at, up), fr.world(*to, up), 0.014,
                 rail or colour)
    for k in range(n + 1):
        s, p = o + d * k / n
        add_block(model, fr, s - w, s + w, p - w, p + w, z, z + h, colour)


def barrier(model, fr: Frame, at, z, *, length, lift=0.0, turn=0.0,
            colours=((236, 236, 236), (150, 20, 20))):
    """The striped pole of a gate from its stand to the left, its far end
    `lift` up."""
    f, n = along(fr, *at, turn), max(4, round(length / 0.045))
    add_block(model, f, -0.02, 0.02, -0.02, 0.02, z, z + 0.08, colours[1])
    a, b = (0.0, 0.07), (-length, 0.07 + lift)
    for k in range(n):
        p, q = ([u + (v - u) * j / n for u, v in zip(a, b)]
                for j in (k, k + 1))
        add_beam(model, f.world(0, p[0], z + p[1]),
                 f.world(0, q[0], z + q[1]), 0.024, colours[k % 2])


def lorry(model, fr: Frame, at, z, *, turn=0.0, cab=(20, 160, 20),
          load=(160, 10, 10), length=0.42):
    """A lorry with a box on it."""
    truck(model, fr, *at, a=turn, cab=cab, colour=load, length=length)


def posts(model, fr: Frame, at, z, *, size, n, h, colour):
    """`n` by `n` columns over an area of `size`, the starter bars of the
    next storey on them."""
    for i in range(n):
        for j in range(n):
            s, p = (c + (k / (n - 1) - 0.5) * v
                    for c, k, v in zip(at, (i, j), size))
            # Not all are as far.
            top = z + h * (1 - 0.15 * ((3 * i + 5 * j) % 4))
            add_block(model, fr, s - 0.022, s + 0.022, p - 0.022, p + 0.022,
                      z, top, colour, side_shader=plaster(colour))
            for u in (-0.012, 0.012):
                add_beam(model, fr.world(s + u, p - u, top),
                         fr.world(s + u, p - u, top + 0.05), 0.008,
                         shade(colour, 1.6))


def crop(model, fr: Frame, at, z, *, size, n, colours, h=0.0, ears=0.6):
    """What grows on a field in `n` rows that run front to back, soil between
    them. `colours` are those of the plants, the last of their ears, which a
    share `ears` of them has. Without `h` the plants are only painted."""
    paints = np.array(colours, float)
    m, q = size[0] / 2, size[1] / 2
    pitch, plant = size[1] / n, 0.022

    def in_row(p):
        """How far `p` is from the middle of its row, 1 halfway to the next."""
        return np.abs(((p - at[1] + q) / pitch) % 1 - 0.5) * 2

    def cells(v):
        return np.floor((v + 9) / plant).astype(np.uint32)

    def leaves(u, v):
        return paints[(hash_noise01(u, v) * (len(paints) - 1)).astype(int)] \
            * (0.8 + 0.4 * hash_noise01(u + 5, v))[:, None]

    def painted(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        u, v = cells(s), cells(p)
        return leaves(u, v), \
            hash_noise01(u, v + 77) < 1.05 - in_row(p)

    def ragged(k, across):
        def shader(wx, wy, sx, sy, wz):
            s, p = fr.local(wx, wy)
            u = cells(p if across else s)
            v = np.full(len(u), 7 * k + across, np.uint32)
            up = (wz - z) / h / (0.65 + 0.35 * hash_noise01(u, v))
            rgb = leaves(u, cells(wz) + v)
            ear = (up > 0.6) & (hash_noise01(u + 11, v) < ears)
            rgb[ear] = paints[-1]
            # As light as the ground it covers, though upright, and dark
            # below, where the next row takes the light.
            rgb *= 1.7 * np.clip(0.2 + 1.2 * up, 0, 1)[:, None]
            stands = (up < 1) & (hash_noise01(u, v + 77) < 0.8)
            return rgb, stands & (in_row(p) < 0.5) if across else stands
        shader.wants_z = True
        return shader
    if not h:
        # Just clear of the plot (`city.py`).
        add_face(model, [fr.world(at[0] + a * m, at[1] + b * q, z + 0.016)
                         for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
                 colours[0], outward=fr.world(*at, z - 1), shader=painted)
        return
    # Seen from both sides, so all are lit as from where the sun is, or
    # from the east of it where it shines along them.
    x, y, _ = fr.world(*at, z)
    behind = x - 99 * SUN_DIR[0] - 1, y - 99 * SUN_DIR[1], z

    def sheet(a, b, k, across):
        a, b = ([c + d for c, d in zip(at, e)] for e in (a, b))
        add_face(model, [fr.world(*a, z), fr.world(*b, z),
                         fr.world(*b, z + h), fr.world(*a, z + h)],
                 colours[0], outward=behind, shader=ragged(k, across))
    for k in range(2 * n):
        # Two abreast make a row.
        p = (k // 2 + 0.38 + 0.24 * (k % 2)) * pitch - q
        sheet((-m, p), (m, p), k, False)
    across = round(4 * m / pitch)
    for k in range(across):
        s = (2 * k + 1) * m / across - m
        sheet((s, -q), (s, q), k, True)


def cow(model, fr: Frame, at, z, *, turn, colour):
    """Looking `turn` degrees from the front."""
    f = along(fr, *at, turn)
    white = (230, 226, 222)
    for s in (-0.07, 0.07):
        for p in (-0.022, 0.022):
            add_block(model, f, s - 0.011, s + 0.011, p - 0.011, p + 0.011,
                      z, z + 0.06, shade(colour, 0.8))
    add_block(model, f, -0.095, 0.085, -0.038, 0.038, z + 0.05, z + 0.135,
              colour, side_shader=speckle_shader(colour))
    add_block(model, f, 0.085, 0.135, -0.022, 0.022, z + 0.09, z + 0.145,
              white)


def table(model, fr: Frame, at, z, *, size, turn, colour):
    """With a bench on either side."""
    f = along(fr, *at, turn)
    a, b = (v / 2 for v in size)
    for k in (-1, 1):
        for q in (-0.8 * b, 0.8 * b):
            add_beam(model, f.world(k * 0.8 * a, q, z),
                     f.world(-k * 0.3 * a, q, z + 0.07), 0.016, IRON)
        add_block(model, f, *sorted((k * a, k * 0.7 * a)), -b, b, z + 0.04,
                  z + 0.052, shade(colour, 0.7))
    add_block(model, f, -0.5 * a, 0.5 * a, -b, b, z + 0.07, z + 0.085, colour)


def tank(model, fr: Frame, at, z, *, size, r, colour, turn=0.0):
    """A cylinder `size` long, `r` thick, that lies on two saddles."""
    f = along(fr, *at, turn)
    lying_tank(model, f, 0, 0, z, size, r, colour)
    for s in (-0.3 * size, 0.3 * size):
        add_block(model, f, s - 0.02, s + 0.02, -0.6 * r, 0.6 * r, 0.0,
                  z + 0.4 * r, IRON)


def wheel(model, fr: Frame, at, z, *, r, w, colour, turn=0.0, spokes=8):
    """A mill's: two rims `w` apart with the paddles between them.
    It turns on the axis that `turn` points along."""
    f = along(fr, *at, turn)
    rim = [(p * r, z + r + q * r) for p, q in (
        (math.cos(k * math.pi / spokes), math.sin(k * math.pi / spokes))
        for k in range(2 * spokes))]
    for s in (-w / 2, w / 2):
        for k, (p, h) in enumerate(rim):
            add_beam(model, f.world(s, *rim[k - 1]), f.world(s, p, h),
                     0.03, colour)
            if k % 2:
                add_beam(model, f.world(s, 0, z + r), f.world(s, p, h),
                         0.016, colour)
    for p, h in rim:
        add_beam(model, f.world(-w / 2, p, h), f.world(w / 2, p, h),
                 0.04, shade(colour, 0.7))


KINDS = {f.__name__: f for f in (crane, statue, boulder, bench, bridge,
                                 balloon, awning, crowd, posts, crop, cow,
                                 table, tank, flue, vent, dish, aerial,
                                 barrier, lorry, fence, silo, basin, chimney,
                                 piping, lift_truck, turned,
                                 water_tower, wheel)}
LENGTHS = {"z", "h", "r", "w", "jib", "back", "hook", "size", "rise", "at",
           "points", "to", "pitch", "profile", "leg", "foot", "floor", "deck",
           "shaft", "pit"}


def thing(model, fr: Frame, spec: dict, tile: float) -> None:
    """The one `spec` describes, `tile` of the model a side of pak128's."""
    def scaled(k, v):
        if k not in LENGTHS:
            return v
        if isinstance(v, list):
            # Not the colour of a part.
            return v if isinstance(v[0], int) and v[0] > 9 \
                else [scaled(k, x) for x in v]
        return v if isinstance(v, bool) else tile * v
    how = {k: scaled(k, v) for k, v in spec.items() if k != "kind"}
    KINDS[spec["kind"]](model, fr, how.pop("at"), how.pop("z", 0.0), **how)
