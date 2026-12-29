"""What stands by the city buildings and is not made of boxes: cranes,
statues, balloons, people, corn.  `at` is `(s, p)`, `z` the foot; the other
words are those of a description (`words.py`), lengths in world
units.  What is `facing` 0 looks to the front.
"""
from __future__ import annotations

import math

import numpy as np

from .building_kit import add_beam
from .hex_synth import hash_noise01
from .laid import PX, UP
from .plot import pipe, railing
from .props import (
    along, bench as seat, forklift, hoist, lying_tank, person, ring_solid,
    shade, steel_tank, truck)
from .render import METAL, SUN_DIR
from .shaders import everywhere, pixel_noise, plaster, speckle_shader
from .sculpture import both, sculpt, stone_goddess
from .snow import sweep
from .solids import (
    Frame, add_block, add_face, add_frustum, add_post, add_solid,
    add_spheroid)
from .textures import chequered, gleam, stripes

IRON = (74, 74, 72)
WHITE, RED = (236, 236, 236), (150, 20, 20)
STRAW = 192, 183, 177         # under a thin cover of snow


def crane(model, fr: Frame, at, z, *, high, jib, back, paint, facing=0.0,
          hook=0.0, wide=0.08):
    """A tower crane: a lattice mast to `high`, over it the cab, and a jib that
    points to where it is `facing`, a counterweight at its `back`.
    `hook` is how far the ropes hang from its tip."""
    f = along(fr, *at, facing)
    r, dark = wide / 2, shade(paint, 0.55)

    def lattice(a, b, step, across):
        """Four beams from `a` to `b`, each a corner, and their braces."""
        n = max(2, round(abs(b - a) / step))
        for i, (u, v) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
            x, y = ((-1, -1), (1, -1), (1, 1), (-1, 1))[(i + 1) % 4]
            add_beam(model, across(a, u, v), across(b, u, v), 0.016, paint)
            for k in range(n):
                q0, q1 = (a + (b - a) * (k + j) / n for j in (0, 1))
                if (k + i) % 2:
                    q0, q1 = q1, q0
                add_beam(model, across(q0, u, v), across(q1, x, y), 0.012,
                         dark)
    lattice(z, high, 0.9 * wide, lambda q, u, v: f.world(u * r, v * r, q))
    half = 0.34 * wide
    low = high + 0.35 * wide
    lattice(-back, jib, 0.8 * wide, lambda q, u, v: f.world(
        q, u * half, low + (v + 1) * half))
    add_block(model, f, -0.7 * r, 1.3 * r, -2.4 * r, -0.4 * r, 
              high - 0.6 * wide, high + 0.5 * wide, (222, 224, 226))
    # The head of the mast, and the stays from there to both ends.
    add_beam(model, f.world(0, 0, high), f.world(0, 0, high + 3 * wide), 0.03,
             paint)
    for q in (-0.9 * back, 0.9 * jib):
        add_beam(model, f.world(0, 0, high + 3 * wide),
                 f.world(q, 0, low + 2 * half), 0.012, paint)
    add_block(model, f, -back, -0.65 * back, -half, half, low - 0.5 * wide,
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

    def shader(wx, wy, sx, sy, wz):
        x, y = sx.astype(np.uint32), sy.astype(np.uint32)
        k = 1 + depth * (0.65 * hash_noise01(x // 2, y // 2)
                         + 0.6 * hash_noise01(x // 3 + 7, y // 4) - 0.62)
        return everywhere(colour * k[:, None])
    return shader


def boulder(model, fr: Frame, at, z, *, wide, deep, high, paint, top,
            facing=0.0):
    """A block of rough stone, cut at its corners."""
    f = along(fr, *at, facing)
    a, b = deep / 2, wide / 2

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
        c = top if z1 == 1 else paint
        ring_solid(model, f, ring(*r0), z + high * z0, ring(*r1),
                   z + high * z1, c,
                   side_shader=carved(c), top_shader=carved(top, 0.1))


# The statues: `(paint, chains)` of `sculpture.sculpt`, in shares of their
# height.  A paint is a share of the colour of the stone, or "skin", "hair" or
# "gold".
STATUES = {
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


def statue(model, fr: Frame, at, z, *, high, paint, pose, facing=0.0,
           hair=None):
    """One of the `STATUES`, up to `high`.
    Snow lies on the stone table only."""
    start = len(model.quads)
    own = {"hair": hair or shade(paint, 0.8), "skin": (228, 190, 160),
           "gold": (236, 200, 90)}
    sculpt(model, along(fr, *at, facing), z, [
        (own.get(c) or shade(paint, 1.2 * c),
         [[tuple(high * v for v in ball) for ball in chain]
          for chain in chains])
        for c, chains in STATUES[pose]], soft=0.04 * high, grain=0.3,
        cell=min(0.013, 0.045 * high), reach=min(0.04, 0.08 * high))
    if pose != "stone":
        sweep(model, start)


def goddess(model, fr: Frame, at, z, *, paint, facing=0.0):
    """The stone woman of the landmark `denkforum`."""
    stone_goddess(model, along(fr, *at, facing), z, paint)


def bench(model, fr: Frame, at, z, *, wide, paint, facing=0.0):
    seat(model, fr, *at, a=facing, z=z, long=wide, colour=paint)


def bridge(model, fr: Frame, at, z, *, wide, deep, rise, paint, post,
           facing=0.0):
    """A humped footbridge with a post at each end
    and in the middle of its rails."""
    f = along(fr, *at, facing)
    a, b, n = deep / 2, wide / 2, 10
    line = [(-a + 2 * a * k / n, z + 0.02 + rise * math.sin(math.pi * k / n))
            for k in range(n + 1)]
    for (s0, z0), (s1, z1) in zip(line, line[1:]):
        add_solid(model, [f.world(s, p, up - 0.03) for s, p, up in (
            (s0, -b, z0), (s1, -b, z1), (s1, b, z1), (s0, b, z0))],
            [f.world(s, p, up) for s, p, up in (
                (s0, -b, z0), (s1, -b, z1), (s1, b, z1), (s0, b, z0))],
            shade(paint, 1.0 if (s0 + a) // (4 * a / n) % 2 else 0.85))
        for p in (-b, b):
            for up in (0.06, 0.11):
                add_beam(model, f.world(s0, p, z0 + up),
                         f.world(s1, p, z1 + up), 0.014, shade(paint, 1.25))
    for s, up in (line[0], line[n // 2], line[-1]):
        for p in (-b, b):
            add_frustum(model, f, s, p, 0.026, 0.026, z, up + 0.16, post, n=6)


def balloon(model, fr: Frame, at, z, *, high, wide, paints):
    """A hot-air balloon with gores of two paints over its basket."""
    f, r = along(fr, *at), wide / 2
    n, rings = 24, 12
    # The outline of the envelope from its mouth up, `(out, up)`.
    line = []
    for k in range(rings + 1):
        t = k / rings
        a = math.pi * t
        out = math.sin(a) ** 0.85 * (1 - 0.22 * math.cos(a)) \
            if 0 < k < rings else 0.0
        line.append((max(r * out * 0.98, 0.18 * r * (k < 2)),
                     z + high * (0.17 + 0.83 * (0.5 - 0.5 * math.cos(a))
                              ** 0.9)))
    middle = f.world(0, 0, z + 0.6 * high)
    for (r0, z0), (r1, z1) in zip(line, line[1:]):
        for i in range(n):
            a, b = (2 * math.pi * (i + j) / n for j in (0, 1))
            add_face(model, [f.world(q * math.cos(t), q * math.sin(t), up)
                             for q, t, up in ((r0, a, z0), (r0, b, z0),
                                              (r1, b, z1), (r1, a, z1))],
                     paints[i % 2], outward=middle)
    w = 0.13 * r
    add_post(model, f, 0.0, 0.0, w, z, z + 0.09 * high, (142, 92, 58),
             side_shader=plaster((142, 92, 58)))
    for u in (-w, w):
        for v in (-w, w):
            add_beam(model, f.world(u, v, z + 0.08 * high),
                     f.world(1.2 * u, 1.2 * v, z + 0.18 * high), 0.008, IRON)


def awning(model, fr: Frame, at, z, *, wide, deep, rise, paints, facing=0.0,
           chequer=False):
    """A cloth, `rise` higher behind, in stripes or in a `chequer`."""
    f = along(fr, *at, facing)
    s, p = deep / 2, wide / 2
    ring = [f.world(s, -p, z), f.world(s, p, z), f.world(-s, p, z + rise),
            f.world(-s, -p, z + rise)]
    cloth = chequered(f, *paints, pitch=3 * PX, upright=False) \
        if chequer else stripes(f, *paints, pitch=2 * p / 9, along="p")
    for k in (-1, 1):
        # Seen from above, and from below.
        add_face(model, ring, paints[0], outward=(
            ring[0][0], ring[0][1], ring[0][2] - 9 * k), shader=cloth)


def strewn(n):
    """The places of `n` things over an area, `(s, p)` from -0.5 to 0.5."""
    return [((k * 0.618) % 1 - 0.5, (k * 0.382 + 0.17 * (k % 3)) % 1 - 0.5)
            for k in range(n)]


def crowd(model, fr: Frame, at, z, *, wide, deep, n):
    """`n` people."""
    for k, (a, b) in enumerate(strewn(n)):
        person(model, fr, at[0] + a * deep, at[1] + b * wide, k=k, z=z)


def scrap(model, fr: Frame, at, z, *, wide, deep, high, n, paints):
    """A heap of `n` odd parts, highest in its middle: boxes, drums and bars,
    each turned its own way, in the `paints` by turns."""
    r = high / 5
    for k, (a, b) in enumerate(strewn(n)):
        f = along(fr, at[0] + a * deep, at[1] + b * wide, 137 * k)
        paint = paints[k % len(paints)]
        foot = z + (high - 2 * r) * (1 - 2 * max(abs(a), abs(b)))
        if k % 3 == 0:
            add_block(model, f, -1.6 * r, 1.6 * r, -r, r, z, foot + 2 * r,
                      paint)
        elif k % 3 == 1:
            lying_tank(model, f, 0, 0, foot + r, 2.5 * r, r, paint, cap=0.0)
        else:
            for p in (-r, 0.0, r):
                add_block(model, f, -4 * r, 4 * r, p - 0.35 * r, p + 0.35 * r,
                          foot + r, foot + 1.7 * r, paint)


def flue(model, fr: Frame, at, z, *, high, wide=4 * PX, paint=(226, 226, 228),
         cowl=False):
    """A steel chimney, sooty at its mouth, maybe under a `cowl`."""
    r = wide / 2
    k = z + high * (0.86 if cowl else 0.95)
    add_frustum(model, fr, *at, r, r, z, k, paint, n=8)
    add_frustum(model, fr, *at, 0.7 * r, 0.7 * r, k, z + high, IRON, n=6)
    if cowl:
        add_frustum(model, fr, *at, r, 0.7 * r, z + 0.92 * high,
                    z + 0.96 * high, IRON, n=8)


def vent(model, fr: Frame, at, z, *, wide, deep=None, high,
         paint=(150, 150, 166), facing=0.0):
    """A ventilator on a roof: a box with cut corners, a grating on it."""
    f, grey = along(fr, *at, facing), np.array(paint, float)
    a, b = (deep or wide) / 2, wide / 2
    c, d = (v - 0.4 * min(a, b) for v in (a, b))
    ring = [(a, -d), (a, d), (c, b), (-c, b), (-a, d), (-a, -d), (-c, -b),
            (c, -b)]

    def grating(wx, wy, sx, sy, wz):
        s, p = f.local(wx, wy)
        hole = (np.abs(s) < 0.72 * a) & (np.abs(p) < 0.72 * b) \
            & (np.floor(s / 0.031 + 99) % 2 == np.floor(p / 0.031 + 99) % 2)
        return everywhere(np.where(hole[:, None], 26.0, grey))
    ring_solid(model, f, ring, z, [(0.88 * s, 0.88 * p) for s, p in ring],
               z + high, paint, top_shader=grating)


def silo(model, fr: Frame, at, z, *, wide, high, paint, stain=None, roof=0.3,
         bands=2, ladder=False, cap=None):
    """An upright steel tank of rolled plates, `stain` the rust that runs
    down from its rim, `cap` the paint of its roof."""
    r = wide / 2
    steel_tank(model, fr, *at, r, z + high, paint, z0=z, roof=roof,
               bands=bands, ladder=ladder, cap=cap,
               side=streaked(fr, at, paint, stain, z + high, high))


def streaked(fr: Frame, at, colour, stain, top, deep):
    """Steel round a tank, and rust in runs from the `top`."""
    colour = np.array(colour, float)
    rust = np.array(stain or colour, float)
    seed = int(abs(at[0]) * 97 + abs(at[1]) * 389)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        turn = np.arctan2(p - at[1], s - at[0])
        run = np.floor(turn * 23 / math.pi + 99).astype(np.uint32)
        far = hash_noise01(run + seed, np.full_like(run, 5))
        m = np.where((stain is not None) & (far > 0.7), np.clip(
            1 - (top - wz) / (deep * (far - 0.62) * 2.2), 0, 0.75), 0)
        return everywhere((colour * gleam(turn)[:, None]) * (1 - m[:, None])
                          + rust * m[:, None])
    return shader


def ribbed(fr: Frame, at, colour, n, line):
    """Plates in uneven light between `n` upright ribs, a pixel across."""
    colour, line = np.array(colour, float), np.array(line, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        s, p = s - at[0], p - at[1]
        off = np.arctan2(p, s) * n / (2 * np.pi) % 1 - 0.5
        out = 0.5 - np.abs(off)
        rib = out * 2 * np.pi / n * np.hypot(s, p) < PX / 2
        k = 0.8 + 0.4 * pixel_noise(sx, sy)
        return everywhere(np.where(rib[:, None], line, colour * k[:, None]))
    return shader


def starred(fr: Frame, at, colour, paint, z, r):
    """Round, with four stars round it at `z`, `r` from the middle of each to
    its points."""
    colour, paint = np.array(colour, float), np.array(paint, float)
    fifth = math.pi / 5
    q = 0.4 * r * math.cos(fifth) - r, 0.4 * r * math.sin(fifth)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        s, p = s - at[0], p - at[1]
        u = (np.arctan2(p, s) % (math.pi / 2) - math.pi / 4) * np.hypot(s, p)
        h = (wz - z) * PX / UP
        turn = np.abs((np.arctan2(u, h) + fifth) % (2 * fifth) - fifth)
        x, y = np.hypot(u, h) * (np.cos(turn), np.sin(turn))
        on = q[0] * y - q[1] * (x - r) > 0
        return everywhere(np.where(on[:, None], paint, colour))
    return shader


def turned(model, fr: Frame, at, z, *, profile, paint=None, paints=None,
           steel=False, star=None):
    """Round, as from a lathe: the rings `(wide, high)` of its `profile`,
    from the foot up, in one paint or in one between each two, maybe with
    stars of the paint `star` on it where it is widest.  A step straight out
    or in is the underside of a part, or the top of one, which has it
    already."""
    wide, up = max(profile)
    for (w0, z0), (w1, z1), c in zip(
            profile, profile[1:], paints or [paint] * len(profile)):
        if z0 == z1:
            continue
        add_frustum(model, fr, *at, w0 / 2, w1 / 2, z + z0, z + z1, c, n=20,
                    material=METAL if steel else None,
                    side_shader=starred(fr, at, c, star, z + up, 0.3 * wide)
                    if star else None)


def fan(model, fr: Frame, at, z, *, wide, high=0.06, paint=(125, 116, 112),
        cap=IRON):
    """On a roof: a pale ring round a dark well, in it the hub of the blades
    in the paint `cap`."""
    for k, up, c in ((1, 1, paint), (0.8, 1.02, (24, 24, 26)),
                     (0.25, 1.1, cap)):
        add_frustum(model, fr, *at, k * wide / 2, k * wide / 2, z,
                    z + up * high, c, n=20)


def ball(model, fr: Frame, at, z, *, wide, paint, seam=None):
    """A steel tank for gas, maybe with a `seam` between its plates."""
    add_spheroid(model, fr, *at, z + wide / 2, wide / 2, paint, material=METAL,
                 shader=ribbed(fr, at, paint, 16, seam) if seam else None)


# How high up and how wide, as shares of the whole.
ONION = [(0, 0.82), (0.08, 0.92), (0.2, 1), (0.34, 0.97), (0.48, 0.82),
         (0.6, 0.6), (0.72, 0.38), (0.84, 0.2), (1, 0.06)]


def dome(model, fr: Frame, at, z, *, wide, high=None, paint, onion=False,
         stripe=None):
    """Smooth, with no grain of its own: half a ball, on a drum if it
    is higher, or an `onion`, maybe with stripes of the paint `stripe` that
    wind up round it."""
    r = wide / 2
    high = high or (2.4 * r if onion else r)

    def striped(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        t = 8 * np.arctan2(p - at[1], s - at[0]) / (2 * math.pi) \
            + 2 * (wz - z) / high
        return everywhere(np.where((t % 1 < 0.5)[:, None], paint, stripe))
    shader = striped if stripe is not None else None
    rings = [(z + high * up, r * out) for up, out in ONION]
    if not onion:
        ball = min(high, r)
        rings = [(z, r), (z + high - ball, r)] if high > r else []
        add_spheroid(model, fr, *at, z + high - ball, r, paint,
                     rise=ball / r, dome=True, shader=shader)
    for (z0, r0), (z1, r1) in zip(rings, rings[1:]):
        add_frustum(model, fr, *at, r0, r1, z0, z1, paint, n=24,
                    side_shader=shader)


def post(model, fr: Frame, at, z, *, wide, high, paint):
    add_frustum(model, fr, *at, wide / 2, wide / 2, z, z + high, paint)


def cross(model, fr: Frame, at, z, *, high, paint, facing=0.0):
    """On a church."""
    f, arm, up = along(fr, *at, facing), 0.2 * high, z + 0.7 * high
    add_beam(model, f.world(0, 0, z), f.world(0, 0, z + high), PX, paint)
    add_beam(model, f.world(0, -arm, up), f.world(0, arm, up), PX, paint)


def water_tower(model, fr: Frame, at, z, *, wide, high, floor, paint, legs):
    """A tank between `floor` and `high` under a conical roof, on a square
    deck and four splayed `legs`, a ladder up its front."""
    r, out = wide / 2, 0.44 * wide
    s, p = at
    steel_tank(model, fr, s, p, r, z + high, paint, z0=z + floor, roof=0.01,
               ladder=False,
               side=streaked(fr, at, paint, None, z + high, high - floor))
    turned(model, fr, at, z + high, steel=True,
           profile=[(1.04 * wide, 0), (0.1 * wide, 0.45 * r),
                    (0.1 * wide, 0.45 * r + 0.03)],
           paints=[paint, shade(paint, 0.6)])
    add_frustum(model, fr, s, p, 3 * PX, 3 * PX, z, z + floor,
                shade(paint, 0.6), n=8)
    low = z + floor - 0.045
    add_post(model, fr, s, p, out, low, z + floor, legs)
    stilts(model, fr, at, z, wide=0.92 * wide, head=1.8 * out, high=low - z,
           paint=legs, thick=1.7 * PX, bays=2)
    for q in (-1.5 * PX, 1.5 * PX):
        add_block(model, fr, s + r, s + r + 0.8 * PX, p + q - 0.4 * PX,
                  p + q + 0.4 * PX, z, z + high, legs)
    for k in range(1, int(high / (3 * UP))):
        add_block(model, fr, s + r, s + r + 0.6 * PX, p - 1.5 * PX,
                  p + 1.5 * PX, z + 3 * k * UP, z + (3 * k + 0.7) * UP, legs)


def stilts(model, fr: Frame, at, z, *, wide, high, paint, head=None,
           thick=1.2 * PX, bays=1):
    """Four legs under a tank, `wide` apart at the foot and `head` at their
    tops, crossed by struts in `bays` one over another."""
    s, p = at
    foot, top = wide / 2, (head or wide) / 2

    def corner(k, up):
        """Of the `k`th leg, `up` of its height."""
        q = foot + (top - foot) * up
        a, b = ((1, 1), (1, -1), (-1, -1), (-1, 1))[k % 4]
        return fr.world(s + a * q, p + b * q, z + high * up)
    for k in range(4):
        add_beam(model, corner(k, 0), corner(k, 1), thick, paint)
        for i in range(bays):
            for one, two in ((i, i + 1), (i + 1, i)):
                add_beam(model, corner(k, one / bays),
                         corner(k + 1, two / bays), 0.35 * thick, paint)
        for i in range(1, bays):
            add_beam(model, corner(k, i / bays), corner(k + 1, i / bays),
                     0.5 * thick, paint)


def walk(model, fr: Frame, at, z, *, wide, paint, posts=False):
    """A gangway round a tank that is so `wide`, with a railing, maybe on
    `posts` from the ground."""
    r, n = wide / 2 + 1.5 * PX, 10
    add_frustum(model, fr, *at, r, r, z - 0.012, z, paint, n=20)
    railing(model, fr, *at, r, z, 3 * UP, paint, n=n)
    for k in range(n if posts else 0):
        a = 2 * math.pi * k / n
        add_post(model, fr, at[0] + r * math.cos(a), at[1] + r * math.sin(a),
                 0.5 * PX, 0.0, z, paint)


def basin(model, fr: Frame, at, z, *, wide, high, paint, water):
    """A round settling basin, open, a smaller one in its middle."""
    r = wide / 2
    add_frustum(model, fr, *at, r, r, z, z + high, paint, n=20,
                material=METAL, top_shader=plaster(paint))
    for q, up, c in ((0.74, 0.002, shade(water, 0.45)), (0.7, 0.003, water),
                     (0.32, 0.004, shade(water, 0.3)),
                     (0.24, 0.02, shade(paint, 0.6))):
        add_frustum(model, fr, *at, q * r, q * r, z + high, z + high + up, c,
                    n=20)
    n = 20
    for k in range(n):
        a, b = ((at[0] + 0.96 * r * math.cos(t), at[1] + 0.96 * r
                 * math.sin(t)) for t in (2 * math.pi * k / n,
                                          2 * math.pi * (k + 1) / n))
        add_beam(model, fr.world(*a, z + high), fr.world(*a, z + high + 0.04),
                 0.012, IRON)
        add_beam(model, fr.world(*a, z + high + 0.04),
                 fr.world(*b, z + high + 0.04), 0.012, paint)


def chimney(model, fr: Frame, at, z, *, wide, high, paint):
    """Of bricks, narrower in steps, black with soot at its mouth."""
    r = wide / 2
    steps = 3
    for k in range(steps):
        n = steps - 1 - k
        z0, z1 = (z + high * (j / steps) ** 0.8 for j in (k, k + 1))
        q = r * (1 + 0.16 * n)
        add_frustum(model, fr, *at, q, 0.96 * q, z0, z1, paint, n=10,
                    side_shader=sooty(paint, z + high, 0.3 * high),
                    top_shader=speckle_shader(paint))
    add_frustum(model, fr, *at, 0.72 * r, 0.72 * r, z + high - 0.02,
                z + high + 0.004, (30, 28, 28), n=10)


def sooty(colour, top, deep):
    """Bricks blackened from the `top` down."""
    colour = np.array(colour, float)

    def shader(wx, wy, sx, sy, wz):
        n = pixel_noise(sx, sy // 2)
        soot = np.clip(1 - (top - wz) / deep, 0, 1) * (0.4 + 0.6 * n)
        k = (0.88 + 0.2 * n) * (1 - 0.7 * soot)
        return everywhere(colour * k[:, None])
    return shader


def piping(model, fr: Frame, at, z, *, ends, wide, paint):
    """A pipe from `at` through all its `ends`."""
    pipe(model, fr, [(*at, z), *ends], wide, paint)


def lift_truck(model, fr: Frame, at, z, *, facing=0.0, paint=(236, 220, 40),
               small=False):
    """A fork-lift truck under a canopy, or a `small` one."""
    (forklift if small else hoist)(model, fr, *at, facing, colour=paint)


def dish(model, fr: Frame, at, z, *, wide, facing=45.0,
         struts=1, paint=(232, 232, 230)):
    """A dish for satellites on its foot, its feed on one strut from the
    middle or on several from the rim."""
    r, f = wide / 2, along(fr, *at, facing)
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
        for ring, back, c, out in ((rim, bowl, paint, -9),
                                   (*behind, shade(paint, 0.7), 9)):
            add_face(model, [ring[k], ring[j], back[j], back[k]], c,
                     outward=point(0, out, 0))
    # The middle of the bowl.
    for m in range(1, n - 2, 2):
        add_face(model, [bowl[0], *bowl[m:m + 3]], paint,
                 outward=point(0, -9, 0))
    for k in range(struts):
        foot = (0.27 * r, 0.9 * r) if struts > 1 else (0, 0)
        add_beam(model, point(n * k / struts, *foot), point(0, 0.8 * r, 0),
                 0.016, IRON)


def mast(model, fr: Frame, at, z, *, high, paint, wide=0.03, apart=0.05,
         braced=False):
    """A lattice mast, a ring of beams every `apart`, and between
    them `braced` by diagonals."""
    s, p = at
    ring = [(s + a * wide / 2, p + b * wide / 2)
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    n = round(high / apart)
    for q, r in zip(ring, ring[1:] + ring[:1]):
        add_beam(model, fr.world(*q, z), fr.world(*q, z + high), 0.012, paint)
        for k in range(1, n + 1):
            up = z + high * k / n
            add_beam(model, fr.world(*q, up), fr.world(*r, up), 0.01, paint)
            if braced:
                add_beam(model, fr.world(*q, up - high / n), fr.world(*r, up),
                         0.01, paint)


def aerial(model, fr: Frame, at, z, *, high, facing=0.0,
           paint=(232, 232, 234)):
    """For television, on a roof: a pole, and near its top a boom with four
    rods across it."""
    f, top = along(fr, *at, facing), z + high - 0.02
    add_beam(model, f.world(0, 0, z), f.world(0, 0, z + high), 0.022, paint)
    add_beam(model, f.world(0, -0.08, top), f.world(0, 0.08, top), 0.016,
             paint)
    for p in (-0.08, -0.03, 0.03, 0.08):
        add_beam(model, f.world(-0.04, p, top), f.world(0.04, p, top), 0.014,
                 paint)


def fence(model, fr: Frame, at, z, *, ends, high, paint, apart=0.045, rails=2,
          rail=None):
    """Palings from `at` to its end, whose third number says how much higher
    it lies; one sees through between them.  The `rails` are of the paint
    `rail` where that is another."""
    [(*to, rise)] = [(*end, 0.0)[:3] for end in ends]
    o, d = np.array(at, float), np.subtract(to, at)
    n = max(1, round(math.hypot(*d) / apart))
    w = min(0.15 * apart, 0.01)
    for k in range(rails):
        up = z + high * (0.85 - 0.9 * k / rails)
        add_beam(model, fr.world(*at, up), fr.world(*to, up + rise), 0.014,
                 rail or paint)
    for k in range(n + 1):
        (s, p), up = o + d * k / n, z + rise * k / n
        add_post(model, fr, s, p, w, up, up + high, paint)


def barrier(model, fr: Frame, at, z, *, long, facing=0.0):
    """The striped pole of a gate from its stand to the left."""
    f, n = along(fr, *at, facing), max(4, round(long / 0.045))
    add_post(model, f, 0.0, 0.0, 0.02, z, z + 0.08, RED)
    for k in range(n):
        add_beam(model, *(f.world(0, -long * j / n, z + 0.07)
                          for j in (k, k + 1)), 0.024, (WHITE, RED)[k % 2])


def lorry(model, fr: Frame, at, z, *, long, facing=0.0, cab=(20, 160, 20),
          load=(160, 10, 10), type="box", bonnet=0.0):
    """A lorry with a "box" on it, or another load of `props.truck`: a
    "tipper", a "mixer".  An old one has a `bonnet` before its cab."""
    truck(model, fr, *at, a=facing, cab=cab, colour=load, length=long,
          load=type, bonnet=bonnet)


def crop(model, fr: Frame, at, z, *, wide, deep, n, paints, high=0.0,
         ears=0.6, dense=0.8):
    """What grows on a field in `n` rows that run front to back, soil between
    them. `paints` are those of the plants, the last of their ears, which a
    share `ears` of them has.  They leave gaps as they are less `dense`.
    Without `high` the plants are only painted."""
    leafy = np.array(paints, float)
    m, q = deep / 2, wide / 2
    pitch, plant = wide / n, 0.022

    def in_row(p):
        """How far `p` is from the middle of its row, 1 halfway to the next."""
        return np.abs(((p - at[1] + q) / pitch) % 1 - 0.5) * 2

    def cells(v):
        return np.floor((v + 9) / plant).astype(np.uint32)

    def leaves(u, v):
        return leafy[(hash_noise01(u, v) * (len(leafy) - 1)).astype(int)] \
            * (0.8 + 0.4 * hash_noise01(u + 5, v))[:, None]

    def painted(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        u, v = cells(s), cells(p)
        return leaves(u, v), \
            hash_noise01(u, v + 77) < 1.05 - in_row(p)

    def ragged(k, across):
        def shader(wx, wy, sx, sy, wz):
            s, p = fr.local(wx, wy)
            u = cells(p if across else s)
            v = np.full(len(u), 7 * k + across, np.uint32)
            up = (wz - z) / high / (0.65 + 0.35 * hash_noise01(u, v))
            rgb = leaves(u, cells(wz) + v)
            ear = (up > 0.6) & (hash_noise01(u + 11, v) < ears)
            rgb[ear] = leafy[-1]
            # As light as the ground it covers, though upright, and dark
            # below, where the next row takes the light.
            rgb *= 1.7 * np.clip(0.2 + 1.2 * up, 0, 1)[:, None]
            stands = (up < 1) & (hash_noise01(u, v + 77) < dense)
            return rgb, stands & (in_row(p) < 0.5) if across else stands
        return shader
    if not high:
        # Just clear of the plot (`city.py`).
        add_face(model, [fr.world(at[0] + a * m, at[1] + b * q, z + 0.016)
                         for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
                 paints[0], outward=fr.world(*at, z - 1), shader=painted)
        return
    # Seen from both sides, so all are lit as from where the sun is, or
    # from the east of it where it shines along them.
    x, y, _ = fr.world(*at, z)
    behind = x - 99 * SUN_DIR[0] - 1, y - 99 * SUN_DIR[1], z

    def sheet(a, b, k, across):
        a, b = ([c + d for c, d in zip(at, e)] for e in (a, b))
        add_face(model, [fr.world(*a, z), fr.world(*b, z),
                         fr.world(*b, z + high), fr.world(*a, z + high)],
                 paints[0], outward=behind, shader=ragged(k, across))
    for k in range(2 * n):
        # Two abreast make a row.
        p = (k // 2 + 0.38 + 0.24 * (k % 2)) * pitch - q
        sheet((-m, p), (m, p), k, False)
    across = round(4 * m / pitch)
    for k in range(across):
        s = (2 * k + 1) * m / across - m
        sheet((s, -q), (s, q), k, True)


def stubble(model, fr: Frame, at, z, *, wide, deep, **_):
    """What winter leaves of a `crop`: straw that shows through the snow."""
    def shader(wx, wy, sx, sy, wz):
        s, p = (np.floor(v / 0.022 + 400).astype(np.uint32)
                for v in fr.local(wx, wy))
        n = hash_noise01(s, p)
        return np.multiply.outer(0.85 + 0.6 * n, STRAW), n < 0.45
    add_face(model, [fr.world(at[0] + a * deep / 2, at[1] + b * wide / 2,
                              z + 0.016)
                     for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
             STRAW, outward=fr.world(*at, z - 1), shader=shader)


def cow(model, fr: Frame, at, z, *, paint, belt=None, facing=0.0):
    """Brown or black, its head white, with a `belt` of another paint."""
    f = along(fr, *at, facing)
    white = (230, 226, 222)
    for s in (-0.07, 0.07):
        for p in (-0.022, 0.022):
            add_post(model, f, s, p, 0.011, z, z + 0.06, shade(paint, 0.8))
    add_block(model, f, -0.095, 0.085, -0.038, 0.038, z + 0.05, z + 0.135,
              paint, side_shader=speckle_shader(paint))
    if belt:
        add_block(model, f, -0.045, 0.035, -0.04, 0.04, z + 0.048, z + 0.137,
                  belt)
    add_block(model, f, 0.085, 0.135, -0.022, 0.022, z + 0.09, z + 0.145,
              white)


def table(model, fr: Frame, at, z, *, wide, deep, paint, facing=0.0):
    """With a bench on either side."""
    f = along(fr, *at, facing)
    a, b = deep / 2, wide / 2
    for k in (-1, 1):
        for q in (-0.8 * b, 0.8 * b):
            add_beam(model, f.world(k * 0.8 * a, q, z),
                     f.world(-k * 0.3 * a, q, z + 0.07), 0.016, IRON)
        add_block(model, f, *sorted((k * a, k * 0.7 * a)), -b, b, z + 0.04,
                  z + 0.052, shade(paint, 0.7))
    add_block(model, f, -0.5 * a, 0.5 * a, -b, b, z + 0.07, z + 0.085, paint)


def tank(model, fr: Frame, at, z, *, long, wide, paint, facing=0.0):
    """A cylinder `long`, that lies on two saddles."""
    f, r = along(fr, *at, facing), wide / 2
    lying_tank(model, f, 0, 0, z, long, r, paint)
    for s in (-0.3 * long, 0.3 * long):
        add_block(model, f, s - 0.02, s + 0.02, -0.6 * r, 0.6 * r, 0.0,
                  z + 0.4 * r, IRON)


def wheel(model, fr: Frame, at, z, *, wide, deep, paint, facing=0.0):
    """A mill's: two rims `deep` apart with the paddles between them.
    It turns on the axis it is `facing`."""
    f, r, spokes = along(fr, *at, facing), wide / 2, 8
    rim = [(p * r, z + r + q * r) for p, q in (
        (math.cos(k * math.pi / spokes), math.sin(k * math.pi / spokes))
        for k in range(2 * spokes))]
    for s in (-deep / 2, deep / 2):
        for k, (p, h) in enumerate(rim):
            add_beam(model, f.world(s, *rim[k - 1]), f.world(s, p, h),
                     0.03, paint)
            if k % 2:
                add_beam(model, f.world(s, 0, z + r), f.world(s, p, h),
                         0.016, paint)
    for p, h in rim:
        add_beam(model, f.world(-deep / 2, p, h), f.world(deep / 2, p, h),
                 0.04, shade(paint, 0.7))


KINDS = {f.__name__: f for f in (
    crane, statue, goddess, boulder, bench, bridge, balloon, awning, crowd,
    scrap, crop, stubble, cow, table, tank, flue, vent, dish, aerial, mast,
    barrier, lorry, fence, silo, basin, chimney, piping, lift_truck, turned,
    fan, ball, dome, cross, post, water_tower, stilts, walk, wheel)}
