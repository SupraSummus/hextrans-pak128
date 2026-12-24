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
from .props import along, lying_tank, person, ring_solid, shade
from .render import SUN_DIR
from .shaders import plaster, speckle_shader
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
            add_beam(model, across(a, u, v), across(b, u, v), 0.02, colour)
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
    add_block(model, f, -0.7 * r, 1.3 * r, r, 3 * r, h - 0.4 * w, h + 0.7 * w,
              (222, 224, 226))
    add_beam(model, f.world(0, 0, h), f.world(0, 0, h + 1.9 * w), 0.03, colour)
    for q in (-0.9 * back, 0.6 * jib):
        add_beam(model, f.world(0, 0, h + 1.9 * w),
                 f.world(q, 0, low + 2 * half), 0.009, dark)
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


def folds(f: Frame, colour, n=9):
    """Cloth that hangs round the origin of `f` in `n` folds."""
    colour = np.array(colour, float)

    def shader(wx, wy, sx, sy):
        s, p = f.local(wx, wy)
        a = np.arctan2(p, s) * n / (2 * math.pi)
        k = 0.74 + 0.3 * np.abs((a % 1) * 2 - 1) + 0.1 * hash_noise01(
            sx.astype(np.uint32), sy.astype(np.uint32) // 3)
        return colour * k[:, None], np.ones(len(s), bool)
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


def statue(model, fr: Frame, at, z, *, h, colour, pose="standing", turn=0.0,
           hair=None, skin=(228, 190, 160)):
    """A figure `h` high looking `turn` degrees from the front: `standing`
    in a long robe with a staff at its shoulder, `sitting` in a wide one,
    a `bust` in a cloak, a `rider` with his lance on a horse, or a `stone`
    table, the wind having worn away its foot."""
    f = along(fr, *at, turn)
    stone = carved(colour)

    def limb(a, b, w, c=colour):
        add_beam(model, f.world(*(h * v for v in a[:2]), z + h * a[2]),
                 f.world(*(h * v for v in b[:2]), z + h * b[2]), h * w, c)

    def part(s, p, r0, r1, z0, z1, shader=stone, n=10):
        add_frustum(model, f, h * s, h * p, h * r0, h * r1, z + h * z0,
                    z + h * z1, colour, n=n, side_shader=shader,
                    top_shader=stone)

    def ball(s, p, up, r, c=colour, rise=1.2):
        add_spheroid(model, f, h * s, h * p, z + h * up, h * r, c, rise=rise,
                     rings=6, n=10, shader=carved(c))
    if pose == "standing":
        cloth = folds(f, colour)
        for p in (-0.038, 0.04):
            part(0.01, p, 0.036, 0.04, 0.0, 0.24)
        # The cloak behind, and the robe with a belt.
        for p in (-0.05, 0, 0.05):
            part(-0.045, p, 0.05, 0.04, 0.19, 0.76, cloth)
        part(0, 0, 0.1, 0.082, 0.2, 0.52, cloth, 14)
        part(0, 0, 0.088, 0.088, 0.52, 0.545)
        part(0, 0, 0.082, 0.098, 0.545, 0.74, cloth, 14)
        part(0, 0, 0.098, 0.035, 0.74, 0.8)
        # A head with long hair under a pointed cap.
        ball(-0.01, 0, 0.83, 0.062, rise=1.1)
        ball(0.012, 0, 0.87, 0.052)
        part(0, 0, 0.06, 0.012, 0.9, 1.0)
        # An arm bent across the belt, the other holds the staff.
        limb((0, -0.1, 0.74), (0.02, -0.12, 0.58), 0.05)
        limb((0.02, -0.12, 0.58), (0.1, -0.01, 0.62), 0.045)
        limb((0, 0.09, 0.73), (0.05, 0.11, 0.66), 0.05)
        part(0.02, 0.122, 0.026, 0.03, 0.2, 0.9)
        part(0.02, 0.122, 0.034, 0.012, 0.9, 0.97)
    elif pose == "sitting":
        cloth = folds(f, colour, 7)
        part(0.05, 0, 0.3, 0.25, 0.0, 0.14, cloth)
        part(0.02, 0, 0.25, 0.14, 0.14, 0.5, cloth)
        part(-0.02, 0, 0.14, 0.17, 0.5, 0.62)
        limb((-0.02, -0.17, 0.62), (0.13, -0.2, 0.34), 0.09)
        limb((-0.02, 0.17, 0.62), (0.13, 0.2, 0.34), 0.09)
        part(-0.02, 0, 0.17, 0.05, 0.62, 0.7)
        ball(0.0, 0, 0.8, 0.11, skin)
        ball(-0.04, 0, 0.87, 0.13, hair or shade(colour, 0.8), 1.0)
    elif pose == "bust":
        cloth = folds(f, colour, 13)
        # Broad shoulders in a cloak, thrown over the left.
        for p, up in ((-0.17, 0), (0, 0.03), (0.17, 0.06)):
            part(0, p, 0.13, 0.2, 0.0, 0.16 + up, cloth)
            ball(0, p, 0.22 + up, 0.2, rise=0.8)
        limb((0.15, -0.16, 0.26), (0.12, 0.16, 0.4), 0.08)
        part(0, 0, 0.13, 0.12, 0.3, 0.52)
        # A beard, a face and thick hair.
        ball(0.09, 0, 0.53, 0.12, rise=1.0)
        ball(0.05, 0, 0.67, 0.16, rise=1.2)
        limb((0.22, 0, 0.7), (0.26, 0, 0.61), 0.06)
        for s, p, up, r in ((-0.05, 0, 0.76, 0.19), (0, -0.11, 0.7, 0.11),
                            (0, 0.11, 0.7, 0.11), (0.08, 0, 0.87, 0.11)):
            ball(s, p, up, r, hair or colour, 1.0)
    elif pose == "rider":
        for s, p, lift in ((0.28, -0.07, 0.16), (0.25, 0.07, 0.0),
                           (-0.24, -0.07, 0.0), (-0.28, 0.07, 0.05)):
            limb((0.75 * s, p, 0.42), (s, p, 0.2 + lift), 0.075)
            limb((s, p, 0.2 + lift), (0.95 * s, p, lift), 0.05)
        for s, up, r in ((-0.2, 0.47, 0.13), (0, 0.46, 0.12),
                         (0.2, 0.48, 0.13)):
            ball(s, 0, up, r, rise=1.0)
        limb((0.24, 0, 0.52), (0.4, 0, 0.72), 0.13)
        limb((0.36, 0, 0.74), (0.56, 0, 0.62), 0.1)
        limb((-0.3, 0, 0.52), (-0.42, 0, 0.3), 0.06)
        for p in (-0.13, 0.13):
            limb((0, p, 0.58), (0.08, p, 0.3), 0.08)
        part(-0.02, 0, 0.1, 0.12, 0.54, 0.84)
        ball(-0.02, 0, 0.93, 0.08)
        limb((0, -0.12, 0.8), (0.14, -0.2, 0.68), 0.07)
        limb((0.05, -0.2, 0.42), (0.34, -0.2, 1.5), 0.045)
        limb((0, 0.12, 0.8), (0.2, 0.06, 0.62), 0.07)
    elif pose == "stone":
        boulder(model, f, (0, 0), z, size=(0.34 * h, 0.4 * h), h=0.22 * h,
                colour=colour, top=shade(colour, 1.1))
        part(-0.02, 0, 0.17, 0.12, 0.18, 0.4)
        ball(0.02, 0.03, 0.44, 0.17, rise=0.8)
        part(0, 0, 0.13, 0.22, 0.48, 0.68)
        boulder(model, f, (0.02 * h, 0), z + 0.66 * h,
                size=(0.42 * h, 0.76 * h), h=0.26 * h, colour=colour,
                top=shade(colour, 1.12))


def bench(model, fr: Frame, at, z, *, size, colour, turn=0.0):
    """A seat `size` long with a back, looking `turn` degrees from the
    front."""
    f = along(fr, *at, turn)
    b = size / 2
    for p in (-0.8 * b, 0.8 * b):
        add_block(model, f, -0.03, 0.03, p - 0.01, p + 0.01, z, z + 0.06,
                  shade(colour, 0.6))
    add_block(model, f, -0.045, 0.045, -b, b, z + 0.06, z + 0.08, colour)
    add_block(model, f, -0.06, -0.035, -b, b, z + 0.06, z + 0.17, colour)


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
    # Seen from both sides, so all are lit as from where the sun is.
    x, y, _ = fr.world(*at, z)
    behind = x - 99 * SUN_DIR[0], y - 99 * SUN_DIR[1], z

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


KINDS = {f.__name__: f for f in (crane, statue, boulder, bench, bridge,
                                 balloon, awning, crowd, posts, crop, cow,
                                 table, tank)}
LENGTHS = {"z", "h", "r", "w", "jib", "back", "hook", "size", "rise", "at"}


def thing(model, fr: Frame, spec: dict, tile: float) -> None:
    """The one `spec` describes, `tile` of the model a side of pak128's."""
    def scaled(k, v):
        if k not in LENGTHS:
            return v
        return [tile * x for x in v] if isinstance(v, list) else tile * v
    how = {k: scaled(k, v) for k, v in spec.items() if k != "kind"}
    KINDS[spec["kind"]](model, fr, how.pop("at"), how.pop("z", 0.0), **how)
