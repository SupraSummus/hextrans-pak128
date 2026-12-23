"""What stands in the measured city buildings (`city.py`) and is not made
of boxes: cranes, statues, balloons, people.

A spec lists them by hand under `things`, each a `kind` and its measures
in sides of pak128's tile: `at` is `(s, p)`, `z` the foot.
"""
from __future__ import annotations

import math

from .building_kit import add_beam
from .props import along, person, shade
from .shaders import plaster, speckle_shader
from .solids import Frame, add_block, add_face, add_frustum, add_spheroid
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


def statue(model, fr: Frame, at, z, *, h, colour, pose="standing", turn=0.0,
           hair=None):
    """A figure `h` high looking `turn` degrees from the front: `standing`
    in a robe with a load on its shoulder, `sitting`, a `bust`, or a
    `stone` on another."""
    f = along(fr, *at, turn)
    stone = speckle_shader(colour)

    def limb(a, b, w):
        add_beam(model, f.world(*(h * v for v in a[:2]), z + h * a[2]),
                 f.world(*(h * v for v in b[:2]), z + h * b[2]), h * w, colour)

    def part(s, p, r0, r1, z0, z1):
        add_frustum(model, f, h * s, h * p, h * r0, h * r1, z + h * z0,
                    z + h * z1, colour, n=10, side_shader=stone)

    def ball(s, p, up, r, c=colour, rise=1.2):
        add_spheroid(model, f, h * s, h * p, z + h * up, h * r, c, rise=rise,
                     rings=6, n=10, shader=speckle_shader(c))
    if pose == "standing":
        part(0, 0, 0.11, 0.09, 0.0, 0.08)
        for p in (-0.045, 0.05):
            part(0.01, p, 0.05, 0.065, 0.06, 0.42)
        part(-0.02, 0, 0.125, 0.1, 0.2, 0.5)
        part(0, 0, 0.1, 0.13, 0.48, 0.72)
        part(0, 0, 0.13, 0.045, 0.72, 0.8)
        ball(0.01, 0, 0.88, 0.068)
        part(0, 0, 0.075, 0.02, 0.92, 1.0)
        # An arm on the belt, the other holds the load on the shoulder.
        limb((0, -0.11, 0.73), (0.03, -0.135, 0.56), 0.06)
        limb((0.03, -0.135, 0.56), (0.12, -0.02, 0.52), 0.055)
        limb((0, 0.11, 0.73), (0.06, 0.14, 0.62), 0.06)
        limb((0.06, 0.14, 0.62), (0.05, 0.13, 0.82), 0.055)
        part(0, 0.13, 0.05, 0.06, 0.78, 0.95)
        limb((-0.1, 0.1, 0.75), (-0.13, 0.1, 0.1), 0.09)
    elif pose == "sitting":
        ball(0.1, 0, 0.12, 0.3, rise=0.5)
        part(-0.05, 0, 0.17, 0.13, 0.1, 0.6)
        limb((0, -0.14, 0.55), (0.2, -0.08, 0.28), 0.07)
        limb((0, 0.14, 0.55), (0.2, 0.08, 0.28), 0.07)
        ball(-0.02, 0, 0.8, 0.13, (228, 190, 160))
        ball(-0.06, 0, 0.85, 0.15, hair or shade(colour, 0.8))
    elif pose == "bust":
        part(0, 0, 0.2, 0.27, 0.0, 0.18)
        ball(0, 0, 0.26, 0.33, rise=0.62)
        part(0, 0, 0.13, 0.11, 0.35, 0.6)
        ball(0.03, 0, 0.74, 0.19, rise=1.3)
        ball(-0.04, 0, 0.82, 0.2, hair or shade(colour, 0.85), rise=0.95)
        limb((0.2, 0, 0.7), (0.25, 0, 0.66), 0.06)
    elif pose == "stone":
        part(0, 0, 0.17, 0.14, 0.0, 0.5)
        part(0.01, 0.02, 0.2, 0.42, 0.45, 0.68)
        part(0.01, 0.02, 0.44, 0.36, 0.68, 1.0)
        for s, p, r in ((0.26, 0.2, 0.15), (-0.16, 0.3, 0.13),
                        (0.16, -0.28, 0.14)):
            ball(s, p, 0.86, r, rise=0.8)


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


KINDS = {f.__name__: f for f in (crane, statue, balloon, awning, crowd,
                                 posts)}
LENGTHS = {"z", "h", "r", "w", "jib", "back", "hook", "size", "rise", "at"}


def thing(model, fr: Frame, spec: dict, tile: float) -> None:
    """The one `spec` describes, `tile` of the model a side of pak128's."""
    def scaled(k, v):
        if k not in LENGTHS:
            return v
        return [tile * x for x in v] if isinstance(v, list) else tile * v
    how = {k: scaled(k, v) for k, v in spec.items() if k != "kind"}
    KINDS[spec["kind"]](model, fr, how.pop("at"), how.pop("z", 0.0), **how)
