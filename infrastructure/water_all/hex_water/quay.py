"""What the harbours share: the quay on the shore tile, and the cranes,
rails and lamps on it.

A harbour is modelled on the plot of `tools/threed/plot.py`, the water
at `-p`.  The quay is ground and follows the tile, the houses on it do
not (`Shore`).  What stands on it is built from `z = 0`, its deck, and
lifted (`props.lifted`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from tools.threed.building_kit import add_beam
from tools.threed.plot import (
    APOTHEM, HEX_RING, PLOT, SQUARE_RING, Look, edges, guard, limb, shrunk)
from tools.threed.props import lifted, shade
from tools.threed.render import LIT, engine_z_per_step, unit
from tools.threed.solids import Frame, add_block, add_face, add_frustum
from tools.threed.special_colours import LAMPS
from tools.threed.textures import masonry, yard

LAMP = LAMPS[2]
STONE, COPING = (178, 173, 158), (188, 186, 168)
RAIL = (112, 108, 116)
IRON = (34, 32, 34)


@dataclass(frozen=True)
class Shore:
    """The shore tile: its outline in the plan, anticlockwise from the
    left end of its edge on the water, how high the land lies behind it
    and how far off the middle of the water tile is."""
    ring: list[tuple[float, float]]
    step: float
    pitch: float

    def foot(self, p):
        """Where the slope lies at a corner: of the narrow one, only the
        corners on the land side are up."""
        return self.step if p > 0.1 else 0.0

    def inner(self, t):
        """The outline drawn in by `t`."""
        return shrunk(self.ring, t)

    def upto(self, line, p0, side):
        """The part of an outline with `side * p >= side * p0`, one open
        line."""
        out = []
        n = len(line)
        for k in range(n):
            a, b = line[k], line[(k + 1) % n]
            if side * (a[1] - p0) >= 0:
                out.append(a)
            if (a[1] - p0) * (b[1] - p0) < 0:
                t = (p0 - a[1]) / (b[1] - a[1])
                out.append((a[0] + t * (b[0] - a[0]), p0))
        # Start it where the outline crosses `p0` into the part.
        first = next(k for k, q in enumerate(out)
                     if abs(q[1] - p0) < 1e-9
                     and abs(out[k - 1][1] - p0) < 1e-9)
        return out[first:] + out[:first]


HEX = Shore(HEX_RING, engine_z_per_step(1), 2 * APOTHEM)
# pak128's: a step is 16 px high, `z` as in `plot.py`.
SQUARE = Shore(SQUARE_RING, 16 / 63.5, 2 * PLOT)


def quay(model, fr: Frame, shore: Shore, look: Look, deck, *, wall=-0.02,
         rails=True, **paint):
    """The block of the quay, its foot on the slope: `deck` colours its
    top, `paint` goes to `textures.yard`; round the land side from `wall`
    on stands a parapet, along the water rails."""
    for a, b in edges(list(shore.ring)):
        run = (b[0] - a[0], b[1] - a[1])
        f = Frame((fr.u[0] * run[0] + fr.v[0] * run[1],
                   fr.u[1] * run[0] + fr.v[1] * run[1]))
        add_face(model, [fr.world(*a, shore.foot(a[1])),
                         fr.world(*b, shore.foot(b[1])),
                         fr.world(*b, shore.step), fr.world(*a, shore.step)],
                 STONE, outward=fr.world(0, 0, 0),
                 shader=masonry(f, STONE, h=0.072, w=0.2, vary=0.16,
                                joint=0.92))
    top = [fr.world(s, p, shore.step) for s, p in shore.ring]
    floor = yard(fr, look.lawn(deck), **paint)
    for k in range(1, len(top) - 1, 2):
        add_face(model, [top[0], top[k], top[k + 1],
                         top[min(k + 2, len(top) - 1)]], deck,
                 outward=fr.world(0, 0, -1), shader=floor)

    def on_top(m):
        out, inn = (shore.upto(line, wall, 1)
                    for line in (list(shore.ring), shore.inner(0.05)))
        for (a, b), (c, d) in zip(zip(out, out[1:]), zip(inn, inn[1:])):
            curb(m, fr, (a, b, d, c), 0.0, 0.13, look.roof(COPING))
        line = shore.upto(shore.inner(0.02), wall, -1)
        if rails:
            guard(m, fr, line, 0.0, 0.1, RAIL, step=0.13, closed=False)
        for a, b in zip(line, line[1:]):
            limb(m, fr, [(*a, 0.004), (*b, 0.004)], 0.014, IRON)
    lifted(model, shore.step, on_top)


def curb(model, fr: Frame, poly, z0, z1, top):
    """A stretch of parapet over the plan `poly`, its outer face first,
    over a pale and a dark line."""
    a, b, c, d = poly
    inside = fr.world(*np.mean(poly, axis=0), (z0 + z1) / 2)

    def face(p, q, lo, hi, colour):
        add_face(model, [fr.world(*p, lo), fr.world(*q, lo),
                         fr.world(*q, hi), fr.world(*p, hi)], colour,
                 outward=inside)
    for lo, hi, colour in ((z0, z0 + 0.018, IRON),
                           (z0 + 0.018, z0 + 0.04, (226, 226, 206)),
                           (z0 + 0.04, z1, (178, 174, 158))):
        face(a, b, lo, hi, colour)
    for p, q in ((b, c), (c, d), (d, a)):
        face(p, q, z0, z1, (178, 174, 158))
    add_face(model, [fr.world(*q, z1) for q in poly], top, outward=inside)


def buoys(model, fr: Frame, shore: Shore):
    """A lit buoy at each corner of the water tile."""
    for s, p in shore.inner(0.05):
        p -= shore.pitch
        add_frustum(model, fr, s, p, 0.022, 0.014, 0.0, 0.04, (196, 34, 70),
                    n=6)
        add_frustum(model, fr, s, p, 0.01, 0.01, 0.04, 0.07, LAMP, n=4,
                    material=LIT)


def lamp(model, fr: Frame, s, p, z=0.0, h=0.17, *, a=(-1, 0)):
    """A dark post `h` high on `z`, its lamp on the side `a`."""
    limb(model, fr, [(s, p, z), (s, p, z + h)], 0.017, IRON)
    ds, dp = a[0] * 0.02, a[1] * 0.02
    add_block(model, fr, s + ds - 0.014, s + ds + 0.014, p + dp - 0.014,
              p + dp + 0.014, z + h - 0.008, z + h + 0.01, LAMP,
              material=LIT)


def lattice(model, a, b, w, colour, *, bar=0.012, pitch=0.08):
    """Two chords and zigzag braces from `a` to `b`, `w` apart in the
    level across them."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    side = np.cross(d, (0.0, 0.0, 1.0))
    if math.hypot(*side) < 1e-6:
        side = np.array((1.0, 0.0, 0.0))
    side = unit(side) * w / 2
    for o in (side, -side):
        add_beam(model, a + o, b + o, bar, colour)
    n = max(2, round(math.hypot(*d) / pitch))
    for k in range(n):
        sign = 1 if k % 2 else -1
        add_beam(model, a + d * k / n + sign * side,
                 a + d * (k + 1) / n - sign * side, bar * 0.7,
                 shade(colour, 0.85))


def slewing_crane(model, fr: Frame, s, p, post, k, colour, tip, *,
                  mast=IRON, foot=0.0):
    """A crane on a post `post` high: a platform along `s` with an
    A-frame over its middle and a counterweight at `+s`, the lattice jib
    from its other end up to `tip`, `(s, p, z)`.  `k` scales it."""
    dark = shade(colour, 0.7)
    add_frustum(model, fr, s, p, 0.05 * k, 0.045 * k, foot, post, mast, n=8)
    add_block(model, fr, s - 0.05 * k, s + 0.05 * k, p - 0.05 * k,
              p + 0.05 * k, post - 0.05 * k, post, dark)
    z = post + 0.05 * k
    add_block(model, fr, s - 0.13 * k, s + 0.08 * k, p - 0.07 * k,
              p + 0.07 * k, post, z, colour)
    add_block(model, fr, s + 0.08 * k, s + 0.27 * k, p - 0.05 * k,
              p + 0.05 * k, z, z + 0.04 * k, colour)
    add_block(model, fr, s - 0.12 * k, s - 0.02 * k, p - 0.05 * k,
              p + 0.03 * k, z, z + 0.09 * k, shade(colour, 0.85))
    top = (s + 0.1 * k, p, post + 0.62 * k)
    for q in (-0.055 * k, 0.055 * k):
        for r in (-0.05, 0.25):
            limb(model, fr, [(s + r * k, p + q, z),
                             (top[0], p + q * 0.3, top[2])], 0.022 * k,
                 colour)
        for h in (0.35, 0.65):      # rungs between the legs
            limb(model, fr, [
                (s - 0.05 * k + 0.15 * k * h, p + q * (1 - 0.7 * h),
                 z + (top[2] - z) * h),
                (s + 0.25 * k - 0.15 * k * h, p + q * (1 - 0.7 * h),
                 z + (top[2] - z) * h)], 0.013 * k, dark)
    add_block(model, fr, top[0] - 0.03 * k, top[0] + 0.03 * k, p - 0.03 * k,
              p + 0.03 * k, top[2] - 0.02 * k, top[2] + 0.02 * k, colour)
    lattice(model, fr.world(s - 0.12 * k, p, z), fr.world(*tip), 0.06 * k,
            colour, bar=0.015 * k + 0.003, pitch=0.09 * k)
    limb(model, fr, [top, tip], 0.006, dark)
