"""A vehicle as a list of parts, all of one kind: a hull between two
cross-sections.  A bonnet, a window, a lamp and a wheel differ only in
their numbers; a window is a box a little wider than the wall it is on.

A part is `[paint, back, front]`, with a dict of what it has besides:

`paint`         its number among the paints of the vehicle
`back`, `front` a cross-section each, `[s, width, bottom, top]`, `s`
                forwards from the point the engine moves
`r`             how round its long edges are, from 0, a box, to 1
`corner`        to how many points a round edge is drawn, 2 if not said
`top`           the share of its width that it has at the top, 1 if not said
`arch`          it is a vault from edge to edge, of which it is this share
`p`             how far from the middle it is, one on either side; a pair
                if not as far at its back as at its front
`only`          1 or -1 of these, the one on the left or on the right
`row`           `[n, step]`: so many, so far from one another along `s`
`wheel`         it is round seen from the side
`spokes`        its faces are cut like a cake, every other piece in shade
`vessel`        it is round from everywhere, with a paint of several shades
                from dark to light; "can" if as wide below as in the middle,
                "pipe" if as wide above too
`word`          it is a word on the flank `p` from the middle, not a hull

in pixels of pak128's side view, where the numbers can be read off.
A paint of several shades is of grains.
`shapes.py` says which vehicles have which.
"""
from __future__ import annotations

import math
from functools import lru_cache
from itertools import product
from random import Random

import numpy as np

from tools.threed.render import ELEV, PIXELS_PER_UNIT
from tools.threed.special_colours import lit
from tools.threed.sprite_kit import Body, Shades

from .body import sunlight

# A pixel of the side view along, across and up, in world units.
PIXEL = np.array([1.0, 1.0, 1 / math.cos(ELEV)]) / float(PIXELS_PER_UNIT)
SPOKE = 0.5             # darker, what one sees between two of them
GRAIN = 1.2 / float(PIXELS_PER_UNIT)


def hull(paint, back, front, **more):
    return [paint, [*back], [*front], more]


def box(paint, s0, s1, wide, z0, z1, **more):
    return hull(paint, (s0, wide, z0, z1), (s1, wide, z0, z1), **more)


def vessel(paint, s, long, wide, z0, z1, kind="ball", **more):
    return box(paint, s - long / 2, s + long / 2, wide, z0, z1, vessel=kind,
               **more)


def text(paint, word, s, z, p, **more):
    """The `word` along both sides, its middle at `s`, its foot at `z`."""
    return box(paint, s, s, 0, z, z, word=word, p=p, **more)


def axles(s, d, p, row=(1, 0), paints=("tyre", "hub"), tread=1, **hub):
    """Wheels `d` high about `s`, one `p` from the middle on either side,
    their tyre as thick as the `tread`, and what more there is of the
    `hub`."""
    return [box(paint, s - d / 2 + less, s + d / 2 - less, 1, less, d - less,
                p=p + 0.1 * i, wheel=True, row=row, **more)
            for i, (paint, more) in enumerate(zip(paints, ({}, hub)))
            for less in [i * tread]]


@lru_cache(None)
def outline(r: float, corner=2) -> np.ndarray:
    """A square from -1 to 1, its corners rounded by the share `r`, each to
    so many points."""
    if not r:
        return np.array([(1, -1), (1, 1), (-1, 1), (-1, -1)], float)
    turns = [math.pi * (q / 2 - 0.5 + t) for q in range(4)
             for t in ((i + 0.5) / corner / 2 for i in range(corner))]
    square = np.repeat([(1, -1), (1, 1), (-1, 1), (-1, -1)], corner, 0)
    return (1 - r) * square + r * np.array([(math.cos(t), math.sin(t))
                                            for t in turns])


FACETS = np.linspace(1, -1, 8)      # the edges of a vault's, across it


@lru_cache(None)
def vault(share: float) -> np.ndarray:
    """The `share` in the middle of an arch from -1 to 1 across and up."""
    y = np.array([share, *(q for q in FACETS if abs(q) < share), -share])
    z = np.interp(y, FACETS[::-1], 1 - FACETS ** 2)
    return np.array([(share, -1), *zip(y, 2 * z - 1), (-share, -1)])


def globe(back, front, p, kind) -> list[np.ndarray]:
    """The rings of a vessel, from its foot up."""
    (s0, w, z0, z1), (s1, *_) = back, front
    turns, ups = np.linspace(0, math.tau, 21)[:-1], \
        np.linspace(-math.pi / 2, math.pi / 2, 13)
    return [np.stack([(s0 + s1) / 2 + (s1 - s0) / 2 * out * np.cos(turns),
                      p + w / 2 * out * np.sin(turns),
                      np.full(len(turns), (z0 + z1) / 2
                              + (z1 - z0) / 2 * math.sin(up))], -1)
            for up in ups for out in [1.0 if up < {"can": 0, "pipe": ups[-1]}
                                      .get(kind, -math.pi) else math.cos(up)]]


def hulls(part) -> list[np.ndarray]:
    """The rings of points of each solid of a part, in world units:
    `(rings, points, 3)`, two rings but of a vessel."""
    _, *sections, more = part if isinstance(part[-1], dict) else (*part, {})
    many, step = more.get("row", (1, 0))
    out = []
    sides = (more["only"],) if "only" in more else (1, -1)
    for p, k in product([way * np.array(more["p"]) for way in sides]
                        if "p" in more else (0.0,), range(many)):
        p0, p1 = np.broadcast_to(p, 2)
        if more.get("wheel"):
            (s0, w, z0, z1), (s1, *_) = sections
            y, z = outline(1.0, more.get("corner", 2)).T
            rings = [np.stack([(s0 + s1) / 2 + (s1 - s0) / 2 * y,
                               np.full(len(y), p + side * w / 2),
                               (z0 + z1) / 2 + (z1 - z0) / 2 * z], -1)
                     for side in (-1, 1)]
        elif "vessel" in more:
            rings = globe(*sections, p, more["vessel"])
        else:
            y, z = (vault(more["arch"]) if "arch" in more else outline(
                more.get("r", 0), more.get("corner", 2))).T
            y = np.where(z > 0, more.get("top", 1), 1) * y
            rings = [np.stack([np.full(len(y), float(s)), q + w / 2 * y,
                               (z0 + z1) / 2 + (z1 - z0) / 2 * z], -1)
                     for q, (s, w, z0, z1) in zip((p0, p1), sections)]
        out.append((np.stack(rings) + (k * step, 0, 0)) * PIXEL)
    return out


def heap(m: Body, back, front, shades, pick: Random, boards) -> None:
    """A hull of coal or the like: grains of all its `shades`, or `boards`
    from its back to its front."""
    middle = (back.mean(0) + front.mean(0)) / 2
    for corners in zip(back, np.roll(back, -1, 0), front,
                       np.roll(front, -1, 0)):
        a, b, c, d = corners
        rows, columns = (max(round(float(np.abs(way).max()) / GRAIN), 1)
                         for way in (c - a, b - a))
        rows = 1 if boards else rows

        def at(i, k):
            u, v = i / rows, k / columns
            return (1 - u) * ((1 - v) * a + v * b) + u * ((1 - v) * c + v * d)
        for i, k in product(range(rows), range(columns)):
            m.face([at(i, k), at(i, k + 1), at(i + 1, k + 1), at(i + 1, k)],
                   pick.choice(shades), middle)
    for ring in (back, front):
        for i in range(1, len(ring) - 1):
            m.face(ring[[0, i, i + 1]], shades[len(shades) // 2], middle)


def spokes(m: Body, back, front, paint) -> None:
    """A wheel, every other piece of its faces in shade."""
    if np.ndim(paint) > 1:
        paint = paint[len(paint) // 2]
    middle = (back.mean(0) + front.mean(0)) / 2
    for i in range(len(back)):
        a, b, c, d = back[i - 1], back[i], front[i], front[i - 1]
        m.face([a, b, c, d], paint, middle)
        for ring, edge in ((back, (a, b)), (front, (d, c))):
            m.face([ring.mean(0), *edge], lit(paint, 1 - SPOKE * (i % 2)),
                   middle)


def put(m: Body, parts) -> None:
    """Add `parts`, each with its paint itself in place of a number."""
    pick = Random(1)
    for part in parts:
        paint = part[0]
        word = part[-1].get("word") if isinstance(part[-1], dict) else None
        for rings in hulls(part):
            back, front = rings[0], rings[-1]
            if word:
                m.write(word, *back[0], paint)
                continue
            if len(rings) > 2:
                shades = Shades(map(tuple, paint)) if np.ndim(paint) > 1 \
                    else paint
                for low, high in zip(rings, rings[1:]):
                    for a, b, c, d in zip(low, np.roll(low, -1, 0),
                                          np.roll(high, -1, 0), high):
                        m.face([a, b, c, d], shades, (back + front).mean(0)
                               / 2)
                continue
            if isinstance(part[-1], dict) and "spokes" in part[-1]:
                spokes(m, back, front, paint)
                continue
            if np.ndim(paint) > 1:
                heap(m, back, front, paint, pick,
                     "boards" in part[-1])
                continue
            m.solid(back, front, paint)
            for i in range(1, len(back) - 1):
                m.face(back[[0, i, i + 1]], paint, front.mean(0))


def build(spec) -> Body:
    """The model of a `spec`: its `light`, its `parts` and their `paints`."""
    m = Body()
    m.shown = sunlight(spec["light"])
    put(m, [[spec["paints"][name], *part] for name, *part in spec["parts"]])
    return m
