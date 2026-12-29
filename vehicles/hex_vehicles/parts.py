"""A vehicle as a list of parts, all of one kind: a hull between two
cross-sections.  A bonnet, a window, a lamp and a wheel differ only in
their numbers; a window is a box a little wider than the wall it is on.

All is in pixels of pak128's side view, where the numbers can be read off.
Where a side view is longer than the views along the track, those are right:
they go with the `length` in the `.dat`, by which the engine couples.
A paint of several shades is of grains.
`named.py` makes them of the words of a description.
"""
from __future__ import annotations

import math
from functools import lru_cache
from itertools import product
from random import Random
from typing import NamedTuple

import numpy as np

from tools.threed.render import ELEV, PIXELS_PER_UNIT
from tools.threed.special_colours import lit
from tools.threed.sprite_kit import Body

# A pixel of the side view along, across and up, in world units.
PIXEL = np.array([1.0, 1.0, 1 / math.cos(ELEV)]) / float(PIXELS_PER_UNIT)
SPOKE = 0.5             # darker, what one sees between two of them
DEPTH = 0.25            # of the shade on a wall, in shares of its paint
PALE = 200              # from here on a paint is a light one
GRAIN = 1.2 / float(PIXELS_PER_UNIT)


class Part(NamedTuple):
    """A hull from its `back` to its `front`, a cross-section each, `(s,
    width, bottom, top)`, `s` forwards from the point the engine moves.  Its
    `paint` is a name until `named.painted_parts` looks it up.  What it has
    besides, `more`:

    `r`       how round its long edges are, from 0, a box, to 1
    `corner`  to how many points a round edge is drawn, 2 if not said
    `top`     the share of its width that it has at the top, 1 if not said
    `arch`    it is a vault from edge to edge, of which it is this share
    `p`       how far from the middle it is, one on either side; a pair if
              not as far at its back as at its front
    `only`    1 or -1 of these, the one on the left or on the right
    `wheel`   it is round seen from the side
    `spokes`  its faces are cut like a cake, every other piece in shade
    `vessel`  it is round from everywhere, a "ball", a "can" if as wide below
              as in the middle, a "pipe" if as wide above too
    `plate`   it is so thick, or a pair, a wing or a fin from its root to its
              tip, each `(s, chord, p, z)`, `s` that of its leading edge
    `light`   it is a lamp there, a pixel in every view, that shines
              forwards, 1, or back, -1, or all round, 0
    `word`    it is a word on the flank `p` from the middle, not a hull
    """
    paint: object
    back: tuple
    front: tuple
    more: dict

    def but(self, **more) -> Part:
        """The same with other options."""
        return self._replace(more=self.more | more)

    def moved(self, along=0.0, up=0.0) -> Part:
        back, front = ((s + along, wide, low + up, high + up)
                       for s, wide, low, high in (self.back, self.front))
        return self._replace(back=back, front=front)


def hull(paint, back, front, **more) -> Part:
    return Part(paint, (*back,), (*front,), more)


def box(paint, s0, s1, wide, z0, z1, **more):
    return hull(paint, (s0, wide, z0, z1), (s1, wide, z0, z1), **more)


def vessel(paint, s, long, wide, z0, z1, kind="ball", **more):
    return box(paint, s - long / 2, s + long / 2, wide, z0, z1, vessel=kind,
               **more)


def pair(k) -> dict:
    """Of what may stand one in the middle or two `apart`: how far `p` they
    are from there."""
    return {"p": k["apart"] / 2} if "apart" in k else {}


def text(paint, word, s, z, p, **more):
    """The `word` along both sides, its middle at `s`, its foot at `z`."""
    return box(paint, s, s, 0, z, z, word=word, p=p, **more)


def lamp(paint, s, z, way=0, **more):
    return box(f"{paint} lamp", s, s, 0, z, z, light=way, **more)


def axles(s, d, p, paints=("tyre", "hub"), tread=1, **hub):
    """Wheels `d` high about `s`, one `p` from the middle on either side,
    their tyre as thick as the `tread`, and what more there is of the
    `hub`."""
    return [box(paint, s - d / 2 + less, s + d / 2 - less, 1, less, d - less,
                p=p + 0.1 * i, wheel=True, **more)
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


def plate(root, tip, thick):
    """The rings of a wing at its ends, `thick` across the way it goes."""
    out, up = np.subtract(tip, root)[2:] / math.hypot(
        *np.subtract(tip, root)[2:])
    return np.stack([[(s - back * chord, p - way * t / 2 * up,
                       z + way * t / 2 * out)
                      for back, way in ((0, -1), (1, -1), (1, 1), (0, 1))]
                     for (s, chord, p, z), t in zip(
                         (root, tip), np.broadcast_to(thick, 2))])


def hulls(part) -> list[np.ndarray]:
    """The rings of points of each solid of a part, in world units:
    `(rings, points, 3)`, two rings but of a vessel."""
    _, *sections, more = part
    if "plate" in more:
        return [plate(*sections, more["plate"]) * PIXEL]
    out = []
    sides = (more["only"],) if "only" in more else (1, -1)
    for p in [way * np.array(more["p"]) for way in sides] \
            if "p" in more else (0.0,):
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
        out.append(np.stack(rings) * PIXEL)
    return out


def heap(m: Body, back, front, shades, pick: Random) -> None:
    """A hull of coal or the like: grains of all its `shades`."""
    middle = (back.mean(0) + front.mean(0)) / 2
    for corners in zip(back, np.roll(back, -1, 0), front,
                       np.roll(front, -1, 0)):
        a, b, c, d = corners
        rows, columns = (max(round(float(np.abs(way).max()) / GRAIN), 1)
                         for way in (c - a, b - a))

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
    """Add `parts`, each with its paint itself in place of the name."""
    pick = Random(1)
    for part in parts:
        paint, more = part.paint, part.more
        for rings in hulls(part):
            back, front = rings[0], rings[-1]
            if "word" in more:
                m.write(more["word"], *back[0], paint)
            elif "light" in more:
                m.lamp(back[0], more["light"], paint)
            elif "vessel" in more:
                for low, high in zip(rings, rings[1:]):
                    for a, b, c, d in zip(low, np.roll(low, -1, 0),
                                          np.roll(high, -1, 0), high):
                        m.face([a, b, c, d], paint, (back + front).mean(0)
                               / 2)
            elif "spokes" in more:
                spokes(m, back, front, paint)
            elif np.ndim(paint) > 1:
                heap(m, back, front, paint, pick)
            else:
                m.solid(back, front, paint)
                for i in range(1, len(back) - 1):
                    m.face(back[[0, i, i + 1]], paint, front.mean(0))


def sunlight(paint, own, normal, sun):
    """The light on a vehicle, `Body.shown`: a wall square to the camera is
    as painted.  Between the sunny side and the one in shade lies `DEPTH`:
    a light paint loses it in the shade and a black one gains it in the sun,
    as pak128 drew them, so that white does not burn out nor black drown."""
    x, y, z = normal
    flat = math.hypot(x, y)
    if flat < 1e-6:
        return lit(paint, 1.0)
    towards = -(x * sun[0] + y * sun[1]) / flat / math.hypot(*sun[:2])
    pale = min(sum(paint) / 3 / PALE, 1.0)
    half = math.sqrt(0.5)       # of the way: a wall square to the camera
    wall = DEPTH * (pale * min(max(towards, 0.0) / half - 1.0, 0.0)
                    + (1.0 - pale) * max(towards - half, 0.0) / (1.0 - half))
    share = 1.0 + wall * (1.0 - max(z, 0.0))
    return lit(paint, share)
