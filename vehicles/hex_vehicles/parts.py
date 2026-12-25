"""A vehicle as a list of parts, all of one kind: a hull between two
cross-sections.  A bonnet, a window, a lamp and a wheel differ only in
their numbers; a window is a box a little wider than the wall it is on.

A part is `[paint, back, front]`, with a dict of what it has besides:

`paint`         its number among the paints of the vehicle
`back`, `front` a cross-section each, `[s, width, bottom, top]`, `s`
                forwards from the point the engine moves
`r`             how round its long edges are, from 0, a box, to 1
`p`             how far from the middle it is, one on either side
`row`           `[n, step]`: so many, so far from one another along `s`
`wheel`         it is round seen from the side

in pixels of pak128's side view, where the numbers can be read off.
`shapes.py` says which vehicles have which.
"""
from __future__ import annotations

import math
from functools import lru_cache
from itertools import product

import numpy as np

from tools.threed.render import ELEV, PIXELS_PER_UNIT
from tools.threed.sprite_kit import Body

from .body import sunlight

# A pixel of the side view along, across and up, in world units.
PIXEL = np.array([1.0, 1.0, 1 / math.cos(ELEV)]) / float(PIXELS_PER_UNIT)


def hull(paint, back, front, **more):
    return [paint, [*back], [*front], more]


def box(paint, s0, s1, wide, z0, z1, **more):
    return hull(paint, (s0, wide, z0, z1), (s1, wide, z0, z1), **more)


def axles(s, d, p, row=(1, 0)):
    """Wheels `d` high about `s`, one `p` from the middle on either side."""
    return [box("tyre", s - d / 2, s + d / 2, 1, 0, d, p=p, wheel=True,
                row=row),
            box("hub", s - d / 2 + 1, s + d / 2 - 1, 1, 1, d - 1, p=p + 0.1,
                wheel=True, row=row)]


@lru_cache(None)
def outline(r: float) -> np.ndarray:
    """A square from -1 to 1, its corners rounded by the share `r`."""
    if not r:
        return np.array([(1, -1), (1, 1), (-1, 1), (-1, -1)], float)
    turns = [math.pi * (q / 2 - 0.5 + t) for q in range(4)
             for t in (1 / 8, 3 / 8)]
    corner = np.repeat([(1, -1), (1, 1), (-1, 1), (-1, -1)], 2, 0)
    return (1 - r) * corner + r * np.array([(math.cos(t), math.sin(t))
                                            for t in turns])


def hulls(part) -> list[np.ndarray]:
    """Two rings of as many points for each solid of a part, in world
    units: `(2, points, 3)`."""
    _, *sections, more = part if isinstance(part[-1], dict) else (*part, {})
    many, step = more.get("row", (1, 0))
    out = []
    for p, k in product((more["p"], -more["p"]) if "p" in more else (0.0,),
                        range(many)):
        if more.get("wheel"):
            (s0, w, z0, z1), (s1, *_) = sections
            y, z = outline(1.0).T
            rings = [np.stack([(s0 + s1) / 2 + (s1 - s0) / 2 * y,
                               np.full(len(y), p + side * w / 2),
                               (z0 + z1) / 2 + (z1 - z0) / 2 * z], -1)
                     for side in (-1, 1)]
        else:
            y, z = outline(more.get("r", 0)).T
            rings = [np.stack([np.full(len(y), float(s)), p + w / 2 * y,
                               (z0 + z1) / 2 + (z1 - z0) / 2 * z], -1)
                     for s, w, z0, z1 in sections]
        out.append((np.stack(rings) + (k * step, 0, 0)) * PIXEL)
    return out


def build(spec) -> Body:
    """The model of a `spec`: its `light`, its `parts` and their `paints`."""
    m, paints = Body(), spec["paints"]
    m.shown = sunlight(spec["light"])
    for part in spec["parts"]:
        for back, front in hulls(part):
            paint, n = paints[part[0]], len(back)
            m.solid(back, front, paint)
            for i in range(1, n - 1):
                m.face(back[[0, i, i + 1]], paint, front.mean(0))
    return m
