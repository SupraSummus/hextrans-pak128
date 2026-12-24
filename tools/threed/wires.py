"""Kit of what is strung along a way: catenaries, power lines, cables.

A thing beside a way is placed in the frame of the edge it is by
(`way.edge_frame`), so both tiles at the edge agree on where it stands.
"""
from __future__ import annotations

import math

import numpy as np

from .frame import Frame
from .viaduct import beam

WIRE = 0.006            # half a wire's thickness, a pixel on the hexes


def far_side(fr: Frame) -> int:
    """The sign of `p` on the side away from the camera, the west of a
    way along the view."""
    return -fr.front_sign() or (1 if fr.v[0] < 0 else -1)


def layer_at(fr: Frame, p: float) -> str:
    """The layer of what stands beside the way at `p`; beside a way
    along the view nothing hides a vehicle."""
    return "front" if p * fr.front_sign() > 0 else "back"


def bar(m, fr: Frame, a, b, half, colour, layer="back") -> None:
    """A beam between two `(s, p, z)` points."""
    beam(m, fr.world(*a), fr.world(*b), half, colour, layer)


def runs(a, b, pitch: float):
    """The pieces of the line from `a` to `b`, about `pitch` long."""
    a, b = np.array(a, float), np.array(b, float)
    n = max(1, round(math.hypot(*(b - a)) / pitch))
    pts = [a + (b - a) * k / n for k in range(n + 1)]
    return list(zip(pts, pts[1:]))


def piece(a, b) -> tuple[Frame, float]:
    """Frame along the line from `a` to `b`, and its length."""
    d = np.subtract(b, a)
    return Frame(tuple(d), origin=tuple(a)), math.hypot(*d)
