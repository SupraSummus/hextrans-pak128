"""The ends of the cars of the Wuppertal Suspension Railway.  Their sides are
measured, but pak128 has no view along the rail to measure an end in, only
glimpses of it from the corners.  So each is written as in `parts.py`: a
driver's front, its stripes those of the side, or the bellows between the
sections of a train."""
from __future__ import annotations

from tools.threed.sprite_kit import Body

from . import body
from .parts import PIXEL, box, hull, put

GLASS = (86, 100, 110)
ROOF = (128, 128, 64)
# A stripe is its paint and the height it goes up to.
RED = (((190, 0, 0), 3), ((255, 184, 72), 4), ((255, 255, 160), 8.6),
       ((180, 0, 0), None))
BLUE = (((24, 92, 200), 3), ((204, 255, 120), 4), ((255, 255, 160), 8.6),
        ((20, 84, 184), None))
BROWN = (((104, 48, 8), 1), ((168, 72, 4), 8.6), ((104, 48, 8), None))
YELLOW = (((228, 160, 8), 1), ((255, 200, 48), None))


def front(stripes):
    """Rounded, with two windows."""
    def parts(inner, tip, wide, high):
        def layer(paint, z0, z1, less=0.0):
            ends = sorted([(inner, wide - less, z0, z1),
                           (tip, wide - less - 3, z0, z1)])
            return hull(paint, *ends)
        out, z = [layer(ROOF, high - 0.3, high + 0.1, 1.5)], 0
        for paint, top in stripes:
            out.append(layer(paint, z, top or high - 0.2))
            z = top
        return [*out, pair(GLASS, tip, 4.4, 7.8)]
    return parts


def pair(paint, tip, z0, z1):
    return box(paint, tip - 0.1, tip + 0.1, 2.6, z0, z1, p=1.7)


def cab(inner, tip, wide, high):
    """A driver's, with a window on either side and a crest over it."""
    at, (s0, s1) = (inner + tip) / 2, sorted((inner, tip))
    return [*front(YELLOW)(inner, tip, wide, high),
            pair((0, 40, 220), tip, 2, 3.6),
            box(GLASS, at - 1.6, at + 1.6, wide - 1, 4.4, 7.4),
            box((255, 180, 90), s0, s1, wide - 3, high, high + 1)]


def bellows(paint, edge):
    def parts(inner, tip, wide, high):
        s0, s1 = sorted((inner, tip))
        return [box(paint, s0, s1, wide - 2, -0.5, high - 2.2),
                box(edge, s0, s1, wide - 2, high - 2.4, high - 2)]
    return parts


GREY = bellows((128, 128, 128), (146, 146, 146))
VIOLET = bellows((92, 96, 164), (128, 128, 255))

# Of each car, its back and its front.
ENDS = {"yoshi_wup01": (VIOLET, cab), "yoshi_wup02": (VIOLET, VIOLET),
        "yoshi_wup03": (cab, VIOLET),
        "yoshi_wup1900": (front(BROWN),) * 2,
        "yoshi_wup1950": (front(RED),) * 2,
        "yoshi_wup196201": (GREY, front(RED)),
        "yoshi_wup196202": (GREY, GREY),
        "yoshi_wup196203": (front(RED), GREY),
        "yoshi_wup196501": (GREY, front(BLUE)),
        "yoshi_wup196502": (GREY, GREY),
        "yoshi_wup196503": (front(BLUE), GREY)}


def build(name: str, spec) -> Body:
    """A car: what is measured of it between the ends, and those."""
    first, *middle, last = spec["sections"]
    m = body.build({**spec, "sections": middle})
    size = spec["w"] / PIXEL[1], middle[0]["h"][0] / PIXEL[2]
    for end, (tip, inner) in zip(ENDS[name], (first["s"], last["s"][::-1])):
        put(m, end(inner / PIXEL[0], tip / PIXEL[0], *size))
    return m
