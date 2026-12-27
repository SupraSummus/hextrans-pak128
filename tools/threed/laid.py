"""What roofs and yards are laid with, as pak128 draws it: a shader
`laid(frame, colour)` each.

The frame of a slope lies on its eaves, `s` along them (`slope`).
Sizes are in pixels of the drawing, `PX` along the ground and `UP` upwards.
`slabs` and `stones` are only the light and dark of a paving at `(s, p)`,
for `textures.yard` to paint over.
"""
from __future__ import annotations

import numpy as np

from .frame import PLOT, Frame
from .hex_synth import hash_noise01
from .render import ELEV, PIXELS_PER_UNIT
from .solids import add_face
from .special_colours import grained
from .textures import _cells, cloud

PX = 2 * PLOT / 64
UP = float(2 * PLOT / (PIXELS_PER_UNIT * np.cos(ELEV)))
GRAIN = 24              # from the darkest speck to the palest


def speckled(colour, k, sx, sy):
    """`colour` times `k`, grained as much where it is dark as where it is
    pale."""
    n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32)) - 0.5
    return grained(colour, k + GRAIN * n / max(*colour, GRAIN)), \
        np.ones(len(n), bool)


def courses(p, wz, high):
    """The number of each course, `high` along the slope, and how far up it."""
    row, rest = np.divmod(np.abs(p) / PX + wz / UP, high)
    return row.astype(np.uint32), rest / high


def pitched(shader):
    """For a slope, whose courses lie as close however steep it is."""
    shader.wants_z = True
    return shader


def slope(model, points, colour, laid, *, inside, **kw):
    """A slope through world `points`, the first two its eaves."""
    (x0, y0, _), (x1, y1, _) = points[:2]
    fr = Frame((x1 - x0, y1 - y0), (x0, y0))
    add_face(model, points, colour, outward=inside, shader=laid(fr, colour),
             **kw)


def hipped(model, low, high, colour, laid):
    """The slopes between two rings of world points, the eaves `low`."""
    inside = np.mean(low, axis=0)
    for a, b, c, d in zip(low, low[1:] + low[:1], high[1:] + high[:1], high):
        slope(model, [a, b, c, d], colour, laid, inside=inside)


def slates(fr: Frame, colour):
    """Small ones, whose courses hardly show from afar."""
    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        k = 0.93 + 0.1 * cloud(s, p, 0.3)
        k[courses(p, wz, 3)[1] > 0.7] *= 0.93
        return speckled(colour, k, sx, sy)
    return pitched(shader)


def tiles(fr: Frame, colour):
    """Large ones: every course throws a shadow on the next."""
    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        k = 1 + 0.1 * cloud(s, p, 0.3)
        k[courses(p, wz, 4.5)[1] > 0.65] *= 0.7
        return speckled(colour, k, sx, sy)
    return pitched(shader)


def shingles(fr: Frame, colour):
    """Of wood or stone, or old tiles, no two alike."""
    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        row, high = courses(p, wz, 3)
        one = np.floor(s / (2 * PX) + 0.4 * (row % 3) + 99).astype(np.uint32)
        k = 0.82 + 0.4 * hash_noise01(one, row)
        k[high > 0.65] *= 0.85
        return speckled(colour, k, sx, sy)
    return pitched(shader)


def sheets(fr: Frame, colour):
    """Corrugated iron, some lengths of it rustier or newer."""
    colour = np.array(colour, float)

    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        length = np.floor(s / (6 * PX) + 99).astype(np.uint32)
        k = 0.82 + 0.3 * hash_noise01(length, length // 5)
        k[s / (2 * PX) % 1 > 0.5] *= 0.9
        rust = 0.1 * hash_noise01(length + 7, length // 3) - 0.05
        return colour * (k[:, None] + rust[:, None] * (1, 0, -1)), \
            np.ones(len(s), bool)
    return shader


def gravel(fr: Frame, colour):
    """A flat roof of tar and gravel, worn and stained."""
    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        return speckled(colour, 0.84 + 0.32 * cloud(s, p, 8 * PX), sx, sy)
    return shader


def slabs(s, p):
    """Square ones, four pixels wide, with dark joints."""
    k = 1.05 + 0.1 * cloud(s, p, 8 * PX)
    k[(s / PX % 4 < 1) | (p / PX % 4 < 1)] *= 0.75
    return k


def stones(s, p):
    """Cobbles, no two alike."""
    return 0.62 + 0.76 * _cells(p / PX / 1.3, s / PX / 1.3)


def flags(fr: Frame, colour):
    """A terrace of `slabs`."""
    def shader(wx, wy, sx, sy):
        return speckled(colour, slabs(*fr.local(wx, wy)), sx, sy)
    return shader


def cobbles(fr: Frame, colour):
    """A yard of `stones`."""
    colour = np.array(colour, float)

    def shader(wx, wy, sx, sy):
        k = stones(*fr.local(wx, wy))
        return colour * k[:, None], np.ones(len(k), bool)
    return shader


def smooth(fr: Frame, colour):
    """Sheet metal or glass, that the weather has hardly stained."""
    def shader(wx, wy, sx, sy):
        k = 0.95 + 0.1 * cloud(*fr.local(wx, wy), 8 * PX)
        return grained(colour, k), np.ones(len(k), bool)
    return shader


ROOFS = {f.__name__: f for f in (slates, tiles, shingles, sheets)}
