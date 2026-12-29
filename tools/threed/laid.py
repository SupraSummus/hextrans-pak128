"""What roofs, walls and yards are laid with, as pak128 draws it: a shader
`laid(frame, colour)` each.

The frame of a slope lies on its eaves, `s` along them (`slope`).
Sizes are in pixels of the drawing, `PX` along the ground and `UP` upwards.
`slabs` and `stones` are only the light and dark of a paving at `(s, p)`,
for `textures.yard` to paint over.
"""
from __future__ import annotations

from functools import partial

import numpy as np

from .frame import PLOT, Frame
from .hex_synth import hash_noise01
from .render import ELEV, PIXELS_PER_UNIT
from .shaders import cell_noise, everywhere, pixel_noise
from .solids import add_beam, add_face, add_solid
from .special_colours import grained
from .textures import cloud

PX = 2 * PLOT / 64
UP = float(2 * PLOT / (PIXELS_PER_UNIT * np.cos(ELEV)))
GRAIN = 24              # from the darkest speck to the palest


def speckled(colour, k, sx, sy):
    """`colour` times `k`, grained as much where it is dark as where it is
    pale."""
    n = pixel_noise(sx, sy) - 0.5
    return everywhere(grained(colour, k + GRAIN * n / max(*colour, GRAIN)))


def courses(p, wz, high):
    """The number of each course, `high` along a slope of any pitch, and how
    far up it."""
    row, rest = np.divmod(np.abs(p) / PX + wz / UP, high)
    return row.astype(np.uint32), rest / high


def slope(model, points, colour, laid, *, inside, **kw):
    """A slope through world `points`, the first two its eaves."""
    (x0, y0, _), (x1, y1, _) = points[:2]
    fr = Frame((x1 - x0, y1 - y0), (x0, y0))
    add_face(model, points, colour, outward=inside, shader=laid(fr, colour),
             **kw)


def gable_wall(model, fr: Frame, s0, s1, outline, colour, *, shader,
               edge=None):
    """A curved or stepped gable from `s0` to `s1`, the front: `outline` is
    half its width and the height at each bend, `edge` the paint of the
    moulding on what is not upright of it."""
    rings = [[fr.world(s, p, z) for s, p in (
        (s0, -half), (s1, -half), (s1, half), (s0, half))]
             for half, z in outline]
    for (half0, z0), (half1, z1), low, high in zip(outline, outline[1:],
                                                   rings, rings[1:]):
        if z0 < z1:     # else it steps in
            add_solid(model, low, high, colour, side_shader=shader)
        if edge and half0 != half1:
            for side in (1, 2):
                add_beam(model, low[side], high[side], 1.3 * PX, edge)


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
    return shader


def tiles(fr: Frame, colour):
    """Large ones: every course throws a shadow on the next."""
    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        k = 1 + 0.1 * cloud(s, p, 0.3)
        k[courses(p, wz, 3)[1] > 0.65] *= 0.75
        return speckled(colour, k, sx, sy)
    return shader


def shingles(fr: Frame, colour):
    """Of wood or stone, or old tiles, no two alike."""
    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        row, high = courses(p, wz, 3)
        one = np.floor(s / (2 * PX) + 0.4 * (row % 3) + 99).astype(np.uint32)
        k = 0.82 + 0.4 * hash_noise01(one, row)
        k[high > 0.65] *= 0.85
        return speckled(colour, k, sx, sy)
    return shader


def sheets(fr: Frame, colour):
    """Corrugated iron, some lengths of it rustier or newer."""
    colour = np.array(colour, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        length = np.floor(s / (6 * PX) + 99).astype(np.uint32)
        k = 0.9 + 0.14 * hash_noise01(length, length // 5)
        k[s / (2 * PX) % 1 > 0.5] *= 0.86
        rust = 0.1 * hash_noise01(length + 7, length // 3) - 0.05
        return everywhere(colour * (k[:, None] + rust[:, None] * (1, 0, -1)))
    return shader


def gravel(fr: Frame, colour):
    """A flat roof of tar and gravel, worn and stained."""
    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        return speckled(colour, 0.84 + 0.32 * cloud(s, p, 8 * PX), sx, sy)
    return shader


def concrete(fr: Frame, colour):
    """Walls and roofs of it, of one shade but for the grain."""
    def shader(wx, wy, sx, sy, wz):
        return speckled(colour, np.ones(len(wx)), sx, sy)
    return shader


def cast(fr: Frame, colour):
    """Concrete as it came out of its boards: each lift of them a shade of
    its own between faint joints, and stains running over all."""
    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        one, joints = bond((s + p) / PX, wz / UP, 24, 8)
        k = 0.97 + 0.05 * one - 0.12 * cloud((s + p) / 2, wz, 5 * PX)
        k[joints] *= 0.97
        return everywhere(np.array(colour, float) * (
            k + 0.03 * (pixel_noise(sx, sy) - 0.5))[:, None])
    return shader


def bond(u, h, wide=2, high=2):
    """The bricks or stones `wide` long in courses `high` of a wall, at `u`
    along it and `h` up: a number from 0 to 1 for each, and the joints."""
    row, up = np.divmod(h, high)
    u = u / wide + 0.5 * (row % 2)
    return cell_noise(u, row + 40), np.minimum(up, u % 1 * wide) < high / 4


def masonry(fr: Frame, colour, *, wide=2, high=2, vary, joint, burnt=None):
    """Walls of them, each its own shade within `vary`, the joints `joint`
    times as light.  `burnt` is another colour and the share of them
    that has it."""
    colour = np.array(colour, float)
    other, share = burnt or (colour, 0)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        # Every wall runs along s or p, so the sum runs along it.
        one, joints = bond((s + p) / PX, wz / UP, wide, high)
        k = 1 + vary * (7 * one % 1 - 0.5)
        k[joints] *= joint
        rgb, keep = speckled(colour, k, sx, sy)
        fired = one < share
        rgb[fired] = speckled(other, k, sx, sy)[0][fired]
        return rgb, keep
    return shader


bricks = partial(masonry, vary=0.25, joint=0.88)
fieldstone = partial(masonry, wide=1.7, vary=0.45, joint=0.8)
blocks = partial(masonry, wide=5, high=3, vary=0.12, joint=0.88)
# Level courses of long bricks or stones, as on bridges.
ashlar = partial(masonry, wide=4.6, vary=0.3, joint=0.66)


def boards(fr: Frame, colour):
    """Lapped, three pixels wide, each in the shadow of the one above it."""
    def shader(wx, wy, sx, sy, wz):
        row, up = np.divmod(wz / UP, 3)
        k = 1 + 0.08 * (cell_noise(row, row * 0 + 40) - 0.5)
        k[up > 2] *= 0.86
        return speckled(colour, k, sx, sy)
    return shader


def planks(fr: Frame, colour):
    """The boards of a floor along `s`, weathered."""
    base = np.array(colour, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        t = p / 0.077
        k = 0.84 + 0.2 * cloud(s / 2, p, 0.2) + 0.08 * cell_noise(t, s / 0.1) \
            - 0.09 * (t % 1.0 < 0.4)
        return everywhere(base * k[:, None])
    return shader


def slabs(s, p):
    """Square ones, four and a half pixels wide, with thin joints."""
    k = 1.03 + 0.1 * cloud(s, p, 8 * PX)
    k[(s / PX % 4.5 < 1) | (p / PX % 4.5 < 1)] *= 0.85
    return k


def stones(s, p):
    """Cobbles in rows along `s`, each half a stone on from the last; they
    are round, pale on top and dark at the rim.  Two and three pixels in
    size, they come out whole on the hex tile, so that the next goes on."""
    row, up = np.divmod(24 * p, 1)
    along = 28 / 3 ** 0.5 * s + 0.5 * (row % 2)
    top = (np.sin(np.pi * up) * np.sin(np.pi * along)) ** 2
    return 0.53 + 0.5 * cell_noise(along, row + 40) + 0.9 * top


def flags(fr: Frame, colour):
    """A terrace of `slabs`."""
    def shader(wx, wy, sx, sy, wz):
        return speckled(colour, slabs(*fr.local(wx, wy)), sx, sy)
    return shader


def cobbles(fr: Frame, colour):
    """A yard of `stones`."""
    colour = np.array(colour, float)

    def shader(wx, wy, sx, sy, wz):
        k = stones(*fr.local(wx, wy))
        return everywhere(colour * k[:, None])
    return shader


def smooth(fr: Frame, colour):
    """Sheet metal or glass, that the weather has hardly stained."""
    def shader(wx, wy, sx, sy, wz):
        k = 0.95 + 0.1 * cloud(*fr.local(wx, wy), 8 * PX)
        return everywhere(grained(colour, k))
    return shader


def glazing(fr: Frame, colour):
    """Glass in level courses, dark in the joints."""
    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        k = 1 + 0.05 * cloud(s, p, 0.3)
        k[courses(p, wz, 4)[1] > 0.65] *= 0.15
        return everywhere(grained(colour, k))
    return shader


ROOFS = {f.__name__: f for f in (slates, tiles, shingles, sheets, glazing)}
