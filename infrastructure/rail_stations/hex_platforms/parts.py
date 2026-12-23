"""What the one-sided platforms share: the platform, and what several of
them have on it.

Each part goes on the frame of `through_stop.side_frame`: the way is at
`+s`, the outer side of the platform at `-PLOT`.
"""
from __future__ import annotations

import numpy as np

from tools.threed.plot import PLOT, limb
from tools.threed.solids import Frame, add_block, add_solid
from tools.threed.special_colours import PLAYER
from tools.threed.textures import _all, _cells, _z, cloud, yard
from tools.threed.through_stop import Reach, bays, slab

OWNER = PLAYER[0]
Z = 0.035
BACK = -0.6                     # where the posts stand
ASH, BLACK = (180, 181, 180), (40, 38, 34)
CONCRETE, BASE = (190, 184, 172), (204, 192, 176)
YELLOW = (255, 204, 0)


def platform(model, fr: Frame, reach: Reach, colour, *, side=BASE, kerbs=(),
             back=-PLOT, **kw):
    """The platform; `kerbs` are strips along the way, `(from, to,
    colour)` as distances from its edge.  `kw` goes to `yard`."""
    e = reach.edge
    slab(model, fr, reach, back, e, Z, colour, side_color=side,
         top_shader=yard(fr, colour, zones=[
             *kw.pop("zones", ()),
             *((e - b, e - a, -2, 2, c) for a, b, c in kerbs)], **kw))


def block(model, fr: Frame, s, p, half, z0, z1, colour, **kw):
    """A square post."""
    add_block(model, fr, s - half, s + half, p - half, p + half, z0, z1,
              colour, **kw)


def frames(reach: Reach, inset=0.02):
    """The `p` of the posts and beams across the row: one over each
    joint, at the end towards the camera, where the roof of the next stop
    covers what it should."""
    yield reach.p0 + inset * reach.ends[0]
    if reach.ends[1]:
        yield reach.p1 - inset


def end_of(reach: Reach):
    """The end that has the sign and the way down, of two the nearer, and
    the direction into the stop; None in the middle of a row."""
    if reach.ends[0]:
        return reach.p0, 1
    return (reach.p1, -1) if reach.ends[1] else None


def surface(model, fr: Frame, reach: Reach, profile, colour, *, t=0.02,
            side=None, shader=None):
    """A roof over the row, `t` thick, its top through `profile`,
    `(s, z)` points."""
    for (a, y), (b, z) in zip(profile, profile[1:]):
        for ring in bays(reach, a, b):
            top = [fr.world(s, p, y + (z - y) * (s - a) / (b - a))
                   for s, p in ring]
            add_solid(model, [(x, w, h - t) for x, w, h in top], top, colour,
                      side_color=side or colour, top_shader=shader)


def across(reach: Reach, s):
    """The place `s` of the plot on a hall that spans the row: from the
    outer side of the platform as far beyond the way."""
    return reach.way + s * (PLOT + reach.way) / PLOT


def end_beam(model, fr: Frame, reach: Reach, points, w, colour):
    """A beam across the row through `(s, z)` points at its `frames`."""
    for p in frames(reach, w / 2):
        limb(model, fr, [(s, p, z) for s, z in points], w, colour)


def lattice(fr: Frame, axis, z0, z1, colour, *, pitch=0.075):
    """A girder of which you see through the panels: upright on the
    frame's `axis`, between chords."""
    base = np.array(colour, float)

    def shader(wx, wy, sx, sy, wz):
        t = fr.local(wx, wy)[axis] / pitch
        u = (wz - z0) / (z1 - z0)
        keep = (t % 1.0 < 0.55) | (u < 0.35) | (u > 0.75)
        return np.repeat(base[None], len(wx), 0), keep
    return _z(shader)


def gravel(model, fr: Frame, reach: Reach):
    """The ballast beyond the way, thin towards it: greyer and finer than
    the bed of any track, as pak128 has it at these two stations."""
    base = np.array((120, 108, 102), float)
    near, far = reach.way + 0.08, reach.way + PLOT

    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        n, m = _cells(sx, sy), _cells(sx / 2 + 50, sy)
        cover = np.minimum((s - near) / 0.2 + 0.1, (far - s) / 0.05)
        for end, sign in zip(reach.ends, (1, -1)):
            if end:
                cover = np.minimum(cover, (PLOT + sign * p) / 0.05)
        rgb = _all(base * (0.72 + 0.5 * n + 0.2 * _cells(s / 0.1, p / 0.1)
                           )[:, None])[0]
        return rgb, m < cover
    for ring in bays(reach, near, far):
        model.add_quad([fr.world(*q, 0.004) for q in _up(fr, ring)], base,
                       layer="back", shader=shader)


def _up(fr: Frame, ring):
    """A plan ring in the order that faces it up, on either hand."""
    left = fr.u[0] * fr.v[1] - fr.u[1] * fr.v[0] > 0
    return ring if left else ring[::-1]


PLANK = (134, 112, 88)


def planks(fr: Frame, look, reach: Reach, colour=PLANK):
    """Boards across the row, weathered, in winter under snow but for a
    strip along the outer side and the ends."""
    base, snow = np.array(colour, float), np.array(look.roof(colour), float)

    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        t = p / 0.077
        k = 0.84 + 0.2 * cloud(s / 2, p, 0.2) + 0.08 * _cells(t, s / 0.1) \
            - 0.09 * (t % 1.0 < 0.4)
        rgb = base * k[:, None]
        if look.snow:
            rim = 0.05 + 0.04 * cloud(p, s, 0.07)
            on = s + PLOT > rim
            for k, end in enumerate((p - reach.p0, reach.p1 - p)):
                on &= (end > rim - 0.02) | (not reach.ends[k])
            rgb[on] = snow
        return _all(rgb)
    return shader
