"""What the depots share: walls with an inside, a door to look through
and the shade on the way under the roof.

A depot is modelled on the plot of `tools/threed/plot.py`, its exit in
the wall at `-p`.  A wall is drawn in the frame of its side (`side`),
where it runs along `s` and faces `-p`.
"""
from __future__ import annotations

import math

import numpy as np

from tools.threed.plot import plate
from tools.threed.props import along, rect
from tools.threed.solids import Frame, add_face, add_frustum, add_solid

EXIT, RIGHT, BACK, LEFT = 0, 90, 180, 270   # the sides, seen from outside
INSIDE = (40, 40, 40)


def side(fr: Frame, which) -> Frame:
    return along(fr, 0.0, 0.0, which)


def panel(model, f: Frame, outline, p, colour, *, t=0.03, inside=INSIDE,
          ends=None, **kw):
    """A wall of a convex `outline` of `(s, z)` whose face stands at `p`,
    `t` thick, `inside` the colour of its back.  It is mitred at its
    `ends`, the corners of the house, to share no face with the next
    wall.  `kw` goes to `add_solid`, `top_shader` painting the face."""
    a, b = ends or (-math.inf, math.inf)
    back = [f.world(min(max(s, a + t), b - t), p + t, z) for s, z in outline]
    add_solid(model, back, [f.world(s, p, z) for s, z in outline], colour,
              **kw)
    for i in range(1, len(back) - 1):
        add_face(model, [back[0], back[i], back[i + 1]], inside,
                 outward=f.world(outline[0][0], p, outline[0][1]))


def wall(model, f: Frame, a, b, p, top, colour, *, door=None, **kw):
    """A `panel` from `a` to `b` and up to `top`, a height or the
    `(s, z)` points it runs through.  `door` is the line `(s, z)` over an
    opening, from one jamb to the other."""
    top = [(a, top), (b, top)] if isinstance(top, float) else top
    door = door or []
    at = sorted({s for s, _ in (*top, *door)})
    jambs = (door[0][0], door[-1][0]) if door else (b, b)

    def level(line, s):
        return float(np.interp(s, *zip(*line)))
    for s0, s1 in zip(at, at[1:]):
        inside = jambs[0] <= (s0 + s1) / 2 <= jambs[1]
        low = [level(door, s) if inside else 0.0 for s in (s0, s1)]
        panel(model, f, [(s0, low[0]), (s1, low[1]), (s1, level(top, s1)),
                         (s0, level(top, s0))], p, colour, ends=(a, b), **kw)


def arch(half, spring, rise, n=8):
    """The line of an arched head, for `wall`."""
    return [(-half * math.cos(math.pi * k / n),
             spring + rise * math.sin(math.pi * k / n))
            for k in range(n + 1)]


def shade_floor(model, fr: Frame, s0, s1, p0, p1, deep=math.inf):
    """The shade under the roof: every other pixel of the way is dark, as
    pak128 has it, and all of them past `deep`."""
    def shader(wx, wy, sx, sy, wz):
        return (np.full((len(wx), 3), (14, 16, 14), float),
                ((np.floor(sx) + np.floor(sy)).astype(int) % 2 == 0)
                | (fr.local(wx, wy)[1] > deep))
    add_face(model, [fr.world(s, p, 0.004) for s, p in rect(s0, s1, p0, p1)],
             (14, 16, 14), outward=fr.world(0, 0, -1), shader=shader)


def filled(model, f: Frame, p, line, colour, *, off=0.006, **kw):
    """A leaf in the opening under `line` (see `wall`)."""
    for (a, y0), (b, y1) in zip(line, line[1:]):
        plate(model, f, "p", p, [(a, 0.0), (b, 0.0), (b, y1), (a, y0)],
              colour, off=off, **kw)


def vent(model, fr: Frame, s, p, z, *, r=0.045, h=0.03,
         colour=(62, 64, 66)):
    """A squat cowl on a roof."""
    add_frustum(model, fr, s, p, r * 0.6, r * 0.6, z, z + h * 0.5,
                (34, 34, 36), n=8)
    add_frustum(model, fr, s, p, r, r * 0.35, z + h * 0.5, z + h, colour,
                n=8)
