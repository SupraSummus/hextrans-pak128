"""What the corn, the cotton and the grain farm share: the square plot,
windows and barn doors."""
from __future__ import annotations

import math

from tools.threed.building_kit import add_beam, wall_quad
from tools.threed.props import along, plot_of
from tools.threed.solids import Frame

DIMS = (2, 2)
PLOT = plot_of(DIMS)
FR, HS, HP = PLOT
# `s` of this one is `p` of the plot, and its `p` is `-s`: for a roof
# with its ridge across.
ACROSS = along(FR, 0, 0, 90)

WHITE = (236, 234, 224)
DARK = (34, 34, 30)
PANES = (58, 72, 76)


def barn_door(model, fr: Frame, q0, q1, h, leaf, trim, *, s, open_=0.42):
    """A doorway from `q0` to `q1` in the wall that faces `+s` at `s`, its
    two leaves slid aside and braced with a cross."""
    wall_quad(model, fr, (s, q0), (s, q1), 0.0, h, 0.006, (48, 44, 24), (-1, 0))
    w = (q1 - q0) * (1 - open_) / 2
    for a, b in ((q0, q0 + w), (q1 - w, q1)):
        wall_quad(model, fr, (s, a), (s, b), 0.0, h, 0.012, leaf, (-1, 0))
        a, b, x = a + 0.01, b - 0.01, s + 0.014
        for (p, z), (q, y) in (((a, 0), (a, h)), ((b, 0), (b, h)),
                               ((a, 0.01), (b, 0.01)), ((a, h), (b, h)),
                               ((a, 0), (b, h)), ((b, 0), (a, h))):
            add_beam(model, fr.world(x, p, z), fr.world(x, q, y), 0.017, trim)


def panes(model, fr: Frame, a, b, inward, n, sills, h, *, w=0.05, glass=PANES,
          frame=WHITE):
    """`n` windows `w` by `h` at each of the `sills` on the wall from `a`
    to `b`, framed all round."""
    length = math.dist(a, b)
    d = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)

    def at(t):
        return a[0] + d[0] * t, a[1] + d[1] * t
    for z in sills:
        for k in range(n):
            c = length * (k + 0.5) / n
            for rim, off, colour in ((0.014, 0.006, frame), (0, 0.01, glass)):
                wall_quad(model, fr, at(c - w / 2 - rim), at(c + w / 2 + rim),
                          z - rim, z + h + rim, off, colour, inward)
