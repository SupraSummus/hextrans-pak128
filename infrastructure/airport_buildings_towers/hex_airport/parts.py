"""What the airport's buildings share, whatever their year: panes in a
frame, paving, bands round a house, an old motor car."""
from __future__ import annotations

from tools.threed.laid import slabs
from tools.threed.plot import box, on_wall, paved, plate
from tools.threed.props import along, rect, wheels
from tools.threed.render import LIT
from tools.threed.solids import Frame, add_block, add_face, add_frustum, limb
from tools.threed.special_colours import (
    GREYS, LAMP_WHITE, LAMP_YELLOW, WINDOW, WINDOW_GREY, WINDOW_LILAC)
from tools.threed.textures import yard

PAVING = (204, 202, 194)
BLIND = (264, 230, 174)
# Glass and lamps have the colours the engine lights at night.
SLATE, YELLOW, MILK, LILAC, DUSK = \
    WINDOW, LAMP_YELLOW, LAMP_WHITE, WINDOW_LILAC, WINDOW_GREY
DIM, ASH, GREY, PALE, BRIGHT = GREYS
BLACK, WHITE = (34, 34, 36), (236, 236, 230)
H = 0.615                       # half of a house that fills the plot


def terrace(model, fr: Frame, q, z):
    """Paving on the plan rectangle `q`, `z` high."""
    add_face(model, [fr.world(s, p, z) for s, p in rect(*q)], PAVING,
             outward=fr.world(0, 0, z - 1),
             shader=yard(fr, PAVING, laid=slabs, blotch=0.08))


def forecourt(model, fr: Frame, colour=PAVING, **kw):
    """The plot in large slabs; `kw` goes to `textures.yard`."""
    paved(model, fr, colour, **{
        "laid": slabs, "grain": 0.12, "blotch": 0.08, **kw})


def pane(model, fr: Frame, side, wall, t, w, z0, z1, colour, off=0.01):
    """Glass that keeps its `colour`."""
    plate(model, fr, side, wall, box(t - w / 2, t + w / 2, z0, z1), colour,
          off=off, material=LIT)


def glazed(model, fr: Frame, side, wall, a, b, z0, z1, n, glass, *,
           frame, blind=0.0, sill=0.014):
    """`n` panes from `a` to `b` in a `frame`, a blind drawn over the
    upper part of them."""
    on_wall(model, fr, side, wall, ((a + b) / 2,), b - a, z0, z1, frame)
    w = (b - a - 0.012) / n
    at = [a + 0.006 + w * (k + 0.5) for k in range(n)]
    low, top = z0 + sill, z1 - 0.01
    cut = top - blind * (top - low)
    bar = min(0.02, w * 0.3)
    for t in at:
        pane(model, fr, side, wall, t, w - bar, low, cut, glass)
    if blind:
        on_wall(model, fr, side, wall, at, w - bar, cut, top, BLIND, 0.01)


def windows(model, fr: Frame, side, wall, at, w, z0, z1, frame, glass, *,
            rim=0.014):
    """A window of one pane at each of `at`."""
    on_wall(model, fr, side, wall, at, w, z0, z1, frame)
    for t in at:
        pane(model, fr, side, wall, t, w - 2 * rim, z0 + rim, z1 - rim, glass)


def band(model, fr: Frame, s0, s1, p0, p1, z, colour, h=0.06):
    """A stripe round a house, `z` the top of it."""
    e = 0.004
    add_block(model, fr, s0 - e, s1 + e, p0 - e, p1 + e, z - h, z, colour)


def lamp_post(model, fr: Frame, s, p, h, post, cap, light=YELLOW):
    """A lamp under a flat round cap; one of another colour than the
    engine's lamps stays dark at night."""
    limb(model, fr, [(s, p, 0.0), (s, p, h - 0.035)], 0.018, post)
    add_frustum(model, fr, s, p, 0.03, 0.03, h - 0.045, h - 0.015, light, n=8,
                material=LIT)
    add_frustum(model, fr, s, p, 0.055, 0.03, h - 0.015, h + 0.005, cap, n=10)


def old_car(model, fr: Frame, s, p, a, paint, *, length=0.42, roof=BLACK,
            fender=BLACK, bed=None):
    """A motor car of the twenties, `a` degrees its nose from `s`; `bed`
    is the colour of the open box of a lorry."""
    f = along(fr, s, p, a)
    k, w = length / 2, 0.062
    wheels(model, f, (-0.62 * k, 0.62 * k), w + 0.012, 0.048)
    add_block(model, f, -k, 0.9 * k, -w, w, 0.035, 0.05, fender)
    add_block(model, f, 0.25 * k, k, -0.6 * w, 0.6 * w, 0.05, 0.125, paint)
    back = -0.1 * k if bed else -0.85 * k
    add_block(model, f, back, 0.25 * k, -w, w, 0.05, 0.12, paint)
    add_block(model, f, back + 0.01, 0.22 * k, -0.9 * w, 0.9 * w, 0.12, 0.175,
              (58, 66, 68))
    add_block(model, f, back - 0.01, 0.27 * k, -w, w, 0.175, 0.19, roof)
    if bed:
        tail = -1.1 * k
        add_block(model, f, tail, back, -w, w, 0.05, 0.075, bed)
        for q in ((tail, back, -w, -w + 0.012), (tail, back, w - 0.012, w),
                  (tail, tail + 0.012, -w, w)):
            add_block(model, f, *q, 0.075, 0.125, bed)
