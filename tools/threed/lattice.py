"""Girders, legs and masts of thin beams, which one sees through."""
from __future__ import annotations

import numpy as np

from .render import unit
from .solids import Frame, add_beam

CORNERS = ((-1, -1), (1, -1), (1, 1), (-1, 1))


def square(fr: Frame, s, p, half, z) -> list:
    """The corners of a level square round `(s, p)`, `half` to each side."""
    return [fr.world(s + a * half, p + b * half, z) for a, b in CORNERS]


def band(a, b, w) -> tuple[list, list]:
    """The two corners at either end of a level band `w` wide from the world
    point `a` to `b`, that on the left first."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    side = w / 2 * unit(np.cross((0.0, 0.0, 1.0), b - a))
    return [a + side, a - side], [b + side, b - side]


def girder(a, b, w) -> tuple[list, list]:
    """The four corners at either end of a girder `w` square, the lower two
    first."""
    d = unit(np.subtract(b, a))
    lift = w / 2 * np.cross(d, unit(np.cross((0.0, 0.0, 1.0), d)))
    return tuple([r - lift, q - lift, q + lift, r + lift]
                 for q, r in band(a, b, w))


def braces(a, b, web: str, first: int = 0):
    """The bars across the panels between two chords, given as their nodes:
    in each panel one from `a` on to `b` (`"slant"`), in every other the
    other way (`"warren"`), or both (`"x"`).  Yields `(panel, from, to)`;
    `first` is the number of the first panel."""
    for k in range(len(a) - 1):
        back = web == "warren" and (first + k) % 2 == 1
        if web == "x" or not back:
            yield k, a[k], b[k + 1]
        if web == "x" or back:
            yield k, b[k], a[k + 1]


def lattice(model, foot, head, panels: int, color, *, w, thin, rungs=0.0,
            web="slant", inner=None, **kw) -> None:
    """Chords `w` thick from each of the world points `foot` to the same of
    `head`: two make a flat lattice, four a girder or a leg.  Between
    neighbours `panels` crossed by a `web` of `braces`, `thin`, and closed
    by `rungs` so thick, all of the colour `inner`."""
    chords = [np.linspace(p, q, panels + 1) for p, q in zip(foot, head)]
    for a in chords:
        add_beam(model, a[0], a[-1], w, color, **kw)
    faces = list(zip(chords, chords[1:] + chords[:1]))
    for i, (a, b) in enumerate(faces if len(faces) > 2 else faces[:1]):
        # The zigzag of a face meets that of the next.
        for _, p, q in braces(a, b, web, i):
            add_beam(model, p, q, thin, inner or color, **kw)
        for p, q in zip(a[1:], b[1:]) if rungs else ():
            add_beam(model, p, q, rungs, inner or color, **kw)


def lattice_tower(model, fr: Frame, s, p, base, top, h, color, *, levels, w,
                  z0=0.0) -> None:
    """Four legs leaning in from `base` to `top` half-width, `h` high
    from `z0`, braced across every face at each level."""
    lattice(model, square(fr, s, p, base, z0), square(fr, s, p, top, z0 + h),
            levels, color, w=w, thin=0.6 * w, rungs=0.8 * w)
