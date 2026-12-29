"""The paint of glass, by which the kits light the windows of a building.

A pane painted in one of the `special_colours` shines at night, and one
in any other colour stays dark: `render` keeps the two apart.  Where the
original lights only some of its windows the glass is `SomeLit`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hex_synth import hash_noise01
from .special_colours import LAMP_WHITE, LAMP_YELLOW, WINDOW, WINDOWS


@dataclass(frozen=True)
class SomeLit:
    """`glass`, a `share` of whose panes, here and there, are `lit`."""
    share: float
    glass: tuple
    lit: tuple = WINDOW


def unlit(colour) -> tuple:
    """That of a window that shines at night, for what is dark then."""
    r, g, b = colour
    return (r, g, b - 4) if (r, g, b) in WINDOWS else (r, g, b)


def nearest(colour) -> tuple:
    """The colour that shines at night and is by day most like `colour`."""
    return min((*WINDOWS, LAMP_YELLOW, LAMP_WHITE), key=lambda lit: sum(
        (a - b) ** 2 for a, b in zip(lit, colour)))


def panes(paint, u, v) -> np.ndarray:
    """The colours of glass painted `paint`, a row for each of the panes
    in the columns `u` and rows `v`."""
    if not isinstance(paint, SomeLit):
        return np.repeat(np.array([paint], float), len(u), 0)
    k = hash_noise01(*(np.floor(q).astype(np.int64) for q in (u, v)))
    return np.where((k < paint.share)[:, None], np.array(paint.lit, float),
                    np.array(paint.glass, float))


def pane(paint, at, z) -> tuple:
    """That of the one window that starts `z` up at the plan point `at`."""
    if not isinstance(paint, SomeLit):
        return paint
    s, p = at
    return tuple(panes(paint, [100 * (s + 1.7 * p)], [100 * z])[0].tolist())
