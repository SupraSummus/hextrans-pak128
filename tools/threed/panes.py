"""The paint of glass, by which the kits light the windows of a building.

A pane painted in one of the `special_colours` shines at night, and one
in any other colour stays dark: `render` keeps the two apart.  Where the
original lights only some of its windows the glass is `SomeLit`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hex_synth import hash_noise01
from .special_colours import (
    WINDOW, WINDOW_BLUE, WINDOW_GREY, WINDOW_LILAC)

WINDOWS = (WINDOW, WINDOW_BLUE, WINDOW_GREY, WINDOW_LILAC)


@dataclass(frozen=True)
class SomeLit:
    """`glass`, a `share` of whose panes, here and there, are `lit`."""
    share: float
    glass: tuple
    lit: tuple = WINDOW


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


def unlit(model):
    """`model` with its windows a shade off the special colours: for a
    building that shares its parts with others but stays dark at night."""
    model.quads = [(*q[:4], (*q[4][:2], q[4][2] - 1), *q[5:])
                   if q[4] in WINDOWS else q for q in model.quads]
    return model
