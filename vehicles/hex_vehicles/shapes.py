"""A row of the tables of vehicles, `scene.TABLES`: some that
have the same shape, and what is known of it before `fit.py` finds its
numbers."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Callable, NamedTuple

from .parts import box, hull


class Shape(NamedTuple):
    kind: Callable              # measures -> parts
    names: list[str]            # the numbers are kept under the first
    extras: tuple[Callable, ...]    # the same as `kind`, one after another
    known: dict                 # the paints not to be read off the drawing

    def spec(self, measures, paints) -> dict:
        """What `parts.build` takes."""
        m = SimpleNamespace(**measures)
        return {"light": [[m.side_away, m.side_facing],
                          [m.end_away, m.end_facing]],
                "parts": [part for has in (self.kind, *self.extras)
                          for part in has(m)], "paints": paints}


def shape(kind, names: str, *extras, **known) -> Shape:
    return Shape(kind, names.split(), extras, known)


def specs(shapes, found) -> dict[str, dict]:
    """Name -> what `parts.build` takes, of what `fit.py` found."""
    return {name: s.spec(found[s.names[0]]["measures"], paints)
            for s in shapes
            for name, paints in found[s.names[0]]["paints"].items()}


# --- What a kind is put together from ----------------------------------------

def made(wide: float, *things):
    """All of the `things`, each a function of the width."""
    return lambda m: [part for thing in things for part in thing(wide)]


def on(paint, s0, s1, z0, z1, out=0.2):
    """A board or a stripe along both sides, `out` over them."""
    return lambda wide: [box(paint, s0, s1, 1, z0, z1,
                             p=(wide + out - 1) / 2)]


def ribs(paint, s0, n, step, z0, z1):
    return lambda wide: [box(paint, s0, s0 + 1, 1, z0, z1,
                             p=(wide - 0.7) / 2, row=(n, step))]


def block(paint, s0, s1, wide, z0, z1, **more):
    return lambda _: [box(paint, s0, s1, wide, z0, z1, **more)]


def solid(paint, back, front, **more):
    return lambda _: [hull(paint, back, front, **more)]


def shine(s0, s1, wide, high, tall=None, flat=0.4):
    """The light along the shoulders of a `parts.drum`, from where they
    begin to lean in."""
    cut = (1 - flat) / 2
    return lambda _: [box("shine", s0, s1, wide + 0.3,
                          high - cut * (tall or wide),
                          high - 0.35 * cut * (tall or wide),
                          top=1 - 0.65 * (1 - flat))]
