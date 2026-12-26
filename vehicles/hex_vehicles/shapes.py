"""A row of the tables of vehicles, `scene.TABLES`: some that
have the same shape, and what is known of it before `fit.py` finds its
numbers."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Callable, NamedTuple

from .parts import axles, box, drum, vessel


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
    """The kind of all these `things`: a thing is a part, a list of things
    or a function that gives one for the width of the vehicle."""
    def parts(thing):
        if callable(thing):
            thing = thing(wide)
        return [thing] if isinstance(thing[0], str) \
            else [part for one in thing for part in parts(one)]
    return lambda _: parts(things)


def wheels(*at, d=5, within=0.45, paints=("tyre", "hub")):
    """A pair `d` high at each place, so far `within` the sides."""
    return lambda wide: [axles(s, d, wide / 2 - within, paints=paints)
                         for s in at]


def on(paint, s0, s1, z0, z1, out=0.2):
    """A board or a stripe along both sides, `out` over them."""
    return lambda wide: box(paint, s0, s1, 1, z0, z1, p=(wide + out - 1) / 2)


def ribs(paint, s0, n, step, z0, z1):
    return lambda wide: box(paint, s0, s0 + 1, 1, z0, z1, p=(wide - 0.7) / 2,
                            row=(n, step))


def tank(s0, s1, wide, low, high, flat=0.4):
    return drum(("belly", "tank", "crown"), s0, s1, wide, low, high, flat)


def shine(s0, s1, wide, high, tall=None, flat=0.4):
    """The light along the shoulders of a `parts.drum`, from where they
    begin to lean in."""
    cut = (1 - flat) / 2
    return box("shine", s0, s1, wide + 0.3, high - cut * (tall or wide),
               high - 0.35 * cut * (tall or wide),
               top=1 - 0.65 * (1 - flat))


def balls(long, wide, low, high, *at):
    return [vessel("ball", s, long, wide, low, high) for s in at]


# The shades of those of the grey, the cream and the white cement carriers.
GREY = [(80, 81, 66), (104, 105, 90), (118, 119, 103), (134, 135, 119),
        (152, 153, 137), (176, 177, 161)]
CREAM = [(168, 172, 156), (192, 196, 179), (212, 216, 197), (224, 228, 210),
         (234, 238, 220), (236, 239, 236)]
