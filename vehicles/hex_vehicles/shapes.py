"""A row of the tables of vehicles, `cars.py` and `heads.py`: some that
have the same shape, and what is known of it before `fit.py` finds its
numbers."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Callable, NamedTuple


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
