"""What pak128 builds bridges, viaducts and tunnels of."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import Callable

from .frame import Frame
from .laid import ashlar, fieldstone
from .textures import render_coat

RGB = tuple[int, int, int]


@dataclass(frozen=True)
class Stone:
    """A `colour`, and what is built of it: a wall in one piece, or one of
    the walls of `laid.py`."""
    colour: RGB
    laid: Callable = render_coat

    @property
    def coursed(self) -> bool:
        return self.laid is not render_coat

    def coat(self, fr: Frame):
        return self.laid(fr, self.colour)


RUBBLE = Stone((194, 182, 160), fieldstone)
DARK_RUBBLE = replace(RUBBLE, colour=(158, 145, 122))
BRICK = Stone((244, 214, 180), partial(
    ashlar, burnt=((232, 172, 128), 0.25)))
BLOCKS = Stone((212, 202, 190), ashlar)
CONCRETE = Stone((225, 225, 226))
# The dressed stones of copings, arches and the foot of a pier.
TRIM: RGB = (212, 211, 194)
PLINTH = Stone((170, 152, 142), ashlar)
