"""What pak128 builds bridges, viaducts and tunnels of."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import Callable

import numpy as np

from .frame import Frame
from .laid import ashlar, cast, fieldstone
from .shaders import everywhere

RGB = tuple[int, int, int]


@dataclass(frozen=True)
class Stone:
    """A `colour`, and what is built of it: a wall in one piece, or one of
    the walls of `laid.py`."""
    colour: RGB
    laid: Callable = cast

    @property
    def coursed(self) -> bool:
        return self.laid is not cast

    def coat(self, fr: Frame):
        return self.laid(fr, self.colour)


def grating(fr: Frame, colour):
    """A mesh as fine as the pixels."""
    pale, dark = (np.array(colour, float) * k for k in (0.93, 0.68))

    def shader(wx, wy, sx, sy, wz):
        return everywhere(np.where(((sx + sy) % 2 == 0)[:, None], pale, dark))
    return shader


RUBBLE = Stone((194, 182, 160), fieldstone)
# The rough stone of the oldest tunnels and piers, with deep joints.
DARK_RUBBLE = Stone((168, 154, 130), partial(
    fieldstone, vary=0.7, joint=0.65))
BRICK = Stone((244, 214, 180), partial(
    ashlar, burnt=((232, 172, 128), 0.25)))
BLOCKS = Stone((212, 202, 190), ashlar)
CONCRETE = Stone((225, 225, 226))
# That of the newest lines.
PALE_CONCRETE = Stone((255, 255, 254))
MESH = replace(CONCRETE, laid=grating)
# The dressed stones of copings, arches and the foot of a pier.
TRIM: RGB = (212, 211, 194)
PLINTH = Stone((170, 152, 142), ashlar)
