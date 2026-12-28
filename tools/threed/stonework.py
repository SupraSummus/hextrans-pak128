"""What pak128 builds bridges, viaducts and tunnels of."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import Callable

import numpy as np

from .frame import Frame
from .laid import ashlar, cast, fieldstone
from .render import Material, Model
from .shaders import everywhere

RGB = tuple[int, int, int]


@dataclass(frozen=True)
class Stone:
    """A `colour`, and what is built of it: a wall in one piece, or one of
    the walls of `laid.py`, and how it takes the light."""
    colour: RGB
    laid: Callable = cast
    material: Material | None = None

    @property
    def coursed(self) -> bool:
        return self.laid is not cast

    def coat(self, fr: Frame):
        return self.laid(fr, self.colour)

    def light(self, model: Model, first: int) -> None:
        """Light the quads of `model` from `first` on as this stone, but
        for those of a material of their own."""
        model.quads[first:] = [(*q[:8], q[8] or self.material, *q[9:])
                               for q in model.quads[first:]]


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
# That of the arches and portals of the years between, which pak128 draws
# with darker shadows.
GREY_CONCRETE = Stone((246, 246, 249), material=Material(sun=0.3))
# That of the piers of rail_080b, rail_120b, road_070 and road_090, and of the
# ramps of road_090 and highway_110 and the portal of highway_110.
DARK_CONCRETE = Stone((216, 216, 218), material=Material(sun=0.2))
MESH = replace(CONCRETE, laid=grating)
# The dressed stones of copings, arches and the foot of a pier.
TRIM: RGB = (212, 211, 194)
PLINTH = Stone((170, 152, 142), ashlar)
