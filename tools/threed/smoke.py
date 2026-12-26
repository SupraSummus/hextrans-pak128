"""Where the smoke of a factory leaves its chimney, for its `.dat`."""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from .building import (
    footprint, layout_frame, layout_tile, layout_turn, tile_centre)
from .dat import edit_dat
from .hex_synth import HexGeom
from .render import plan_turn, world_to_screen_hex

# The pixel of its 128 px cell on which the first puff of a smoke object of
# `base/smokes/Smokes.dat` stands: pak128 has it on the chimney's mouth.
PUFF_FOOT = {"industry_smoke": (62, 82), "Steam_ship": (63, 92)}


def smoke_lines(mouth, dims, layouts: int, smoke: str) -> list[str]:
    """`SmokeTile[l]` and `SmokeOffset[l]` for `smoke` leaving the world
    point `mouth` of a model built for layout 0, in each of `layouts`
    layouts (`building.layout_turn`).  The engine draws the cell of the
    puff over that of the tile, the nearest here, shifted by the offset
    in units of two pixels (`fabrik_t::smoke`, `wolke_t::calc_yoff`)."""
    foot_x, foot_y = PUFF_FOOT[smoke]
    geom = HexGeom()
    out = []
    for lo in range(layouts):
        m = plan_turn(*layout_turn(dims, lo))(mouth)
        x, y = min(footprint(layout_frame(lo, dims)[2]),
                   key=lambda t: math.dist(
                       tile_centre(*layout_tile(lo, dims, *t)), m[:2]))
        cx, cy = tile_centre(*layout_tile(lo, dims, x, y))
        sx, sy, _ = world_to_screen_hex(
            np.array([m[0] - cx, m[1] - cy, m[2]]), geom)
        out += [f"SmokeTile[{lo}]={x},{y}",
                f"SmokeOffset[{lo}]="
                f"{round((sx - foot_x) / 2)},{round((sy - foot_y) / 2)}"]
    return out


SMOKE = re.compile(r"(?i)^\s*Smoke\s*=\s*(\w+)")
SMOKE_PLACE = re.compile(r"(?i)^\s*Smoke(Tile|Offset)\[\d+\]\s*=")


def set_smoke(dat: Path, mouth, dims, layouts: int) -> None:
    """Write the `smoke_lines` of a factory under its `Smoke=`; one
    without that key does not smoke."""
    def edit(old):
        out = []
        for line in old:
            if SMOKE_PLACE.match(line):
                continue
            out.append(line)
            if m := SMOKE.match(line):
                out += smoke_lines(mouth, dims, layouts, m[1])
        return out
    edit_dat(dat, edit)
