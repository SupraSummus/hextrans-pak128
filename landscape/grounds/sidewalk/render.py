#!/usr/bin/env python3
"""Canonical renderer for the hex sidewalk (city-road pavement) cells.

A flat-top hex silhouette laid with the cobbles of the yards (`stones`
of `tools/threed/laid.py`), or under snow.  Flat only: the engine makes
a texture of the cell and lights it for each slope itself.  It draws the
pavement under the road sprite when `weg_t::hat_gehweg()` is true, as a
tunnel's floor, and as the building's footpath sprite via `gebaeude.cc`.

Geometry comes from `tools/threed/hex_synth.py` so this baker stays in
lockstep with the rest of the parametric ground family (lightmap,
borders, marker, …).

Usage:
    render.py {bare,snowy} <out.png>     # one sidewalk cell
    build_pakset.py                      # bake the atlas + .dat
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
from PIL import Image

from tools.threed.frame import Frame
from tools.threed.hex_synth import (
    DEFAULT_W,
    HexGeom,
    silhouette_mask,
)
from tools.threed.laid import stones
from tools.threed.plot import APOTHEM
from tools.threed.textures import _cells


# Single source of truth for the city-pavement grey, exported so the
# road bakers (`infrastructure/roads/road_params.RoadParams.sidewalk_color`)
# can key their kerb slabs off the same value — a road tile's kerb
# composites over the sidewalk ground tile under it (dither holes
# expose the underlay), and the tile-to-tile seam between a city road
# and a sidewalk-only neighbour reads as one continuous grey only if
# the two bakers agree.  Value is the median of pak128's upstream
# `src/sidewalk.png` flat cell — cool green-tinted mid-grey (G > R > B).
PAVEMENT_RGB: tuple[int, int, int] = (135, 143, 124)

NE_SW = Frame((APOTHEM, 0.5))


def cobbled(x, y):
    """The `stones` of a yard, in rows along the way from NE to SW."""
    return stones(*NE_SW.local(x, y))


def snow(x, y):
    """As grainy as the flat snow cell of upstream `src/sidewalk.png`."""
    return 0.955 + 0.09 * _cells(64 * x, 64 * y)


class Surface(NamedTuple):
    rgb: tuple[int, int, int]
    laid: Callable      # light and dark of it at `(x, y)` on the tile


BARE = Surface(PAVEMENT_RGB, cobbled)
SNOWY = Surface((223, 223, 236), snow)


def render_sidewalk(surface: Surface, geom: HexGeom) -> np.ndarray:
    """The flat cell of `surface` as HxWx4 RGBA, transparent outside the hex."""
    mask = silhouette_mask(0, geom)
    iy, ix = np.nonzero(mask)
    x = 2 * (ix + 0.5) / geom.w - 1
    y = APOTHEM * (geom.mid_y - iy - 0.5) / (geom.bot_y - geom.mid_y)

    buf = np.zeros((geom.h, geom.w, 4), dtype=np.uint8)
    buf[mask, :3] = np.clip(
        np.outer(surface.laid(x, y), surface.rgb), 0, 255)
    buf[mask, 3] = 255
    return buf


def main():
    p = argparse.ArgumentParser(description="Render one sidewalk cell.")
    p.add_argument("surface", choices=("bare", "snowy"))
    p.add_argument("out", type=Path, help="output PNG path")
    p.add_argument("--w", type=int, default=DEFAULT_W,
                   help=f"raster tile width (default {DEFAULT_W})")
    args = p.parse_args()

    surface = {"bare": BARE, "snowy": SNOWY}[args.surface]
    Image.fromarray(render_sidewalk(surface, geom=HexGeom(raster_w=args.w)),
                    mode="RGBA").save(str(args.out))


if __name__ == "__main__":
    main()
