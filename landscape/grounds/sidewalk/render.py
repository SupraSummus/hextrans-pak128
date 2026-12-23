#!/usr/bin/env python3
"""Canonical renderer for the hex sidewalk (city-road pavement) cells.

A flat-top hex silhouette filled with one colour,
`hash_noise01`-driven grit on top.  Flat only: the engine makes a
texture of the cell and lights it for each slope itself.  It draws the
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
from typing import NamedTuple

import numpy as np
from PIL import Image

from tools.threed.hex_synth import (
    DEFAULT_W,
    HexGeom,
    hash_noise01,
    silhouette_mask,
)


# Single source of truth for the city-pavement grey, exported so the
# road bakers (`infrastructure/roads/road_params.RoadParams.sidewalk_color`)
# can key their kerb slabs off the same value — a road tile's kerb
# composites over the sidewalk ground tile under it (dither holes
# expose the underlay), and the tile-to-tile seam between a city road
# and a sidewalk-only neighbour reads as one continuous grey only if
# the two bakers agree.  Value is the median of pak128's upstream
# `src/sidewalk.png` flat cell — cool green-tinted mid-grey (G > R > B).
PAVEMENT_RGB: tuple[int, int, int] = (135, 143, 124)
# How far its cobbles, a pixel each, spread, as a share of the colour:
# those of the upstream cell deviate by 0.24, evenly spread noise by 0.29
# of its range.
PAVEMENT_GRIT = 0.8


class Surface(NamedTuple):
    rgb: tuple[int, int, int]
    noise_amp: float  # per-pixel offsets in `[-noise_amp/2, +noise_amp/2]`


BARE = Surface(PAVEMENT_RGB, PAVEMENT_GRIT * PAVEMENT_RGB[1])
# median and spread of the flat snow cell of upstream `src/sidewalk.png`
SNOWY = Surface((223, 223, 236), 20.0)


def render_sidewalk(surface: Surface, geom: HexGeom) -> np.ndarray:
    """The flat cell of `surface` as HxWx4 RGBA, transparent outside the hex."""
    iy, ix = np.mgrid[0:geom.h, 0:geom.w].astype(np.uint32)
    grit = (hash_noise01(ix, iy) - 0.5) * np.float32(surface.noise_amp)
    mask = silhouette_mask(0, geom)

    buf = np.zeros((geom.h, geom.w, 4), dtype=np.uint8)
    buf[mask, :3] = np.clip(
        np.array(surface.rgb) + grit[mask, None].astype(np.int16), 0, 255)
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
