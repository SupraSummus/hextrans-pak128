#!/usr/bin/env python3
"""Canonical renderer for the hex pakset's fence cells.

A fence cell carries the fence of one of the tile's three north-side
edges (the engine's back-wall slots, as cliff faces are):

  * wall 0 -- NW edge (W -> NW corners)
  * wall 1 -- N  edge (NW -> NE corners)
  * wall 2 -- NE edge (NE -> E  corners)

The engine draws it where the neighbour behind a level edge is lower
(`calc_back_image` / `display_boden` in `ground/grund.cc`), before the
tile's own ground image.  The ground therefore covers every cell pixel
on or below the edge line, and a fence is only visible above it: the
cell stands the fence on the edge and starts drawing one pixel up.

Edge endpoints are `hex_synth.CLIFF_WALL_ENDPOINTS`, the same corner
pairs the cliff-face baker uses; the cell is the flat tile, the engine
lifts it by its edge's height.  A fence is flat lines in
screen space -- posts are vertical, rails parallel to the edge -- so
its rail heights are plain vertical offsets from the edge line, exactly
what the hex projection does to a height above ground.

Style follows the legacy pak128 fences (Fabio Gonella, 2006): natural
ground gets a one-pixel dark-olive line along the edge (the cliff
border), artificial ground a low brown wooden fence, six pixels of
posts with two rails at thirds of their height.

Usage:
    render.py <wall> {natural,artificial} <out.png>
    build_pakset.py                          # bake the 6-cell atlas
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from tools.threed import hex_synth


WALL_COUNT = hex_synth.BACK_WALL_COUNT
EDGE_NAMES = hex_synth.BACK_WALL_EDGE_NAMES


@dataclass(frozen=True)
class FenceStyle:
    """One fence flavour.

    `color`: flat RGB at RGB555 quantisation points (see back_wall).
    `height`: top of the fence above the edge line, in engine height
    steps (`geom.lift` pixels each; the legacy sprites were 6 px of
    the 16 px a step has at W = 128).
    `rails`: rail heights as fractions of `height`; a rail is at least
    one pixel up, the first row not covered by the ground.
    `posts`: intervals per edge, posts standing at both ends of each
    (so `posts + 1` per edge, equally spaced along the edge as it is
    in the world); 0 = no posts.
    """
    color: tuple[int, int, int]
    height: float
    rails: tuple[float, ...]
    posts: int


# Legacy (48, 64, 32) and (100, 50, 20), snapped to 5-bit points.
NATURAL = FenceStyle(color=(49, 66, 33), height=1 / 16,
                     rails=(1.0,), posts=0)
ARTIFICIAL = FenceStyle(color=(99, 49, 16), height=6 / 16,
                        rails=(1 / 3, 2 / 3), posts=8)


def render_fence(wall: int, artificial: bool,
                 geom: hex_synth.HexGeom | None = None) -> np.ndarray:
    """Render one fence cell.

    Output is HxWx4 RGBA: fence pixels are opaque, everything else
    stays alpha=0 so makeobj's PNG -> RLE encoder skips them.
    """
    if not 0 <= wall < WALL_COUNT:
        raise ValueError(f"fence wall {wall} outside 0..{WALL_COUNT - 1}")
    if geom is None:
        geom = hex_synth.HexGeom()
    style = ARTIFICIAL if artificial else NATURAL

    top = max(1, round(style.height * geom.lift))
    buf = np.zeros((geom.h, geom.w, 4), dtype=np.uint8)

    fence = np.zeros((geom.h, geom.w), dtype=bool)
    for frac in style.rails:
        rise = max(1, round(frac * top))
        fence |= hex_synth.wall_mask(wall, rise - 1, rise, rise, geom)
    if style.posts:
        wood = hex_synth.wall_mask(wall, 0, top, top, geom)
        columns = np.flatnonzero(wood.any(axis=0))
        ends = columns[0], columns[-1]
        posts = np.linspace(*ends, style.posts + 1).round().astype(int)
        fence[:, posts] |= wood[:, posts]
    buf[fence] = (*style.color, 255)
    return buf


def main():
    p = argparse.ArgumentParser(description="Render one hex fence cell.")
    p.add_argument("wall", type=int, choices=range(WALL_COUNT),
                   help="edge: 0 = NW, 1 = N, 2 = NE")
    p.add_argument("flavor", choices=("natural", "artificial"),
                   help="natural ground or building (artificial) ground")
    p.add_argument("out", type=Path, help="output PNG path")
    p.add_argument("--w", type=int, default=hex_synth.DEFAULT_W,
                   help=f"raster tile width (default {hex_synth.DEFAULT_W})")
    args = p.parse_args()

    geom = hex_synth.HexGeom(raster_w=args.w)
    cell = render_fence(args.wall, artificial=(args.flavor == "artificial"),
                        geom=geom)
    Image.fromarray(cell, mode="RGBA").save(str(args.out))


if __name__ == "__main__":
    main()
