#!/usr/bin/env python3
"""Canonical renderer for the hex pakset's animated open-water cells.

pak128's sea is a field of soft streaks, wide and low as waves look from
this camera, that hardly moves: a fainter field of the same streaks
flickers over it.  Both are drawn here as noise smeared along x in three
sizes (`LAYERS`).

The noise lives on the lattice of the tiles, so the sea runs on over
every tile edge, and its mean is the same in every frame.
All of it is whole numbers, so every CPU bakes the same bytes.

Usage:
    render.py <stage> <out.png> [--depth D]   # one frame
    build_pakset.py                            # bake the full atlas
"""

from __future__ import annotations

import argparse
import functools
from pathlib import Path

import numpy as np
from PIL import Image

from tools.threed import hex_synth
from tools.threed.noise import ONE, box, to_one, white


# Number of (depth, stage) axes — match the legacy pak128 water_ani
# exactly.  Both axes are consumed: wasser_t::display calls
# `sea->get_image(depth, stage)` with the running animation stage on
# every depth tier (so all 6 × 32 cells must be declared, not just
# depth 0); the engine clamps the depth axis at `water_depth_levels =
# count - 2` per `ground_desc.cc::register_desc`.
N_DEPTHS = 6
N_STAGES = 32

# Mean colour of the shallowest sea and its spread, in tenths, as in
# pak128.  A depth takes away 4.4 % of both, 22 % at the deepest.
MEAN_RGB10 = (790, 902, 1174)
SPREAD_RGB10 = (98, 94, 74)
DEPTH_PERMILLE = 44

# Streaks of three sizes: the width and height of the boxes the noise is
# averaged over, one after the other.
LAYERS = (
    ((3, 1), (2, 1)),
    ((6, 2), (4, 1)),
    ((14, 3), (8, 2)),
)
# Each point is cleared of the mean of a box this wide and high round it,
# so that no large blotch shows up again on every tile.
CLEARED = (33, 11)

# Rms of the standing streaks and of those that flicker over them, in
# hundredths of the spread: it moves about as much as pak128's.
STANDING, FLICKER = 92, 40
# Which streaks stand: those that make up no pattern from tile to tile,
# the most even of sixty tried.
SEED = 118
# How a flickering streak fades over the stages.
FADE = (3, 2, 1)


def _streaks(key: int, geom: hex_synth.HexGeom) -> np.ndarray:
    """A field of streaks over two tiles side by side, the least rectangle
    the sea repeats in."""
    u = geom.u
    ys, xs = np.mgrid[0:2 * u, 0:6 * u]
    column, xs = np.divmod(xs, 3 * u)
    ys = (ys - column * u) % (2 * u)
    total = 0
    for i, boxes in enumerate(LAYERS):
        layer = white(xs, ys, len(LAYERS) * key + i)
        for w, h in boxes:
            layer = box(layer, w, h)
        total = total + to_one(layer)
    w, h = CLEARED
    return to_one(total * (w * h) - box(total, w, h))


@functools.lru_cache(maxsize=1)
def _sea(geom_w: int) -> list[np.ndarray]:
    """The field of every stage, in hundredths of `ONE`."""
    geom = hex_synth.HexGeom(raster_w=geom_w)
    standing = _streaks(SEED, geom)
    fresh = [_streaks(SEED + 1 + s, geom) for s in range(N_STAGES)]
    return [STANDING * standing
            + FLICKER * to_one(sum(w * fresh[s - k]
                                    for k, w in enumerate(FADE)))
            for s in range(N_STAGES)]


def render_water(stage: int, depth: int = 0,
                 geom: hex_synth.HexGeom | None = None) -> np.ndarray:
    """Render one (depth, stage) cell of flat hex water.

    HxWx4 RGBA, `alpha = 0` outside the hex.  The streaks are the same at
    every depth, only darker.
    """
    if geom is None:
        geom = hex_synth.HexGeom()
    if not (0 <= stage < N_STAGES):
        raise ValueError(f"stage {stage} out of range [0, {N_STAGES})")
    if not (0 <= depth < N_DEPTHS):
        raise ValueError(f"depth {depth} out of range [0, {N_DEPTHS})")

    buf = np.zeros((geom.h, geom.w, 4), dtype=np.uint8)
    mask = hex_synth.silhouette_mask(0, geom)
    ys, xs = np.nonzero(mask)
    field = _sea(geom.w)[stage][ys % (2 * geom.u), xs]
    shade = 1000 - DEPTH_PERMILLE * depth
    unit = 100 * ONE
    rgb = (np.array(MEAN_RGB10) * unit
           + field[:, None] * np.array(SPREAD_RGB10)) * shade
    whole = 10 * unit * 1000
    buf[ys, xs, :3] = np.clip((rgb + whole // 2) // whole, 0, 255)
    buf[ys, xs, 3] = 255
    return buf


def main():
    p = argparse.ArgumentParser(description="Render one (depth, stage) cell of hex open water.")
    p.add_argument("stage", type=int, help=f"animation stage (0..{N_STAGES - 1})")
    p.add_argument("out", type=Path, help="output PNG path")
    p.add_argument("--depth", type=int, default=0,
                   help=f"depth tier (0..{N_DEPTHS - 1}; 0 = shallow)")
    p.add_argument("--w", type=int, default=hex_synth.DEFAULT_W,
                   help=f"raster tile width (default {hex_synth.DEFAULT_W})")
    args = p.parse_args()

    geom = hex_synth.HexGeom(raster_w=args.w)
    Image.fromarray(render_water(args.stage, depth=args.depth, geom=geom),
                    mode="RGBA").save(str(args.out))


if __name__ == "__main__":
    main()
