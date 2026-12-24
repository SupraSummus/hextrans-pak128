#!/usr/bin/env python3
"""Canonical renderer for the hex pakset's cliff-face (back-wall) cells.

Per-(wall, index, artificial) cell carrying one cliff-face polygon
attached to one of the tile's three north-side edges:

  * wall 0 — NW edge (W -> NW corners)
  * wall 1 — N  edge (NW -> NE corners)
  * wall 2 — NE edge (NE -> E  corners)

Geometry and `(h1, h2)` encoding live in `hex_synth.wall_mask` /
`hex_synth.decode_cliff_index`; the faces are here.

They follow Fabio Gonella's walls for pak128: a natural cliff is
grey rock in upright streaks with dark cracks, a man-made one is
a brick wall with pilasters.  Rock and brick keep his size in pixels
on every wall, though the N edge is drawn twice as wide.  As there,
the wall that faces left on the screen is in the light and the one that
faces right in shade; the N edge, which pak128 did not have, lies between.

Usage:
    render.py <wall> <index> {natural,fundament} <out.png>
    build_pakset.py                              # bake both atlases
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from tools.threed import hex_synth
from tools.threed.noise import ONE, box, to_one, white


WALL_COUNT = hex_synth.BACK_WALL_COUNT
IMAGE_COUNT = hex_synth.CLIFF_IMAGE_COUNT


# Mean colour by (artificial, wall): pak128's for the walls 0 and 2.
FACE_COLOR = {
    (False, 0): ( 67,  70,  61),
    (False, 1): ( 93,  96,  86),
    (False, 2): (119, 122, 110),
    (True,  0): ( 93,  82,  69),
    (True,  1): (120, 106,  89),
    (True,  2): (147, 129, 108),
}

# Rms of the light and dark of the rock round its mean colour.
ROCK_CONTRAST = np.array((33, 34, 35))

# Bricks are `BRICK` pixels wide and one high.  Their tones, in percent of
# the wall's colour more or less: burnt, dark, plain, red, grey and pale.
BRICK = 3
BRICK_TONES = np.array([(-32, -34, -37), (-12, -18, -20), (-3, -4, -4),
                        (26, 8, -4), (4, 13, 18), (26, 29, 30)])
# A pilaster every `PILASTER_PITCH` pixels: one side in shadow, the other
# in a light that depends on the wall; in percent of the brick's colour.
PILASTER_PITCH = 16
PILASTER_SHADOW = 64
PILASTER_SIDE = (175, 125, 78)


def _rock(xs: np.ndarray, zs: np.ndarray, wall: int,
          geom: hex_synth.HexGeom) -> np.ndarray:
    """RGB of the rock at column `xs` of wall `wall`, `zs` pixels up."""
    grid = np.mgrid[0:2 * geom.lift, 0:2 * geom.u][::-1]
    # cracks run where a smooth field crosses zero
    blocks = to_one(box(box(white(*grid, 3 * wall), 11, 13), 5, 7))
    cracks = to_one(np.minimum(np.abs(blocks), ONE // 2))
    streaks = to_one(box(box(white(*grid, 3 * wall + 1), 1, 5), 1, 3))
    broken = to_one(box(white(*grid, 3 * wall + 2), 2, 3))
    light = to_one(4 * streaks + 2 * broken + 3 * cracks)
    return (np.array(FACE_COLOR[False, wall])
            + light[zs, xs, None] * ROCK_CONTRAST // ONE)


def _bricks(xs: np.ndarray, zs: np.ndarray, wall: int,
            geom: hex_synth.HexGeom) -> np.ndarray:
    """RGB of the brick wall at column `xs` of wall `wall`, `zs` pixels up."""
    brick = (xs + zs % 2 * (BRICK // 2)) // BRICK
    tone = BRICK_TONES[white(brick, zs, 9) % len(BRICK_TONES)]
    light = np.full(PILASTER_PITCH, 100)
    light[3:5] = PILASTER_SHADOW
    light[12] = PILASTER_SIDE[wall]
    return (np.array(FACE_COLOR[True, wall]) * (100 + tone)
            * light[xs % PILASTER_PITCH, None] // 10000)


def render_back_wall(wall: int, index: int, artificial: bool,
                     geom: hex_synth.HexGeom | None = None) -> np.ndarray:
    """Render one cliff-face cell: HxWx4 RGBA, `alpha = 0` off the wall.

    The engine piles the level walls of one and two steps up under
    the others, so the texture repeats every two steps.
    """
    if geom is None:
        geom = hex_synth.HexGeom()
    h1, h2 = hex_synth.decode_cliff_index(index)
    mask = hex_synth.wall_mask(wall, 0, h1 * geom.lift, h2 * geom.lift, geom)
    # the lowest row of a wall one step high all along is its foot
    level = hex_synth.wall_mask(wall, 0, geom.lift, geom.lift, geom)
    foot = geom.h - 1 - np.argmax(level[::-1], axis=0)
    ys, xs = np.nonzero(mask)
    zs = (foot[xs] - ys) % (2 * geom.lift)
    face = _bricks if artificial else _rock
    buf = np.zeros((geom.h, geom.w, 4), dtype=np.uint8)
    left = geom.vx[hex_synth.CLIFF_WALL_ENDPOINTS[wall][0]]
    rgb = face(xs - left, zs, wall, geom)
    buf[ys, xs, :3] = np.clip(rgb, 0, 255)
    buf[ys, xs, 3] = 255
    return buf


def main():
    p = argparse.ArgumentParser(description="Render one hex cliff-face (back-wall) cell.")
    p.add_argument("wall", type=int, choices=(0, 1, 2),
                   help="0 = NW edge, 1 = N edge, 2 = NE edge")
    p.add_argument("index", type=int,
                   help=f"per-wall image index (1..{IMAGE_COUNT - 1}; 0 is no cliff)")
    p.add_argument("flavor", choices=("natural", "fundament"),
                   help="natural cliff or man-made fundament platform")
    p.add_argument("out", type=Path, help="output PNG path")
    p.add_argument("--w", type=int, default=hex_synth.DEFAULT_W,
                   help=f"raster tile width (default {hex_synth.DEFAULT_W})")
    args = p.parse_args()

    geom = hex_synth.HexGeom(raster_w=args.w)
    cell = render_back_wall(args.wall, args.index,
                            artificial=(args.flavor == "fundament"),
                            geom=geom)
    Image.fromarray(cell, mode="RGBA").save(str(args.out))


if __name__ == "__main__":
    main()
