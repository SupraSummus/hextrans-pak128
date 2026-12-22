#!/usr/bin/env python3
"""Canonical renderer for the hex ground pakset's lightmap cells.

The pakset deliverable splits per-tile geometry from per-climate biome
art exactly the way pak128 does: a grayscale lightmap PNG carries the
hex silhouette and the per-region shading; pak128's existing
`texture-climate.png` carries the biome colours unchanged.  At runtime
the engine multiplies the two via `create_textured_tile`, so we never
need to bake climate colours into a candidate render — only the
lightmap.

Per-region shading uses `hex_synth.find_min_partition`, the engine's
`ground_surface.h` cut, so multi-region slopes
(saddles, wedges) get one shaded face per coplanar region rather than
a single average shade (`hex_synth.face_shading`).

Geometry, slope decoding, partitioning, and polygon fill are pulled
from `tools/threed/hex_synth.py` so the per-asset bakers (lightmap,
borders, …) share one definition of "what is a hex slope" and stay in
lockstep.

Usage:
    render.py <slope> <out.png>          # one lightmap cell
    build_pakset.py                      # bake the full atlas
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from tools.threed.hex_synth import (
    DEFAULT_W,
    HexGeom,
    decode_corner_heights,
    face_brightness,
    find_min_partition,
    iter_region_shading,
    iter_valid_slopes,
    region_face,
    silhouette_mask,
)
from tools.threed.lightmap import brightness_to_grey


def _check_slopes_show() -> None:
    """Every sloped face is half a grey step or more off flat ground,
    so the dither shows it: no slope reads as flat."""
    for slope in iter_valid_slopes():
        ch = decode_corner_heights(slope)
        for region in find_min_partition(slope):
            if len({ch[i] for i in region}) > 1:
                b = face_brightness(region_face(region, slope))
                assert abs(b - 1.0) >= 1 / 32, f"slope {slope} reads as flat"


_check_slopes_show()


def _check_tiles_meet() -> None:
    """Flat tiles on the engine's lattice, a column step `(3u, u)` and a
    row step `(0, 2u)` (`display/hex_proj.h`), cover each pixel once."""
    geom = HexGeom()
    u = geom.u
    y, x = np.nonzero(silhouette_mask(0, geom))
    column = x // (3 * u)
    cover = np.zeros((2 * u, 3 * u), dtype=int)
    np.add.at(cover, ((y - column * u) % (2 * u), x % (3 * u)), 1)
    assert (cover == 1).all(), "flat tiles overlap or leave gaps"


_check_tiles_meet()


def render_lightmap(slope: int, geom: HexGeom | None = None,
                    regions: list[list[int]] | None = None) -> np.ndarray:
    """Render one slope's lightmap cell, cut into `regions`, by default
    those of natural ground.

    Per-region brightness from `hex_synth.iter_region_shading`, encoded
    as a dithered 5-bit grey via `brightness_to_grey` — see
    `tools/threed/lightmap.py` for the `create_textured_tile`
    multiplier convention and the reserved-palette dodge.

    Hex shape is carried in the alpha channel (255 inside, 0 outside).
    The engine's `create_textured_tile` walks the lightmap RLE, so the
    transparent border becomes the implicit hex mask in the final
    composited tile.
    """
    if geom is None:
        geom = HexGeom()
    if regions is None:
        regions = find_min_partition(slope)

    buf = np.zeros((geom.h, geom.w, 4), dtype=np.uint8)
    iy, ix = np.mgrid[0:geom.h, 0:geom.w]
    for mask, brightness in iter_region_shading(slope, regions, geom):
        buf[mask, :3] = brightness_to_grey(brightness, ix[mask], iy[mask])
        buf[mask, 3] = 255

    return buf


def save_rgba(buf: np.ndarray, path: Path):
    Image.fromarray(buf, mode="RGBA").save(str(path))


def main():
    p = argparse.ArgumentParser(description="Render one hex slope as a grayscale "
                                            "lightmap cell.")
    p.add_argument("slope", type=int, help="raw slope_t index (0..4095)")
    p.add_argument("out", type=Path, help="output PNG path")
    p.add_argument("--w", type=int, default=DEFAULT_W,
                   help=f"raster tile width (default {DEFAULT_W})")
    args = p.parse_args()

    geom = HexGeom(raster_w=args.w)
    save_rgba(render_lightmap(args.slope, geom=geom), args.out)


if __name__ == "__main__":
    main()
