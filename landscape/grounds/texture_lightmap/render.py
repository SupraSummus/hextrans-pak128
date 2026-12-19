#!/usr/bin/env python3
"""Canonical renderer for the hex ground pakset's lightmap cells.

The pakset deliverable splits per-tile geometry from per-climate biome
art exactly the way pak128 does: a grayscale lightmap PNG carries the
hex silhouette and the per-region shading; pak128's existing
`texture-climate.png` carries the biome colours unchanged.  At runtime
the engine multiplies the two via `create_textured_tile`, so we never
need to bake climate colours into a candidate render — only the
lightmap.

An earlier crash-fast probe validated bit-for-bit that this renderer
reproduces the engine's `synth_overlay::rasterise_ground` flat-tile
output across all 8 climates, so we trust the documented constants in
`synth_geometry.h` (vertex layout, lift, fill convention).  Going forward this script *is* the canonical source
of truth for the hex ground deliverable; the engine's in-process synth
path is just a runtime fallback floor.

Per-region shading uses `hex_synth.find_min_partition`, the engine's
`ground_surface.h` cut, so multi-region slopes
(saddles, wedges) get one shaded face per coplanar region rather than
a single average shade (`hex_synth.face_brightness`).

Geometry, slope decoding, partitioning, and polygon fill are pulled
from `tools/threed/hex_synth.py` so the per-asset bakers (lightmap,
borders, …) share one definition of "what is a hex slope" and stay in
lockstep when the engine's synth_geometry constants move.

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


def render_lightmap(slope: int, geom: HexGeom | None = None) -> np.ndarray:
    """Render one slope's lightmap cell.

    Per-region brightness from `hex_synth.iter_region_shading`, encoded
    as a dithered 5-bit grey via `brightness_to_grey` — see
    `tools/threed/lightmap.py` for the `create_textured_tile`
    multiplier convention and the reserved-palette dodge.

    Hex shape is carried in the alpha channel (255 inside, 0 outside).
    The engine's `create_textured_tile` walks the lightmap RLE, so the
    transparent border becomes the implicit hex mask in the final
    composited tile.  The regions are `hex_synth.iter_region_polygons`'
    so `silhouette_mask` can't drift away from this baker's silhouette
    by construction.
    """
    if geom is None:
        geom = HexGeom()

    buf = np.zeros((geom.h, geom.w, 4), dtype=np.uint8)
    iy, ix = np.mgrid[0:geom.h, 0:geom.w]
    for mask, brightness in iter_region_shading(slope, geom):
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
