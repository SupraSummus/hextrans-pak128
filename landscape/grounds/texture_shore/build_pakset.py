#!/usr/bin/env python3
"""Bake the hex pakset's shore-transition deliverable from `render.py`.

Thin caller of `hex_synth.bake_pakset` — see that helper for the
shared atlas / .dat / argparse skeleton across synth-overlay
families.

Run:
    python3 build_pakset.py [--w 128] [--cols 12] [--out-dir <dir>]

Re-running this script should produce a byte-identical diff
against the committed PNG/.dat (CI's lint workflow enforces it).
"""

from __future__ import annotations

from pathlib import Path

from . import render
from tools.threed import hex_synth


HEADER_DOC = """\
One Image[<slope_t>][<water_mask>] entry per slope and corner atom
(`hex_synth.corner_atoms`).
Bit `ci` of the mask is set where hex corner `ci` meets water
at the water's level (`surface_t::get_corner_climates` in the engine).

The .dat indexes by raw `slope_t` (base-4 per corner: E=1, SE=4, SW=16,
W=64, NW=256, NE=1024) and the 6-bit water mask (E=1, SE=2, SW=4, W=8,
NW=16, NE=32).

{n_entries} populated entries out of {n_slots} declared image slots
× 64 mask values.

The engine's `draw_alpha` reads only the **red channel** (`ALPHA_RED`,
mask 0x7c00), so RED = water shows; BLUE (or any non-red colour) =
water suppressed (climate texture wins).  A position-deterministic
hashed dither at the wet/dry boundary preserves the gritty soft-edge
look of the legacy `texture_shore.png`.

Per-line comment carries the per-corner height tuple and the per-
corner mask-flag tuple, both as (E SE SW W NW NE).
"""


if __name__ == "__main__":
    hex_synth.bake_pakset(
        script_path=Path(__file__).resolve(),
        asset_name="texture_shore",
        obj_name="ShoreTrans",
        header_doc=HEADER_DOC,
        render_cell=lambda slope, water_mask, geom: render.render_shore(
            slope, water_mask, geom=geom),
        iter_entries=hex_synth.corner_atom_entries,
    )
