#!/usr/bin/env python3
"""Bake the hex pakset's slope-transition deliverable from `render.py`.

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
One Image[<slope_t>][<corner_mask>] entry per slope and corner atom
(`hex_synth.corner_atoms`).
The engine draws a climate over the corners where it is the highest
climate met, and snow over the slope's high corners.

The .dat indexes by raw `slope_t` (base-4 per corner: E=1, SE=4,
SW=16, W=64, NW=256, NE=1024) and the 6-bit corner mask (E=1,
SE=2, SW=4, W=8, NW=16, NE=32).

{n_entries} populated entries out of {n_slots} declared image slots
× 64 mask values.

The engine's `draw_alpha` reads two alpha keys from this same
texture: ALPHA_GREEN | ALPHA_BLUE for full transitions (climate
mixing, case-1 snowline) and ALPHA_BLUE alone for the tighter
case-2 snowline (mid-slope crossing — only the highest mask
region shows snow).  Three colours encode both:

  RED   — alpha=0 under both keys; base climate stays.
  GREEN — opaque under ALPHA_GREEN | ALPHA_BLUE; transparent
          under ALPHA_BLUE alone.
  BLUE  — opaque under both keys (the highest mask region).

A position-deterministic hashed dither at the band boundaries
preserves the gritty soft-edge look of the legacy
`texture_slope.png` rather than collapsing to clean lines.

Per-line comment carries the per-corner height tuple and the
per-corner mask-flag tuple, both as (E SE SW W NW NE).
"""


if __name__ == "__main__":
    hex_synth.bake_pakset(
        script_path=Path(__file__).resolve(),
        asset_name="texture_slope",
        obj_name="SlopeTrans",
        header_doc=HEADER_DOC,
        render_cell=lambda slope, corner_mask, geom: render.render_slope(
            slope, corner_mask, geom=geom),
        iter_entries=hex_synth.corner_atom_entries,
    )
