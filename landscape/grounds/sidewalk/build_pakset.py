#!/usr/bin/env python3
"""Bake the hex sidewalk (city-road pavement) deliverable from `render.py`.

Thin caller of `hex_synth.bake_pakset` — see that helper for the
shared atlas / .dat / argparse skeleton across the parametric ground
family.  This file carries only the sidewalk-specific bits: the
`render_cell` callback (which delegates to `render.render_sidewalk`)
and the per-asset doc paragraph that goes into the .dat header.

Run:
    python3 -m landscape.grounds.sidewalk.build_pakset

Re-running this script should produce a byte-identical diff against
the committed PNG/.dat (a future CI check will enforce that).
"""

from __future__ import annotations

from pathlib import Path

from . import render
from tools.threed import hex_synth


HEADER_DOC = """\
Two flat cells: Image[0][0] the bare pavement, Image[0][1] under snow.
The engine tiles each into a texture and lights it with the lightmap
of every ground shape, as it does the climates (`pavement_cell` in the
engine's `ground_desc.cc`), so no sloped cell is read.

Replaces upstream pak128's `Obj=misc Sidewalk` descriptor that was
keyed by the legacy 4-corner sprite index — see
`landscape/grounds/sidewalk/src/` for the upstream art kept as
reference.
"""


def entries(geom):
    yield 0, 0, (render.BARE,), "bare"
    yield 0, 1, (render.SNOWY,), "under snow"


if __name__ == "__main__":
    hex_synth.bake_pakset(
        script_path=Path(__file__).resolve(),
        asset_name="sidewalk",
        obj_name="Sidewalk",
        header_doc=HEADER_DOC,
        render_cell=render.render_sidewalk,
        iter_entries=entries,
        default_cols=2,
    )
