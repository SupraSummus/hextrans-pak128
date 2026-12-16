"""Shared baker for hex way-asset atlases.

Every hex way asset emits the same atlases — flat ribi cells and,
unless it is built on flat ground only, axis-slope crossings and
half-slope stubs — and uses the same chord/caps frame machinery from
`way_topology.py`.  This module is the single bake entry point that
threads a `CrossSection` through `for_edges_paths` / `lay_axis_slope`
/ `lay_axis_slope_half` and writes the PNGs.

Caller responsibility shrinks to: define a `CrossSection`, point at
an output dir, declare whether the tier has `has_double_slopes`.
`dat_image_lines` gives the `.dat` keys of the cells this writer lays
down; the key vocabulary is the engine's
`descriptor/way_image_keys::slope_slot_keys`.
"""
from __future__ import annotations

import re
from pathlib import Path

from . import way_topology as wt
from .bespoke import bake_atlas
from .building_kit import edit_dat
from .render import HexCamera, Model, render
from .way import (
    HEX_ENTRIES,
    SLOPE_HEX_DOUBLE_ENTRIES,
    SLOPE_HEX_ENTRIES,
    SLOPE_HEX_HALF_DOUBLE_ENTRIES,
    SLOPE_HEX_HALF_ENTRIES,
)


# The `Model` layers a way is baked in, each with its `.dat` key
# prefix and atlas suffix: all quads at once, or back and front apart.
ONE_LAYER = ((None, "", ""),)
BACK_FRONT = (("back", "", ""), ("front", "Front", "_front"))


def render_flat(cs: wt.CrossSection, edges, layer=None):
    m = Model()
    cs.paint_edges(m, edges)
    return render(m, HexCamera(), layer_filter=layer)


def _render_slope(cs: wt.CrossSection, low_edge: str, *, steps: int, layer):
    m = Model()
    wt.lay_axis_slope(cs, m, low_edge, steps=steps)
    return render(m, HexCamera(), layer_filter=layer)


def _render_slope_half(cs: wt.CrossSection, low_edge: str, *, steps: int,
                       high_half: bool, layer):
    m = Model()
    wt.lay_axis_slope_half(cs, m, low_edge, steps=steps, high_half=high_half)
    return render(m, HexCamera(), layer_filter=layer)


def bake_way_atlases(cs: wt.CrossSection, *, out_dir: Path, name: str,
                     has_double_slopes: bool = False,
                     lone: bool = False, slopes: bool = True,
                     front: bool = False) -> None:
    """Bake the hex atlases for one way asset.

    - `<name>_hex.png` — 8×8 ribi atlas (63 cells, last slot empty),
      in `HEX_ENTRIES` popcount-then-ribi order.
    - `<name>_hex_slope.png`, when `slopes` — axis crossings.  1×6 for single-height
      only; 2×6 for `has_double_slopes` tiers (row 0 single, row 1
      `0→2` double).
    - `<name>_hex_slope_half.png`, when `slopes` — half-slope stubs (way ends on the
      ramp's low or high edge).  2×6 (row 0 = low halves, row 1 =
      high halves) for single-height only; 4×6 with rows 2-3 carrying
      the matching double-height variants when `has_double_slopes`.
    - `<name>_hex_lone.png`, when `lone` — the way through no edge,
      for `Image[-]`, a tile with no neighbour.

    With `front`, the quads of the "front" layer, drawn over the
    vehicles, go to a second set of these atlases, `<name>_hex_front*.png`.

    `dat_image_lines` gives the `.dat` key of each cell.
    """
    for layer, _, suffix in BACK_FRONT if front else ONE_LAYER:
        stem = f"{name}_hex{suffix}"
        if slopes:
            _bake_slopes(cs, out_dir=out_dir, stem=stem, layer=layer,
                         has_double_slopes=has_double_slopes)
        bake_atlas(out_png=out_dir / f"{stem}.png",
                   entries=[(ribi, lambda edges=edges, layer=layer:
                             render_flat(cs, edges, layer))
                            for ribi, edges in HEX_ENTRIES],
                   cols_per_row=8)
        if lone:
            bake_atlas(out_png=out_dir / f"{stem}_lone.png",
                       entries=[("-", lambda layer=layer:
                                 render_flat(cs, (), layer))])


def _bake_slopes(cs: wt.CrossSection, *, out_dir: Path, stem: str, layer,
                 has_double_slopes: bool) -> None:
    slope_entries = [
        (label, lambda e=edge: _render_slope(cs, e, steps=1, layer=layer))
        for label, edge in SLOPE_HEX_ENTRIES
    ]
    slope_half_entries = [
        (label, lambda e=edge, h=high: _render_slope_half(
            cs, e, steps=1, high_half=h, layer=layer))
        for label, edge, high in SLOPE_HEX_HALF_ENTRIES
    ]
    if has_double_slopes:
        slope_entries += [
            (label, lambda e=edge: _render_slope(cs, e, steps=2, layer=layer))
            for label, edge in SLOPE_HEX_DOUBLE_ENTRIES
        ]
        slope_half_entries += [
            (label, lambda e=edge, h=high: _render_slope_half(
                cs, e, steps=2, high_half=h, layer=layer))
            for label, edge, high in SLOPE_HEX_HALF_DOUBLE_ENTRIES
        ]
    bake_atlas(out_png=out_dir / f"{stem}_slope.png",
               entries=slope_entries, cols_per_row=6)
    bake_atlas(out_png=out_dir / f"{stem}_slope_half.png",
               entries=slope_half_entries, cols_per_row=6)


def dat_image_lines(name: str, *, season: int = 0,
                    has_double_slopes: bool = False,
                    lone: bool = False, slopes: bool = True,
                    front: bool = False) -> list[str]:
    """The `.dat` lines keying the cells `bake_way_atlases` writes for
    `name`, for one season.  A narrow and a wide ramp climb the same
    chord, so their keys share a cell; a double ramp has no wide form."""
    k = f"[{season}]"
    lines = []
    for _, prefix, suffix in BACK_FRONT if front else ONE_LAYER:
        stem = f"{name}_hex{suffix}"
        if lone:
            lines.append(f"{prefix}Image[-]{k}={stem}_lone.0.0")
        lines += [f"{prefix}Image[{label}]{k}={stem}.{i // 8}.{i % 8}"
                  for i, (label, _) in enumerate(HEX_ENTRIES)]
        if slopes:
            lines += _slope_lines(f"{prefix}ImageUp", k, stem,
                                  has_double_slopes)
    return lines


def _slope_lines(key, k, stem, has_double_slopes):
    def keyed(label, cell):
        axis, rest = (label.split("_", 1) + [""])[:2]
        keys = [label]
        if "double" not in label:
            keys.append(f"{axis}_wide_{rest}" if rest else f"{axis}_wide")
        return [f"{key}[{slot}]{k}={cell}" for slot in keys]

    lines = []
    ramps = SLOPE_HEX_ENTRIES + (SLOPE_HEX_DOUBLE_ENTRIES
                                 if has_double_slopes else [])
    for i, (label, _) in enumerate(ramps):
        lines += keyed(label, f"{stem}_slope.{i // 6}.{i % 6}")
    halves = SLOPE_HEX_HALF_ENTRIES + (SLOPE_HEX_HALF_DOUBLE_ENTRIES
                                       if has_double_slopes else [])
    for i, (label, _, _) in enumerate(halves):
        lines += keyed(label, f"{stem}_slope_half.{i // 6}.{i % 6}")
    return lines


IMAGE_LINE = re.compile(r"^\s*#?\s*\w*(Image|Diagonal)\w*\[", re.I)


def replace_dat_images(dat: Path, lines: dict[str, list[str]]) -> None:
    """In `dat`, replace the image lines of each object named in `lines`,
    commented-out ones too, by its list, where the first of them was.
    Names match in any case, so a file stem can name its way.
    A name with no image lines in `dat` is an error, not skipped."""
    lines = {name.lower(): block for name, block in lines.items()}

    def edit(old):
        out, name, placed = [], None, set()
        for line in old:
            if line.lower().startswith("name="):
                name = line.split("=", 1)[1].strip().lower()
            if name not in lines or not IMAGE_LINE.match(line):
                out.append(line)
            elif name not in placed:
                out += lines[name]
                placed.add(name)
        if missing := lines.keys() - placed:
            raise ValueError(f"{dat}: no image lines for {sorted(missing)}")
        return out
    edit_dat(dat, edit)
