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

from dataclasses import dataclass
from functools import partial
from pathlib import Path

from . import way_topology as wt
from .bespoke import bake_atlas
from .hex_synth import HexGeom
from .render import HexCamera, Model, render
from .way import (
    HEX_ENTRIES,
    SLOPE_HEX_DOUBLE_ENTRIES,
    SLOPE_HEX_ENTRIES,
    SLOPE_HEX_HALF_DOUBLE_ENTRIES,
    SLOPE_HEX_HALF_ENTRIES,
)


@dataclass(frozen=True)
class Layer:
    """One set of a way's atlases: the `Model` layer it shows (None for
    all quads at once), the prefix of its `.dat` keys, the suffix of its
    files, and how many pixels lower the engine draws it, which gives
    the cell room for what stands under the way (`camera`)."""
    name: str | None = None
    key: str = ""
    suffix: str = ""
    drop: int = 0


def back_front(back: int = 0, front: int = 0) -> tuple[Layer, Layer]:
    """The layers of a way with parts drawn over the vehicles, each with
    its `drop`; they differ where the way is taller than one cell."""
    return Layer("back", drop=back), Layer("front", "Front", "_front", front)


def camera(drop: int, ambient: float) -> HexCamera:
    """The hex camera of a cell the engine draws `drop` pixels lower."""
    return HexCamera(anchor_y=HexGeom().mid_y - drop, ambient=ambient)


def _render(cs: wt.CrossSection, layer: Layer, lay, *args, **kw):
    m = Model()
    lay(m, *args, **kw)
    return render(m, camera(layer.drop, cs.ambient), layer_filter=layer.name)


def render_flat(cs: wt.CrossSection, edges, layer: Layer = Layer()):
    return _render(cs, layer, cs.paint_edges, edges)


def _render_slope(cs: wt.CrossSection, low_edge: str, layer: Layer, *,
                  steps: int):
    return _render(cs, layer, partial(wt.lay_axis_slope, cs), low_edge,
                   steps=steps)


def _render_slope_half(cs: wt.CrossSection, low_edge: str, layer: Layer, *,
                       steps: int, high_half: bool):
    return _render(cs, layer, partial(wt.lay_axis_slope_half, cs), low_edge,
                   steps=steps, high_half=high_half)


def bake_way_atlases(cs: wt.CrossSection, *, out_dir: Path, name: str,
                     has_double_slopes: bool = False,
                     lone: bool = False, slopes: bool = True,
                     layers: tuple[Layer, ...] = (Layer(),)) -> None:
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

    Each of `layers` gets a set of these atlases, `<name>_hex<suffix>*`.

    `dat_image_lines` gives the `.dat` key of each cell.
    """
    for layer in layers:
        stem = f"{name}_hex{layer.suffix}"
        if slopes:
            _bake_slopes(cs, out_dir=out_dir, stem=stem, layer=layer,
                         has_double_slopes=has_double_slopes)
        bake_atlas(out_png=out_dir / f"{stem}.png",
                   entries=[(ribi, partial(render_flat, cs, edges, layer))
                            for ribi, edges in HEX_ENTRIES],
                   cols_per_row=8)
        if lone:
            bake_atlas(out_png=out_dir / f"{stem}_lone.png",
                       entries=[("-", partial(render_flat, cs, (), layer))])


def _bake_slopes(cs: wt.CrossSection, *, out_dir: Path, stem: str,
                 layer: Layer, has_double_slopes: bool) -> None:
    ramps, halves = [], []
    for steps, axes, ends in (
            (1, SLOPE_HEX_ENTRIES, SLOPE_HEX_HALF_ENTRIES),
            (2, SLOPE_HEX_DOUBLE_ENTRIES, SLOPE_HEX_HALF_DOUBLE_ENTRIES),
    )[:1 + has_double_slopes]:
        ramps += [(label, partial(_render_slope, cs, edge, layer, steps=steps))
                  for label, edge in axes]
        halves += [(label, partial(_render_slope_half, cs, edge, layer,
                                   steps=steps, high_half=high))
                   for label, edge, high in ends]
    bake_atlas(out_png=out_dir / f"{stem}_slope.png", entries=ramps,
               cols_per_row=6)
    bake_atlas(out_png=out_dir / f"{stem}_slope_half.png", entries=halves,
               cols_per_row=6)


def dat_image_lines(name: str, *, season: int = 0,
                    has_double_slopes: bool = False,
                    lone: bool = False, slopes: bool = True,
                    layers: tuple[Layer, ...] = (Layer(),)) -> list[str]:
    """The `.dat` lines keying the cells `bake_way_atlases` writes for
    `name`, for one season.  A narrow and a wide ramp climb the same
    chord, so their keys share a cell; a double ramp has no wide form."""
    k = f"[{season}]"
    lines = []
    for layer in layers:
        prefix, stem = layer.key, f"{name}_hex{layer.suffix}"
        at = f",0,{layer.drop}" if layer.drop else ""
        if lone:
            lines.append(f"{prefix}Image[-]{k}={stem}_lone.0.0{at}")
        lines += [f"{prefix}Image[{label}]{k}={stem}.{i // 8}.{i % 8}{at}"
                  for i, (label, _) in enumerate(HEX_ENTRIES)]
        if slopes:
            lines += _slope_lines(f"{prefix}ImageUp", k, stem, at,
                                  has_double_slopes)
    return lines


def _slope_lines(key, k, stem, at, has_double_slopes):
    def keyed(label, cell):
        axis, rest = (label.split("_", 1) + [""])[:2]
        keys = [label]
        if "double" not in label:
            keys.append(f"{axis}_wide_{rest}" if rest else f"{axis}_wide")
        return [f"{key}[{slot}]{k}={cell}{at}" for slot in keys]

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
