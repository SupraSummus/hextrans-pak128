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
from itertools import product
from pathlib import Path

from . import way_topology as wt
from .bespoke import bake_atlas
from .hex_synth import HexGeom
from .livery import render_owned
from .render import HexCamera, Model, face_shade
from .snow import snowed
from .way import (
    HEX_ENTRIES,
    SLOPE_HEX_DOUBLE_ENTRIES,
    SLOPE_HEX_ENTRIES,
    SLOPE_HEX_HALF_DOUBLE_ENTRIES,
    SLOPE_HEX_HALF_ENTRIES,
)


WINTER = "_winter"        # in the names of the atlases under snow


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


def _render(cs: wt.CrossSection, layer: Layer, winter: bool, lay, *args):
    m = Model()
    lay(m, *args)
    if winter:
        m = snowed(m, face_shade((0.0, 0.0, 1.0), cs.ambient))
    return render_owned(m, camera(layer.drop, cs.ambient), layer.name)


def render_flat(cs: wt.CrossSection, edges, layer: Layer = Layer(),
                winter: bool = False):
    return _render(cs, layer, winter, cs.paint_edges, edges)


def slope_cells(has_double_slopes: bool) -> dict[str, list]:
    """The slopes a way is drawn on, by the suffix of their atlas: the
    `ImageUp` keys of each, and `lay(cs, model)`, which lays the way on
    it.  A narrow and a wide ramp climb the same chord, so their keys
    share a cell; a double ramp has no wide form."""
    ramps, halves = [], []
    for steps, axes, ends in (
            (1, SLOPE_HEX_ENTRIES, SLOPE_HEX_HALF_ENTRIES),
            (2, SLOPE_HEX_DOUBLE_ENTRIES, SLOPE_HEX_HALF_DOUBLE_ENTRIES),
    )[:1 + has_double_slopes]:
        def keys(label):
            axis, *rest = label.split("_", 1)
            wide = ["_".join([axis, "wide", *rest])] if steps == 1 else []
            return [f"ImageUp[{slot}]" for slot in [label, *wide]]
        ramps += [(keys(label), partial(wt.lay_axis_slope, low_edge=edge,
                                        steps=steps))
                  for label, edge in axes]
        halves += [(keys(label), partial(wt.lay_axis_slope_half,
                                         low_edge=edge, steps=steps,
                                         high_half=high))
                   for label, edge, high in ends]
    return {"_slope": ramps, "_slope_half": halves}


def bake_way_atlases(cs: wt.CrossSection, *, out_dir: Path, name: str,
                     has_double_slopes: bool = False,
                     lone: bool = False, slopes: bool = True,
                     layers: tuple[Layer, ...] = (Layer(),),
                     winter: bool = False) -> None:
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

    Each of `layers` gets a set of these atlases, `<name>_hex<suffix>*`,
    and with `winter` one under snow (`snow.snowed`),
    `<name>_hex_winter<suffix>*`.

    `dat_image_lines` gives the `.dat` key of each cell.
    """
    for layer, snow in product(layers, (False, True)[:1 + winter]):
        stem = f"{name}_hex{WINTER * snow}{layer.suffix}"
        for suffix, cells in (slope_cells(has_double_slopes).items()
                              if slopes else ()):
            bake_atlas(out_png=out_dir / f"{stem}{suffix}.png",
                       entries=[(keys[0], partial(_render, cs, layer, snow,
                                                  partial(lay, cs)))
                                for keys, lay in cells],
                       cols_per_row=6)
        bake_atlas(out_png=out_dir / f"{stem}.png",
                   entries=[(ribi, partial(render_flat, cs, edges, layer,
                                     snow))
                            for ribi, edges in HEX_ENTRIES],
                   cols_per_row=8)
        if lone:
            bake_atlas(out_png=out_dir / f"{stem}_lone.png",
                       entries=[("-", partial(render_flat, cs, (), layer,
                                           snow))])


def dat_image_lines(name: str, *, season: int | None = 0,
                    has_double_slopes: bool = False,
                    lone: bool = False, slopes: bool = True,
                    layers: tuple[Layer, ...] = (Layer(),),
                    winter: bool = False) -> list[str]:
    """The `.dat` lines keying the cells `bake_way_atlases` writes for
    `name`, for one season, or for a way object, which has none, with
    `season=None`; with `winter` for both."""
    lines = []
    if winter:
        lines = dat_image_lines(
            name, has_double_slopes=has_double_slopes, lone=lone,
            slopes=slopes, layers=layers)
        season = 1
    k = "" if season is None else f"[{season}]"
    for layer in layers:
        prefix = layer.key
        stem = f"{name}_hex{WINTER * winter}{layer.suffix}"
        at = f",0,{layer.drop}" if layer.drop else ""
        if lone:
            lines.append(f"{prefix}Image[-]{k}={stem}_lone.0.0{at}")
        lines += [f"{prefix}Image[{label}]{k}={stem}.{i // 8}.{i % 8}{at}"
                  for i, (label, _) in enumerate(HEX_ENTRIES)]
        for suffix, cells in (slope_cells(has_double_slopes).items()
                              if slopes else ()):
            lines += [f"{prefix}{key}{k}={stem}{suffix}.{i // 6}.{i % 6}{at}"
                      for i, (keys, _) in enumerate(cells) for key in keys]
    return lines
