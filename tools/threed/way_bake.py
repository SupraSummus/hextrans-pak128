"""Shared baker for hex way-asset atlases.

Every hex way asset emits the same atlases — flat ribi cells and,
unless it is built on flat ground only, axis-slope crossings and
half-slope stubs — and uses the same chord/caps frame machinery from
`way_topology.py`.  This module is the single bake entry point that
threads a `CrossSection` through `for_edges_paths` / `lay_axis_slope`
/ `lay_axis_slope_half` and writes the PNGs.

Caller responsibility shrinks to: define a `CrossSection`, point at
an output dir, declare whether the tier has `has_double_slopes`.
The writer returns the `.dat` lines that key the cells it lays down, in
the vocabulary of the engine's
`descriptor/way_image_keys::slope_slot_keys`.
"""
from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import product
from pathlib import Path

from . import way_topology as wt
from .bespoke import bake_atlas
from .building_kit import rewrite_images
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


def _render(cs: wt.CrossSection, layers, winter: bool, lay) -> dict:
    """The images by `(under snow, layer)` of the way that `lay` lays,
    also under snow with `winter`."""
    models = {False: Model()}
    lay(cs, models[False])
    if winter:
        models[True] = snowed(models[False],
                              face_shade((0.0, 0.0, 1.0), cs.ambient))
    return {(snow, layer): render_owned(m, camera(layer.drop, cs.ambient),
                                        layer.name)
            for snow, m in models.items() for layer in layers}


def flat(edges):
    """`lay(cs, model)` for the way through `edges` on level ground."""
    return lambda cs, model: cs.paint_edges(model, edges)


def render_flat(cs: wt.CrossSection, edges):
    return _render(cs, [Layer()], False, flat(edges))[False, Layer()]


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
                     winter: bool = False,
                     season: int | None = 0) -> list[str]:
    """Bake the hex atlases for one way asset and return the `.dat`
    lines that key their cells.

    - `<name>_hex.png` — 8×8 ribi atlas (63 cells, last slot empty),
      in `HEX_ENTRIES` popcount-then-ribi order.
    - `<name>_hex_slope.png`, when `slopes` — axis crossings.  1×6 for
      single-height only; 2×6 for `has_double_slopes` tiers (row 0
      single, row 1 `0→2` double).
    - `<name>_hex_slope_half.png`, when `slopes` — half-slope stubs (way
      ends on the ramp's low or high edge).  2×6 (row 0 = low halves,
      row 1 = high halves) for single-height only; 4×6 with rows 2-3
      carrying the matching double-height variants when
      `has_double_slopes`.
    - `<name>_hex_lone.png`, when `lone` — the way through no edge,
      for `Image[-]`, a tile with no neighbour.

    Each of `layers` gets a set of these atlases, `<name>_hex<suffix>*`,
    and with `winter` one under snow (`snow.snowed`),
    `<name>_hex_winter<suffix>*`.  An atlas of a further layer with
    nothing drawn on it is left out, and so are its keys; the first
    layer is kept whole, as the engine wants an `Image[-]`.

    The keys are of `season`; a way object has none, `None`.
    """
    sheets = [("_lone", 1, [(["Image[-]"], flat(()))])] if lone else []
    sheets += [("", 8, [([f"Image[{ribi}]"], flat(edges))
                        for ribi, edges in HEX_ENTRIES])]
    if slopes:
        sheets += [(suffix, 6, cells) for suffix, cells
                   in slope_cells(has_double_slopes).items()]
    drawn = {suffix: [_render(cs, layers, winter, lay) for _, lay in cells]
             for suffix, _, cells in sheets}
    lines = []
    for snow, layer, (suffix, cols, cells) in product(
            (False, True)[:1 + winter], layers, sheets):
        stem = f"{name}_hex{WINTER * snow}{layer.suffix}{suffix}"
        out_png = out_dir / f"{stem}.png"
        images = [cell[snow, layer] for cell in drawn[suffix]]
        if layer != layers[0] and not any(im[..., 3].any() for im in images):
            out_png.unlink(missing_ok=True)
            continue
        bake_atlas(out_png=out_png, cols_per_row=cols,
                   entries=[(keys[0], lambda im=im: im)
                            for (keys, _), im in zip(cells, images)])
        k = "" if season is None else f"[{season + snow}]"
        at = f",0,{layer.drop}" if layer.drop else ""
        lines += [f"{layer.key}{key}{k}={stem}.{i // cols}.{i % cols}{at}"
                  for i, (keys, _) in enumerate(cells) for key in keys]
    return lines


def bake_tiers(tiers: dict[str, wt.CrossSection], root: Path, *,
               layers: tuple[Layer, ...] = (Layer(),),
               winter: bool = True) -> None:
    """Bake each of `tiers`, by the stem of its `.dat` in `root`, where the
    object has that name in any case, and key its cells there.  It has the
    double ramps if the `.dat` says so."""
    def double(name):
        dat = (root / f"{name}.dat").read_text(errors="replace")
        return re.search(r"^has_double_slopes=1", dat, re.M) is not None

    with ProcessPoolExecutor() as pool:
        jobs = {name: pool.submit(
            bake_way_atlases, cs, out_dir=root, name=name, lone=True,
            has_double_slopes=double(name), winter=winter, layers=layers)
            for name, cs in tiers.items()}
        for name, job in jobs.items():
            rewrite_images(root / f"{name}.dat", {name: job.result()})
