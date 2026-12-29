"""The atlases of a way, `way_topology.CrossSection`: its tiles on level
ground and, unless it is built there only, on slopes, with the `.dat`
lines that key them (engine `descriptor/way_image_keys`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from . import jobs, way_topology as wt
from .bespoke import bake_atlas
from .building_kit import rewrite_images
from .hex_synth import HexGeom
from .render import HexCamera, Model, face_shade, render
from .snow import snowed
from .way import HEX_ENTRIES, HEX_OPPOSITE_EDGE, SLOPE_EDGES


WINTER = "_winter"        # in the names of the atlases under snow


@dataclass(frozen=True)
class Layer:
    """One set of a way's atlases: the `Model` layer it shows (None for
    all quads at once), the prefix of its `.dat` keys and the suffix of
    its files."""
    name: str | None = None
    key: str = ""
    suffix: str = ""


# Of a way with parts drawn over the vehicles.
BACK_FRONT = Layer("back"), Layer("front", "Front", "_front")


# --- What is higher than a cell -----------------------------------------------

def _rows(image: np.ndarray) -> np.ndarray:
    return np.flatnonzero(image[..., 3].any(axis=1))


def _fits(image: np.ndarray) -> bool:
    rows = _rows(image)
    return not len(rows) or np.ptp(rows) < HexGeom().h


def shared(under: int, *layers: np.ndarray) -> tuple[np.ndarray, ...]:
    """The `layers` of a tile, back and front, so that each fits in a cell.
    If one is too high, the front takes the lowest rows of the back, where
    they are rows from `under` on: these show no more of the way than its
    piers, which hide no vehicle.  If they are not, or the front has no
    room for them, it takes the top rows of both, and the back the lowest:
    a vehicle is under the one and beside the other."""
    if all(map(_fits, layers)):
        return layers
    h = HexGeom().h
    back, front = (image.copy() for image in layers)
    whole = np.where(front[..., 3:] > 0, front, back)
    foot = _rows(back)[0] + h
    front[foot:] = whole[foot:]
    if foot >= under and _fits(front):
        back[foot:] = 0
        return back, front
    rows = _rows(whole)
    top, foot = rows[-1] + 1 - h, rows[0] + h
    front[:top], back[:top] = whole[:top], 0
    back[foot:], front[foot:] = whole[foot:], 0
    return back, front


def fitted(image: np.ndarray, top: int) -> tuple[np.ndarray, int]:
    """The cell of `image` from the row `top` on, or as much further down
    or up as what it shows needs, and how much lower that is."""
    h, rows = HexGeom().h, _rows(image)
    at = min(max(top, rows[-1] + 1 - h), rows[0]) if len(rows) else top
    cell = image[at:at + h]
    if len(_rows(cell)) < len(rows):
        raise ValueError("higher than a cell")
    return cell, int(at - top)


def lower(drop: int) -> str:
    """What a `.dat` adds to a cell the engine draws `drop` px lower."""
    return f",0,{drop}" if drop else ""


# --- The images ---------------------------------------------------------------

ABOVE = 64      # rows drawn over the cell of a way, more than any needs


def _render(cs: wt.CrossSection, layers, winter: bool, drop: int, lay,
            slope=None) -> dict:
    """The cells by `(under snow, layer)` of the way that `lay` lays, also
    under snow with `winter`, and how many pixels lower the engine draws
    each: `drop`, or less if the way is too high for that."""
    camera = HexCamera(anchor_y=HexGeom().mid_y - drop, ambient=cs.ambient,
                       slope=slope, above=ABOVE)
    models = {False: Model()}
    lay(cs, models[False])
    if winter:
        models[True] = snowed(models[False],
                              face_shade((0.0, 0.0, 1.0), cs.ambient))
    cells = {}
    for snow, m in models.items():
        images = shared(ABOVE + HexGeom().h - drop, *(
            render(m, camera, layer.name) for layer in layers))
        for layer, image in zip(layers, images):
            cell, lower = fitted(image, ABOVE)
            cells[snow, layer] = cell, drop + lower
    return cells


def flat(edges):
    """`lay(cs, model)` for the way through `edges` on level ground."""
    return lambda cs, model: cs.paint_edges(model, edges)


def render_flat(cs: wt.CrossSection, edges):
    return _render(cs, [Layer()], False, 0, flat(edges))[False, Layer()][0]


def slope_cells(has_double_slopes: bool) -> dict[str, list]:
    """The slopes a way is drawn on, by the suffix of their atlas: the
    `ImageUp` keys of each, `lay(cs, model)`, which lays the way on it,
    right over it or from one of its ends to the middle, and the slope.
    A narrow and a wide slope climb alike, so their keys share a cell."""
    climbs = ((1, ("", "_wide")), (2, ("_double",)))[:1 + has_double_slopes]

    def cells(*ends):
        """Of the way through the edges that `ends` picks from the low and
        the high one, by what they add to the key."""
        return [([f"ImageUp[{low.lower()}{form}{end}]" for form in forms],
                 partial(wt.lay_slope, low_edge=low, steps=steps,
                         edges=(low, HEX_OPPOSITE_EDGE[low])[picked]),
                 wt.slope_face(low, steps))
                for steps, forms in climbs for end, picked in ends
                for low in SLOPE_EDGES]
    return {"_slope": cells(("", slice(2))),
            "_slope_half": cells(("_low_half", slice(1)),
                                 ("_high_half", slice(1, 2)))}


def bake_way_atlases(cs: wt.CrossSection, *, out_dir: Path, name: str,
                     has_double_slopes: bool = False,
                     lone: bool = False, slopes: bool = True,
                     layers: tuple[Layer, ...] = (Layer(),),
                     drop: int = 0, winter: bool = False,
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
    layer is kept whole, as the engine wants an `Image[-]`.  The engine
    draws the cells `drop` pixels lower, which gives them room for what
    stands under the way.

    The keys are of `season`; a way object has none, `None`.
    """
    sheets = [("_lone", 1, [(["Image[-]"], flat(()))])] if lone else []
    sheets += [("", 8, [([f"Image[{ribi}]"], flat(edges))
                        for ribi, edges in HEX_ENTRIES])]
    if slopes:
        sheets += [(suffix, 6, cells) for suffix, cells
                   in slope_cells(has_double_slopes).items()]
    drawn = {suffix: [_render(cs, layers, winter, drop, *cell)
                      for _, *cell in cells]
             for suffix, _, cells in sheets}
    lines = []
    for snow, layer, (suffix, cols, cells) in product(
            (False, True)[:1 + winter], layers, sheets):
        stem = f"{name}_hex{WINTER * snow}{layer.suffix}{suffix}"
        out_png = out_dir / f"{stem}.png"
        images, drops = zip(*(cell[snow, layer] for cell in drawn[suffix]))
        if layer != layers[0] and not any(im[..., 3].any() for im in images):
            out_png.unlink(missing_ok=True)
            continue
        refs = bake_atlas(out_png, images, cols)
        k = "" if season is None else f"[{season + snow}]"
        lines += [f"{layer.key}{key}{k}={ref}{lower(at)}"
                  for (keys, *_), ref, at in zip(cells, refs, drops)
                  for key in keys]
    return lines


def _bake_tier(dat: Path, cs: wt.CrossSection, layers, drop: int,
               winter: bool) -> None:
    double = re.search(r"^has_double_slopes=1",
                       dat.read_text(errors="replace"), re.M) is not None
    rewrite_images(dat, {dat.stem: bake_way_atlases(
        cs, out_dir=dat.parent, name=dat.stem, lone=True,
        has_double_slopes=double, winter=winter, layers=layers, drop=drop)})


def bake_tiers(tiers: dict[str, wt.CrossSection], root: Path, *,
               layers: tuple[Layer, ...] = (Layer(),), drop: int = 0,
               winter: bool = True) -> None:
    """Bake each of `tiers`, by the stem of its `.dat` in `root`, where the
    object has that name in any case, and key its cells there.  It has the
    double ramps if the `.dat` says so."""
    jobs.each(_bake_tier, [(root / f"{name}.dat", cs, layers, drop, winter)
                           for name, cs in tiers.items()])
