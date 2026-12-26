"""Farm fields for the hex grid.

A field covers its tile to the edges, as pak128's do, and joins the next
one.  It has four seasonal images and one for snow: `field_t` picks by
month, and shows the last above the snowline.  `CROPS` gives the soil and
the plants of each; those of the forest plantation are four firs on the
engine's grass (`crops.py`).

Writes `fields_hex.png` (a row per field, a column per image) next to
the factories and rewrites each field's `Image[k]` lines.

    python3 -m factories.hex_fields.scene
    python3 -m factories.hex_fields.scene --preview out.png
"""
from __future__ import annotations

import argparse
import math
from functools import partial
from pathlib import Path

from PIL import Image

from landscape.trees.hex_trees import plants
from tools.threed import jobs
from tools.threed.bespoke import bake_atlas
from tools.threed.building import composite, ground_cell
from tools.threed.building_kit import AMBIENT, rewrite_images
from tools.threed.hex_synth import HEX_CORNER_XY, HexGeom
from tools.threed.plot import PLOT, SQUARE_RING
from tools.threed.render import (
    SQUARE_VIEW, SUN_DIR, HexCamera, Model, render)
from tools.threed.solids import Frame
from tools.threed.sprite_kit import SQUARE_STILL
from tools.threed.square_diff import View

from .crops import Plants, Soil, field, firs

FACTORIES_DIR = Path(__file__).resolve().parent.parent
OUT_PNG = FACTORIES_DIR / "fields_hex.png"

EAST = (math.sqrt(3) / 2, 0.5)
SOUTH_EAST = (math.sqrt(3) / 2, -0.5)

SOIL = Soil((124, 64, 4), (70, 44, 18))
SNOW = Soil((212, 212, 226), (196, 196, 210), fleck=(188, 174, 166),
            share=0.3)
DARK = Soil((54, 45, 22), (26, 20, 6), furrow=0.45)
STALKS = (1.1, 0.6, None)       # a light side, a dark one and a gap
LEAVES = (1.0, 0.7, 0.9)
HUSKS = (1.05, 0.35, 0.85)      # of the corn, dark between them

# The `.dat` of each, the way its rows run and its five images.
CROPS = {
    "grain_field": ("fields_agriculture", SOUTH_EAST, (
        (SOIL, None),
        (SOIL, Plants(0.08, (178, 214, 86), (96, 92, 34), STALKS)),
        (SOIL, Plants(0.11, (168, 216, 74), (92, 98, 36), STALKS)),
        (SOIL, Plants(0.15, (244, 240, 104), (176, 160, 52), (1.05, 0.7, 0.2))),
        (SNOW, None))),
    "cotton_field": ("fields_agriculture", SOUTH_EAST, (
        (Soil(SOIL.light, SOIL.dark, fleck=(60, 124, 50), share=0.05), None),
        (SOIL, Plants(0.06, (62, 134, 54), (70, 84, 28), LEAVES,
                      0.6, 0.6)),
        (SOIL, Plants(0.065, (78, 156, 74), (50, 88, 40), LEAVES,
                      fleck=(196, 204, 190), share=0.12)),
        (SOIL, Plants(0.068, (244, 238, 234), (112, 96, 82), LEAVES,
                      fleck=(120, 70, 28), share=0.08)),
        (SNOW, None))),
    "corn_field": ("corn_farm", EAST, (
        (DARK, None),
        (DARK, Plants(0.18, (62, 112, 66), (24, 46, 24), HUSKS, rough=0.6,
                      fleck=(100, 74, 40), share=0.12)),
        (DARK, Plants(0.26, (54, 102, 56), (18, 40, 20), HUSKS, 0.9, 0.6,
                      fleck=(176, 168, 112), share=0.2)),
        (DARK, Plants(0.22, (160, 156, 114), (62, 60, 36), HUSKS,
                      rough=0.6)),
        (Soil((240, 238, 232), (108, 106, 104), furrow=0.3), None))),
}
FOREST = "forestplantation_field"


def hex_model(name: str, k: int) -> Model:
    _, way, seasons = CROPS[name]
    return field([tuple(map(float, q)) for q in HEX_CORNER_XY], Frame(way),
                 *seasons[k])


def square_model(name: str, k: int) -> Model:
    """On the plot of `tools/threed/plot.py`, its `s` along x."""
    _, way, seasons = CROPS[name]
    return field(SQUARE_RING, Frame((1.0, 0.0) if way == SOUTH_EAST
                                    else (0.0, 1.0)), *seasons[k])


def square_firs() -> Model:
    m = Model()
    for pts, colour in zip(*firs().posed(SQUARE_STILL, SQUARE_VIEW, SUN_DIR)):
        m.add_quad(pts.tolist(), tuple(colour.tolist()))
    return m


def square_views():
    """For `tools.threed.square_diff`: a view for each image."""
    for name, (dat, *_) in CROPS.items():
        for k in range(5):
            yield View(f"factories/{dat}.dat/{name}",
                       partial(square_model, name, k), 0.0, 2 * PLOT, k)
    yield View(f"factories/forestplantation.dat/{FOREST}", square_firs, 0, 1)


def cells():
    camera = HexCamera(ambient=AMBIENT)
    return [[render(hex_model(name, k), camera) for k in range(5)]
            for name in CROPS] + [[plants.draw(firs(2 * PLOT, k == 4))
                                   for k in range(5)]]


def bake_pakset() -> None:
    refs = bake_atlas(OUT_PNG, [im for row in cells() for im in row], 5)
    dats = [dat for dat, *_ in CROPS.values()] + ["forestplantation"]
    # Through `jobs`: the farms and quarries write to some of these files.
    jobs.each(rewrite_images, [
        (FACTORIES_DIR / f"{dat}.dat", {name: [
            f"Image[{k}]={ref}"
            for k, ref in enumerate(refs[5 * row:5 * row + 5])]})
        for row, (dat, name) in enumerate(zip(dats, (*CROPS, FOREST)))])


def preview(out: Path) -> None:
    """Each field in each season on a patch of seven tiles."""
    rows = cells()
    sheets = []
    for row in rows:
        for im in row:
            tiles = {(x, y): [im] for x, y in ((0, 0), (1, 0), (0, 1), (1, -1),
                                               (-1, 1), (-1, 0), (0, -1))}
            sheets.append(composite(tiles, ground_cell(HexGeom())))
    w, h = sheets[0].size
    sheet = Image.new("RGBA", (w * 5, h * len(rows)))
    for k, s in enumerate(sheets):
        sheet.alpha_composite(s, ((k % 5) * w, (k // 5) * h))
    sheet.save(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path,
                    help="write every field on a patch of tiles instead of "
                         "baking")
    a = ap.parse_args()
    if a.preview:
        preview(a.preview)
    else:
        bake_pakset()
