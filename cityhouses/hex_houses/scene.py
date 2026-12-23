"""The pak128 houses (`cityhouses/res`, `res/no-winter`, `res/pioneer`)
for the hex grid.

352 residential buildings, one `.dat` each, from cottages to towers, with
some gardens, parks and pools among them.  Each is built from what
`cityhouses/measure.py` read off its original, `specs.json`, by
`tools.threed.city.measured`.

    python3 -m cityhouses.measure hex_houses
    python3 -m cityhouses.hex_houses.scene
    python3 -m cityhouses.hex_houses.scene --preview out.png [--count 24]
"""
from __future__ import annotations

import argparse
import functools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from tools.threed.building import composite, ground_cell, render_tiles
from tools.threed.building_kit import AMBIENT
from tools.threed.city import (FACES, bake_city, city_buildings, measured,
                               rewrite_city_building, square_view)
from tools.threed.hex_synth import HexGeom

CITY_DIR = Path(__file__).resolve().parent.parent
DIRS = [CITY_DIR / "res", CITY_DIR / "res" / "no-winter",
        CITY_DIR / "res" / "pioneer"]

SPECS = Path(__file__).with_name("specs.json")


@functools.cache
def specs() -> dict[str, dict]:
    return json.loads(SPECS.read_text())


def bake_one(dat: Path, f: dict[str, str]) -> None:
    models = [[measured(specs()[f["name"]], face, season == 1)
               for face in FACES] for season in range(int(f["seasons"]))]
    png = dat.with_name(f"{dat.stem}_hex.png")
    rewrite_city_building(dat, f["name"], bake_city(models, png, 8))


def buildings() -> list[tuple[Path, dict[str, str]]]:
    """Each building's `.dat` and its fields."""
    return [(dat, f) for folder in DIRS for dat in sorted(folder.glob("*.dat"))
            for f in city_buildings(dat)]


def square_views():
    """What `tools.threed.square_diff` compares: the views each spec was
    read from."""
    for dat, f in buildings():
        spec = specs()[f["name"]]
        for view in spec["views"]:
            yield square_view(f"{dat.relative_to(CITY_DIR.parent)}/{f['name']}",
                              spec, view)


def bake_pakset() -> None:
    # The workers find `bake_one` by its module's name: run as a script
    # (or by `tools.bake_all`), this module is a `__main__` they can't see.
    from cityhouses.hex_houses.scene import bake_one
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        list(pool.map(bake_one, *zip(*buildings()), chunksize=8))
    print(f"baked {len(buildings())} houses")


def preview(out: Path, count: int, start: int) -> None:
    """`count` houses from `start`, each facing a different side."""
    grass = ground_cell(HexGeom())
    cells = [composite(render_tiles(
                 measured(specs()[f["name"]], FACES[k % 6]), (1, 1), levels=6,
                 ambient=AMBIENT), grass)
             for k, (_, f) in enumerate(buildings()[start:start + count])]
    w = max(c.width for c in cells)
    h = max(c.height for c in cells)
    cols = 8
    rows = (len(cells) + cols - 1) // cols
    sheet = Image.new("RGBA", (w * cols, h * rows))
    for k, c in enumerate(cells):
        sheet.alpha_composite(c, ((k % cols) * w,
                                  (k // cols) * h + h - c.height))
    sheet.save(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path,
                    help="write --count houses from --start, each facing a "
                         "side, here instead of baking")
    ap.add_argument("--count", type=int, default=24)
    ap.add_argument("--start", type=int, default=0)
    a = ap.parse_args()
    if a.preview:
        preview(a.preview, a.count, a.start)
    else:
        bake_pakset()
