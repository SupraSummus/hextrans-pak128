"""Bakes the forty trees for the hex grid from `trees.json`
(`measure.py`), five ages in as many seasons as each has.

    python3 -m landscape.trees.hex_trees.scene
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tools.threed.bespoke import bake_distinct
from tools.threed.building_kit import rewrite_images

from . import plants

HERE = Path(__file__).resolve().parent


def bake(name: str, images) -> None:
    dat = HERE.parent / f"{name}.dat"
    refs = bake_distinct(
        dat.with_name(f"{name}_hex.png"),
        [plants.draw(plants.grow(name, spec, last=key[0] == "4"))
         for key, spec in images.items()], 5)
    rewrite_images(dat, {name: [f"Image[{key.replace(',', '][')}]={ref}"
                                for key, ref in zip(images, refs)]})


if __name__ == "__main__":
    trees = json.loads((HERE / "trees.json").read_text())
    with ProcessPoolExecutor() as pool:
        list(pool.map(bake, trees, trees.values()))
