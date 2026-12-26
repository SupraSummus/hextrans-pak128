"""Bakes the forty trees for the hex grid from `trees.json`
(`measure.py`), five ages in as many seasons as each has.

    python3 -m landscape.trees.hex_trees.scene
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from tools.threed.bespoke import bake_distinct
from tools.threed.building_kit import rewrite_images
from tools.threed.sprite_diff import Sprite
from tools.threed.sprite_kit import CELLS

from . import measure, plants

HERE = Path(__file__).resolve().parent

TREES = HERE / "trees.json"


def trees() -> dict[str, dict[str, dict]]:
    out = json.loads(TREES.read_text())
    return {name: {key: images[spec] if isinstance(spec, str) else spec
                   for key, spec in images.items()}
            for name, images in out.items()}


def originals() -> list[Sprite]:
    return [Sprite("trees", "landscape/trees", 128, name,
                   f"image[{key.replace(',', '][')}]",
                   partial(plants.grow, name, spec), measure.view)
            for name, images in trees().items()
            for key, spec in images.items()]


def bake(name: str, images) -> None:
    dat = HERE.parent / f"{name}.dat"
    camera, offset = CELLS[176]     # room for the shadows of the tallest
    drawn = {id(spec): plants.draw(plants.grow(name, spec), camera)
             for spec in images.values()}
    refs = bake_distinct(dat.with_name(f"{name}_hex.png"),
                         [drawn[id(spec)] for spec in images.values()], 5)
    rewrite_images(dat, {name: [
        f"Image[{key.replace(',', '][')}]={ref}{offset}"
        for key, ref in zip(images, refs)]})


if __name__ == "__main__":
    known = trees()
    with ProcessPoolExecutor() as pool:
        list(pool.map(bake, known, known.values()))
