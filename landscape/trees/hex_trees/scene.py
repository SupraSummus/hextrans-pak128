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

from . import plants

HERE = Path(__file__).resolve().parent

TREES = HERE / "trees.json"


def trees() -> dict[str, dict[str, dict]]:
    """The images of each tree, with the boughs of its winter for one that
    is `plants.OPEN`."""
    out = json.loads(TREES.read_text())
    for name in plants.OPEN:
        for key, spec in out[name].items():
            if "clumps" in spec:
                spec |= {"boughs": out[name][f"{key[0]},2"]["boughs"],
                         "twigs": spec["bark"]}
    return out


def originals() -> list[Sprite]:
    return [Sprite("trees", "landscape/trees", 128, name,
                   f"image[{key.replace(',', '][')}]",
                   partial(plants.grow, name, spec, key))
            for name, images in trees().items()
            for key, spec in images.items()]


def bake(name: str, images) -> None:
    dat = HERE.parent / f"{name}.dat"
    refs = bake_distinct(
        dat.with_name(f"{name}_hex.png"),
        [plants.draw(plants.grow(name, spec, key))
         for key, spec in images.items()], 5)
    rewrite_images(dat, {name: [f"Image[{key.replace(',', '][')}]={ref}"
                                for key, ref in zip(images, refs)]})


if __name__ == "__main__":
    known = trees()
    with ProcessPoolExecutor() as pool:
        list(pool.map(bake, known, known.values()))
