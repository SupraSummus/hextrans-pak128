"""Bakes the forty trees for the hex grid as `plants.py` grows them from
`trees.toml`, five ages in as many seasons as each has.

    python3 -m landscape.trees.hex_trees.scene
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

from tools.threed import jobs
from tools.threed.bespoke import bake_distinct
from tools.threed.building_kit import rewrite_images
from tools.threed.old_sheets import Directory
from tools.threed.sprite_diff import Sprite
from tools.threed.sprite_kit import CELLS

from . import plants

TREES = Path(__file__).resolve().parents[1]


def images(name: str) -> dict[str, tuple[int, str]]:
    """The age and the look that each image shows."""
    return {f"Image[{age}][{season}]": (age, look)
            for age, own in enumerate(plants.looks(name))
            for season, look in enumerate(own)}


def originals() -> list[Sprite]:
    return [Sprite("trees", "landscape/trees", 128, name, key.lower(),
                   partial(plants.grow, name, *shown), Directory.plant)
            for name in plants.names()
            for key, shown in images(name).items()]


def bake(dat: Path) -> None:
    name = dat.stem
    camera, offset = CELLS[176]     # room for the shadows of the tallest
    shown = images(name)
    drawn = {one: plants.draw(plants.grow(name, *one), camera)
             for one in dict.fromkeys(shown.values())}
    refs = bake_distinct(dat.with_name(f"{name}_hex.png"),
                         [drawn[one] for one in shown.values()], 5)
    rewrite_images(dat, {name: [
        f"{key}={ref}{offset}" for key, ref in zip(shown, refs)]})


if __name__ == "__main__":
    jobs.each(bake, [(TREES / f"{name}.dat",) for name in plants.names()])
