"""City buildings for the hex grid, one tile each, and their bake.

pak128 has well over a thousand city buildings, each a hand-drawn square
sprite.  `cityhouses/` describes them in tables, the houses and workplaces by
their parts (`named.py`), the blocks of flats as rows of one kit
(`hex_blocks/flats.py`), and here a `Family` of them is baked.

A city building turns to face its road on any of the six hex sides:
`stadt_t::orient_city_building` uses layouts 0..5 of an 8-layout
building as S, SE, N, NW, NE, SW (`ribi_t::layout_to_ribi`).  The
bake renders those six and points layouts 6 and 7 at 0 and 1.
Season 1, where the `.dat` has one, is winter: snow on the roofs and
the ground.
"""
from __future__ import annotations

import argparse
import re
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image

from . import jobs
from .bespoke import bake_atlas
from .building import composite, ground_cell, render_tiles
from .building_kit import AMBIENT, FACES, rewrite_images
from .hex_synth import HexGeom
from .plot import PLOT
from .render import ELEV, PIXELS_PER_UNIT, Model
from .solids import Frame
from .special_colours import SHOWN
from .square_diff import View
from .way import edge_frame

TILE = 2 * PLOT     # what a side of pak128's square tile becomes
# A pixel of its drawing, along the ground and up.
PX = TILE / 64
UP = float(TILE / (PIXELS_PER_UNIT * np.cos(ELEV)))

# The frames of a building that faces the square roads.
SQUARE = [Frame(u) for u in ((0, -1), (1, 0), (0, 1), (-1, 0))]


# --- Bake ---------------------------------------------------------------------

def layout_face(layout: int) -> int:
    """The face a layout shows: 0..5 their own, 6 and 7 those of 0, 1."""
    return layout if layout < 6 else layout - 6


def bake_city(models: list[list[Model]], out_png: Path, layouts: int,
              ambient=AMBIENT) -> list[str]:
    """Write the atlas of a one-tile city building, `models[season][face]`
    over the six faces, a column per face and a row per season and
    height; return the `.dat` image lines for `layouts` layouts."""
    stacks = [[render_tiles(m, (1, 1), ambient=ambient, exact=SHOWN)[(0, 0)]
               for m in row]
              for row in models]
    heights = max(len(s) for row in stacks for s in row)
    blank = np.zeros_like(stacks[0][0][0])
    cells = {(season, z, face): s[z] if z < len(s) else blank
             for season, row in enumerate(stacks) for z in range(heights)
             for face, s in enumerate(row)}
    refs = dict(zip(cells, bake_atlas(out_png, cells.values(), len(FACES),
                                      palette=True)))
    return [f"BackImage[{layout}][0][0][{z}][0][{season}]="
            + refs[season, z, layout_face(layout)]
            for season, row in enumerate(stacks) for layout in range(layouts)
            for z in range(len(row[layout_face(layout)]))]


def city_buildings(dat: Path) -> list[dict[str, str]]:
    """The `key=value` fields of each building in `dat` (keys
    lower-case), with `seasons`: how many its images have."""
    out = []
    text = dat.read_text(errors="replace")
    for block in re.split(r"(?im)^\s*obj\s*=", text)[1:]:
        if not block.strip().lower().startswith("building"):
            continue
        f = {}
        for line in block.splitlines():
            m = re.match(r"^\s*([A-Za-z_]+)\s*=\s*(.*?)\s*$", line)
            if m:
                f.setdefault(m.group(1).lower(), m.group(2))
        keys = re.findall(r"(?im)^\s*backimage((?:\[\d+\])+)", block)
        f["seasons"] = str(1 + max((int(re.findall(r"\d+", k)[5])
                                     for k in keys if k.count("[") >= 6),
                                    default=0))
        out.append(f)
    return out


class Family:
    """The buildings of some folders of `cityhouses`, and the `specs` that
    say what each looks like, for `build` to make a model of, with a frame
    and the season.  `ambient` is the light on a wall in the shade."""

    def __init__(self, scene: str, *folders: str, build, specs: dict,
                 ambient=AMBIENT):
        self.build, self.specs, self.ambient = build, specs, ambient
        self.home = Path(scene).resolve().parent
        self.folders = [self.home.parent / f for f in folders]

    def buildings(self) -> list[tuple[Path, dict[str, str]]]:
        """Each building's `.dat` and its fields."""
        return [(dat, f) for folder in self.folders
                for dat in sorted(folder.glob("*.dat"))
                for f in city_buildings(dat)]

    def square_view(self, path: str, spec: dict, view: int) -> View:
        """The model over the original's layout `view`, a quarter turn
        from the one before."""
        return View(path, partial(self.build, spec, SQUARE[view]), 0.0, TILE,
                    view, ambient=self.ambient)

    def square_views(self):
        """What `tools.threed.square_diff` compares: the views each spec
        was read from."""
        for dat, f in self.buildings():
            path = dat.relative_to(self.home.parents[1]) / f["name"]
            spec = self.specs[f["name"]]
            for view in spec["views"]:
                yield self.square_view(str(path), spec, view)

    def bake_one(self, dat: Path, f: dict[str, str]) -> None:
        models = [[self.build(self.specs[f["name"]], edge_frame(face), snow)
                   for face in FACES] for snow in range(int(f["seasons"]))]
        png = dat.with_name(f"{dat.stem}_hex.png")
        rewrite_images(dat, {f["name"]: bake_city(
            models, png, 8, self.ambient)})

    def preview(self, out: Path, count: int, start: int, snow: bool) -> None:
        """`count` buildings from `start`, each facing a different side."""
        grass = ground_cell(HexGeom())
        cells = [composite(render_tiles(
                     self.build(self.specs[f["name"]], edge_frame(FACES[k % 6]),
                                snow), (1, 1), ambient=self.ambient), grass)
                 for k, (_, f) in enumerate(
                     self.buildings()[start:start + count])]
        w = max(c.width for c in cells)
        h = max(c.height for c in cells)
        cols = 8
        sheet = Image.new("RGBA", (w * cols, h * -(-len(cells) // cols)))
        for k, c in enumerate(cells):
            sheet.alpha_composite(c, ((k % cols) * w,
                                      (k // cols) * h + h - c.height))
        sheet.save(out)

    def main(self) -> None:
        ap = argparse.ArgumentParser()
        ap.add_argument("--preview", type=Path,
                        help="write --count buildings from --start, each "
                             "facing a side, here instead of baking")
        ap.add_argument("--count", type=int, default=24)
        ap.add_argument("--start", type=int, default=0)
        ap.add_argument("--snow", action="store_true")
        a = ap.parse_args()
        if a.preview:
            self.preview(a.preview, a.count, a.start, a.snow)
            return
        jobs.each(self.bake_one, self.buildings())
        print(f"baked {len(self.buildings())} buildings")
