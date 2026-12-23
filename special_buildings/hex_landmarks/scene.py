"""3D models of the pak128 one-tile monuments and attractions for the
hex grid.

Forty-eight landmarks, each its own `.dat` under
`special_buildings/monuments`, `city` and `landscape`.  `LANDMARKS`
maps each building's name to a function that builds it in the frame of
the side it faces, in the module named after its folder; `parts.py` is
what they share.  A building with one layout faces SE, so it shows two
sides as pak128's did; one with two faces S and SE.  Winter, where the
`.dat` has it, puts snow on roofs and lawns.

Each follows its original.  The square tile, 128 px wide, becomes the
plot of `PLOT`, so in a cell of the original, `x` px right of its middle
and `y` px above its lower tip,

    x = 51.6 (s + p)        y = 32 + 63.5 z - 25.4 (s - p)

and what stands on the plot is read off the cell with these.
`tools/threed/square_diff.py` lays the two over each other.

    python3 -m special_buildings.hex_landmarks.scene
    python3 -m special_buildings.hex_landmarks.scene --preview out.png
    python3 -m tools.threed.square_diff \\
        special_buildings.hex_landmarks.scene Windmill -o diff.png
"""
from __future__ import annotations

import argparse
import re
from functools import partial
from pathlib import Path

from PIL import Image

from tools.threed.blocks import FACES
from tools.threed.building import composite, ground_cell, render_tiles
from tools.threed.building_kit import AMBIENT, bake_rotations, rewrite_images
from tools.threed.hex_synth import HexGeom
from tools.threed.render import Model
from tools.threed.square_diff import View
from tools.threed.way import edge_frame

from . import city, landscape, monuments
from .parts import Look, PLOT

SPECIAL_DIR = Path(__file__).resolve().parent.parent
LEVELS = 5          # heights a landmark may take, for the tallest tower
FOLDERS = ("monuments", "city", "landscape")
LANDMARKS = {**monuments.LANDMARKS, **city.LANDMARKS,
             **landscape.LANDMARKS}


def buildings():
    """`(dat, name, layouts, seasons)` of every one-tile building here."""
    out = []
    for folder in FOLDERS:
        for dat in sorted((SPECIAL_DIR / folder).glob("*.dat")):
            text = dat.read_text(errors="replace")
            for block in re.split(r"(?im)^\s*obj\s*=", text)[1:]:
                if not block.strip().lower().startswith("building"):
                    continue
                name = re.search(r"(?im)^\s*name\s*=\s*(\S+)", block).group(1)
                if name not in LANDMARKS:
                    continue
                dims = re.search(r"(?im)^\s*dims\s*=\s*([\d, ]+)", block)
                parts = [int(x) for x in dims.group(1).split(",")] if dims \
                    else [1, 1]
                keys = re.findall(r"(?im)^\s*backimage((?:\[\d+\])+)", block)
                seasons = 1 + max((int(re.findall(r"\d+", k)[5])
                                   for k in keys if k.count("[") >= 6),
                                  default=0)
                out.append((dat, name, parts[2] if len(parts) > 2 else 1,
                            seasons))
    return out


def faces(layouts: int):
    return ("SE",) if layouts == 1 else FACES[:layouts]


def model_of(name, face, snow=False) -> Model:
    model = Model()
    LANDMARKS[name](model, edge_frame(face), Look(snow))
    return model


TURNED_BACK = ("RADIO_TOWER_0",)     # its layout 0 faces N, not S


def square_views():
    """What `tools.threed.square_diff` compares: every view that the
    original has, its E, or its only one, being the model's SE."""
    for dat, name, layouts, _ in buildings():
        for layout in range(layouts):
            quarter = layouts - 1 - layout
            if name in TURNED_BACK:
                quarter = -quarter
            yield View(f"{dat.relative_to(SPECIAL_DIR.parent)}/{name}",
                       partial(model_of, name, "SE"), 30.0 - 90.0 * quarter,
                       2 * PLOT, layout)


def bake_pakset() -> None:
    for dat, name, layouts, seasons in buildings():
        png = dat.with_name(f"{dat.stem}_hex.png")
        lines = []
        for season in range(seasons):
            stem = png.stem if season == 0 else f"{png.stem}_winter"
            out = png.with_name(f"{stem}.png")
            got = bake_rotations([model_of(name, f, season == 1)
                                  for f in faces(layouts)], out,
                                 levels=LEVELS)
            lines += [re.sub(r"\]\[0\]=", f"][{season}]=", line, count=1)
                      for line in got]
        rewrite_images(dat, {name: lines})


def preview(out: Path) -> None:
    grass = ground_cell(HexGeom())
    names = list(LANDMARKS)
    cells = [composite(render_tiles(model_of(n, "SE"), (1, 1),
                                    levels=LEVELS, ambient=AMBIENT), grass)
             for n in names]
    w = max(c.width for c in cells)
    h = max(c.height for c in cells)
    cols = 8
    sheet = Image.new("RGBA",
                      (w * cols, h * ((len(cells) + cols - 1) // cols)))
    for k, c in enumerate(cells):
        sheet.alpha_composite(c, ((k % cols) * w,
                                  (k // cols) * h + h - c.height))
    sheet.save(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path,
                    help="write every landmark facing SE on grass here "
                         "instead of baking")
    a = ap.parse_args()
    if a.preview:
        preview(a.preview)
    else:
        bake_pakset()
