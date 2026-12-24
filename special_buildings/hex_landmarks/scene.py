"""3D models of the pak128 one-tile monuments and attractions for the
hex grid.

Forty-eight landmarks, each its own `.dat` under
`special_buildings/monuments`, `city` and `landscape`.  `LANDMARKS`
maps each building's name to a function that builds it in the frame of
the side it faces, in the module named after its folder, on the plot of
`tools/threed/plot.py`, with the trees and flowers they share in
`parts.py`.  A building with one layout faces SE, so it
shows two sides as pak128's did; one with two faces S and SE.  Winter,
where the `.dat` has it, puts snow on roofs and lawns.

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

from tools.threed.blocks import FACES
from tools.threed.building_kit import bake_seasons, preview
from tools.threed.plot import PLOT, Look
from tools.threed.render import Model
from tools.threed.snow import under_snow
from tools.threed.square_diff import View
from tools.threed.way import edge_frame

from . import city, landscape, monuments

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


# On a town square, whose paving is carried on to the hex.
TO_HEX = ("JUSTICE", "Russian_Cathedral")


def model_of(name, face, snow=False, square=False) -> Model:
    """`square` leaves the ground as pak128 has it."""
    model = Model()
    LANDMARKS[name](model, edge_frame(face),
                    Look(snow, name in TO_HEX and not square))
    return under_snow(model) if snow else model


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
                       partial(model_of, name, "SE", square=True),
                       30.0 - 90.0 * quarter, 2 * PLOT, layout)


def bake_pakset() -> None:
    for dat, name, layouts, seasons in buildings():
        bake_seasons(dat, name, [[model_of(name, f, snow)
                                  for f in faces(layouts)]
                                 for snow in (False, True)[:seasons]],
                     levels=LEVELS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path,
                    help="write every landmark facing SE on grass here "
                         "instead of baking")
    a = ap.parse_args()
    if a.preview:
        preview([model_of(name, "SE") for name in LANDMARKS], (1, 1),
                a.preview, levels=LEVELS, cols=8)
    else:
        bake_pakset()
