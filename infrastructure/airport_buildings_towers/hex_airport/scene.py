"""3D models of the pak128 airport buildings and towers for the hex grid.

All of them but `Very_Big_Terminal` are one-tile station extensions on
the plot of `tools/threed/plot.py`, in all six layouts.  The buildings of
a year share a style and a module: `era_1920.py`, `era_1930.py`,
`era_1950.py` and `era_1990.py`; the radar is in `aerials.py`.

    python3 -m infrastructure.airport_buildings_towers.hex_airport.scene
    python3 -m infrastructure.airport_buildings_towers.hex_airport.scene --preview out.png
"""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from tools.threed.bespoke import bake_atlas
from tools.threed.blocks import FACES
from tools.threed.building import render_tiles
from tools.threed.building_kit import (
    AMBIENT, preview, rewrite_images, set_layouts)
from tools.threed.plot import PLOT
from tools.threed.props import along
from tools.threed.render import Model
from tools.threed.square_diff import View
from tools.threed.way import edge_frame

from . import aerials, era_1920, era_1930, era_1950, era_1990

AIRPORT_DIR = Path(__file__).resolve().parent.parent
ROOT = "infrastructure/airport_buildings_towers"

# Builders by name of the object; its `.dat` has the name in small
# letters.  The front of a building looks along `-p`.
MODELS = {
    "Airport1920_AirportBlg": era_1920.airport,
    "PostOffice1920_AirportBlg": era_1920.post_office,
    "Tower1920_AirportBlg": era_1920.tower,
    "Terminal1930_AirportBlg": era_1930.terminal,
    "BigTerminal1930_AirportBlg": era_1930.big_terminal,
    "Airport1930PostOffice": era_1930.post_office,
    "Tower1930_AirportBlg": era_1930.tower,
    "Terminal1950_AirportBlg_S": era_1950.terminal(1),
    "BigTerminal1950_AirportBlg_S": era_1950.terminal(3, emblem=True),
    "LuftPost1950_AirportBlg": era_1950.air_mail,
    "Tower1950_AirportBlg": era_1950.tower,
    "Radar3": aerials.radar,
    "Airport1990_Entrance_AirportBlg": era_1990.entrance,
    "Airport1990_Gates_AirportBlg": era_1990.gates,
    "Airport1990_Small_AirportBlg": era_1990.small_terminal,
    "Airport1990_Small_PostOffice": era_1990.small_post,
    "Airport1990_PostOffice": era_1990.post_office,
    "Airport1990_Big_AirportBlg": era_1990.big_terminal,
    "Airport1990_Big_PostOffice": era_1990.big_post,
    "Airport1990_Warehouse": era_1990.warehouse,
    "Tower1990_AirportBlg": era_1990.tower,
}
# The images of a full turn of an aerial, and the milliseconds each stays.
TURNS = {"Radar3": (18, 100), "Tower1990_AirportBlg": (8, 300)}
# The quarter turns from S to where the front looks in each layout of the
# original, of those pak128 drew from more than one side.
DRAWN = {
    "Airport1920_AirportBlg": (0, 1), "PostOffice1920_AirportBlg": (0, 1),
    "LuftPost1950_AirportBlg": (0, 1), "Airport1990_Gates_AirportBlg": (0, 1),
    "Terminal1930_AirportBlg": (2, 1, 0, 3),
    "BigTerminal1930_AirportBlg": (2, 1, 0, 3),
    "Terminal1950_AirportBlg_S": (2, 1, 0, 3),
    "BigTerminal1950_AirportBlg_S": (2, 1, 0, 3),
    "Airport1990_Entrance_AirportBlg": (2, 1, 0, 3),
}


def model_of(name, face, turn=0) -> Model:
    """`turn` counts the images of an aerial that turns."""
    model = Model()
    fr = along(edge_frame(face), 0.0, 0.0, 90)
    MODELS[name](model, fr, *([turn] if name in TURNS else []))
    return model


def square_views():
    """What `tools.threed.square_diff` compares."""
    for name in MODELS:
        for layout, k in enumerate(DRAWN.get(name, (0,))):
            yield View(f"{ROOT}/{name.lower()}.dat/{name}",
                       partial(model_of, name, "SE"), 90.0 * k - 60.0,
                       2 * PLOT, layout)


def bake_model(name: str) -> None:
    """The six layouts, a column each, and a row for every height; one
    where the aerial turns has a row for each of its images."""
    images, pace = TURNS.get(name, (1, 0))
    stacks = [[render_tiles(model_of(name, face, turn), (1, 1), levels=4,
                            ambient=AMBIENT)[(0, 0)] for face in FACES]
              for turn in range(images)]
    blank = np.zeros_like(stacks[0][0][0])

    def cell(turn, layout, z):
        stack = stacks[turn][layout]
        return stack[z] if z < len(stack) else blank
    dat = AIRPORT_DIR / f"{name.lower()}.dat"
    entries, lines = [], []
    if pace:
        lines.append(f"animation_time={pace}")
    for z in range(max(len(s) for row in stacks for s in row)):
        still = all(np.array_equal(cell(0, lo, z), cell(turn, lo, z))
                    for turn in range(len(stacks)) for lo in range(len(FACES)))
        for turn in range(1 if still else len(stacks)):
            row = len(entries) // len(FACES)
            for lo in range(len(FACES)):
                entries.append((f"[{lo}][{z}][{turn}]",
                                partial(cell, turn, lo, z)))
                lines.append(f"BackImage[{lo}][0][0][{z}][{turn}][0]="
                             f"{dat.stem}_hex.{row}.{lo}")
    bake_atlas(out_png=dat.with_name(f"{dat.stem}_hex.png"), entries=entries,
               cols_per_row=len(FACES))
    rewrite_images(dat, {name: lines})
    set_layouts(dat, {name: len(FACES)})


def bake_pakset() -> None:
    for name in MODELS:
        bake_model(name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path,
                    help="write every layout on grass here, a row for each "
                         "of the `MODELS`, instead of baking")
    a = ap.parse_args()
    if a.preview:
        preview([model_of(name, face) for name in MODELS for face in FACES],
                (1, 1), a.preview, cols=len(FACES))
    else:
        bake_pakset()
