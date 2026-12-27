"""3D models of the pak128 road, rail, tram and monorail depots for the hex grid.

A depot stands on a dead end and faces its exit, one layout per hex
side like the terminal stops (see `infrastructure.road_stops.hex_terminals`).
Each is a module of its own after the four sides pak128 drew, on the
plot of `tools/threed/plot.py`, with the exit in the wall at `-p`; what
they share is in `shell.py`.  The house stands across the tile centre,
so it is cut there (`render_layers`): the camera side goes to
`FrontImage`, over a vehicle inside, the rest to `BackImage`.

    python3 -m infrastructure.depots_rail_road_tram.hex_depots.scene
    python3 -m infrastructure.depots_rail_road_tram.hex_depots.scene --preview out.png
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Callable

from infrastructure.road_stops.hex_terminals.scene import (
    FACES, ROAD_050, junction_preview)
from tools.threed import jobs
from tools.threed.building_kit import (
    CAMERA, bake_layers, rewrite_images, set_layouts)
from tools.threed.plot import PLOT
from tools.threed.props import along
from tools.threed.render import Model
from tools.threed.shelter import joined, layers
from tools.threed.solids import Frame
from tools.threed.square_diff import View
from tools.threed.way import edge_frame

from . import car, monorail, train, tram

DEPOTS_DIR = Path(__file__).resolve().parent.parent
RAIL_060 = DEPOTS_DIR.parent / "rail_tracks" / "rail_060_tracks.dat"
MONORAIL_DIR = DEPOTS_DIR.parent / "schwebebahn_all"


@dataclass(frozen=True)
class Depot:
    name: str               # the .dat object
    png: str                # stem of the .dat and its legacy sheet
    build: Callable[[Model, Frame], None]
    preview_way: Path = ROAD_050
    folder: Path = DEPOTS_DIR
    # How far it stands behind the middle of the tile, over the end of the way.
    back: float = 0.0


DEPOTS = [
    Depot("CarDepot", "player-depot-road-128", car.depot),
    Depot("TrainDepot", "player-depot-rail_2-128", train.depot, RAIL_060),
    Depot("TramDepot", "player-depot-tram_0-128", tram.depot, back=0.2),
    Depot("MonorailDepot", "ls-depot-monorail", monorail.depot,
          folder=MONORAIL_DIR),
]


def model_of(d: Depot, face: str) -> Model:
    model = Model()
    d.build(model, along(edge_frame(face), -d.back, 0.0, 90))
    return model


def render_layers(d: Depot, face: str):
    return layers(joined(house=model_of(d, face)), CAMERA)


def views(depots):
    """What `tools.threed.square_diff` compares: layouts 0..3 of the
    originals have the exit on the S, E, N and W, each the model with it on
    the nearest side of a hex that lies on the same half of the screen."""
    for d in depots:
        root = f"infrastructure/{d.folder.name}"
        for k, (face, turn) in enumerate(
                (("SW", 60.0), ("SE", 30.0), ("NE", 60.0), ("NW", 30.0))):
            drawn = replace(d, back=0.0)    # in the middle of pak128's tile
            yield View(f"{root}/{d.png}.dat/{d.name}",
                       partial(model_of, drawn, face), turn, 2 * PLOT, k)


def bake_depot(dat: Path, d) -> None:
    lines = bake_layers([render_layers(d, face) for face in FACES],
                        dat.with_name(f"{dat.stem}_hex.png"))
    rewrite_images(dat, {d.name: lines})
    set_layouts(dat, len(FACES))


def bake(depots) -> None:
    jobs.each(bake_depot, [(d.folder / f"{d.png}.dat", d) for d in depots])


def preview(depots, out: Path) -> None:
    for d in depots:
        junction_preview([lambda f, d=d: render_layers(d, f)],
                         out.with_stem(f"{out.stem}_{d.name}"), d.preview_way)


def square_views():
    return views(DEPOTS)


def bake_pakset() -> None:
    bake(DEPOTS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path,
                    help="write each six times round a junction, one file "
                         "per depot suffixed with its name, instead of baking")
    a = ap.parse_args()
    if a.preview:
        preview(DEPOTS, a.preview)
    else:
        bake_pakset()
