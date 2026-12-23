"""3D models of the pak128 through depots for the hex grid.

A through depot stands on a straight way, open at both ends, with one
layout per hex axis (`Dims=1,1,3`: layouts 0, 1, 2 along the way from
S, SE and SW).  `DEPOTS` lists the railway depot of 1936 (`train_1936`),
on the plot of `tools/threed/plot.py`; `tools/threed/shelter.py` says
what is drawn over a train.  The ship depot is a yard in
`infrastructure.water_all.hex_water`.

    python3 -m infrastructure.depots_rail_road_tram.hex_through_depots.scene
    python3 -m infrastructure.depots_rail_road_tram.hex_through_depots.scene \
        --preview out.png
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable

from infrastructure.depots_rail_road_tram.hex_depots.scene import RAIL_060
from infrastructure.road_stops.hex_terminals.scene import junction_preview
from tools.threed.building_kit import (
    AMBIENT, bake_layers, rewrite_images, set_layouts)
from tools.threed.plot import PLOT
from tools.threed.props import along
from tools.threed.render import HexCamera, Model
from tools.threed.shelter import joined, layers
from tools.threed.solids import Frame
from tools.threed.square_diff import View
from tools.threed.way import edge_frame

from . import train_1936

DEPOTS_DIR = Path(__file__).resolve().parent.parent

# Layout -> the hex edge the way comes in from.
AXES = ("S", "SE", "SW")


@dataclass(frozen=True)
class ThroughDepot:
    name: str               # the .dat object
    png: str                # stem of the .dat and its legacy sheet
    build: Callable[[Model, Model, Model, Frame], None]
    preview_way: Path


DEPOTS = [ThroughDepot("Depot_train_1936", "depot_train_1936",
                       train_1936.depot, RAIL_060)]


def model_of(d: ThroughDepot, axis: str) -> Model:
    floor, house, roof = Model(), Model(), Model()
    d.build(floor, house, roof, along(edge_frame(axis), 0.0, 0.0, 90))
    return joined(floor=floor, house=house, roof=roof)


def render_layers(d: ThroughDepot, axis: str):
    return layers(model_of(d, axis), HexCamera(ambient=AMBIENT))


def square_views():
    """What `tools.threed.square_diff` compares: layouts 0 and 1 of the
    originals run N-S and E-W."""
    for d in DEPOTS:
        for k in range(2):
            yield View("infrastructure/depots_rail_road_tram/"
                       f"{d.png}.dat/{d.name}", partial(model_of, d, "S"),
                       90.0 * k, 2 * PLOT, k)


def bake_pakset() -> None:
    for d in DEPOTS:
        lines = bake_layers([render_layers(d, axis) for axis in AXES],
                            DEPOTS_DIR / f"{d.png}_hex.png")
        dat = DEPOTS_DIR / f"{d.png}.dat"
        rewrite_images(dat, {d.name: lines})
        set_layouts(dat, len(AXES))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path,
                    help="write each on the six legs of a junction, one "
                         "file per depot suffixed with its name, instead "
                         "of baking")
    a = ap.parse_args()
    if a.preview:
        opposite = {"N": "S", "NW": "SE", "NE": "SW"}
        for d in DEPOTS:
            junction_preview(
                [lambda f, d=d: render_layers(d, opposite.get(f, f))],
                a.preview.with_stem(f"{a.preview.stem}_{d.name}"),
                d.preview_way)
    else:
        bake_pakset()
