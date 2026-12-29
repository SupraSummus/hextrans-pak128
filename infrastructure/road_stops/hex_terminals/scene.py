"""3D models of the pak128 terminal road stops for the hex grid.

A terminal stands on a dead end and faces its exit.  The engine gives
it a layout per hex side when the .dat has six (layouts 0..5 face S,
SE, N, NW, NE, SW, as `ribi_t::layout_to_ribi`); with four it folds NE
and SW onto N and S.  `TERMINALS` lists the two pak128 terminals, each a
module of its own (`bus`, `freight`) after the four sides pak128 drew,
on the plot of `tools/threed/plot.py`, with the exit at `-p`; their
ground goes to the edges of the hex, as far as a vehicle drives.
`tools/threed/shelter.py` says what is drawn over a vehicle.

    python3 -m infrastructure.road_stops.hex_terminals.scene
    python3 -m infrastructure.road_stops.hex_terminals.scene --preview out.png
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable

from tools.threed.building_kit import CAMERA, FACES, bake_layers
from tools.threed.plot import HEX_RING, PLOT, SQUARE_RING
from tools.threed.props import along
from tools.threed.render import Model
from tools.threed.shelter import joined, layers
from tools.threed.solids import Frame
from tools.threed.square_diff import View
from tools.threed.way import edge_frame
from tools.threed.way_preview import junction_preview

from . import bus, freight

STOPS_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Terminal:
    name: str           # the .dat object
    dat: str            # the stem of its file
    build: Callable[[Model, Model, Model, Frame, list], None]


TERMINALS = [
    Terminal("bus_terminus", "terminus", bus.terminus),
    Terminal("CarStop", "player-loadbay-128", freight.loading_bay),
]


def model_of(t: Terminal, face: str, ring=HEX_RING) -> Model:
    """`ring` is the outline of its ground."""
    floor, house, roof = Model(), Model(), Model()
    t.build(floor, house, roof, along(edge_frame(face), 0.0, 0.0, 90),
            ring)
    return joined(floor=floor, house=house, roof=roof)


def render_layers(t: Terminal, face: str):
    return layers(model_of(t, face), CAMERA)


def square_views():
    """What `tools.threed.square_diff` compares: layouts 0..3 of the
    originals have the exit on the S, E, N and W, the first the model's SE."""
    for t in TERMINALS:
        for k in range(4):
            yield View(f"infrastructure/road_stops/{t.dat}.dat/{t.name}",
                       partial(model_of, t, "SE", SQUARE_RING),
                       90.0 * k - 60.0, 2 * PLOT, k)


def bake_pakset() -> None:
    for t in TERMINALS:
        bake_layers(STOPS_DIR / f"{t.dat}.dat", t.name,
                    [render_layers(t, face) for face in FACES])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path,
                    help="write both round a junction here instead of baking")
    a = ap.parse_args()
    if a.preview:
        junction_preview([lambda f, t=t: render_layers(t, f)
                          for t in TERMINALS], a.preview)
    else:
        bake_pakset()
