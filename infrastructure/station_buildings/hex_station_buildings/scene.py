"""3D models of the pak128 one-tile station buildings for the hex grid.

Station extensions placed beside a stop: post offices, warehouses, the
Avila town houses, a signal box, a car park, tanks for liquids and gas,
a bulk loader and the high platform tiles.  `buildings.py` has a model
of each after its original, on the plot of `tools/threed/plot.py`.  The
multi-tile ones are in `hex_large_stations`.

Each is `Dims=1,1,6`: layouts 0..5 face S, SE, N, NW, NE, SW (`FACES`).

    python3 -m infrastructure.station_buildings.hex_station_buildings.scene
    python3 -m infrastructure.station_buildings.hex_station_buildings.scene \
        --preview out.png
    python3 -m tools.threed.square_diff \
        infrastructure.station_buildings.hex_station_buildings.scene -o diff.png
"""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from tools.threed.blocks import FACES
from tools.threed.building_kit import bake_seasons, preview
from tools.threed.plot import PLOT, Look
from tools.threed.props import along
from tools.threed.render import Model
from tools.threed.snow import under_snow
from tools.threed.square_diff import View
from tools.threed.way import edge_frame

from .buildings import BUILDINGS

STATIONS_DIR = Path(__file__).resolve().parent.parent
WINTER = ("ModernPostOffice", "PostOffice")     # the originals with snow
# How many sides pak128 drew of those it drew more than one of.  Its
# Almuthof shows the same front again facing N and W.
DRAWN = {"Almuthof_StationBlg": 2, "ModernPostOffice": 4,
         "Modern_Warehouse": 4, "PostOffice": 4, "ramp_tile_high": 4}


# The platforms join up, so their ground is carried on to the hex.
TO_HEX = ("plain_tile_high", "ramp_tile_high")


def model_of(name, face, snow=False, square=False) -> Model:
    """`square` leaves the ground as pak128 has it."""
    model = Model()
    BUILDINGS[name](model, along(edge_frame(face), 0.0, 0.0, 90),
                    Look(snow, name in TO_HEX and not square))
    return under_snow(model) if snow else model


def square_views():
    """What `tools.threed.square_diff` compares: layouts 0..3 of the
    originals face S, E, N and W, the first the model's SE."""
    for name in BUILDINGS:
        for layout in range(DRAWN.get(name, 1)):
            yield View("infrastructure/station_buildings/"
                       f"{name.lower()}.dat/{name}",
                       partial(model_of, name, "SE", square=True),
                       90.0 * layout - 60.0, 2 * PLOT, layout)


def bake_pakset() -> None:
    for name in BUILDINGS:
        bake_seasons(STATIONS_DIR / f"{name.lower()}.dat", name,
                     [[model_of(name, face, snow) for face in FACES]
                      for snow in (False, True)[:1 + (name in WINTER)]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path,
                    help="write every layout on grass here, a row for each "
                         "building, instead of baking")
    a = ap.parse_args()
    if a.preview:
        preview([model_of(name, face) for name in BUILDINGS
                 for face in FACES], (1, 1), a.preview, cols=len(FACES))
    else:
        bake_pakset()
