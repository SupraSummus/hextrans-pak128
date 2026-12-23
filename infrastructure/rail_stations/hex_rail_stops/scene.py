"""3D models of the pak128 small rail stops for the hex grid.

The ten rail stops have a platform along either side of the track, and
each its own hall, house or goods.  `STOPS` lists them; they are built
in `halls`, `houses` and `goods` on the platforms of `parts`, and
`tools/threed/through_stop.py` says how a stop lies on its way.

    python3 -m infrastructure.rail_stations.hex_rail_stops.scene
    python3 -m infrastructure.rail_stations.hex_rail_stops.scene --preview out.png
"""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from infrastructure.depots_rail_road_tram.hex_depots.scene import RAIL_060
from infrastructure.road_stops.hex_terminals.scene import junction_preview
from tools.threed import through_stop
from tools.threed.through_stop import Stop

from . import goods, halls, houses

STATIONS_DIR = Path(__file__).resolve().parent.parent

STOPS = [
    Stop("TrainStop", "trainstop", halls.wooden, winter=True),
    Stop("ModernTrainStop", "moderntrainstop", halls.modern, winter=True),
    Stop("ClosedTrainStop", "closedtrainstop", halls.closed),
    Stop("VillageTrainStop", "villagetrainstop", houses.village, winter=True),
    Stop("OfficeTrainStop", "officetrainstop", houses.office),
    Stop("OpenTrainStop", "opentrainstop", houses.bare),
    Stop("FreightTrainStop", "freighttrainstop", goods.freight),
    Stop("CoalTrainStop", "coaltrainstop", goods.coal),
    Stop("Container1TrainStop", "container1trainstop",
         partial(goods.containers, load=goods.FEW)),
    Stop("Container2TrainStop", "container2trainstop",
         partial(goods.containers, load=goods.MANY)),
]
square_views = partial(through_stop.square_views,
                       "infrastructure/rail_stations", STOPS)
bake_pakset = partial(through_stop.bake, STATIONS_DIR, STOPS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path,
                    help="write the stops on the legs of junctions, side "
                         "by side, instead of baking")
    a = ap.parse_args()
    if a.preview:
        junction_preview([through_stop.straight(st) for st in STOPS],
                         a.preview, RAIL_060)
    else:
        bake_pakset()
