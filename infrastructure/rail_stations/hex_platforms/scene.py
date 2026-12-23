"""3D models of pak128's one-sided rail platforms for the hex grid.

The SNFOS stations (`steel.py`) and `station_03_*` (`timber.py`) have a
platform on one side of the track; `tools/threed/through_stop.py` says
how such a stop lies on its way, and how two on parallel tracks share an
island.  The subway stations (`subway.py`) have a wall on the far side
and a cut one on the near side; the `single` ones have both.

    python3 -m infrastructure.rail_stations.hex_platforms.scene
    python3 -m infrastructure.rail_stations.hex_platforms.scene --preview out.png
"""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from infrastructure.depots_rail_road_tram.hex_depots.scene import RAIL_060
from infrastructure.road_stops.hex_terminals.scene import junction_preview
from tools.threed import through_stop
from tools.threed.through_stop import Stop

from . import steel, subway, timber

STATIONS_DIR = Path(__file__).resolve().parent.parent


def platform(name, dat, build, **kw) -> Stop:
    return Stop(name, dat, build, png=name, sided=True, **kw)


STOPS = [
    *(platform(f"train_platform_{era}", "SNFOSstations",
               partial(steel.bare, era=era))
      for era in ("early", "med", "modern")),
    *(platform(f"train_small_station_{era}", "SNFOSstations",
               partial(steel.shelter, era=era))
      for era in ("early", "med", "modern")),
    platform("train_station_early", "SNFOSstations2", steel.tin_canopy),
    platform("train_station_modern", "SNFOSstations2", steel.glass_canopy),
    platform("train_flat_station_early", "SNFOSstations2",
             steel.concrete_canopy),
    platform("train_flat_station_modern", "SNFOSstations2",
             steel.flat_glass_canopy),
    platform("train_big_station_early_ext", "SNFOSstations3",
             steel.iron_hall),
    platform("train_big_station_modern_ext", "SNFOSstations3",
             partial(steel.modern_hall, inner=False)),
    platform("train_big_station_modern_int", "SNFOSstations3",
             partial(steel.modern_hall, inner=True)),
    platform("station_03_02", "station_03_02", timber.canopy, winter=True),
    platform("station_03_03", "station_03_03", timber.arch, winter=True),
    *(platform(f"subway_{kind}{suffix}_station", f"subway_station_{i}",
               partial(subway.station, era=era), both=kind == "single")
      for i, (era, suffix) in enumerate(
          (("early", "_old"), ("med", ""), ("modern", "_modern")))
      for kind in ("single", "double")),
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
