"""3D models of the pak128 air depots for the hex grid.

A hangar stands on a dead end and faces its exit, one layout per hex
side, cut in two images like the other depots (see
`infrastructure.depots_rail_road_tram.hex_depots`).  `hangars.py` has
a function for each of the five.

    python3 -m infrastructure.airport_depots.hex_hangars.scene
    python3 -m infrastructure.airport_depots.hex_hangars.scene --preview out.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

from infrastructure.depots_rail_road_tram.hex_depots.scene import (
    Depot, bake, preview, views)

from . import hangars

HANGARS_DIR = Path(__file__).resolve().parent.parent
TAXIWAY = HANGARS_DIR.parent / "airport_ways_items" / "old_taxiway.dat"

HANGARS = [
    Depot(name, name.lower(), build, TAXIWAY, HANGARS_DIR)
    for name, build in (("1920_AirDepot", hangars.hangar_1920),
                        ("1930AirDepot", hangars.hangar_1930),
                        ("1940AirDepot", hangars.hangar_1940),
                        ("1950AirDepot", hangars.hangar_1950),
                        ("1990AirDepot", hangars.hangar_1990))]


def square_views():
    return views(HANGARS)


def bake_pakset() -> None:
    bake(HANGARS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path,
                    help="write each six times round a junction, one file "
                         "per hangar suffixed with its name, instead of "
                         "baking")
    a = ap.parse_args()
    if a.preview:
        preview(HANGARS, a.preview)
    else:
        bake_pakset()
