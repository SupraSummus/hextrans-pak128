"""3D models of pak128's parks, sports grounds and fairs for the hex
grid.  Each follows the one original it replaces and covers its square
plot.

    python3 -m special_buildings.hex_city_parks.scene [NAME...]
    python3 -m special_buildings.hex_city_parks.scene --preview out.png
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

from tools.threed.sites import Site, main
from tools.threed.square_diff import all_sides

from . import (
    central_park, circus, garden, greenhouse, market, pond, sports, wheel)

SPECIAL_DIR = Path(__file__).resolve().parent.parent

SITES = {
    "french_garden_4": Site("city/french_garden_4", garden.DIMS,
                            garden.french_garden, garden.PLOT, winter=True),
    "Little_Central_Park": Site("city/little_central_park", central_park.DIMS,
                                central_park.central_park, central_park.PLOT,
                                winter=True),
    "PARK_0": Site("city/no-winter/park_0", pond.DIMS, pond.pond_park,
                   pond.PLOT),
    "tennis_court": Site("city/tennis_court", (2, 2), sports.tennis, sports.TENNIS,
                         winter=True),
    "STADIUM_RUGBY": Site("city/stadium_rugby", (3, 2), sports.rugby, sports.RUGBY,
                          winter=True),
    "GRASS_STADIUM": Site("city/grass_stadium", (2, 2), sports.football,
                          sports.FOOTBALL, winter=True),
    "MARKET_PLACE_0": Site("city/market_place_0", market.DIMS, market.market,
                           market.PLOT,
                           winter=partial(market.market, snow=True)),
    "CIRCUS_0": Site("city/no-winter/circus_0", circus.DIMS, circus.circus,
                     circus.PLOT),
    "WHEEL": Site("city/no-winter/wheel", wheel.DIMS, wheel.wheel, wheel.PLOT,
                  phases=wheel.PHASES, frame_ms=180),
    "GREEN_HOUSE": Site("city/no-winter/green_house", greenhouse.DIMS,
                        greenhouse.green_house, greenhouse.PLOT),
}


def square_views():
    """The sides pak128 drew of the grounds that have several.  The other
    layout of GREEN_HOUSE is another house."""
    for name, turn, sides in (("MARKET_PLACE_0", 30, 4),
                              ("tennis_court", 30, 4),
                              ("STADIUM_RUGBY", 30, 4),
                              ("GRASS_STADIUM", 120, 2),
                              ("Little_Central_Park", 0, 2)):
        path = f"{SPECIAL_DIR.name}/{SITES[name].stem}.dat/{name}"
        yield from all_sides(__name__, name, path, turn)[:sides]


if __name__ == "__main__":
    main(SITES, SPECIAL_DIR)
