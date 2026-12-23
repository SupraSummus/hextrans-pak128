"""3D models of pak128's multi-tile station buildings for the hex grid:
two country stations, two post offices, the station hall with its shops,
the large warehouse and the container cranes.

The post offices (`posts.py`), the hall (`hall.py`) and the warehouse
(`warehouse.py`) stand on a plot of their own.  The stations
(`country.py`) and the cranes (`cranes.py`) join their neighbours, so
their ground goes to the edges of the hexes (`slab.py`); a way or water
passes under `container_crane_span` (`span.py`).

    python3 -m infrastructure.station_buildings.hex_large_stations.scene \
        [NAME...] [--preview out.png]
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

from tools.threed.sites import Site, bake_site, main
from tools.threed.square_diff import View, all_sides, middle

from .country import cunnersdorf, victorian
from .cranes import QUAY, SMALL, SPAN_DIMS, container_crane, crane_span
from .hall import HALL_DIMS, HALL_PLOT, station_hall
from .posts import PAIR, modern_post, old_post
from .slab import TILE
from .span import bake_span
from .warehouse import YARD_DIMS, YARD_PLOT, warehouse

STATIONS_DIR = Path(__file__).resolve().parent.parent

SITES = {
    "VictorianStation": Site("victorianstation", PAIR, victorian),
    "CunnersdorfStopBlg": Site("cunnersdorfstopblg", PAIR, cunnersdorf),
    "ModernPostOfficeLarge": Site("modernpostofficelarge", PAIR, modern_post,
                                  winter=True),
    "PostOfficeOldLarge": Site("postofficeoldlarge", PAIR, old_post,
                               winter=True),
    "hall_extended_station": Site("hall_extended_station", HALL_DIMS,
                                  station_hall, HALL_PLOT, winter=True),
    "modern_warehouse_big": Site("modern_warehouse_big", YARD_DIMS, warehouse,
                                 YARD_PLOT),
    "containercrane": Site("containercrane", QUAY, container_crane),
    "container_crane_span": Site("container_crane_span", SPAN_DIMS, crane_span),
}


def path(name):
    return f"infrastructure/station_buildings/{SITES[name].stem}.dat/{name}"


def square_views():
    """All the sides pak128 drew.  It mirrored the stations and the
    cranes for their second layout, so they have one, on its square
    ground."""
    for name, build, turn, tile in (
            ("VictorianStation", victorian, 30, TILE),
            ("CunnersdorfStopBlg", cunnersdorf, 30, TILE),
            ("containercrane", container_crane, 0, SMALL),
            ("container_crane_span", crane_span, 30, TILE)):
        site = SITES[name]
        yield View(path(name), partial(build, square=True), turn, tile,
                   middle=middle(site))
    for name in ("PostOfficeOldLarge", "ModernPostOfficeLarge",
                 "hall_extended_station"):
        yield from all_sides(__name__, name, path(name), 30)
    # Its layout 1 is the same picture as layout 0.
    yield from (v for v in all_sides(
        __name__, "modern_warehouse_big", path("modern_warehouse_big"), 30)
        if v.layout != 1)


def bake(name, site, root):
    (bake_span if name == "container_crane_span" else bake_site)(
        name, site, root)


if __name__ == "__main__":
    main(SITES, STATIONS_DIR, bake)
