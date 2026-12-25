"""3D models of the pak128 one-tile station buildings for the hex grid.

Station extensions placed beside a stop: post offices, warehouses, the
Avila town houses, a signal box, a car park, tanks for liquids and gas,
a bulk loader and the high platform tiles.  `buildings.py` has a model
of each after its original, on the plot of `tools/threed/plot.py`.  The
multi-tile ones are in `hex_large_stations`.

    python3 -m infrastructure.station_buildings.hex_station_buildings.scene
    python3 -m infrastructure.station_buildings.hex_station_buildings.scene \
        --preview out.png
    python3 -m tools.threed.square_diff \
        infrastructure.station_buildings.hex_station_buildings.scene -o diff.png
"""
from __future__ import annotations

from pathlib import Path

from tools.threed.sites import Site, main, one_tile
from tools.threed.square_diff import sides

from .buildings import BUILDINGS

STATIONS_DIR = Path(__file__).resolve().parent.parent
WINTER = ("ModernPostOffice", "PostOffice")     # the originals with snow
SITES = {name: Site(name.lower(), (1, 1), one_tile(draw),
                    winter=name in WINTER)
         for name, draw in BUILDINGS.items()}


def square_views():
    """Those pak128 drew from more than one side.  Its Almuthof shows the
    same front again facing N and W."""
    for name in ("ModernPostOffice", "Modern_Warehouse", "PostOffice",
                 "ramp_tile_high"):
        yield from sides(__name__, name)
    yield from sides(__name__, "Almuthof_StationBlg", quarters=(0, 1))


if __name__ == "__main__":
    main(SITES, STATIONS_DIR)
