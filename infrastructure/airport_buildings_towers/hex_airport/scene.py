"""3D models of the pak128 airport buildings and towers for the hex grid.

All of them but `Very_Big_Terminal` are one-tile station extensions on
the plot of `tools/threed/plot.py`, in all six layouts.  The buildings of
a year share a style and a module: `era_1920.py`, `era_1930.py`,
`era_1950.py` and `era_1990.py`; the radar is in `aerials.py`.

    python3 -m infrastructure.airport_buildings_towers.hex_airport.scene
    python3 -m infrastructure.airport_buildings_towers.hex_airport.scene --preview out.png
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

from tools.threed.sites import Site, main, one_tile
from tools.threed.square_diff import sides

from . import aerials, era_1920, era_1930, era_1950, era_1990

AIRPORT_DIR = Path(__file__).resolve().parent.parent

# Builders by name of the object; its `.dat` has the name in small
# letters.
MODELS = {
    "Airport1920_AirportBlg": era_1920.airport,
    "PostOffice1920_AirportBlg": era_1920.post_office,
    "Tower1920_AirportBlg": era_1920.tower,
    "Terminal1930_AirportBlg": era_1930.terminal,
    "BigTerminal1930_AirportBlg": era_1930.big_terminal,
    "Airport1930PostOffice": era_1930.post_office,
    "Tower1930_AirportBlg": era_1930.tower,
    "Terminal1950_AirportBlg_S": partial(era_1950.terminal, floors=1),
    "BigTerminal1950_AirportBlg_S": partial(
        era_1950.terminal, floors=3, emblem=True),
    "LuftPost1950_AirportBlg": era_1950.air_mail,
    "Tower1950_AirportBlg": era_1950.tower,
    "Radar3": aerials.radar,
    "Airport1990_Entrance_AirportBlg": era_1990.entrance,
    "Airport1990_Gates_AirportBlg": era_1990.gates,
    "Airport1990_Small_AirportBlg": era_1990.small_terminal,
    "Airport1990_Small_PostOffice": era_1990.small_post,
    "Airport1990_PostOffice": era_1990.post_office,
    "Airport1990_Big_AirportBlg": era_1990.big_terminal,
    "Airport1990_Big_PostOffice": era_1990.big_post,
    "Airport1990_Warehouse": era_1990.warehouse,
    "Tower1990_AirportBlg": era_1990.tower,
}
# The phases of a full turn of an aerial, and the milliseconds each stays.
TURNS = {"Radar3": (18, 100), "Tower1990_AirportBlg": (8, 300)}
SITES = {name: Site(name.lower(), (1, 1), one_tile(draw), phases=phases,
                    frame_ms=ms)
         for name, draw in MODELS.items()
         for phases, ms in (TURNS.get(name, (1, 0)),)}
# The quarter turns from S to where the front looks in each layout of the
# original, of those pak128 drew from more than one side.
DRAWN = {
    "Airport1920_AirportBlg": (0, 1), "PostOffice1920_AirportBlg": (0, 1),
    "LuftPost1950_AirportBlg": (0, 1), "Airport1990_Gates_AirportBlg": (0, 1),
    "Terminal1930_AirportBlg": (2, 1, 0, 3),
    "BigTerminal1930_AirportBlg": (2, 1, 0, 3),
    "Terminal1950_AirportBlg_S": (2, 1, 0, 3),
    "BigTerminal1950_AirportBlg_S": (2, 1, 0, 3),
    "Airport1990_Entrance_AirportBlg": (2, 1, 0, 3),
}


def square_views():
    """Those pak128 drew from more than one side."""
    for name, quarters in DRAWN.items():
        yield from sides(__name__, name, quarters=quarters)


if __name__ == "__main__":
    main(SITES, AIRPORT_DIR)
