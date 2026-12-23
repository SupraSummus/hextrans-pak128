"""3D models of pak128's country sights for the hex grid, a module each:
every one follows the object pak128 drew part by part.

Each stands on the plot of its original, `s` towards its front; those
that the hexes have no room for are baked smaller (`Site.shrink`).
Where the `.dat` has `needs_ground=1`, the sight paints only the
ground it brings along (`drawn.py`) and the engine's shows round it.

    python3 -m special_buildings.hex_country_sights.scene [NAME...]
    python3 -m special_buildings.hex_country_sights.scene --preview out.png
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

from tools.threed.sites import Site, main
from tools.threed.square_diff import all_sides

from . import (
    castle, fort, hotel, keep, manor, maya, oasis, radar, rock, rocket, ruin,
    ski)

SPECIAL_DIR = Path(__file__).resolve().parent.parent

SITES = {
    "Cross_Country_skiing_resort": Site(
        "landscape/cross_country_skiing_resort", ski.DIMS, ski.ski_resort,
        ski.PLOT, winter=partial(ski.ski_resort, snow=True), shrink=True),
    "Percival_Maya_Temple": Site("landscape/percival_maya_temple", maya.DIMS,
                                 maya.maya_temple, maya.PLOT, shrink=True),
    "MT_HOTEL_0": Site("landscape/mt_hotel_0", hotel.DIMS, hotel.hotel,
                       hotel.PLOT),
    "sh_oasis_seasons": Site(
        "landscape/sh_oasis_seasons", oasis.DIMS, oasis.oasis, oasis.PLOT,
        winter=oasis.frozen_oasis, phases=oasis.PHASES,
        frame_ms=oasis.FRAME_MS),
    "MILITARY_RADAR": Site("landscape/no-winter/military_radar", radar.DIMS,
                           radar.radar, radar.PLOT),
    "RUIN_0": Site("landscape/no-winter/ruin_0", keep.DIMS, keep.castle,
                   keep.PLOT),
    "RUIN_1": Site("landscape/no-winter/ruin_1", ruin.DIMS, ruin.ruin,
                   ruin.PLOT, shrink=True),
    "MANOR_0": Site("landscape/no-winter/manor_0", manor.DIMS, manor.manor,
                    manor.PLOT),
    "FORT_FUN": Site("landscape/no-winter/fort_fun", fort.DIMS, fort.fort,
                     fort.PLOT),
    "rmax_icarus": Site("landscape/no-winter/rmax_icarus", rocket.DIMS,
                        rocket.rocket_pad, rocket.PLOT, shrink=True),
    "CASTLE_0": Site("landscape/no-winter/castle_0", castle.DIMS,
                     castle.castle, castle.PLOT, shrink=True),
    "ROCK_0": Site("landscape/no-winter/rock_0", rock.DIMS, rock.rock,
                   rock.PLOT),
}


def square_views():
    """The sides pak128 drew of the sights that have several."""
    for name, turn in (("Percival_Maya_Temple", 60),
                       ("Cross_Country_skiing_resort", 0)):
        path = f"{SPECIAL_DIR.name}/{SITES[name].stem}.dat/{name}"
        yield from all_sides(__name__, name, path, turn)


if __name__ == "__main__":
    main(SITES, SPECIAL_DIR)
