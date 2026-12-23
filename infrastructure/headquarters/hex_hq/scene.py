"""3D models of the six player headquarters for the hex grid: a yard
(`yard.py`) at the first three levels, an office tower (`tower.py`) at
the last three.  Each level adds to the one before it on the same plot,
as the player's headquarters grow in place.

    python3 -m infrastructure.headquarters.hex_hq.scene
    python3 -m infrastructure.headquarters.hex_hq.scene --preview out.png
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

from tools.threed.sites import Site, main

from . import tower, yard

HQ_DIR = Path(__file__).resolve().parent.parent


def yard_site(level, huts):
    build = partial(yard.yard_hq, huts=huts)
    return Site(f"hq0{level}", yard.DIMS, build, yard.PLOT,
                winter=partial(build, snow=True), shrink=True)


def tower_site(level, floors, **kw):
    return Site(f"hq0{level}", tower.DIMS,
                partial(tower.office, floors, **kw), tower.PLOT, shrink=True)


SITES = {
    "HQ1": yard_site(1, huts=0),
    "HQ2": yard_site(2, huts=1),
    "HQ3": yard_site(3, huts=2),
    "HQ4": tower_site(4, floors=2),
    "HQ5": tower_site(5, floors=7),
    "HQ6": tower_site(6, floors=11, terraced=True),
}


if __name__ == "__main__":
    main(SITES, HQ_DIR)
