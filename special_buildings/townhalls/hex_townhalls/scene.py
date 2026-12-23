"""3D models of the pak128 red-brick townhalls for the hex grid,
`01_CITY` .. `05_CITY`.  In front of the first three plays a fountain.

    python3 -m special_buildings.townhalls.hex_townhalls.scene
    python3 -m special_buildings.townhalls.hex_townhalls.scene --preview out.png
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

from tools.threed.sites import Site, main

from .hall import large_hall, small_hall
from .parts import DIMS, PHASES, PLOT, TALL_EAVE

TOWNHALLS_DIR = Path(__file__).resolve().parent.parent


def site(name, build, **kw):
    return Site("city-townhalls-128", DIMS, build, PLOT,
                sheet=f"town{name[1]}", **kw)


# The length of a cycle is the original's.
SITES = {
    "01_CITY": site("01_CITY", small_hall, phases=PHASES, frame_ms=300),
    "02_CITY": site("02_CITY", partial(small_hall, eave=TALL_EAVE),
                    phases=PHASES, frame_ms=200),
    "03_CITY": site("03_CITY", partial(small_hall, eave=TALL_EAVE,
                                       towered=True),
                    phases=PHASES, frame_ms=200),
    "04_CITY": site("04_CITY", large_hall),
    "05_CITY": site("05_CITY", partial(large_hall, closed=True)),
}


if __name__ == "__main__":
    main(SITES, TOWNHALLS_DIR)
