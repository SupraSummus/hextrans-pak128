"""3D models of the pak128 white-palace townhalls for the hex grid,
`01_CITY_1` .. `04_CITY_1`, those of the hot climates.

    python3 -m special_buildings.townhalls.hex_palace.scene
    python3 -m special_buildings.townhalls.hex_palace.scene --preview out.png
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

from tools.threed.sites import Site, main

from .palace import DIMS, PLOT, palace

TOWNHALLS_DIR = Path(__file__).resolve().parent.parent

# What each size lacks; the last one gains the dome.
SIZES = {
    "01_CITY_1": dict(kiosks=False, arch=False, gate=False, lodges=False),
    "02_CITY_1": dict(gate=False, lodges=False),
    "03_CITY_1": dict(),
    "04_CITY_1": dict(big_dome=True),
}

SITES = {name: Site("city-townhalls-128", DIMS, partial(palace, **size), PLOT,
                    sheet=f"palace{name[1]}")
         for name, size in SIZES.items()}


if __name__ == "__main__":
    main(SITES, TOWNHALLS_DIR)
