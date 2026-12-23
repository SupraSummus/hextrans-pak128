"""3D models of pak128's cornfield and cotton field for the hex grid.

    python3 -m factories.hex_country.scene
    python3 -m factories.hex_country.scene --preview sheet.png
"""
from __future__ import annotations

from pathlib import Path

from tools.threed.sites import Site, main

from . import cornfield, cotton

FACTORIES_DIR = Path(__file__).resolve().parent.parent

SITES = {
    "cornfield": Site("cornfield", cornfield.DIMS, cornfield.cornfield,
                      cornfield.PLOT, shrink=True),
    "cotton_field": Site("cotton_field", cotton.DIMS, cotton.cotton_field,
                         cotton.PLOT, shrink=True),
}


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
