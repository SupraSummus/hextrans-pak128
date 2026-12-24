"""3D models of the pak128 oil field, refinery and oil power plant for
the hex grid, each on the plot of its original.

    python3 -m factories.hex_oil.scene
    python3 -m factories.hex_oil.scene --preview sheet.png
"""
from __future__ import annotations

from pathlib import Path

from factories.hex_oil import field, power, refinery
from factories.hex_oil.parts import DIMS, PLOT
from tools.threed.sites import Site, main

FACTORIES_DIR = Path(__file__).resolve().parent.parent

SITES = {
    "Oelfeld": Site("oelfeld", field.DIMS, field.oelfeld, field.PLOT),
    "Raffinerie": Site("raffinerie", DIMS, refinery.raffinerie, PLOT,
                       shrink=True),
    "oilkraftwerk": Site("powerplants/oilkraftwerk", DIMS, power.oilkraftwerk,
                         PLOT, shrink=True, phases=2, frame_ms=300),
}


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
