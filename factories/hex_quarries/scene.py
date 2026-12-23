"""3D models of pak128's two quarries, two mines and forest plantation for
the hex grid.  The pits are dug below z = 0 (`ground.land`, `Site.dug`).

    python3 -m factories.hex_quarries.scene
    python3 -m factories.hex_quarries.scene --preview sheet.png
"""
from __future__ import annotations

from pathlib import Path

from tools.threed.sites import Site, main

from . import coal, forest, ore, sand, stone

FACTORIES_DIR = Path(__file__).resolve().parent.parent

SITES = {
    "sand_quarry_dd": Site("sand_quarry_dd", sand.DIMS, sand.sand_quarry,
                           sand.PLOT, shrink=True),
    "Stonequarry": Site("stonequarry", stone.DIMS, stone.stone_quarry,
                        stone.PLOT, shrink=True, dug=True),
    "open_coal_mine": Site("open_coal_mine", coal.DIMS, coal.open_coal_mine,
                           coal.PLOT, shrink=True, dug=True),
    "Erzbergwerk": Site("erzbergwerk", ore.DIMS, ore.ore_mine, ore.PLOT,
                        shrink=True, dug=True),
    "ForestPlantation": Site("forestplantation", forest.DIMS,
                             forest.forest_plantation, forest.PLOT,
                             shrink=True, winter=True),
}


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
