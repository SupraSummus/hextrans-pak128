"""3D models of pak128's steel mill, car assembly plant, electronics
factory, classical goods factory and ethanol plant for the hex grid, each
in a module of its own.

The square plots of 3x3 and more do not fit into their hexes at full size:
each is built on that of the original and fitted by the bake
(`Site.shrink`).  In a stitched original, `x` px right of the middle of the
footprint and `y` px below it,

    x = 51.6 (p - s)        y = 25.4 (p + s) - 63.5 z

    python3 -m factories.hex_heavy.scene
    python3 -m factories.hex_heavy.scene --preview sheet.png
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

from factories.hex_heavy import cars, electronics, ethanol, goods, steel
from tools.threed.sites import Site, main
from tools.threed.square_diff import all_sides

FACTORIES_DIR = Path(__file__).resolve().parent.parent

SITES = {
    "steel_mill": Site("steel_mill", steel.DIMS, steel.steel_mill, steel.PLOT,
                       shrink=True),
    "car_assembly_plant": Site("car_assembly_plant", cars.DIMS, cars.car_works,
                               cars.PLOT, shrink=True),
    "electronics_factory_new": Site(
        "electronics_factory_new", electronics.DIMS,
        electronics.electronics_works, electronics.PLOT,
        winter=partial(electronics.electronics_works, snow=True),
        shrink=True),
    "classical_goods_factory": Site(
        "classical_goods_factory", goods.DIMS, goods.goods_factory, goods.PLOT,
        shrink=True),
    "ethanol_plant": Site("ethanol_plant", ethanol.DIMS, ethanol.ethanol_plant,
                          ethanol.PLOT, shrink=True),
}


def square_views():
    """That of which pak128 drew all four sides."""
    name = "electronics_factory_new"
    return all_sides(__name__, name, f"factories/{name}.dat/{name}", 30)


if __name__ == "__main__":
    main(SITES, FACTORIES_DIR)
