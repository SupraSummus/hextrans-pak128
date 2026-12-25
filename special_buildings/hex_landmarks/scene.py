"""3D models of the pak128 one-tile monuments and attractions for the
hex grid.

Forty-eight landmarks, each its own `.dat` under
`special_buildings/monuments`, `city` and `landscape`.  `LANDMARKS`
maps each building's name to a function that builds it in the frame of
the side it faces, in the module named after its folder, on the plot of
`tools/threed/plot.py`, with the trees and flowers they share in
`parts.py`.  pak128 drew most from one side: they have one layout and
face SE, so that they show two walls as they did there.

    python3 -m special_buildings.hex_landmarks.scene
    python3 -m special_buildings.hex_landmarks.scene --preview out.png
    python3 -m tools.threed.square_diff \\
        special_buildings.hex_landmarks.scene Windmill -o diff.png
"""
from __future__ import annotations

from pathlib import Path

from tools.threed.sites import Site, main, one_tile
from tools.threed.square_diff import sides
from tools.threed.way import edge_frame

from . import city, landscape, monuments

SPECIAL_DIR = Path(__file__).resolve().parent.parent

# Those pak128 drew from two sides, which face S and SE, and the quarter
# turns from S to where its layouts 0 and 1 look.
TWO_SIDED = {"OBSERVATORY": (0, 1), "ST_PETER": (0, 1), "TRIUMPH": (0, 1),
             "Pagoda01": (0, 1), "RADIO_TOWER_0": (2, 1)}
# The monuments that have snow, and the one of the others that has none.
SNOWY, BARE = ("denkforum", "denktrack", "roundabout"), ("Windmill",)


def landmark(folder, name, draw) -> Site:
    two = name in TWO_SIDED
    return Site(f"{folder}/{name.lower()}", (1, 1),
                one_tile(draw, edge_frame("S" if two else "SE")),
                winter=name in SNOWY if folder == "monuments"
                else name not in BARE, layouts=1 + two)


SITES = {name: landmark(module.__name__.rpartition(".")[2], name, draw)
         for module in (monuments, city, landscape)
         for name, draw in module.LANDMARKS.items()}


def square_views():
    """Every side pak128 drew: a model that faces SE is 30° short of E."""
    for name in SITES:
        yield from (sides(__name__, name, 0, TWO_SIDED[name])
                    if name in TWO_SIDED else sides(__name__, name, 30, (0,)))


if __name__ == "__main__":
    main(SITES, SPECIAL_DIR)
