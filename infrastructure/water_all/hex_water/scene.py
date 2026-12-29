"""3D models of pak128's harbours, shipyard and canal stops for the hex
grid.

A harbour is two tiles: the shore tile, a slope rising from the water,
and the water tile in front of it, a layout per side
(`ribi_t::layout_to_ribi`), so it turns with the map.  The shore tile
carries a quay level with the top of the slope, which follows the hex,
and the buildings pak128 drew on it, placed by its four views
(`passenger`, `post`, `timber`, `bulk`, `crates`; `quay` is what they
share); round the water tile float buoys.  Winter has images of its own.

The shipyard (`shipyard`) is a through depot (`Dims=1,1,3`, a layout per
hex axis), its hall on the side of the way away from the camera and the
dry dock on the other.  The canal stops (`canal`) are through stops with
the layouts of `tools/threed/through_stop.py`, along both banks.

    python3 -m infrastructure.water_all.hex_water.scene
    python3 -m infrastructure.water_all.hex_water.scene --preview out.png
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable

from tools.threed import through_stop
from tools.threed.building import fade, tile_centre
from tools.threed.building_kit import (
    CAMERA, LAYOUTS, bake_layers, bake_tiles, preview, rewrite_building)
from tools.threed.plot import PLOT
from tools.threed.props import lifted
from tools.threed.render import Model, render
from tools.threed.snow import under_snow
from tools.threed.solids import Frame
from tools.threed.square_diff import View
from tools.threed.through_stop import AXES, Stop
from tools.threed.way import edge_frame

from . import bulk, canal, crates, passenger, post, shipyard, timber
from .quay import HEX, SQUARE, Shore, buoys, quay

WATER_DIR = Path(__file__).resolve().parent.parent
DIMS = (1, 2)


@dataclass(frozen=True)
class Dock:
    name: str                       # the .dat object
    stem: str                       # of its .dat
    on_quay: Callable[[Model, Frame], None]
    paving: dict                    # of the quay


DOCKS = [
    Dock("ShipStop", "shipstop", passenger.on_quay,
         dict(deck=(150, 138, 134), blotch=0.14)),
    Dock("Post_Dock", "post_dock", post.on_quay,
         dict(deck=(164, 154, 144), blotch=0.1)),
    Dock("Long_Goods_Dock", "long_goods_dock", timber.on_quay,
         dict(deck=(138, 132, 134), wall=0.2, blotch=0.12)),
    Dock("Bulk_Dock", "bulk_dock", bulk.on_quay,
         dict(deck=(164, 158, 142), blotch=0.3, grain=0.3,
              discs=[(-0.3, -0.42, 0.18, (120, 116, 108)),
                     (0.25, -0.35, 0.22, (112, 108, 100)),
                     (-0.1, -0.55, 0.1, (190, 186, 170))])),
    Dock("Crate_Goods_Dock", "crate_goods_dock", crates.on_quay,
         dict(deck=(120, 112, 126), blotch=0.12)),
]
CANAL_STOPS = [
    Stop("canal_ChannelStop", "canal_channelstop",
         partial(canal.stop, goods=False)),
    Stop("canal_ware_stop", "canal_ware_stop",
         partial(canal.stop, goods=True)),
]


def dock_model(dock: Dock, shore: Shore = HEX, snow=False) -> Model:
    """The harbour facing S, on the tiles of layout 0."""
    fr = Frame((1.0, 0.0), origin=tile_centre(0, 0))
    model = Model()
    quay(model, fr, shore, **dock.paving)
    lifted(model, shore.step, lambda m: dock.on_quay(m, fr))
    if snow:
        model = under_snow(model)
    buoys(model, fr, shore)
    return model


def bake_dock(dock: Dock) -> None:
    lines = []
    for season in range(2):
        out = WATER_DIR / f"{dock.stem}_hex{'_winter' * season}.png"
        # The shore and the water are no flat ground for a shadow to
        # fall on.
        lines += bake_tiles([dock_model(dock, snow=bool(season))], DIMS, out,
                            season=season, ground=False)
    rewrite_building(WATER_DIR / f"{dock.stem}.dat", dock.name, lines, LAYOUTS)


# --- The way through ----------------------------------------------------------

def yard_frame(axis: int) -> Frame:
    """`p` along the way and `s` to its side nearer the camera, E of the
    one that runs N-S."""
    fr = edge_frame(AXES[axis])
    side = fr.front_sign() or -1
    return Frame((side * fr.v[0], side * fr.v[1]))


def yard_model(axis: int) -> Model:
    model = Model()
    shipyard.yard_of(model, yard_frame(axis))
    return model


def yard_layers(axis: int):
    """The dry dock covers a ship on the way, the hall does not."""
    model, fr = yard_model(axis), yard_frame(axis)

    def near(wx, wy):
        return fr.local(wx, wy)[0] > shipyard.WAY
    return {"back": fade(render(model, CAMERA, ground=True,
                                plan_keep=lambda *at: ~near(*at)), CAMERA),
            "front": render(model, CAMERA, plan_keep=near)}


def bake_yard() -> None:
    bake_layers(WATER_DIR / "shipdepot.dat", "ShipDepot",
                [yard_layers(axis) for axis in range(3)])


# --- Bake ---------------------------------------------------------------------

def square_views():
    """What `tools.threed.square_diff` compares.  Layouts 0..3 of a
    harbour have the water on the S, E, N and W, on pak128's own square
    quay.  The shipyard and a stop lie N-S and E-W, the hall and the
    cabin on the W and the N."""
    root = "infrastructure/water_all"
    for dock in DOCKS:
        for k in range(4):
            yield View(f"{root}/{dock.stem}.dat/{dock.name}",
                       partial(dock_model, dock, SQUARE), 90.0 * k, 2 * PLOT,
                       k, (0.0, -SQUARE.pitch / 2))
    for k, turn in enumerate((0.0, -90.0)):
        yield View(f"{root}/shipdepot.dat/ShipDepot", partial(yard_model, 0),
                   turn, 2 * PLOT, k)
    yield from through_stop.square_views(root, CANAL_STOPS)


def bake_pakset() -> None:
    for dock in DOCKS:
        bake_dock(dock)
    bake_yard()
    through_stop.bake(WATER_DIR, CANAL_STOPS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path,
                    help="write the harbours in their six layouts, summer "
                         "over winter, instead of baking")
    a = ap.parse_args()
    if a.preview:
        preview([dock_model(d, snow=snow) for d in DOCKS
                 for snow in (False, True)], DIMS, a.preview,
                layouts=LAYOUTS, cols=LAYOUTS, ground=False)
    else:
        bake_pakset()
