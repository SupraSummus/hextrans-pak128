"""3D models of the pak128 terminal road stops for the hex grid.

A terminal stands on a dead end and faces its exit.  The engine gives
it a layout per hex side when the .dat has six (layouts 0..5 face S,
SE, N, NW, NE, SW, as `ribi_t::layout_to_ribi`); with four it folds NE
and SW onto N and S.  `TERMINALS` lists the two pak128 terminals, each a
module of its own (`bus`, `freight`) after the four sides pak128 drew,
on the plot of `tools/threed/plot.py`, with the exit at `-p`; their
ground goes to the edges of the hex, as far as a vehicle drives.
`tools/threed/shelter.py` says what is drawn over a vehicle.

    python3 -m infrastructure.road_stops.hex_terminals.scene
    python3 -m infrastructure.road_stops.hex_terminals.scene --preview out.png
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from tools.threed.building import composite, ground_cell
from tools.threed.building_kit import (
    AMBIENT, bake_layers, rewrite_images, set_layouts)
from tools.threed.hex_synth import HexGeom
from tools.threed.plot import HEX_RING, PLOT, SQUARE_RING
from tools.threed.props import along
from tools.threed.render import HexCamera, Model
from tools.threed.shelter import joined, layers
from tools.threed.solids import Frame
from tools.threed.square_diff import View
from tools.threed.way import edge_frame
from tools.threed.way_preview import STEP, dat_cells

from . import bus, freight

STOPS_DIR = Path(__file__).resolve().parent.parent
ROAD_050 = STOPS_DIR.parent / "roads" / "road_050.dat"

# Layout -> the hex edge the exit faces (ribi_t::layout_to_ribi).
FACES = ("S", "SE", "N", "NW", "NE", "SW")


@dataclass(frozen=True)
class Terminal:
    name: str           # the .dat object
    dat: str
    png: str
    build: Callable[[Model, Model, Model, Frame, list], None]


TERMINALS = [
    Terminal("bus_terminus", "terminus.dat", "terminus", bus.terminus),
    Terminal("CarStop", "player-loadbay-128.dat", "player-loadbay-128",
             freight.loading_bay),
]


def model_of(t: Terminal, face: str, ring=HEX_RING) -> Model:
    """`ring` is the outline of its ground."""
    floor, house, roof = Model(), Model(), Model()
    t.build(floor, house, roof, along(edge_frame(face), 0.0, 0.0, 90),
            ring)
    return joined(floor=floor, house=house, roof=roof)


def render_layers(t: Terminal, face: str):
    return layers(model_of(t, face), HexCamera(ambient=AMBIENT))


def square_views():
    """What `tools.threed.square_diff` compares: layouts 0..3 of the
    originals have the exit on the S, E, N and W, the first the model's SE."""
    for t in TERMINALS:
        for k in range(4):
            yield View(f"infrastructure/road_stops/{t.dat}/{t.name}",
                       partial(model_of, t, "SE", SQUARE_RING),
                       90.0 * k - 60.0, 2 * PLOT, k)


def bake_pakset() -> None:
    for t in TERMINALS:
        lines = bake_layers([render_layers(t, face) for face in FACES],
                            STOPS_DIR / f"{t.png}_hex.png")
        rewrite_images(STOPS_DIR / t.dat, {t.name: lines})
        set_layouts(STOPS_DIR / t.dat, len(FACES))


def junction_preview(renders, out: Path, way_dat: Path = ROAD_050) -> None:
    """Each of `renders` (face -> {layer: cell}) six times round a 6-way
    junction, every one facing it, on the way of `way_dat`, side by side."""
    geom = HexGeom()
    stem = f"{way_dat.stem}_hex"
    road = Image.open(way_dat.with_name(f"{stem}.png")).convert("RGBA")
    cells = dat_cells(way_dat, stem)

    def road_cell(key):
        row, col = cells[key]
        return road.crop((col * geom.w, row * geom.h,
                          (col + 1) * geom.w, (row + 1) * geom.h))

    back = {v: k for k, v in STEP.items()}
    sheets = []
    for render_face in renders:
        tiles = {(0, 0): [np.asarray(road_cell("se_s_sw_nw_n_ne"))]}
        for dq, dr in STEP.values():
            face = back[(-dq, -dr)]
            im = road_cell(face)
            for layer in render_face(face.upper()).values():
                im.alpha_composite(Image.fromarray(layer))
            tiles[(dq, dr)] = [np.asarray(im)]
        sheets.append(composite(tiles, ground_cell(geom)))
    sheet = Image.new("RGBA", (sum(s.width for s in sheets),
                               max(s.height for s in sheets)))
    x = 0
    for s in sheets:
        sheet.alpha_composite(s, (x, 0))
        x += s.width
    sheet.save(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path,
                    help="write both round a junction here instead of baking")
    a = ap.parse_args()
    if a.preview:
        junction_preview([lambda f, t=t: render_layers(t, f)
                          for t in TERMINALS], a.preview)
    else:
        bake_pakset()
