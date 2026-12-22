"""The lift bridges that take a road or a track over a canal, on all
three axis pairs.

The engine keys a crossing's art by the ordered pair of axes, the land
way's first (`road_rail_crossings/hex_crossings`), and draws the canal
over the road, so an open bridge lays its deck over the canal and a
closed one, lifted to `LIFT` for a boat, leaves the canal open.  Four
towers on the quays guide the deck, joined in pairs along the road;
what stands on the camera side of the tile centre, and the lifted deck,
go to the front images, over the vehicles and the boats.

    python3 -m infrastructure.road_water_crossings.hex_drawbridges.scene
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np

from infrastructure.rail_tracks.rail_params import (
    RAIL_100, RailCrossSection, RailParams)
from infrastructure.road_rail_crossings.hex_crossings.scene import (
    LAMP_OFF, TIMBER)
from infrastructure.roads.road_params import ROAD_070, RoadParams, RoadSurface
from tools.threed import viaduct as vd
from tools.threed import way_surface as ws
from tools.threed import way_topology as wt
from tools.threed.building_kit import AMBIENT, add_beam
from tools.threed.crossing import AXES, axis_frame, bake, corner
from tools.threed.render import HexCamera, Model, render
from tools.threed.solids import Frame, add_block, add_solid
from tools.threed.textures import masonry

INFRASTRUCTURE = Path(__file__).resolve().parents[2]

CONCRETE, CAP = (206, 206, 200), (232, 232, 226)
STEEL, RAILING = (112, 122, 134), (92, 146, 200)
WHITE, BLACK = (236, 236, 232), (36, 36, 40)
RED_ON, GREEN_ON, GREEN_OFF = (255, 60, 40), (70, 230, 90), (18, 66, 28)

QUAY = 0.43                # half the canal between the deck's ends
TOWER = 0.05               # half a tower's side
TOP = 0.7
LIFT, THICK = 0.4, 0.035


@dataclass(frozen=True)
class Drawbridge:
    """The object in `dat`, and the way on its deck, `half_w` wide."""
    name: str
    dat: Path
    way: RoadParams | RailParams
    half_w: float


ROAD = Drawbridge("CrossingRoadWater", INFRASTRUCTURE / "road_water_crossings"
                  / "Canal_crossing.dat", ROAD_070, 0.36)
TRACK = Drawbridge("CrossingTrackWater", INFRASTRUCTURE
                   / "rail_water_crossings" / "Canal_crossing.dat",
                   RAIL_100, 0.27)


def deck(m: Model, st: Drawbridge, land: int, canal: int, z: float,
         layer: str) -> None:
    """The deck with its top at `z`, its way painted on, hazard stripes
    down its ends and a railing on either side."""
    road, water = axis_frame(land), axis_frame(canal)
    plan = [corner(road, water, p, q) for p, q in
            ((-st.half_w, -QUAY), (st.half_w, -QUAY),
             (st.half_w, QUAY), (-st.half_w, QUAY))]
    paved = isinstance(st.way, RoadParams)
    surface = RoadSurface(st.way) if paved else None

    def top(wx, wy, sx, sy):
        f = ws.centreline_field(AXES[land][1], wx, wy)
        s, v = road.local(wx, wy)
        if paved:
            rgb, _ = surface.shade(f, sx, sy)
        else:
            tone = 0.92 + 0.16 * ws.pixel_noise(sx, sy, 1)
            rgb = np.outer(tone, TIMBER.color)
            rgb[TIMBER.joints(s, v, st.half_w)] *= 0.72
            rgb = rgb / ws.FLAT_SHADE
        across = np.abs(water.local(wx, wy)[1])
        end = across > QUAY - 0.045
        stripe = np.floor((v + 10.0) / 0.06) % 2 < 1
        paint = np.where(stripe[:, None], WHITE, BLACK) / ws.FLAT_SHADE
        rgb = np.where(end[:, None], paint, rgb)
        return rgb, np.ones(len(sx), bool)

    add_solid(m, [(x, y, z - THICK) for x, y in plan],
              [(x, y, z) for x, y in plan], STEEL, layer, top_shader=top)
    if not paved:
        rails = Model()
        a, b = (corner(road, water, 0.0, q) for q in (-QUAY, QUAY))
        RailCrossSection(replace(st.way, ballast_bands=(), n_ties=0)
                         ).paint_straight(rails, wt.StraightPath(
                             start=a, end=b, cap_a=water.u, cap_b=water.u))
        first = len(m.verts)
        m.verts += [(x, y, z + dz) for x, y, dz in rails.verts]
        m.quads += [(*(first + v for v in q[:4]), q[4], layer, *q[6:])
                    for q in rails.quads]
    for side in (-1, 1):
        p = side * (st.half_w - 0.015)
        a, b = (np.array(corner(road, water, p, q)) for q in (-QUAY, QUAY))
        own = layer if layer == "front" else side_of((a + b) / 2)
        n = 8
        for k in range(n + 1):
            c = a + (b - a) * k / n
            add_beam(m, (*c, z), (*c, z + 0.095), 0.012, RAILING, layer=own)
        for h in (0.05, 0.095):
            add_beam(m, (*a, z + h), (*b, z + h), 0.014, RAILING, layer=own)


def side_of(at) -> str:
    return "front" if at[1] < 1e-6 else "back"


def towers(m: Model, st: Drawbridge, land: int, canal: int,
           lifted: bool) -> None:
    road, water = axis_frame(land), axis_frame(canal)
    for side in (-1, 1):
        ends = []
        for q in (-1, 1):
            at = corner(road, water, side * (st.half_w + TOWER + 0.01),
                        q * (QUAY - TOWER + 0.02))
            fr, layer = Frame(road.u, origin=at), side_of(at)
            ends.append(at)
            t = TOWER
            add_block(m, fr, -t, t, -t, t, 0.0, TOP, CONCRETE, layer,
                      side_shader=masonry(fr, CONCRETE, w=0.1, h=0.05, vary=0.12,
                                          joint=0.86))
            t += 0.012
            add_block(m, fr, -t, t, -t, t, TOP, TOP + 0.05, CAP, layer)
            add_block(m, fr, -t, t, -t, t, 0.0, 0.05, CAP, layer)
            # A lamp for the road on each end, one for the boats inside.
            for z, on, off, lit in ((0.3, RED_ON, LAMP_OFF, lifted),
                                    (0.25, GREEN_ON, GREEN_OFF, not lifted)):
                s = q * (TOWER + 0.012)
                add_block(m, fr, s - 0.014, s + 0.014, -0.02, 0.02,
                          z - 0.02, z + 0.02, on if lit else off, layer)
        a, b = ends
        layer = side_of(np.add(a, b) / 2)
        add_beam(m, (*a, TOP + 0.02), (*b, TOP + 0.02), 0.05, CAP,
                 layer=layer)


def cells(st: Drawbridge, land: int, canal: int):
    out = {}
    for lifted in (False, True):
        m = Model()
        towers(m, st, land, canal, lifted)
        first = len(m.quads)
        deck(m, st, land, canal, LIFT if lifted else 0.02,
             "front" if lifted else "back")
        vd.relight(m, first)
        for layer in ("back", "front"):
            out[layer, lifted] = render(m, HexCamera(ambient=AMBIENT),
                                        layer_filter=layer)
    return out


def bake_pakset() -> None:
    for st in (ROAD, TRACK):
        bake(st.dat, st.name, partial(cells, st))


if __name__ == "__main__":
    bake_pakset()
