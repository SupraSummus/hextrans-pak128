"""The lift bridges that take a road or a track over a canal, on all
three axis pairs.

The engine keys a crossing's art by the ordered pair of axes, the land
way's first (`road_rail_crossings/hex_crossings`), and draws the canal
over the road, so an open bridge lays its deck over the canal and a
closed one, lifted for a boat, leaves the canal open.  Four
lattice towers on the quays guide the deck.  Those of the road are
joined in pairs over it; the track runs in a truss of its own.  What
stands on the camera side of the tile centre, what is over the way, and
the lifted deck go to the front images, over the vehicles and the boats.

    python3 -m infrastructure.road_water_crossings.hex_drawbridges.scene
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np

from infrastructure.rail_tracks.rail_params import (
    RAIL_180, RailCrossSection, RailParams)
from infrastructure.roads.road_params import ROAD_070, RoadParams, RoadSurface
from tools.threed import viaduct as vd
from tools.threed import way_surface as ws
from tools.threed import way_topology as wt
from tools.threed.building_kit import AMBIENT
from tools.threed.crossing import LISTS, axis_frame, bake, corner
from tools.threed.livery import render_owned
from tools.threed.old_sheets import REPO
from tools.threed.render import LIT, HexCamera, Model
from tools.threed.solids import Frame, add_block, add_solid
from tools.threed.special_colours import LAMP_GREEN, LAMP_RED, PLAYER
from tools.threed.square_diff import View

INFRASTRUCTURE = Path(__file__).resolve().parents[2]

WHITE_STEEL, CAP = (226, 224, 216), (232, 230, 224)
FOOT = (170, 146, 130)
STEEL = PLAYER[0][7]
FLOOR, UNDER = (150, 150, 150), (120, 120, 120)
LINE = (216, 216, 212)
WHITE, BLACK = (246, 246, 242), (22, 22, 24)
# The lamps from the top, as they shine and as they don't.
LAMPS = ((LAMP_RED, (74, 14, 12)), (None, (126, 120, 0)),
         (LAMP_GREEN, (0, 58, 8)))

QUAY = 0.47                # half the canal between the deck's ends
TOWER = 0.0625             # half a tower's side
TOP = 0.72
THICK = 0.035
TRUSS = 0.44               # height of the truss round a track


@dataclass(frozen=True)
class Drawbridge:
    """The object in `dat`, and the way on its deck, `half_w` wide
    either side and lifted by `lift`."""
    name: str
    dat: Path
    way: RoadParams | RailParams
    half_w: float = 0.36
    lift: float = 0.5


ROAD = Drawbridge("CrossingRoadWater", INFRASTRUCTURE / "road_water_crossings"
                  / "Canal_crossing.dat", ROAD_070)
TRACK = Drawbridge("CrossingTrackWater", INFRASTRUCTURE
                   / "rail_water_crossings" / "Canal_crossing.dat", RAIL_180,
                   lift=0.4)


def deck(m: Model, st: Drawbridge, road: Frame, water: Frame, z: float,
         layer: str) -> None:
    """The deck with its top at `z`, its way painted on, hazard stripes
    along its edges and what stands on either side."""
    plan = [corner(road, water, p, q) for p, q in
            ((-st.half_w, -QUAY), (st.half_w, -QUAY),
             (st.half_w, QUAY), (-st.half_w, QUAY))]
    a, b = (corner(road, water, 0.0, q) for q in (-QUAY, QUAY))
    path = wt.StraightPath(start=a, end=b, cap_a=water.u, cap_b=water.u)
    paved = isinstance(st.way, RoadParams)
    surface = RoadSurface(st.way) if paved else None

    def top(wx, wy, sx, sy):
        if paved:
            f = ws.straight_field(path, wx, wy)
            rgb = surface.shade(f, sx, sy)[0]
        else:
            groove = road.local(wx, wy)[1] / 0.045 % 1.0 < 0.3
            tone = 0.95 + 0.1 * ws.pixel_noise(sx, sy, 1)
            rgb = np.outer(tone * np.where(groove, 0.9, 1.0), FLOOR)
        return rgb / ws.FLAT_SHADE, np.ones(len(sx), bool)

    def edge(wx, wy, sx, sy):
        s, p = road.local(wx, wy)
        stripe = np.floor((s + 10.0) / 0.06) % 2 < 1
        rgb = np.where(stripe[:, None], WHITE, BLACK) * 1.3
        side = np.abs(p) > st.half_w - 0.01
        return np.where(side[:, None], rgb, np.array(UNDER, float)), \
            np.ones(len(sx), bool)

    add_solid(m, [(x, y, z - THICK) for x, y in plan],
              [(x, y, z) for x, y in plan], UNDER, layer, side_shader=edge,
              top_shader=top)
    if not paved:
        rails = Model()
        RailCrossSection(replace(st.way, ballast_bands=())
                         ).paint_straight(rails, path)
        first = len(m.verts)
        m.verts += [(x, y, z + 0.5 * dz) for x, y, dz in rails.verts]
        m.quads += [(*(first + v for v in q[:4]), q[4], layer, *q[6:])
                    for q in rails.quads]
    n = 10 if paved else 4
    frames = []
    for side in (-1, 1):
        p = side * (st.half_w - 0.015)
        a, b = (np.array(corner(road, water, p, q)) for q in (-QUAY, QUAY))
        own = layer if layer == "front" else side_of((a + b) / 2)
        ts = [a + (b - a) * k / n for k in range(n + 1)]
        frames.append(ts)
        if paved:
            for c in ts:
                vd.beam(m, (*c, z), (*c, z + 0.095), 0.011, STEEL, own)
            vd.beam(m, (*a, z + 0.095), (*b, z + 0.095), 0.014, STEEL, own)
        else:
            truss(m, ts, z, own)
    if not paved:
        for c, d in zip(*frames):
            vd.beam(m, (*c, z + TRUSS), (*d, z + TRUSS), 0.013, STEEL,
                    "front")


def truss(m: Model, ts, z: float, layer: str) -> None:
    """One side of the box a track runs in: a plate girder below and a
    plate at each end, a post at each of `ts` and crossed cables between
    them."""
    a, b = ts[0], ts[-1]
    length = math.dist(a, b)
    fr = Frame(tuple(b - a), origin=tuple(a))

    def plate(s0, s1, z0, z1, half=0.012):
        add_block(m, fr, s0, s1, -half, half, z + z0, z + z1, STEEL, layer)
    plate(0.0, length, 0.0, 0.055)
    plate(0.0, length, 0.055, 0.075, 0.02)
    for s in (0.0, length - 0.075):
        plate(s, s + 0.075, 0.075, TRUSS)
    vd.beam(m, (*a, z + TRUSS), (*b, z + TRUSS), 0.016, STEEL, layer)
    for c in ts[1:-1]:
        vd.beam(m, (*c, z), (*c, z + TRUSS), 0.015, STEEL, layer)
    for c, d in zip(ts, ts[1:]):
        for lo, hi in ((c, d), (d, c)):
            vd.beam(m, (*lo, z + 0.07), (*hi, z + TRUSS - 0.02), 0.005, STEEL,
                    layer)


def side_of(at) -> str:
    return "front" if at[1] < 1e-6 else "back"


def lattice(fr: Frame, half: float):
    """Riveted steel for the sides of a post `half` either way of `fr`:
    crossed bars between two angles, open between them."""
    base = np.array(WHITE_STEEL, float) * 1.3

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        s = np.where(np.abs(s) > np.abs(p), p, s)
        bar = np.minimum(*(np.abs((wz + k * s) / 0.06 % 1.0 - 0.5)
                           for k in (-1, 1)))
        solid = np.abs(s) > half - 0.022
        rgb = base * np.where(solid, 1.0, 0.9)[:, None]
        return rgb, solid | (bar < 0.17)
    shader.wants_z = True
    return shader


def towers(m: Model, st: Drawbridge, road: Frame, water: Frame,
           lifted: bool) -> None:
    t = TOWER
    for q in (-1, 1):
        ends = []
        for side in (-1, 1):
            at = corner(road, water, side * (st.half_w + t + 0.01),
                        q * (QUAY - t + 0.02))
            fr, layer = Frame(road.u, origin=at), side_of(at)
            ends.append(at)
            add_block(m, fr, -t, t, -t, t, 0.05, TOP, WHITE_STEEL, layer,
                      side_shader=lattice(fr, t))
            add_block(m, fr, -t, t, -t, t, TOP, TOP + 0.03, CAP, layer)
            add_block(m, fr, -t, t, -t, t, 0.0, 0.05, FOOT, layer)
            # Hazard stripes for the boats, on the corner over the water.
            for k in range(6):
                add_block(m, fr, *sorted((-q * t, -q * (t + 0.012))),
                          -0.02, 0.02, 0.02 * k, 0.02 * (k + 1),
                          (WHITE, BLACK)[k % 2], layer)
            if side == q and isinstance(st.way, RoadParams):
                signal(m, fr, q, lifted, layer)
        if isinstance(st.way, RoadParams):
            a, b = (corner(road, water, q * p, q * (QUAY + 0.06))
                    for p in (0.05, 0.3))
            vd.beam(m, (*a, -0.012), (*b, -0.012), 0.016, LINE, "back")
            a, b = ends
            vd.lattice_strip(m, (*a, TOP + 0.02), (*b, TOP + 0.02), 0.06,
                             0.08, 0.012, CAP, "front")


def signal(m: Model, fr: Frame, q: int, lifted: bool, layer: str) -> None:
    """Three lamps over one another, towards the road that comes from the
    end `q`."""
    s = sorted((q * TOWER, q * (TOWER + 0.02)))
    add_block(m, fr, *s, -0.03, 0.03, 0.26, 0.44, BLACK, layer)
    s = sorted((q * (TOWER + 0.02), q * (TOWER + 0.03)))
    for k, (on, off) in enumerate(LAMPS):
        lit = k == (0 if lifted else 2)
        z = 0.41 - 0.06 * k
        add_block(m, fr, *s, -0.022, 0.022, z - 0.022, z + 0.022,
                  on if lit else off, layer, material=LIT if lit else None)


def model(st: Drawbridge, road: Frame, water: Frame, lifted: bool) -> Model:
    # Across the water in the direction of the road.
    (ux, uy), (vx, vy) = road.u, water.v
    if ux * vx + uy * vy < 0.0:
        water = Frame((-water.u[0], -water.u[1]))
    m = Model()
    towers(m, st, road, water, lifted)
    deck(m, st, road, water, st.lift if lifted else 0.02,
         "front" if lifted else "back")
    return m


def square_views():
    """What `square_diff` compares: open and closed to the land way."""
    ns, ew = Frame((0.0, 1.0)), Frame((1.0, 0.0))
    return [View(f"{st.dat.relative_to(REPO)}/{st.name}",
                 partial(model, st, *frames, lifted), 0, 1,
                 key=f"{state}image[{axis}]")
            for st in (ROAD, TRACK)
            for lifted, state in enumerate(("open", "closed"))
            for axis, frames in (("ns", (ns, ew)), ("ew", (ew, ns)))]


def cells(st: Drawbridge, land: int, canal: int):
    models = [model(st, axis_frame(land), axis_frame(canal), lifted)
              for lifted in (False, True)]
    return {(layer, lifted): render_owned(
                models[lifted], HexCamera(ambient=AMBIENT), layer)
            for layer, lifted in LISTS}


def bake_pakset() -> None:
    for st in (ROAD, TRACK):
        bake(st.dat, st.name, partial(cells, st))


if __name__ == "__main__":
    bake_pakset()
