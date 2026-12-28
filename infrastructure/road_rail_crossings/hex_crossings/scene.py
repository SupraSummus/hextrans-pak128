"""Road-rail level crossings for the hex grid, on all three axis pairs.

The engine draws a crossing over both of its ways, the road first,
and keys its art by the ordered pair of axes,
`openimage[<road axis>][<rail axis>]` and likewise for the closed
and front lists (engine `crossing_desc_t::get_image`).
The track's ballast and ties are drawn over the road,
so a crossing covers the patch where the carriageway and the track's
bed overlap with a deck, the rails on top.
Outside that patch the ways on the tile show through.

Barriers and warning lights stand off the corners of the patch,
the barrier on the right of each approach and the lights on its left.
A part on the camera side of the tile centre goes to the front images,
drawn over a vehicle on the crossing, as in `road_stops/hex_terminals`.

    python3 -m infrastructure.road_rail_crossings.hex_crossings.scene
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Callable

import numpy as np

from infrastructure.rail_tracks.rail_params import (
    RAIL_080, RAIL_160, RailCrossSection, RailParams)
from infrastructure.roads.road_params import (
    LINE_W, PAINT, ROAD_040, ROAD_090, RoadParams, RoadSurface)
from tools.threed import way_surface as ws
from tools.threed import way_topology as wt
from tools.threed.building_kit import add_beam
from tools.threed.crossing import bake, corner
from tools.threed.hex_synth import hash_noise01
from tools.threed.render import LIT, HexCamera, Model
from tools.threed.solids import Frame, add_block
from tools.threed.special_colours import LAMP_RED as LAMP_ON

CROSSINGS_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Deck:
    """What lies between and beside the rails: a colour, and the mask
    of its joints over `(s, v)`, along and across the track."""
    color: tuple[int, int, int]
    joints: Callable[[np.ndarray, np.ndarray], np.ndarray]


# Boards along the track, their ends staggered.
TIMBER = Deck((146, 120, 97), lambda s, v: ((v / 0.034) % 1 < 0.15)
              | ((s + 0.11 * (np.floor(v / 0.034) % 3)) % 0.3 < 0.012))
# Panels across the track, a seam down each side of the rails.
CONCRETE = Deck((168, 164, 156), lambda s, v: (s % 0.2 < 0.016)
                | (np.abs(np.abs(v) - 0.1) < 0.008))


@dataclass(frozen=True)
class CrossingParams:
    """One crossing: the road and track it is drawn with, its deck and
    whether it has barriers."""
    name: str
    road: RoadParams
    rail: RailParams
    deck: Deck
    gates: bool


P128_040_080 = CrossingParams(
    name="p128_crossing_road040_rail080",
    road=ROAD_040, rail=RAIL_080, deck=TIMBER, gates=False)
P128_090_160 = CrossingParams(
    name="p128_crossing_road090_rail160",
    road=ROAD_090, rail=RAIL_160, deck=CONCRETE, gates=True)


def bed_half_w(rail: RailParams) -> float:
    return max(b.outer for b in rail.ballast_bands)


# --- Patch --------------------------------------------------------------------

GROOVE_RGB = (46, 40, 34)
GROOVE_W = 0.014        # flangeway inside each rail


def lay_patch(m: Model, params: CrossingParams, road: Frame,
              rail: Frame) -> None:
    """Where the carriageway and the track's bed overlap,
    the deck all over it with a flangeway inside each rail, the edge lines
    of the road, and the rails across."""
    track = params.rail
    road_w, bed = params.road.half_w, bed_half_w(track)
    groove = track.rail_gauge_half - track.rail_half_w - GROOVE_W / 2

    def shader(wx, wy, sx, sy, wz):
        s, v = rail.local(wx, wy)
        tone = 1 + 0.08 * (hash_noise01(sx.astype(np.uint32) + np.uint32(17),
                                        sy.astype(np.uint32) + np.uint32(9931))
                           - 0.5)
        paint = np.outer(tone, params.deck.color)
        paint[params.deck.joints(s, v)] *= 0.72
        q = np.abs(road.local(wx, wy)[1])
        if params.road.edge_line:
            paint[np.abs(q - params.road.edge_line) < LINE_W] = PAINT
        rgb = paint / ws.FLAT_SHADE
        rgb[np.abs(np.abs(v) - groove) < GROOVE_W / 2] = \
            np.array(GROOVE_RGB) / ws.FLAT_SHADE
        keep = (q < road_w) & (np.abs(v) < bed)
        return rgb, keep

    m.add_quad(ws.hex_cover_quad(0.01), (0, 0, 0), shader=shader)
    # The rails across the road's band, cut along its edges.
    a, b = (corner(road, rail, side * road_w, 0.0) for side in (-1, 1))
    RailCrossSection(replace(track, ballast_bands=(), n_ties=0)).paint_straight(
        m, wt.StraightPath(start=a, end=b, cap_a=road.u, cap_b=road.u))


# --- Barriers and lights ------------------------------------------------------

POST_RGB = (132, 132, 134)
PLATE_RGB = (150, 150, 150)
HOUSING_RGB = (62, 62, 66)
RED = (196, 32, 28)
WHITE = (226, 226, 220)
LAMP_OFF = (70, 20, 18)
PANEL_RGB = (30, 30, 32)

SET_BACK = 0.04         # from the track's bed to a post
ROAD_GAP = 0.08         # from the road's edge to a post
PIVOT_Z = 0.125
BOOM_W = 0.03
STRIPE = 0.035


def striped_beam(model, a, b, w, layer):
    """Red and white beam from `a` to `b`, white at both ends, `STRIPE`
    long bands."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = round(math.dist(a, b) / STRIPE) // 2 * 2 + 1
    for i in range(n):
        add_beam(model, a + (b - a) * i / n, a + (b - a) * (i + 1) / n, w,
                 RED if i % 2 else WHITE, layer=layer)


def barrier(model, fr: Frame, layer, closed: bool, length: float):
    """A housing on a concrete plate at the frame's origin and a boom
    pivoting over it on a white counterweight; closed, the boom lies across
    the road, which is towards `-p`."""
    for half, low, high, rgb in ((0.075, 0.0, 0.015, PLATE_RGB),
                                 (0.05, 0.015, 0.05, HOUSING_RGB),
                                 (0.032, 0.05, PIVOT_Z - 0.02, HOUSING_RGB)):
        add_block(model, fr, -half, half, -half, half, low, high, rgb, layer)
    add_block(model, fr, -0.03, 0.03, -0.03, 0.03, PIVOT_Z - 0.02,
              PIVOT_Z + 0.02, WHITE, layer)
    end = fr.world(0, -length, PIVOT_Z) if closed \
        else fr.world(0, 0, PIVOT_Z + length)
    striped_beam(model, fr.world(0, 0, PIVOT_Z), end, BOOM_W, layer)


def lights(model, fr: Frame, layer, closed: bool):
    """Two lamps facing `+s` on a black board with a striped rim, over a
    crossbuck with red ends, on a post at the frame's origin."""
    add_block(model, fr, -0.045, 0.045, -0.045, 0.045, 0.0, 0.015, PLATE_RGB,
              layer)
    add_block(model, fr, -0.012, 0.012, -0.012, 0.012, 0.015, 0.23, POST_RGB,
              layer)
    for side in (-1, 1):
        a, b, c, d = (fr.world(0.018, side * k * 0.05, 0.13 + k * 0.05)
                      for k in (-1, -0.6, 0.6, 1))
        for lo, hi, rgb in ((a, b, RED), (b, c, WHITE), (c, d, RED)):
            add_beam(model, lo, hi, 0.024, rgb, layer=layer)
    low, high, half = 0.215, 0.345, 0.05
    add_block(model, fr, -0.01, 0.01, -half, half, low, high, PANEL_RGB,
              layer)
    rim = [fr.world(0.012, p, z) for p, z in (
        (-half, low), (half, low), (half, high), (-half, high))]
    for a, b in zip(rim, rim[1:] + rim[:1]):
        striped_beam(model, a, b, 0.014, layer)
    for side in (-1, 1):
        p, z = side * 0.016, (low + high) / 2 + side * 0.022
        add_block(model, fr, 0.01, 0.022, p - 0.018, p + 0.018, z - 0.018,
                  z + 0.018, LAMP_ON if closed else LAMP_OFF, layer,
                  material=LIT if closed else None)


def lay_gates(m: Model, params: CrossingParams, road: Frame, rail: Frame,
              closed: bool) -> None:
    """For the approach from each end of the road, a barrier on its right
    and lights on its left, each in a frame facing the traffic.

    A part reaches across the road from `p` to `reach`, a closed boom
    towards the centreline and the lights nowhere.  The track crosses
    at 60 degrees, so on one diagonal the outer end of a part is the
    nearer to it and on the other the inner end: the part stands back
    until the nearer end is `clear` of the track."""
    across = RoadSurface(params.road).outer_w + ROAD_GAP
    boom = params.road.half_w + 0.01
    clear = bed_half_w(params.rail) + SET_BACK
    # The side of the track the road's `+s` end lies on.
    side = 1 if road.u[0] * rail.v[0] + road.u[1] * rail.v[1] > 0 else -1
    for end in (1, -1):
        # Traffic from the `end` side drives towards `-end * u`,
        # `end * v` on its right.
        def place(p, reach):
            s = max((road.local(*corner(road, rail, q, end * side * clear))[0]
                     for q in (p, reach)), key=abs)
            at = road.world(s, p, 0)[:2]
            return (Frame((end * road.u[0], end * road.u[1]), origin=at),
                    "front" if at[1] < 0 else "back")

        barrier(m, *place(end * across, end * (across - boom)), closed, boom)
        lights(m, *place(-end * across, -end * across), closed)


# --- Bake ---------------------------------------------------------------------

def model(params: CrossingParams, road: Frame, rail: Frame,
          closed: bool) -> Model:
    m = Model()
    lay_patch(m, params, road, rail)
    if params.gates:
        lay_gates(m, params, road, rail, closed)
    return m


def bake_pakset() -> None:
    for params in (P128_040_080, P128_090_160):
        bake(CROSSINGS_DIR / f"{params.name}.dat", params.name,
             partial(model, params), HexCamera())


if __name__ == "__main__":
    bake_pakset()
