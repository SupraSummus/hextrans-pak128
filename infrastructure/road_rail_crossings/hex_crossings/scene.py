"""Road-rail level crossings for the hex grid, on all three axis pairs.

The engine draws a crossing over both of its ways, the road first,
and keys its art by the ordered pair of axes,
`openimage[<road axis>][<rail axis>]` and likewise for the closed
and front lists (engine `crossing_desc_t::get_image`).
The track's ballast and ties are drawn over the road,
so a crossing repaints the patch where the road's band and the track's
bed overlap: its own road surface, a deck between the rails,
the rails on top.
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
from pathlib import Path
from typing import Callable

import numpy as np

from infrastructure.rail_tracks.rail_params import (
    RAIL_080, RAIL_160, RailCrossSection, RailParams)
from infrastructure.roads.road_params import (
    ROAD_040, ROAD_090, RoadParams, RoadSurface)
from tools.threed import way_surface as ws
from tools.threed import way_topology as wt
from tools.threed.bespoke import bake_atlas
from tools.threed.building_kit import add_beam
from tools.threed.hex_synth import hash_noise01
from tools.threed.render import HexCamera, Model, render
from tools.threed.solids import Frame, add_block
from tools.threed.way import edge_midpoint
from tools.threed.way_bake import replace_dat_images

CROSSINGS_DIR = Path(__file__).resolve().parent.parent

# The engine's axes in `way_image_keys::axis_index` order, each by
# its `.dat` key and the two edges it joins.
AXES = (("se_nw", ("SE", "NW")), ("s_n", ("S", "N")), ("sw_ne", ("SW", "NE")))
# Ordered (road axis, rail axis) pairs, in the order of the atlas columns.
PAIRS = [(a0, a1) for a0 in range(3) for a1 in range(3) if a0 != a1]


@dataclass(frozen=True)
class Deck:
    """What lies between and beside the rails: a colour, and the mask
    of its joints over `(s, v)`, along and across the track, for a
    deck `w` either side of it."""
    color: tuple[int, int, int]
    joints: Callable[[np.ndarray, np.ndarray, float], np.ndarray]


# Boards along the track, their ends staggered.
TIMBER = Deck((112, 86, 58), lambda s, v, w: ((v / 0.034) % 1 < 0.15)
              | ((s + 0.11 * (np.floor(v / 0.034) % 3)) % 0.3 < 0.012))
# Panels across the track, a seam down each side.
CONCRETE = Deck((168, 164, 156), lambda s, v, w: (s % 0.2 < 0.01)
                | (np.abs(np.abs(v) - w) < 0.008))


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


def axis_frame(axis: int) -> Frame:
    """Frame through the tile centre, `s` along `axis` from its first
    edge to its second, `p` across it."""
    a, b = (edge_midpoint(e) for e in AXES[axis][1])
    return Frame((b[0] - a[0], b[1] - a[1]))


def corner(road: Frame, rail: Frame, p_road: float, p_rail: float):
    """Plan point `p_road` across the road's axis and `p_rail` across
    the track's."""
    (ax, ay), (bx, by) = road.v, rail.v
    det = ax * by - ay * bx
    return ((p_road * by - p_rail * ay) / det,
            (ax * p_rail - bx * p_road) / det)


def bed_half_w(rail: RailParams) -> float:
    return max(b.outer for b in rail.ballast_bands)


# --- Patch --------------------------------------------------------------------

GROOVE_RGB = (46, 40, 34)
GROOVE_W = 0.014        # flangeway inside each rail


def lay_patch(m: Model, params: CrossingParams, road_axis: int,
              rail_axis: int) -> None:
    """Road surface where the road's band and the track's bed overlap,
    the deck on the ties' width with a flangeway inside each rail,
    and the rails across."""
    road, rail = axis_frame(road_axis), axis_frame(rail_axis)
    surface, track = RoadSurface(params.road), params.rail
    road_w, bed = surface.outer_w, bed_half_w(track)
    deck_w = track.tie_half_w + 0.01
    groove = track.rail_gauge_half - track.rail_half_w - GROOVE_W / 2

    def shader(wx, wy, sx, sy):
        f = ws.centreline_field(AXES[road_axis][1], wx, wy,
                                band_w=params.road.half_w, bevel=0.0)
        rgb, _ = surface.shade(f, sx, sy)
        s, v = rail.local(wx, wy)
        tone = 1 + 0.08 * (hash_noise01(sx.astype(np.uint32) + np.uint32(17),
                                        sy.astype(np.uint32) + np.uint32(9931))
                           - 0.5)
        paint = np.outer(tone, params.deck.color)
        paint[params.deck.joints(s, v, deck_w)] *= 0.72
        deck = np.abs(v) < deck_w
        rgb[deck] = paint[deck] / ws.FLAT_SHADE
        rgb[np.abs(np.abs(v) - groove) < GROOVE_W / 2] = \
            np.array(GROOVE_RGB) / ws.FLAT_SHADE
        keep = (np.abs(road.local(wx, wy)[1]) < road_w) & (np.abs(v) < bed)
        return rgb, keep

    m.add_quad(ws.hex_cover_quad(0.01), (0, 0, 0), shader=shader)
    # The rails across the road's band, cut along its edges.
    a, b = (corner(road, rail, side * road_w, 0.0) for side in (-1, 1))
    RailCrossSection(replace(track, ballast_bands=(), n_ties=0)).paint_straight(
        m, wt.StraightPath(start=a, end=b, cap_a=road.u, cap_b=road.u))


# --- Barriers and lights ------------------------------------------------------

POST_RGB = (92, 92, 98)
HOUSING_RGB = (62, 62, 66)
RED = (196, 32, 28)
WHITE = (226, 226, 220)
LAMP_OFF = (70, 20, 18)
LAMP_ON = (255, 60, 40)
PANEL_RGB = (30, 30, 32)

SET_BACK = 0.04         # from the track's bed to a post
ROAD_GAP = 0.08         # from the road's edge to a post
PIVOT_Z = 0.125
BOOM_W = 0.022
STRIPE = 0.06


def striped_beam(model, a, b, w, layer):
    """Red and white beam from `a` to `b`, `STRIPE` long bands."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(1, round(math.dist(a, b) / STRIPE))
    for i in range(n):
        add_beam(model, a + (b - a) * i / n, a + (b - a) * (i + 1) / n, w,
                 RED if i % 2 else WHITE, layer=layer)


def barrier(model, fr: Frame, layer, closed: bool, length: float):
    """Housing at the frame's origin and a boom pivoting over it;
    closed, the boom lies across the road, which is towards `-p`."""
    add_block(model, fr, -0.035, 0.035, -0.035, 0.035, 0.0, PIVOT_Z - 0.015,
              HOUSING_RGB, layer)
    pivot = fr.world(0, 0, PIVOT_Z)
    end = fr.world(0, -length, PIVOT_Z) if closed \
        else fr.world(0, 0, PIVOT_Z + length)
    striped_beam(model, pivot, end, BOOM_W, layer)
    weight = fr.world(0, 0.07, PIVOT_Z) if closed \
        else fr.world(0, 0, PIVOT_Z - 0.045)
    add_beam(model, pivot, weight, 0.03, HOUSING_RGB, layer=layer)


def lights(model, fr: Frame, layer, closed: bool):
    """Post at the frame's origin with two lamps facing `+s`, under a
    crossbuck."""
    add_block(model, fr, -0.01, 0.01, -0.01, 0.01, 0.0, 0.22, POST_RGB, layer)
    add_block(model, fr, -0.006, 0.006, -0.055, 0.055, 0.13, 0.17,
              PANEL_RGB, layer)
    for p in (-0.035, 0.035):
        add_block(model, fr, 0.006, 0.018, p - 0.014, p + 0.014, 0.136, 0.164,
                  LAMP_ON if closed else LAMP_OFF, layer)
    for lo in (-1, 1):
        add_beam(model, fr.world(0.006, lo * 0.06, 0.18),
                 fr.world(0.006, -lo * 0.06, 0.25), 0.014, WHITE, layer=layer)


def lay_gates(m: Model, params: CrossingParams, road_axis: int,
              rail_axis: int, closed: bool) -> None:
    """For the approach from each end of the road, a barrier on its right
    and lights on its left, each in a frame facing the traffic.

    A part reaches across the road from `p` to `reach`, a closed boom
    towards the centreline and the lights nowhere.  The track crosses
    at 60 degrees, so on one diagonal the outer end of a part is the
    nearer to it and on the other the inner end: the part stands back
    until the nearer end is `clear` of the track."""
    road, rail = axis_frame(road_axis), axis_frame(rail_axis)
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

LISTS = {("back", False): "openimage", ("front", False): "front_openimage",
         ("back", True): "closedimage", ("front", True): "front_closedimage"}


def cells(params: CrossingParams, road_axis: int, rail_axis: int
          ) -> dict[tuple[str, bool], np.ndarray]:
    """The image of each list."""
    out = {}
    for closed in (False, True):
        m = Model()
        lay_patch(m, params, road_axis, rail_axis)
        if params.gates:
            lay_gates(m, params, road_axis, rail_axis, closed)
        for layer in ("back", "front"):
            out[layer, closed] = render(m, HexCamera(), layer_filter=layer)
    return out


def bake(params: CrossingParams) -> None:
    """Atlas of a row per list and a column per pair of axes, and the
    `.dat` image block keyed on it.  A list with nothing drawn is left
    out; a list equal to an earlier one takes its row."""
    stem = f"{params.name}_hex"
    per_pair = [cells(params, a0, a1) for a0, a1 in PAIRS]
    rows, row_of = [], {}
    for key in LISTS:
        if not any(c[key][..., 3].any() for c in per_pair):
            continue
        same = [k for k in rows
                if all(np.array_equal(c[key], c[k]) for c in per_pair)]
        if not same:
            rows.append(key)
        row_of[key] = rows.index(same[0] if same else key)
    bake_atlas(out_png=CROSSINGS_DIR / f"{stem}.png",
               entries=[(f"{LISTS[k]}[{AXES[a0][0]}][{AXES[a1][0]}]",
                         lambda c=c[k]: c)
                        for k in rows for (a0, a1), c in zip(PAIRS, per_pair)],
               cols_per_row=len(PAIRS))
    lines = [f"{LISTS[k]}[{AXES[a0][0]}][{AXES[a1][0]}][0]={stem}.{r}.{col}"
             for k, r in row_of.items() for col, (a0, a1) in enumerate(PAIRS)]
    replace_dat_images(CROSSINGS_DIR / f"{params.name}.dat",
                       {params.name: lines})


def bake_pakset() -> None:
    for params in (P128_040_080, P128_090_160):
        bake(params)


if __name__ == "__main__":
    bake_pakset()
