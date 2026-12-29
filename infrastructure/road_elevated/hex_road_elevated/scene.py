"""The six elevated roads: the carriageway of the road tier each is
named for (`road_params.py`) on a viaduct (`tools/threed/viaduct.py`).

As pak128 draws them, the old ones stand on arches, of stone and then
of concrete, behind a parapet of posts and blue iron panels; the later
ones are a slab on piers, behind a guard rail or, on the 200, a noise
wall on the far side and a concrete one on the near.
"""
from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path

from infrastructure.roads import road_params as rp
from tools.threed import viaduct as vd
from tools.threed.square_diff import tier_views
from tools.threed.stonework import (
    BRICK, CONCRETE as STONE, DARK_CONCRETE, GREY_CONCRETE)
from tools.threed.way_bake import BACK_FRONT, bake_tiers

ROOT = Path(__file__).resolve().parents[1]

CONCRETE, PALE = STONE.colour, (236, 236, 234)


def road(params):
    """The road's surface without its own barrier."""
    return rp.RoadSurface(replace(params, barrier=None))


# On a deck the wall reaches over its edge.
NOISE_WALL = replace(rp.NOISE_WALL, foot=-0.05)

TIERS = {
    "road_040_elevated": vd.Viaduct(road(rp.ROAD_040), 0.485, (
        vd.Arcade(BRICK), vd.Parapet(BRICK))),
    "road_050_elevated": vd.Viaduct(road(rp.ROAD_050), 0.485, (
        vd.Arcade(GREY_CONCRETE, panels=vd.SUNK),
        vd.Parapet(STONE, share=0.16, coping=PALE))),
    "road_090_elevated": vd.Viaduct(road(rp.ROAD_090), 0.43, (
        vd.Slab(0.09, CONCRETE),
        vd.Pier((0.11, 0.11), DARK_CONCRETE, cut=0.04),
        rp.SLIM_RAIL)),
    "highway_110_elevated": vd.Viaduct(road(rp.HIGHWAY_110), 0.485, (
        vd.Slab(0.09, CONCRETE),
        vd.Pier((0.055, 0.0), STONE, (-0.35, 0.0, 0.35), round_=True),
        rp.GUARD_RAIL)),
    "highway_130_elevated": vd.Viaduct(road(rp.HIGHWAY_130), 0.485, (
        vd.Slab(0.07, CONCRETE),
        vd.Pier((0.11, 0.11), STONE, (-0.27, 0.27), cut=0.04),
        rp.GUARD_RAIL)),
    "highway_200_elevated": vd.Viaduct(road(rp.HIGHWAY_200), 0.485, (
        vd.Slab(0.07, CONCRETE),
        vd.Stem((0.12, 0.26), (0.16, 0.42), CONCRETE, neck=-0.4),
        NOISE_WALL)),
}

square_views = partial(tier_views, TIERS, ROOT)


if __name__ == "__main__":
    bake_tiers(TIERS, ROOT, layers=BACK_FRONT, drop=vd.DROP)
