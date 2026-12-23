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
from tools.threed.special_colours import PLAYER
from tools.threed.stonework import BRICK, CONCRETE as STONE

ROOT = Path(__file__).resolve().parents[1]

CONCRETE, PALE = STONE.colour, (236, 236, 234)
STRIPES = ((236, 32, 70), (244, 246, 244))


def road(params):
    """The road's surface without its own barriers."""
    return rp.RoadSurface(replace(params, barriers=None))


GUARD_RAIL = vd.Rail(colour=vd.RAILING, post=(250, 250, 250),
                     bars=(0.065,), pitch=0.096, end=STRIPES)
HIGH_RAIL = replace(GUARD_RAIL, bars=(0.062, 0.092), half=0.008)
NOISE_WALL = vd.Wall(0.12, (206, 204, 196), foot=-0.05, joint=0.125,
                     far=tuple(ramp[1:3] for ramp in PLAYER))

TIERS = {
    "road_040_elevated": vd.Viaduct(road(rp.ROAD_040), 0.485, (
        vd.Arcade(BRICK), vd.Parapet(BRICK))),
    "road_050_elevated": vd.Viaduct(road(rp.ROAD_050), 0.485, (
        vd.Arcade(STONE),
        vd.Parapet(STONE, share=0.16, coping=PALE))),
    "road_090_elevated": vd.Viaduct(road(rp.ROAD_090), 0.43, (
        vd.Slab(0.09, CONCRETE),
        vd.Columns((0.1, 0.11), CONCRETE),
        GUARD_RAIL)),
    "highway_110_elevated": vd.Viaduct(road(rp.HIGHWAY_110), 0.485, (
        vd.Slab(0.09, CONCRETE),
        vd.Columns((0.075, 0.0), CONCRETE, (-0.35, 0.0, 0.35), round_=True),
        HIGH_RAIL)),
    "highway_130_elevated": vd.Viaduct(road(rp.HIGHWAY_130), 0.485, (
        vd.Slab(0.07, CONCRETE),
        vd.Columns((0.1, 0.11), CONCRETE, (-0.3, 0.3)),
        HIGH_RAIL)),
    "highway_200_elevated": vd.Viaduct(road(rp.HIGHWAY_200), 0.485, (
        vd.Slab(0.07, CONCRETE),
        vd.Stem((0.12, 0.26), (0.16, 0.42), CONCRETE, neck=-0.4),
        NOISE_WALL)),
}

square_views = partial(vd.square_views, TIERS, ROOT)


if __name__ == "__main__":
    vd.bake(TIERS, ROOT)
