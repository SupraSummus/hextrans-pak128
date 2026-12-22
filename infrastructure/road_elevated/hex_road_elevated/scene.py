"""The six elevated roads: the carriageway of the road tier each is
named for (`road_params.py`) on a viaduct (`tools/threed/viaduct.py`).

As pak128 draws them, the old ones stand on arches, of stone and then
of concrete, behind a parapet of posts and blue iron panels; the later
ones are a slab on piers, behind a guard rail or, on the 200, a noise
wall on the far side and a concrete one on the near.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from infrastructure.roads import road_params as rp
from tools.threed import viaduct as vd
from tools.threed.viaduct import BLUE, CONCRETE, STONE, STONE_TRIM

ROOT = Path(__file__).resolve().parents[1]

STRIPES = ((236, 32, 70), (244, 246, 244))


def road(params):
    """The road's surface without its own barriers."""
    return rp.RoadSurface(replace(params, barriers=None))


def guard_rail(kerb=CONCRETE):
    return vd.Rail(colour=(120, 164, 206), post=(176, 180, 182), kerb=kerb,
                   end=STRIPES)


TIERS = {
    "road_040_elevated": vd.Viaduct(road(rp.ROAD_040), 0.485, (
        vd.Arcade(colour=STONE, ring=STONE_TRIM),
        vd.Parapet(post=STONE_TRIM, panel=BLUE, kerb=STONE))),
    "road_050_elevated": vd.Viaduct(road(rp.ROAD_050), 0.485, (
        vd.Arcade(colour=CONCRETE, ring=(250, 250, 246), block=None,
                  pier=0.13, spring=-0.34),
        vd.Parapet(post=(228, 228, 224), panel=BLUE, kerb=CONCRETE))),
    "road_090_elevated": vd.Viaduct(road(rp.ROAD_090), 0.43, (
        vd.Slab(0.06, CONCRETE),
        vd.Columns(0.1, CONCRETE, inset=0.07),
        guard_rail())),
    "highway_110_elevated": vd.Viaduct(road(rp.HIGHWAY_110), 0.485, (
        vd.Slab(0.06, CONCRETE),
        vd.Columns(0.055, CONCRETE, inset=0.04, pitch=0.866, round_=True),
        guard_rail())),
    "highway_130_elevated": vd.Viaduct(road(rp.HIGHWAY_130), 0.485, (
        vd.Slab(0.07, CONCRETE),
        vd.Stem((0.09, 0.22), (0.12, 0.3), CONCRETE, neck=-0.2),
        guard_rail())),
    "highway_200_elevated": vd.Viaduct(road(rp.HIGHWAY_200), 0.485, (
        vd.Slab(0.07, CONCRETE),
        vd.Stem((0.1, 0.16), (0.14, 0.4), CONCRETE, neck=-0.45),
        vd.Wall(0.12, (206, 204, 196), foot=-0.05,
                far=((70, 106, 138), (155, 126, 5))))),
}


if __name__ == "__main__":
    vd.bake(TIERS, ROOT)
