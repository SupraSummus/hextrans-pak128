"""The ten roads, from a dirt track to the autobahn between barriers;
`road_params.py` tells them apart."""
from __future__ import annotations

from functools import partial
from pathlib import Path

from infrastructure.roads import road_params as rp
from tools.threed.square_diff import tier_views
from tools.threed.way_bake import back_front, bake_tiers

ROOT = Path(__file__).resolve().parents[1]

TIERS = {p.name: rp.RoadSurface(p) for p in (
    rp.CITYROAD_030, rp.ROAD_030, rp.ROAD_040, rp.ROAD_050, rp.ROAD_055,
    rp.ROAD_070, rp.ROAD_090, rp.HIGHWAY_110, rp.HIGHWAY_130,
    rp.HIGHWAY_200)}

square_views = partial(tier_views, TIERS, ROOT)


if __name__ == "__main__":
    bake_tiers(TIERS, ROOT, layers=back_front())
