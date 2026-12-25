"""The fourteen railway tracks, from timber ties on thin gravel to a slab
of concrete; `rail_params.py` tells them apart."""
from __future__ import annotations

from functools import partial
from pathlib import Path

from infrastructure.rail_tracks import rail_params as rp
from tools.threed.square_diff import tier_views
from tools.threed.way_bake import bake_tiers

ROOT = Path(__file__).resolve().parents[1]

TIERS = {p.name: rp.RailCrossSection(p) for p in (
    rp.RAIL_060, rp.RAIL_080, rp.RAIL_080B, rp.RAIL_100, rp.RAIL_120,
    rp.RAIL_120B, rp.RAIL_140, rp.RAIL_160, rp.RAIL_180, rp.RAIL_200,
    rp.RAIL_240, rp.RAIL_280, rp.RAIL_320, rp.RAIL_400)}

square_views = partial(tier_views, TIERS, ROOT)


if __name__ == "__main__":
    bake_tiers(TIERS, ROOT)
