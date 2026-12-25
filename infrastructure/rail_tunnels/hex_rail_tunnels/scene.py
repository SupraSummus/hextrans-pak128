"""The portals of the fourteen rail tunnels, from a stone arch to a bare
tube; `tunnel_params.py` tells them apart."""
from __future__ import annotations

from functools import partial
from pathlib import Path

from infrastructure import tunnel_params as tp

ROOT = Path(__file__).resolve().parents[1]

TUNNELS = (
    tp.RAIL_060_TUNNEL, tp.RAIL_080_TUNNEL, tp.RAIL_080B_TUNNEL,
    tp.RAIL_100_TUNNEL, tp.RAIL_120_TUNNEL, tp.RAIL_120B_TUNNEL,
    tp.RAIL_140_TUNNEL, tp.RAIL_160_TUNNEL, tp.RAIL_180_TUNNEL,
    tp.RAIL_200_TUNNEL, tp.RAIL_240_TUNNEL, tp.RAIL_280_TUNNEL,
    tp.RAIL_320_TUNNEL, tp.RAIL_400_TUNNEL)

square_views = partial(tp.square_views, TUNNELS, ROOT)


if __name__ == "__main__":
    tp.bake(TUNNELS, ROOT)
