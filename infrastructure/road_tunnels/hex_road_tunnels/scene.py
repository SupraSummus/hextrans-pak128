"""The portals of the six road tunnels; `tunnel_params.py` tells them
apart."""
from __future__ import annotations

from functools import partial
from pathlib import Path

from infrastructure import tunnel_params as tp

ROOT = Path(__file__).resolve().parents[1]

TUNNELS = (
    tp.ROAD_040_TUNNEL, tp.ROAD_050_TUNNEL, tp.ROAD_070_TUNNEL,
    tp.ROAD_090_TUNNEL, tp.HIGHWAY_110_TUNNEL, tp.HIGHWAY_130_TUNNEL)

square_views = partial(tp.square_views, TUNNELS, ROOT)


if __name__ == "__main__":
    tp.bake(TUNNELS, ROOT)
