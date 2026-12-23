"""rail_280 concrete trough bridge: `RAIL_280_BRIDGE` through the
bridge family generator (`tools/threed/bridge.py`)."""
from infrastructure.rail_bridges.rail_bridge_params import (
    RAIL_280_BRIDGE, make_tier,
)

bake_pakset, square_views = make_tier(RAIL_280_BRIDGE)

if __name__ == "__main__":
    bake_pakset()
