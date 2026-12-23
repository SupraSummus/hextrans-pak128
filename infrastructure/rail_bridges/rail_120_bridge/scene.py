"""rail_120 stone arch viaduct: `RAIL_120_BRIDGE` through the bridge family
generator (`tools/threed/bridge.py`)."""
from infrastructure.rail_bridges.rail_bridge_params import (
    RAIL_120_BRIDGE, make_tier,
)

bake_pakset, square_views = make_tier(RAIL_120_BRIDGE)

if __name__ == "__main__":
    bake_pakset()
