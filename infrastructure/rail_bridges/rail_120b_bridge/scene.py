"""rail_120b parallel-chord through truss bridge: `RAIL_120B_BRIDGE` through the bridge family
generator (`tools/threed/bridge.py`)."""
from infrastructure.rail_bridges.rail_bridge_params import (
    RAIL_120B_BRIDGE, make_tier,
)

bake_pakset, square_views = make_tier(RAIL_120B_BRIDGE)

if __name__ == "__main__":
    bake_pakset()
