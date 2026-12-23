"""rail_180 slim concrete arch viaduct: `RAIL_180_BRIDGE` through the bridge family
generator (`tools/threed/bridge.py`)."""
from infrastructure.rail_bridges.rail_bridge_params import (
    RAIL_180_BRIDGE, make_tier,
)

bake_pakset, square_views = make_tier(RAIL_180_BRIDGE)

if __name__ == "__main__":
    bake_pakset()
