"""rail_160 concrete arch viaduct: `RAIL_160_BRIDGE` through the bridge family
generator (`tools/threed/bridge.py`)."""
from infrastructure.rail_bridges.rail_bridge_params import (
    RAIL_160_BRIDGE, make_tier,
)

bake_pakset, square_views = make_tier(RAIL_160_BRIDGE)

if __name__ == "__main__":
    bake_pakset()
