"""rail_400 vaulted barrel bridge: `RAIL_400_BRIDGE` through the
bridge family generator (`tools/threed/bridge.py`)."""
from infrastructure.rail_bridges.rail_bridge_params import (
    RAIL_400_BRIDGE, make_tier,
)

bake_pakset, square_views = make_tier(RAIL_400_BRIDGE)

if __name__ == "__main__":
    bake_pakset()
