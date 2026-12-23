"""rail_200 lattice girder bridge: `RAIL_200_BRIDGE` through the bridge family
generator (`tools/threed/bridge.py`)."""
from infrastructure.rail_bridges.rail_bridge_params import (
    RAIL_200_BRIDGE, make_tier,
)

bake_pakset, square_views = make_tier(RAIL_200_BRIDGE)

if __name__ == "__main__":
    bake_pakset()
