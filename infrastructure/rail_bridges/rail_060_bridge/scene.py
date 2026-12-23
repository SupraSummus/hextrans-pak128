"""rail_060 timber trestle bridge: `RAIL_060_BRIDGE` through the bridge family
generator (`tools/threed/bridge.py`)."""
from infrastructure.rail_bridges.rail_bridge_params import (
    RAIL_060_BRIDGE, make_tier,
)

bake_pakset = make_tier(RAIL_060_BRIDGE)

# Imported by the rail_060 tunnel: its portal stone.
STONE_GREY = (140, 130, 115)

if __name__ == "__main__":
    bake_pakset()
