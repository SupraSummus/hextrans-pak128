"""3D model of the highway_130 autobahn: highway_110's carriageway
between barriers.  All tier-specific values live in
`infrastructure/roads/road_params.HIGHWAY_130`.
"""
from infrastructure.roads.road_params import HIGHWAY_130, make_tier

CS, bake_pakset = make_tier(HIGHWAY_130)


if __name__ == "__main__":
    bake_pakset()
