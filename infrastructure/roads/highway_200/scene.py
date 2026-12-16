"""3D model of the highway_200 autobahn: highway_110's carriageway
between barriers.  All tier-specific values live in
`infrastructure/roads/road_params.HIGHWAY_200`.
"""
from infrastructure.roads.road_params import HIGHWAY_200, make_tier

CS, bake_pakset = make_tier(HIGHWAY_200)


if __name__ == "__main__":
    bake_pakset()
