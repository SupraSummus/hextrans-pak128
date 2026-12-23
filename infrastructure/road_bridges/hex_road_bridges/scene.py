"""The nine road bridges: the carriageway of the road tier each is
named for (`road_params.py`) on the spans of the bridge generator
(`tools/threed/road_bridge.py`).

As pak128 draws them: a timber trestle for the 30, arches of rubble,
brick and concrete for the 55, 40 and 50, a tied concrete arch for the
70, and slabs on piers for the faster ones, behind the same parapets
as the elevated roads (`hex_road_elevated/scene.py`).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from infrastructure.road_elevated.hex_road_elevated import scene as elevated
from infrastructure.roads import road_params as rp
from tools.threed import bridge as br
from tools.threed import road_bridge as rb
from tools.threed import viaduct as vd

ROOT = Path(__file__).resolve().parents[1]

CONCRETE, STONE, TRIM, BLUE = (
    vd.CONCRETE, vd.STONE, vd.STONE_TRIM, vd.BLUE)
RUBBLE = (206, 190, 166)
TIMBER, TIMBER_DARK = (122, 86, 48), (84, 58, 32)
HANDRAIL = (176, 132, 78)
BRICK, COBBLE = (0.085, 0.045), (0.06, 0.05)


def deck(name, way, half_w, edge, *, support, pillar, sides=(), floor=None,
         bottom=-0.06, colour=CONCRETE):
    return br.BridgeParams(
        name=name, deck=br.Deck(half_w=half_w, bottom_z=bottom, color=colour),
        support=support, sides=sides, pillar=pillar,
        track=rb.RoadDeck(vd.Viaduct(way, half_w, edge, floor=floor)))


def arches(name, way, half_w, parapet, stone, ring, block, *, pier=0.125, **kw):
    return deck(
        name, way, half_w, (parapet,), bottom=-0.04, colour=stone,
        support=br.Arch(spring_z=-0.33, crown_z=-0.08, pier_half=pier,
                        color=stone, ring_color=ring, block=block),
        pillar=br.BoxPillar(half_side=half_w - 0.04, color=stone, block=block,
                            along_aspect=pier / (half_w - 0.04)), **kw)


def slab(name, params, half_w, edge, pillar, **kw):
    return deck(name, elevated.road(params), half_w, edge, pillar=pillar,
                support=rb.Abutment((196, 196, 192)), **kw)


def pier(across, along):
    return br.BoxPillar(half_side=across, along_aspect=along / across,
                        color=CONCRETE)


TRESTLE = br.Trestle(post_half=0.02, color=TIMBER_DARK, brace_color=TIMBER)
GUARD_RAIL = (elevated.guard_rail(),)

TIERS = (
    deck("road_030_bridge", rb.Planks(0.32, (112, 84, 50)), 0.32,
         (vd.Rail(colour=HANDRAIL, post=TIMBER_DARK, bars=(0.06, 0.12),
                  half=0.013, pitch=0.19),),
         support=TRESTLE, pillar=TRESTLE, bottom=-0.03, colour=TIMBER),
    arches("road_040_bridge", elevated.road(rp.ROAD_040), 0.485,
           vd.Parapet(post=TRIM, panel=BLUE, kerb=STONE), STONE, TRIM, BRICK),
    arches("road_050_bridge", elevated.road(rp.ROAD_050), 0.485,
           vd.Parapet(post=(228, 228, 224), panel=BLUE, kerb=CONCRETE),
           CONCRETE, (250, 250, 246), None),
    arches("road_055_bridge", elevated.road(rp.ROAD_055), 0.36,
           vd.Parapet(post=TRIM, panel=(96, 84, 40), kerb=RUBBLE),
           RUBBLE, TRIM, COBBLE, pier=0.16,
           floor=vd.Ballast(rp.ROAD_055.surface_color, rp.GRAINS[rp.GRAVEL][0])),
    slab("road_070_bridge", rp.ROAD_070, 0.42,
         (vd.Parapet(post=CONCRETE, panel=BLUE, kerb=CONCRETE),),
         pier(0.38, 0.1),
         sides=(rb.Bow(0.42, (244, 244, 240)),),
         floor=vd.Ballast((176, 176, 172), rp.GRAINS[rp.GRAVEL][0])),
    slab("road_090_bridge", rp.ROAD_090, 0.43, GUARD_RAIL, pier(0.3, 0.1)),
    slab("highway_110_bridge", rp.HIGHWAY_110, 0.485, GUARD_RAIL,
         pier(0.36, 0.09)),
    slab("highway_130_bridge", rp.HIGHWAY_130, 0.485, GUARD_RAIL,
         pier(0.3, 0.13)),
    slab("highway_200_bridge", rp.HIGHWAY_200, 0.485,
         (vd.Wall(0.12, (206, 204, 196), foot=-0.05,
                  far=((70, 106, 138), (155, 126, 5))),),
         pier(0.2, 0.14)),
)


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        for job in [pool.submit(br.bake_pakset, tier, ROOT)
                    for tier in TIERS]:
            job.result()
