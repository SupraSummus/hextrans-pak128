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
from functools import partial
from pathlib import Path

from infrastructure.road_elevated.hex_road_elevated import scene as elevated
from infrastructure.roads import road_params as rp
from tools.threed import bridge as br
from tools.threed import road_bridge as rb
from tools.threed import viaduct as vd
from tools.threed.stonework import CONCRETE, RUBBLE

ROOT = Path(__file__).resolve().parents[1]

TIMBER, TIMBER_DARK = (134, 108, 60), (88, 68, 36)
IRON = (104, 88, 44)


def slab(name, params, half_w, edge, pillar, ends=None, floor=None, high=(),
         ramp2=False):
    return br.BridgeParams(
        name=name, pillar=pillar, ends=(ends or pillar,), high=bool(high),
        ramp2=ramp2,
        track=rb.RoadDeck(vd.Viaduct(
            elevated.road(params), half_w,
            (vd.Slab(0.09, CONCRETE.colour), *edge), floor=floor), high=high))


def pier(across, along, *at, **kw):
    return br.BoxPillar(across, along, CONCRETE, at or (0.0,), **kw)


GUARD_RAIL, HIGH_RAIL = (rp.GUARD_RAIL,), (rp.HIGH_RAIL,)

TIERS = (
    br.BridgeParams(
        name="road_030_bridge", deck=br.Deck(0.32, -0.03, TIMBER),
        support=br.Trestle(), pillar=br.Trestle(), ramp2=True,
        track=rb.RoadDeck(vd.Viaduct(
            rb.Planks(0.32, (104, 90, 58)), 0.32,
            (vd.Rail(colour=TIMBER_DARK, post=TIMBER_DARK, bars=(0.05, 0.1),
                     half=0.011, pitch=0.125),)))),
    rb.arches("road_040_bridge", elevated.TIERS["road_040_elevated"],
              ramp2=True),
    rb.arches("road_050_bridge", elevated.TIERS["road_050_elevated"],
              ramp2=True),
    rb.arches("road_055_bridge", vd.Viaduct(
        elevated.road(rp.ROAD_055), 0.36,
        (vd.Arcade(RUBBLE, pier=0.16), vd.Parapet(
            RUBBLE, panels=(IRON, IRON), rail=TIMBER)),
        floor=vd.Ballast(rp.ROAD_055.surface_color,
                         rp.GRAINS[rp.GRAVEL][0])), ramp2=True),
    slab("road_070_bridge", rp.ROAD_070, 0.42,
         (vd.Parapet(CONCRETE, share=0.16, coping=elevated.PALE),),
         pier(0.38, 0.1, ends=CONCRETE), high=(rb.Bow(0.42, CONCRETE.colour),),
         ramp2=True,
         floor=vd.Ballast((176, 176, 172), rp.GRAINS[rp.GRAVEL][0])),
    slab("road_090_bridge", rp.ROAD_090, 0.43, GUARD_RAIL, pier(0.11, 0.11),
         rb.Abutment(0.43, CONCRETE), ramp2=True),
    slab("highway_110_bridge", rp.HIGHWAY_110, 0.485, HIGH_RAIL,
         pier(0.075, 0.075, -0.35, 0.0, 0.35, round_=True),
         rb.Abutment(0.48, CONCRETE)),
    slab("highway_130_bridge", rp.HIGHWAY_130, 0.485, HIGH_RAIL,
         pier(0.12, 0.1, -0.3, 0.3)),
    slab("highway_200_bridge", rp.HIGHWAY_200, 0.485,
         (elevated.NOISE_WALL,), pier(0.32, 0.11)),
)

square_views = partial(br.square_views, TIERS, ROOT)


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        for job in [pool.submit(br.bake_pakset, tier, ROOT)
                    for tier in TIERS]:
            job.result()
