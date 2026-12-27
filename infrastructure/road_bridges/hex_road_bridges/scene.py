"""The nine road bridges: the carriageway of the road tier each is
named for (`road_params.py`) on a bridge (`tools/threed/bridge.py`).

As pak128 draws them: a timber trestle for the 30, arches of rubble,
brick and concrete for the 55, 40 and 50, a tied concrete arch for the
70, and slabs on piers for the faster ones, behind the same parapets
as the elevated roads (`hex_road_elevated/scene.py`).
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

from infrastructure.road_elevated.hex_road_elevated import scene as elevated
from infrastructure.roads import road_params as rp
from tools.threed import bridge as br
from tools.threed import viaduct as vd
from tools.threed.stonework import BLOCKS, BRICK, CONCRETE, RUBBLE, Stone

ROOT = Path(__file__).resolve().parents[1]

TIMBER = (108, 84, 40)
IRON = (74, 57, 20)
WHITE_CONCRETE = Stone((290, 290, 292))


def trestle(name, half_w=0.235, depth=0.065):
    deck = vd.Viaduct(None, half_w, (
        vd.Logs(depth, vd.TIMBER), vd.timber_fence(depth)))
    end = deck.plus(vd.Trestle())
    return br.Bridge(name, span=deck, start=end, ramp=end,
                     pillar=(vd.Trestle(),), ramp2=True)


def slab(name, params, half_w, edge, piers, end=None, floor=None, bow=None,
         ramp2=False):
    """A slab on piers, or at its ends on `end`, with a `bow` over a high
    span."""
    deck = vd.Viaduct(elevated.road(params), half_w,
                      (vd.Slab(0.09, CONCRETE.colour), edge), floor)
    end = deck.plus(*(end or piers))
    return br.Bridge(name, span=deck, start=end, ramp=end, pillar=piers,
                     high=bow and deck.plus(bow), ramp2=ramp2)


def rows(along, across, *at, **kw):
    return vd.Pier((along, across), CONCRETE, at or (0.0,), **kw),


BRIDGES = (
    trestle("road_030_bridge"),
    br.arches("road_040_bridge", elevated.TIERS["road_040_elevated"],
              ramp2=True, feet=BRICK),
    br.arches("road_050_bridge", elevated.TIERS["road_050_elevated"],
              ramp2=True),
    br.arches("road_055_bridge", vd.Viaduct(
        elevated.road(rp.ROAD_055), 0.36,
        (vd.Arcade(RUBBLE, pier=0.16, leg=0.13, feet=BLOCKS, closed=True),
         vd.Parapet(RUBBLE, iron=(IRON, IRON), rail=TIMBER)),
        floor=vd.Ballast(rp.ROAD_055.surface_color,
                         rp.GRAINS[rp.GRAVEL][0])), ramp2=True),
    slab("road_070_bridge", rp.ROAD_070, 0.42,
         vd.Parapet(CONCRETE, share=0.16, coping=elevated.PALE),
         br.wall(0.1, 0.38, CONCRETE), ramp2=True,
         bow=vd.Bow(0.42, CONCRETE.colour),
         floor=vd.Ballast((176, 176, 172), rp.GRAINS[rp.GRAVEL][0])),
    slab("road_090_bridge", rp.ROAD_090, 0.43, rp.GUARD_RAIL,
         rows(0.11, 0.11, cut=0.04), (vd.Abutment(0.43, CONCRETE),),
         ramp2=True),
    slab("highway_110_bridge", rp.HIGHWAY_110, 0.485, rp.GUARD_RAIL,
         rows(0.075, 0.0, -0.35, 0.0, 0.35, round_=True),
         (vd.Abutment(0.48, CONCRETE),)),
    slab("highway_130_bridge", rp.HIGHWAY_130, 0.485, rp.GUARD_RAIL,
         (vd.Pier((0.1, 0.12), WHITE_CONCRETE, (-0.3, 0.3), cut=0.04),)),
    slab("highway_200_bridge", rp.HIGHWAY_200, 0.485, elevated.NOISE_WALL,
         rows(0.11, 0.32, cut=0.04)),
)

square_views = partial(br.square_views, BRIDGES, ROOT)


if __name__ == "__main__":
    br.bake(BRIDGES, ROOT)
