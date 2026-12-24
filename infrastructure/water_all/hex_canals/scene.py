"""The two canals for the hex grid, painted like the roads.

A canal lies between walls whose copings are level with the ground:
rubble along the narrow `canal_020`, concrete along `canal_030`,
which is as wide as the tile's edge, as in pak128.
Of the far wall the camera sees a strip over the water.
Up a slope a canal climbs in a lock:
its walls stand level with the upper end.

The bake writes the same atlases as a road (`tools/threed/way_bake.py`),
without the double slopes a canal never takes,
and a pool for a canal tile with no neighbour.

    python3 -m infrastructure.water_all.hex_canals.scene
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from tools.threed import viaduct as vd
from tools.threed import way_surface as ws
from tools.threed.building_kit import AMBIENT, rewrite_images
from tools.threed.render import engine_z_per_step
from tools.threed.square_diff import straights
from tools.threed.stonework import CONCRETE, RUBBLE, Stone
from tools.threed.way import HEX_OPPOSITE_EDGE, edge_midpoint
from tools.threed.way_bake import back_front, bake_way_atlases

WATER_DIR = Path(__file__).resolve().parent.parent
COPING_W = 0.03


@dataclass(frozen=True)
class CanalParams:
    name: str
    outer_w: float              # to the outside of the copings
    wall: Stone
    coping: tuple[int, int, int]
    grit: float                 # how rough the walls are


CANAL_020 = CanalParams("canal_020", 0.34, RUBBLE, (192, 187, 176), 0.7)
CANAL_030 = CanalParams("canal_030", 0.5, CONCRETE, (182, 183, 186), 0.1)


class CanalSurface(ws.Painted):
    depth = 0.045
    wander = 0.0

    def __init__(self, params: CanalParams) -> None:
        self.params = params
        self.outer_w = params.outer_w
        self.half_w = params.outer_w - COPING_W
        self.swept_w = self.half_w          # no snow on the water

    def shade(self, f, sx, sy, *, legs=2, edge=None):
        p = self.params
        n1 = ws.pixel_noise(sx, sy, 1)
        rgb = ws.ripples(sx, sy)
        wall = f.beyond > self.half_w
        rgb[wall] = np.array(p.wall.colour) * (
            f.lit * (1 + p.grit * (n1 - 0.5)))[wall, None]
        rgb[f.d > self.half_w] = p.coping
        rgb[f.d > self.half_w] *= (0.96 + 0.08 * n1)[f.d > self.half_w, None]
        return rgb / ws.FLAT_SHADE, f.d < self.outer_w

    def paint_climb(self, model, edges, low_edge, steps) -> None:
        """The walls of the lock."""
        low = np.array(edge_midpoint(low_edge))
        up = np.array(edge_midpoint(HEX_OPPOSITE_EDGE[low_edge])) - low
        top, p = engine_z_per_step(steps), self.params

        def water(side, t):
            return top * float((side.point(t) - low) @ up / (up @ up))

        first = len(model.quads)
        for side in vd.Plan(edges).sides(self.outer_w):
            vd.strip(model, side, partial(water, side), top, p.wall.colour,
                     shader=p.wall.coat, thick=COPING_W, layer=None)
            vd.strip(model, side, top, top + 0.012, p.coping,
                     thick=COPING_W, layer=None)
        vd.relight(model, first, AMBIENT, self.ambient)


def square_views():
    return [v for p in (CANAL_020, CANAL_030)
            for v in straights(f"infrastructure/water_all/{p.name}.dat/"
                               f"{p.name}", CanalSurface(p))]


def bake_pakset() -> None:
    for params in (CANAL_020, CANAL_030):
        rewrite_images(WATER_DIR / f"{params.name}.dat", {
            params.name: bake_way_atlases(
                CanalSurface(params), out_dir=WATER_DIR, name=params.name,
                lone=True, winter=True, layers=back_front())})


if __name__ == "__main__":
    bake_pakset()
