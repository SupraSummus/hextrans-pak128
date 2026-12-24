"""Road-family parameters and the shared surface painter.

Parallel to `infrastructure/rail_tracks/rail_params.py` for the rail
family — every road tier (road_030 ... road_090, cityroad_030,
highway_110 ... highway_200) reduces to a `RoadParams` instance plus a
short scene file that pipes it into the shared `RoadSurface`.

Unlike rail, a road cell is not built from slabs: `RoadSurface`
draws one flat quad over the hex and colours each pixel from the
centreline field in `tools/threed/way_surface.py` — carriageway
material, verge, kerb and markings are bands and patterns over that
field.  Only the barriers are solid, a part of `viaduct.py`.
What tells the tiers apart is set out in `devdocs/hex-road-style.md`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from landscape.grounds.sidewalk.render import PAVEMENT_GRIT, PAVEMENT_RGB
from tools.threed import viaduct as vd
from tools.threed import way_surface as ws
from tools.threed import way_topology as wt
from tools.threed import way_verify
from tools.threed.building_kit import AMBIENT, rewrite_images
from tools.threed.hex_synth import hash_noise01
from tools.threed.solids import add_solid
from tools.threed.special_colours import PLAYER
from tools.threed.way_bake import (
    back_front, bake_way_atlases)


ROADS_DIR = Path(__file__).resolve().parent


# --- Per-tier parameter type ------------------------------------------------

# Surface materials (`RoadParams.surface`).
ASPHALT, BROWN, SETTS, DIRT, GRAVEL = \
    "asphalt", "brown asphalt", "setts", "dirt", "gravel"
# Verges, i.e. what borders the carriageway (`RoadParams.verge`):
# a cobble sidewalk behind a kerb, sand, a clean tarmac edge, or the
# carriageway's own ragged edge fading into grass.
SIDEWALK, SAND, CLEAN, SOFT = "sidewalk", "sand", "clean", "soft"

# Centre lines (`RoadParams.centre`).
SOLID, DASHED = "solid", "dashed"

PAINT = (198, 195, 189)
GRASS = (96, 112, 50)

# The grain of the loose and the worn surfaces, and the width of its
# patches, read off road_050, road_030 and road_055 as `rail_params` does
# off the beds, and how much of it lies in stripes along the way.
GRAINS = {
    ASPHALT: (ws.Grain((0.945, 0.943, 0.925), (1.08, 1.10, 1.11),
                       0.04, 0.03), 0.075, 0.0),
    BROWN: (ws.Grain((0.925, 0.905, 0.885), (1.12, 1.13, 1.13),
                     0.055, 0.045), 0.075, 0.0),
    DIRT: (ws.Grain((0.82, 0.80, 0.78), (1.31, 1.24, 1.12), 0.035),
           0.04, 0.4),
    GRAVEL: (ws.Grain((0.87, 0.82, 0.81), (1.135, 1.16, 1.17), 0.025, 0.01),
             0.06, 0.0),
    SAND: (ws.Grain((0.93, 0.87, 0.88), (1.03, 1.05, 1.06)), 0.055, 0.0),
}


# What stands along the autobahns, on the ground as on a viaduct
# (`hex_road_elevated`): on the 200 a noise wall on the far side, with
# panels in the owner's two colours, and a concrete one on the near.
STRIPES = ((236, 32, 70), (244, 246, 244))
GUARD_RAIL = vd.GuardRail(colour=vd.RAILING, post=(250, 250, 250),
                          bars=(0.065,), pitch=0.096, end=STRIPES)
NOISE_WALL = vd.Wall(0.12, (206, 200, 188), joint=0.125,
                     far=tuple(ramp[1:3] for ramp in PLAYER[::-1]),
                     end=GUARD_RAIL)


@dataclass(frozen=True)
class Strewn:
    """Stones on either verge and one bush, which the snow covers."""
    at: float = 0.4             # from the centreline
    stone: tuple[int, int, int] = (250, 222, 176)
    leaves: tuple[int, int, int] = (122, 136, 62)

    def build(self, model, plan, half_w):
        lone = True
        for side in plan.sides(self.at):
            if side.end or side.length < 0.6:
                continue
            for k, t in enumerate((0.22, 0.68) if lone else (0.45,)):
                self._ball(model, side.point(t), 0.024 + 0.004 * k, 1.0,
                           self.stone)
            if lone:
                self._ball(model, side.point(0.9), 0.05, 1.7, self.leaves)
            lone = False

    @staticmethod
    def _ball(model, at, r, tall, colour):
        """The upper half of an egg `tall` times as high as its radius,
        and its shadow to the north-east."""
        x, y = at

        def lost(wx, wy, sx, sy):
            return np.repeat(np.array([colour], float), len(wx), 0), \
                np.ones(len(wx), bool)
        lost.winter = None

        def shadow(wx, wy, sx, sy):
            return np.repeat(np.array([[116, 84, 62]], float), len(wx), 0), \
                np.hypot(wx - x, wy - y) < 3 * r
        shadow.winter = None

        def ring(k, z, dx=0.0):
            return [(x + dx + k * r * np.cos(a), y + dx + k * r * np.sin(a), z)
                    for a in np.arange(8) * np.pi / 4]
        add_solid(model, ring(1.0, 0.0), ring(1.0, 0.012, 0.6 * r * tall),
                  colour, top_shader=shadow, side_shader=shadow)
        for (k0, z0), (k1, z1) in (((1.0, 0.0), (0.85, 0.5)),
                                   ((0.85, 0.5), (0.4, 0.95))):
            add_solid(model, ring(k0, z0 * tall * r), ring(k1, z1 * tall * r),
                      colour, top_shader=lost, side_shader=lost)


@dataclass(frozen=True)
class RoadParams:
    """Look of one road tier; see `devdocs/hex-road-style.md` for what
    tells the tiers apart.  Widths are half-widths from the centreline
    in world units (edge length 1, so 0.5 fills the entry edge)."""
    name: str
    surface: str
    surface_color: tuple[int, int, int]
    half_w: float
    verge: str = SOFT
    verge_color: tuple[int, int, int] | None = None
    verge_half_w: float = 0.5
    # The line down the middle, and how far from it the solid lines
    # along the edges are painted.
    centre: str | None = None
    edge_line: float | None = None
    zebras: bool = False
    ruts: bool = False
    # `has_double_slopes=1` opt-in in the tier's .dat.  When True the
    # bake emits a second 1×6 row in `<name>_hex_slope.png` with the
    # 0→2 chord climb; the .dat references those cells via
    # `ImageUp[<axis>_double]`.
    has_double_slopes: bool = False
    # Barrier along the carriageway.  What is before it is drawn over
    # the vehicles, from the `.dat`'s `FrontImage` keys.
    barrier: vd.Part | None = None
    # What lies about on the verge.
    strewn: vd.Part | None = None


# --- Per-tier instances -----------------------------------------------------
# Colours are medians of each tier's pak128 straight cell (1.5).

ROAD_030 = RoadParams(
    name="road_030", surface=DIRT, surface_color=(142, 113, 78),
    half_w=0.24, ruts=True, has_double_slopes=True,
)
CITYROAD_030 = RoadParams(
    name="cityroad_030", surface=DIRT, surface_color=(142, 113, 78),
    half_w=0.26, verge=SAND, verge_color=(200, 154, 109),
    ruts=True, has_double_slopes=True, strewn=Strewn(),
)
ROAD_040 = RoadParams(
    name="road_040", surface=SETTS, surface_color=(101, 93, 74),
    half_w=0.32, verge=SIDEWALK, verge_color=PAVEMENT_RGB,
    has_double_slopes=True,
)
ROAD_050 = RoadParams(
    name="road_050", surface=ASPHALT, surface_color=(110, 103, 89),
    half_w=0.32, verge=SIDEWALK, verge_color=PAVEMENT_RGB,
    centre=SOLID, zebras=True, has_double_slopes=True,
)
ROAD_055 = RoadParams(
    name="road_055", surface=GRAVEL, surface_color=(157, 146, 140),
    half_w=0.27, has_double_slopes=True,
)
ROAD_070 = RoadParams(
    name="road_070", surface=ASPHALT, surface_color=(110, 103, 89),
    half_w=0.36, verge=CLEAN, centre=DASHED, has_double_slopes=True,
)
ROAD_090 = RoadParams(
    name="road_090", surface=ASPHALT, surface_color=(110, 103, 89),
    half_w=0.43, verge=CLEAN, centre=DASHED, edge_line=0.375,
    has_double_slopes=True,
)
HIGHWAY_110 = RoadParams(
    name="highway_110", surface=ASPHALT, surface_color=(110, 103, 89),
    half_w=0.5, verge=CLEAN, centre=DASHED, edge_line=0.35,
)
# The two autobahns differ from highway_110 by their barriers; colours
# are those of their pak128 straight cells (1.5 and 4.5).
HIGHWAY_130 = RoadParams(
    name="highway_130", surface=BROWN, surface_color=(76, 67, 54),
    half_w=0.5, verge=CLEAN, centre=DASHED, edge_line=0.35,
    barrier=GUARD_RAIL,
)
HIGHWAY_200 = RoadParams(
    name="highway_200", surface=BROWN, surface_color=(76, 67, 54),
    half_w=0.5, verge=CLEAN, centre=DASHED, edge_line=0.35,
    barrier=NOISE_WALL,
)


BARRIER_INSET = 0.015      # from the carriageway's edge to the barrier


# --- Surface painter --------------------------------------------------------

DASH_PERIOD = ws.STRAIGHT / 7      # pak128's four to the tile's edge
LINE_W = 0.012                     # half-width of a painted line
ZEBRA_GAP = 0.03                   # from a junction's edge to its zebra
ZEBRA_LEN = 0.2
KERB_W = 0.022                     # kerb stone band outside the carriageway
KERB_H = 0.015
KERB_RGB = (138, 138, 140)


class RoadSurface(ws.Painted):
    """Paints a road tier as one flat surface per cell (see
    `tools/threed/way_surface.py`): carriageway, verge and markings are
    bands and patterns over the centreline field."""

    def __init__(self, params: RoadParams) -> None:
        self.params = params
        self.outer_w = params.verge_half_w \
            if params.verge in (SIDEWALK, SAND) else params.half_w
        if params.verge == SIDEWALK:
            self.depth = KERB_H
        # On a loose surface the snow stays.
        if params.surface in (ASPHALT, BROWN, SETTS):
            self.swept_w = 0.68 * params.half_w

    def paint_edges(self, model, edges) -> None:
        super().paint_edges(model, edges)
        self._add_barrier(model, vd.Plan(tuple(edges)))

    def paint_straight(self, model, path: wt.StraightPath) -> None:
        super().paint_straight(model, path)
        self._add_barrier(model, vd.Straight(path))

    def _add_barrier(self, model, plan) -> None:
        if self.params.barrier:
            first = len(model.quads)
            vd.build(model, plan, self.params.half_w - BARRIER_INSET,
                     (self.params.barrier,))
            vd.relight(model, first, AMBIENT, self.ambient)
        if self.params.strewn:
            self.params.strewn.build(model, plan, self.params.half_w)

    def covered(self, f, sx, sy, keep):
        """Snow hides a verge of sand: the ground's lies on it."""
        if self.params.verge != SAND:
            return keep
        return keep & (f.d < self.params.half_w - 0.05
                       + 0.08 * ws.pixel_noise(sx, sy, 3))

    def shade(self, f: ws.Field, sx, sy, *, legs: int = 2, edge=None):
        noise = [ws.pixel_noise(sx, sy, k) for k in (1, 2, 3)]
        rgb = self._material(f, noise, (sx, sy), junction=legs >= 3)
        keep = self._verge(f, noise, (sx, sy), rgb)
        self._markings(f, noise, rgb, legs, edge)
        return rgb / ws.FLAT_SHADE, keep

    def _material(self, f, noise, pixel, *, junction):
        p = self.params
        n1, n2, n3 = noise
        s, v = f.s, f.v
        rgb = np.empty(f.d.shape + (3,))
        rgb[:] = p.surface_color
        if p.surface in GRAINS:
            grain, cell, streak = GRAINS[p.surface]
            rgb *= ws.grained(grain, s, v, f.length, *pixel, cell=cell,
                              streak=streak)
        elif p.surface == SETTS:
            row_len, col_w = 0.045, 0.04
            row = np.floor(s / row_len)
            col = np.floor(v / col_w + 0.5 * (row % 2))
            tone = hash_noise01(row.astype(np.int64).astype(np.uint32),
                                col.astype(np.int64).astype(np.uint32))
            rgb *= (0.89 + 0.22 * tone + 0.26 * (n1 - 0.5))[:, None]
            rgb *= 1 + 0.05 * (np.stack(noise, axis=1) - 0.5)
        if p.ruts and not junction:
            # Worn wheel tracks, soft and broken; they end at a
            # junction, like the lines on a paved road.
            lane = (np.abs(v) / p.half_w - 0.45) / 0.18
            wear = np.clip(1 - lane * lane, 0, 1) * (n3 > 0.2)
            rgb *= (1 - 0.2 * wear * (0.7 + 0.6 * n2))[:, None]
        return rgb

    def _verge(self, f, noise, pixel, rgb):
        """Paint the verge into `rgb`; return the mask of pixels drawn."""
        p = self.params
        n1, n2, n3 = noise
        d = f.d
        # A loose surface has a ragged edge, thinning out into the grass.
        ragged = d < p.half_w - 0.05 + 0.08 * n3
        if p.verge == SOFT:
            return ragged
        on_road = ragged if p.verge == SAND else d < p.half_w
        if p.verge == CLEAN:
            return on_road
        band = ~on_road & (d < self.outer_w)
        rgb[band] = p.verge_color
        if p.verge == SAND:
            grain, cell, _ = GRAINS[SAND]
            rgb[band] *= ws.grained(grain, f.s, f.v, f.length, *pixel,
                                    cell=cell)[band]
            # Grass is left along the edge.
            tufts = band & (d < p.half_w + 0.03) & (n2 < 0.09)
            rgb[tufts] = np.array(GRASS) * (0.8 + 0.4 * n1[tufts])[:, None]
        else:
            rgb[band] *= (1 + PAVEMENT_GRIT * (n1[band] - 0.5))[:, None]
            rgb[band & (d < p.half_w + KERB_W)] = KERB_RGB
            # The kerb's side, in shadow: of the near one it is hidden.
            rgb[on_road & (f.beyond > p.half_w)] *= 0.6
        return d < self.outer_w

    def _markings(self, f, noise, rgb, legs, edge):
        """White lines on the carriageway.  They end at a junction, where
        zebras cross the mouth of each road just inside its edge, and
        short of the end of a dead end."""
        p = self.params
        d, s, v = f.d, f.s, f.v
        on_road = d < p.half_w
        paint = on_road & (0 < legs < 3)
        if legs == 1:
            paint &= s < ws.APOTHEM - 0.1
        marks = np.zeros_like(d)

        def line(where, off):
            """Worn thin towards the edges."""
            np.maximum(marks, where * np.clip(1.5 - off / LINE_W, 0, 1),
                       out=marks)
        if p.centre:
            if p.centre == DASHED:
                paint &= ws.dashes(s, f.length, period=DASH_PERIOD, duty=0.6)
            line(paint, np.abs(v))
        if p.edge_line:
            line(on_road, np.abs(d - p.edge_line))
        if p.zebras and edge is not None:
            depth, along = edge
            line(on_road & (depth > ZEBRA_GAP)
                 & (depth < ZEBRA_GAP + ZEBRA_LEN)
                 & (np.abs(along) < p.half_w - 0.04)
                 & ((along / 0.1 + 0.25) % 1 < 0.5), 0.0)
        rgb += (marks * (0.86 + 0.14 * noise[0]))[:, None] * (PAINT - rgb)


# --- Per-tier scene helper --------------------------------------------------

def make_tier(params: RoadParams):
    """Wire one road tier up for hex bake + square verification.

    Each tier's `scene.py` reduces to::

        from infrastructure.roads.road_params import ROAD_050, make_tier
        CS, bake_pakset = make_tier(ROAD_050)
        if __name__ == "__main__":
            bake_pakset()

    The returned `CS` is the per-tier `RoadSurface` instance
    (consumed by `way_verify.verify_square` for the dimetric diff
    against pak128 cells 1.5 / 1.6).  `bake_pakset()` writes the hex
    atlases next to the tier's `.dat` (`tools.threed.way_bake`) and
    the image block of that `.dat`.
    """
    cs = RoadSurface(params)

    def bake_pakset() -> None:
        rewrite_images(ROADS_DIR / f"{params.name}.dat", {
            params.name: bake_way_atlases(
                cs, out_dir=ROADS_DIR, name=params.name, lone=True,
                has_double_slopes=params.has_double_slopes, winter=True,
                layers=back_front())})

    return cs, bake_pakset


def verify_tier(scene_mod) -> None:
    """Square-projection verification + hex bake for one road tier.

    Cropped refs, candidate renders, debug diffs land in the tier's
    own model dir under `infrastructure/roads/<name>/`.  Each tier's
    `build.py` reduces to::

        from . import scene
        from infrastructure.roads.road_params import verify_tier
        if __name__ == "__main__":
            verify_tier(scene)
    """
    name = scene_mod.CS.params.name
    way_verify.verify_square(
        scene_mod=scene_mod,
        sheet_path=ROADS_DIR / f"{name}.png",
        here=ROADS_DIR / name,
    )
