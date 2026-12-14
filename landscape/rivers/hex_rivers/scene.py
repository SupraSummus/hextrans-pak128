"""The five rivers for the hex grid.

Painted over the centreline field (`tools/threed/way_surface.py`),
as the canals are: water between gravel banks that fray into the ground.
A river's dead ends are round,
and `swirl` turns each cell's plan so a run of tiles winds.
Water widths are pak128's;
the bank stops short of the tile edge,
which on hex would chain the tiles into grey hexagons.

    python3 -m landscape.rivers.hex_rivers.scene
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tools.threed import way_surface as ws
from tools.threed import way_topology as wt
from tools.threed.hex_synth import hash_noise01
from tools.threed.way_bake import (
    bake_way_atlases, dat_image_lines, replace_dat_images)

RIVERS_DIR = Path(__file__).resolve().parent.parent

WATER = (81, 93, 117)          # medians of pak128's river cells
SHALLOW = (104, 114, 122)
GRAVEL = (128, 131, 121)
WET = (100, 100, 88)
REED = (92, 116, 56)
WINTER_WATER = (70, 80, 102)
ICE = (176, 190, 206)
SNOW = (216, 220, 232)
BEVEL = 0.08                   # cut inside corners at junctions


@dataclass(frozen=True)
class RiverParams:
    """Half-widths in world units from the centreline (edge length 1)."""
    name: str
    half_w: float           # the water
    bank_w: float           # gravel beyond the water
    turn: float             # `swirl` at the tile centre, in radians
    winter_open: float      # share of the water left open in winter
    reeds: float            # share of the outer bank grown with reeds


RIVERS = (
    RiverParams("river_0a", 0.12, 0.13, 0.4, 0.0, 0.2),
    RiverParams("river_0b", 0.17, 0.13, 0.4, 0.6, 0.2),
    RiverParams("river_10", 0.28, 0.12, 0.3, 0.55, 0.2),
    RiverParams("river_20", 0.36, 0.11, 0.15, 1.0, 0.0),
    RiverParams("river_30", 0.41, 0.09, 0.08, 1.0, 0.0),
)


def swirl(wx, wy, turn: float):
    """Turn each plan point about the tile centre,
    by `turn` at the centre falling to 0, with its slope,
    at the inscribed circle; the points beyond stay.
    A way through the centre bends into an S,
    and still meets each edge midpoint square on,
    so the cells of a river join as unturned ones do.
    The turn commutes with the hex's rotations,
    so the six directions of a cell stay alike."""
    r = np.hypot(wx, wy)
    a = turn * np.clip(1 - r / ws.APOTHEM, 0.0, None) ** 2
    c, s = np.cos(a), np.sin(a)
    return c * wx - s * wy, s * wx + c * wy


def _noise(sx, sy, salt: int):
    return hash_noise01(sx.astype(np.uint32) + np.uint32(salt * 7919),
                        sy.astype(np.uint32) + np.uint32(salt * 104729))


def _streaks(f: ws.Field):
    """Noise drawn out along the flow, for glints on the water."""
    a = np.floor(f.s * 24).astype(np.int64).astype(np.uint32)
    b = np.floor(f.v * 90).astype(np.int64).astype(np.uint32)
    return hash_noise01(a, b)


class RiverSurface(wt.CrossSection):
    """Paints one season of a river: water, gravel banks fraying into
    the ground, and in winter snow and ice."""

    def __init__(self, params: RiverParams, *, winter: bool = False):
        self.params = params
        self.winter = winter

    def paint_edges(self, model, edges) -> None:
        p = self.params

        def shader(wx, wy, sx, sy):
            f = ws.centreline_field(edges, *swirl(wx, wy, p.turn),
                                    band_w=p.half_w, bevel=BEVEL,
                                    round_end=True)
            return self.shade(f, sx, sy)

        model.add_quad(ws.hex_cover_quad(0.01), (0, 0, 0), shader=shader)

    def shade(self, f: ws.Field, sx, sy):
        p = self.params
        noise = [_noise(sx, sy, k) for k in (1, 2, 3)]
        water = f.d < p.half_w + 0.015 * (noise[0] - 0.5)
        keep = f.d < p.half_w + p.bank_w - 0.03 + 0.06 * noise[2]
        paint = self._winter if self.winter else self._summer
        return paint(f, water, noise) / ws.FLAT_SHADE, keep

    def _summer(self, f, water, noise):
        p = self.params
        n1, n2, n3 = noise
        rgb = np.empty(f.d.shape + (3,))
        rgb[:] = GRAVEL
        rgb *= (0.8 + 0.4 * n1)[:, None]
        rgb[n2 > 0.9] *= 1.2
        rgb[n2 < 0.1] *= 0.75
        wet = ~water & (f.d < p.half_w + 0.025)
        rgb[wet] = np.array(WET) * (0.9 + 0.2 * n1[wet])[:, None]
        reed = ~water & (f.d > p.half_w + 0.4 * p.bank_w) & (n3 > 1 - p.reeds)
        rgb[reed] = np.array(REED) * (0.8 + 0.4 * n2[reed])[:, None]
        w = np.empty((water.sum(), 3))
        w[:] = WATER
        w *= (0.95 + 0.1 * n2[water])[:, None]
        w[f.d[water] > p.half_w - 0.035] = SHALLOW
        w[f.d[water] < p.half_w * 0.5] *= 0.92
        w[_streaks(f)[water] > 0.93] *= 1.15
        rgb[water] = w
        return rgb

    def _winter(self, f, water, noise):
        p = self.params
        n1, n2, _ = noise
        rgb = np.empty(f.d.shape + (3,))
        rgb[:] = SNOW
        rgb *= (0.92 + 0.1 * n1)[:, None]
        rgb[n2 < 0.08] = np.array(GRAVEL) * 0.9
        # Snow over the water, ice showing through in patches.
        ice = water & (n2 > 0.4)
        rgb[ice] = np.array(ICE) * (0.95 + 0.1 * n1[ice])[:, None]
        open_ = f.d < p.half_w * p.winter_open
        rgb[open_] = np.array(WINTER_WATER) * (0.95 + 0.1 * n2[open_])[:, None]
        rgb[open_ & (_streaks(f) > 0.95)] *= 1.15
        return rgb


def bake_pakset() -> None:
    lines = {}
    for p in RIVERS:
        lines[p.name] = []
        for season, stem in ((0, p.name), (1, f"{p.name}_winter")):
            bake_way_atlases(RiverSurface(p, winter=season == 1),
                             out_dir=RIVERS_DIR, name=stem, pond=True)
            lines[p.name] += dat_image_lines(stem, season=season, pond=True)
    replace_dat_images(RIVERS_DIR / "rivers.dat", lines)


if __name__ == "__main__":
    bake_pakset()
