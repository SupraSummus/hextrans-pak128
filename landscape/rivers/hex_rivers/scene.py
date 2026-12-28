"""The five rivers for the hex grid.

Painted over the centreline field (`tools/threed/way_surface.py`),
as the canals are: their water,
between gravel banks that fray into the ground.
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
from tools.threed.building_kit import rewrite_images
from tools.threed.hex_synth import value_noise
from tools.threed.way_bake import bake_way_atlases

RIVERS_DIR = Path(__file__).resolve().parent.parent

# Medians of pak128's river cells.
GRAVEL, STONES = (133, 135, 122), ws.Grain((0.66, 0.67, 0.65),
                                           (1.34, 1.33, 1.38), 0.1, 0.05)
TUFT = (152, 124, 62)
SNOW, ICE = (206, 206, 217), (185, 187, 202)


@dataclass(frozen=True)
class RiverParams:
    """Half-widths in world units from the centreline (edge length 1)."""
    name: str
    half_w: float           # the water
    bank_w: float           # gravel beyond the water
    turn: float             # `swirl` at the tile centre, in radians
    winter_open: float      # share of the water left open in winter
    reeds: float            # share of the bank grown with tufts


RIVERS = (
    RiverParams("river_0a", 0.12, 0.13, 0.4, 0.0, 0.2),
    RiverParams("river_0b", 0.22, 0.13, 0.4, 0.45, 0.2),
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


class RiverSurface(wt.CrossSection):
    """Paints one season of a river: water, gravel banks fraying into
    the ground, and in winter snow and ice."""

    def __init__(self, params: RiverParams, *, winter: bool = False):
        self.params = params
        self.winter = winter

    def paint_edges(self, model, edges) -> None:
        p = self.params

        def shader(wx, wy, sx, sy, wz):
            f = ws.centreline_field(edges, *swirl(wx, wy, p.turn),
                                    round_end=True)
            return self.shade(f, wx, wy, sx, sy)

        model.add_quad(ws.hex_cover_quad(0.01), (0, 0, 0), shader=shader)

    def shade(self, f: ws.Field, wx, wy, sx, sy):
        p = self.params
        n1, n2, n3 = (ws.pixel_noise(sx, sy, k) for k in (1, 2, 3))
        # The water's edge wanders, but is where the next tile's is.
        inside = np.clip(np.minimum(f.s, f.length - f.s) / 0.12, 0, 1)
        wander = (2 * value_noise(wx / 0.09, wy / 0.09, 9) - 1) * inside
        keep = f.d < p.half_w + p.bank_w - 0.03 + 0.06 * n3
        water = ws.ripples(sx, sy)
        if self.winter:
            rgb = np.repeat(np.array([SNOW], float), len(f.d), 0)
            if not p.winter_open:
                rgb[f.d < p.half_w + 0.03 * wander] = ICE
            rgb *= (0.95 + 0.1 * n1)[:, None]
            rgb[n2 < 0.05] *= 0.85
            open_ = f.d < p.half_w * p.winter_open * (1 + 0.25 * wander)
        else:
            rgb = np.array(GRAVEL) * ws.grained(
                STONES, f.s, f.v, f.length, sx, sy, cell=0.035)
            over = f.d - p.half_w
            # Water runs in among the stones, and tufts grow there.
            tuft = (over > 0) & (over < 0.6 * p.bank_w) & (n3 > 1 - p.reeds)
            rgb[tuft] = np.array(TUFT) * (0.7 + 0.6 * n2[tuft])[:, None]
            open_ = over < 0.03 * wander + 0.05 * (n1 - 0.5)
        rgb[open_] = water[open_]
        return rgb / ws.FLAT_SHADE, keep


def bake_pakset() -> None:
    rewrite_images(RIVERS_DIR / "rivers.dat", {p.name: [
        line for season, stem in ((0, p.name), (1, f"{p.name}_winter"))
        for line in bake_way_atlases(
            RiverSurface(p, winter=season == 1), out_dir=RIVERS_DIR,
            name=stem, lone=True, season=season)] for p in RIVERS})


if __name__ == "__main__":
    bake_pakset()
