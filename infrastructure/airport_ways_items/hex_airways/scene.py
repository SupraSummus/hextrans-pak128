"""The four airport ways for the hex grid, painted like the roads
(`tools/threed/way_surface.py`).
The modern ways are concrete; the 1918 ones are a grass strip,
pak128's dot raster that lets the ground show through.

Every cell is a taxiway, and a runway paints its runs over it.
A run is an axis with both of its edges in the cell,
or the one leg of a dead end, where the runway stops at a threshold.
That is all a runway cell holds:
the engine builds a runway straight,
crossing another only edge to edge
(`way_builder_t::intern_calc_route_runways`),
so its other legs are taxiways turning off it.
Air ways are built on flat ground only,
so the bake writes no slope atlases.

    python3 -m infrastructure.airport_ways_items.hex_airways.scene
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from infrastructure.roads.road_params import BEVEL, LINE_W, WHITE
from tools.threed import way_surface as ws
from tools.threed import way_topology as wt
from tools.threed.hex_synth import hash_noise01
from tools.threed.way import HEX_OPPOSITE_EDGE
from tools.threed.way_bake import (
    bake_way_atlases, dat_image_lines, replace_dat_images)

AIRWAYS_DIR = Path(__file__).resolve().parent.parent

# The concrete and the strip's dots are medians of pak128's cells.
CONCRETE = (123, 117, 111)
STRIP = (114, 92, 54)
YELLOW = (214, 190, 20)
GREEN = (60, 220, 70)
RED = (230, 20, 10)

HALF_W = 0.5
EDGE_LINE = HALF_W - 0.06      # centre of the painted edge lines
LIGHT_R = 0.028                # half-size of a painted light
LIGHT_PERIOD = ws.STRAIGHT / 3

# A threshold, measured back from the runway's end.
END_LIGHTS = 0.03
BARS = (0.07, 0.32)
DIGIT_PX = 0.045               # one pixel of the font, in world units
DIGITS = {
    "0": ("###", "#.#", "#.#", "#.#", "###"),
    "1": (".#.", "##.", ".#.", ".#.", "###"),
    "2": ("###", "..#", "###", "#..", "###"),
    "3": ("###", "..#", "###", "..#", "###"),
    "4": ("#.#", "#.#", "###", "..#", "..#"),
    "6": ("###", "#..", "###", "#.#", "###"),
    "8": ("###", "#.#", "###", "#.#", "###"),
}
DIGIT_ROWS, DIGIT_COLS = 5, 3
NUMBER = (0.38, 0.38 + DIGIT_ROWS * DIGIT_PX)
THRESHOLD = NUMBER[1] + 0.08
# The number at a threshold is the bearing an aircraft takes off on,
# away from the end through the leg's edge.
BEARING = {"N": "36", "NE": "06", "SE": "12", "S": "18", "SW": "24",
           "NW": "30"}


@dataclass(frozen=True)
class Airway:
    stem: str          # of the .dat, and of the atlases the bake writes
    way: str           # its `name=`
    runway: bool
    grass: bool


WAYS = (
    Airway("old_runway", "old_runway", runway=True, grass=True),
    Airway("modern_runway", "runway_modern", runway=True, grass=False),
    Airway("old_taxiway", "old_taxiway", runway=False, grass=True),
    Airway("taxiway", "air_movement_area", runway=False, grass=False),
)


def _runs(edges) -> list[tuple[tuple[str, ...], str | None]]:
    """The runway's runs through a cell leaving by `edges`:
    each axis with both edges there, or the leg of a dead end,
    with the edge of that leg."""
    if len(edges) == 1:
        return [(edges, edges[0])]
    return [((e, HEX_OPPOSITE_EDGE[e]), None)
            for i, e in enumerate(edges) if HEX_OPPOSITE_EDGE[e] in edges[i:]]


def _strip_dots(sx, sy):
    """pak128's grass-strip raster: every other pixel of every other
    row, the rows staggered, fixed to the screen so tiles join."""
    sx = sx.astype(np.int64)
    sy = sy.astype(np.int64)
    return (sx % 2 == 0) & ((sx // 2 + sy) % 2 == 0)


def _edge_lights(f: ws.Field):
    """Lights on the edge line, `LIGHT_PERIOD` apart along the way."""
    return (np.abs(f.d - EDGE_LINE) < LIGHT_R) & \
        ws.dashes(f.s, f.length, period=LIGHT_PERIOD,
                  duty=2 * LIGHT_R / LIGHT_PERIOD)


def _tyre_wear(v):
    """How much the tyres darken the concrete at lateral offset `v`:
    two bands under the main wheels, in streaks along the runway."""
    band = np.clip(1 - ((np.abs(v) - 0.17) / 0.12) ** 2, 0, 1)
    lane = np.floor(v / 0.012).astype(np.int64)
    streak = hash_noise01(lane.astype(np.uint32), np.uint32(7))
    return 0.4 * band * (0.3 + 0.7 * streak)


def _number(text: str, s, v):
    """Mask of `text` in the font `DIGITS`, its top row at `s = 0`,
    rows down along +`s` and columns along +`v`, centred on `v = 0`."""
    width = (len(text) * (DIGIT_COLS + 1) - 1) * DIGIT_PX
    col = np.floor((v + width / 2) / DIGIT_PX).astype(np.int64)
    row = np.floor(s / DIGIT_PX).astype(np.int64)
    out = np.zeros(s.shape, bool)
    for i, ch in enumerate(text):
        glyph = np.array([[c == "#" for c in line] for line in DIGITS[ch]])
        c = col - i * (DIGIT_COLS + 1)
        inside = (row >= 0) & (row < DIGIT_ROWS) & (c >= 0) & (c < DIGIT_COLS)
        out[inside] = glyph[row[inside], c[inside]]
    return out


class AirwaySurface(wt.CrossSection):

    def __init__(self, airway: Airway):
        self.airway = airway

    def paint_edges(self, model, edges) -> None:
        runs = _runs(edges) if self.airway.runway else []

        def field(e, wx, wy):
            return ws.centreline_field(e, wx, wy, band_w=HALF_W, bevel=BEVEL)

        def shader(wx, wy, sx, sy):
            return self.paint(field(edges, wx, wy),
                              [(field(e, wx, wy), end) for e, end in runs],
                              sx, sy, marked=bool(edges))

        model.add_quad(ws.hex_cover_quad(0.01), (0, 0, 0), shader=shader)

    def paint(self, f, runs, sx, sy, *, marked):
        """Colour and draw mask of the cell of field `f` with `runs`;
        a cell with no edge has no centreline to mark."""
        noise = [ws.pixel_noise(sx, sy, k) for k in (1, 2)]
        on = f.d < HALF_W
        rgb = np.empty(f.d.shape + (3,))
        if self.airway.grass:
            rgb[:] = STRIP
            keep = on & _strip_dots(sx, sy)
        else:
            rgb[:] = CONCRETE
            rgb *= (1 + 0.08 * (noise[0] - 0.5))[:, None]
            rgb[noise[1] < 0.04] *= 0.88
            rgb[on & (f.d > HALF_W - 0.02)] *= 0.8
            keep = on

        def put(mask, colour):
            mask = mask & on
            rgb[mask] = np.array(colour) * \
                (0.94 + 0.08 * noise[0][mask])[:, None]
            keep[mask] = True

        def darken(mask, by):
            rgb[mask] *= (1 - by[mask])[:, None]

        on_run = [r.d < HALF_W for r, _ in runs]
        runs_over = sum(on_run, np.zeros(on.shape, int))
        if marked:
            self._taxiway(f, runs_over == 0, put)
        for (r, end), mine in zip(runs, on_run):
            self._run(r, end, mine, runs_over - mine > 0, put, darken)
        return rgb / ws.FLAT_SHADE, keep

    def _taxiway(self, f, where, put):
        if self.airway.grass:
            put(where & _edge_lights(f), YELLOW)
            return
        put(where & (np.abs(f.d - EDGE_LINE) < LINE_W), YELLOW)
        line = where & (np.abs(f.v) < LINE_W)
        put(line, YELLOW)
        put(line & ws.dashes(f.s, f.length, period=LIGHT_PERIOD / 2,
                             duty=0.15), GREEN)

    def _run(self, f, end, where, crossed, put, darken):
        """The run of field `f` over the pixels `where`, its edges broken
        where another run `crossed` it; `end` is a threshold's edge."""
        if self.airway.grass:
            put(where & ~crossed & _edge_lights(f), RED)
            return
        put(where & ~crossed & (np.abs(f.d - EDGE_LINE) < LINE_W), WHITE)
        if end is not None:
            where = where & self._threshold(f, end, put)
        darken(where, _tyre_wear(f.v))
        put(where & (np.abs(f.v) < LINE_W * 1.3) &
            ws.dashes(f.s, f.length, period=ws.STRAIGHT / 2), WHITE)

    def _threshold(self, f, edge, put):
        """Lights across the end, bars and the number; returns the mask
        of the run before them.  A dead end's leg runs from its edge
        (`s = 0`) to `HALF_W` past the centre; `u` measures back from
        there, the way a pilot reads it."""
        u = ws.APOTHEM + HALF_W - f.s
        across = np.abs(f.v)
        put((u < END_LIGHTS) & (across < HALF_W - 0.03) &
            (np.abs((f.v / 0.09) % 1 - 0.5) < 0.25), GREEN)
        put((u > BARS[0]) & (u < BARS[1]) & (across > 0.05) &
            (across < EDGE_LINE - 0.05) &
            (np.abs((across - 0.05) / 0.07 % 1 - 0.5) > 0.2), WHITE)
        # Read facing away from the end: the top row is furthest out,
        # and the pilot's right is +v (see `way_surface._leg`).
        put(_number(BEARING[edge], NUMBER[1] - u, f.v), WHITE)
        return u > THRESHOLD


def bake_pakset() -> None:
    for a in WAYS:
        bake_way_atlases(AirwaySurface(a), out_dir=AIRWAYS_DIR, name=a.stem,
                         lone=True, slopes=False)
        replace_dat_images(AIRWAYS_DIR / f"{a.stem}.dat",
                           {a.way: dat_image_lines(a.stem, lone=True,
                                                   slopes=False)})


if __name__ == "__main__":
    bake_pakset()
