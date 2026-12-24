"""The four airport ways for the hex grid, painted like the roads
(`tools/threed/way_surface.py`).
The modern ways are concrete; the 1918 ones are a grass strip,
pak128's dot raster that lets the ground show through,
marked out by what stands along its edges.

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

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tools.threed import way_surface as ws
from tools.threed import way_topology as wt
from tools.threed.building_kit import rewrite_images
from tools.threed.hex_synth import hash_noise01
from tools.threed.render import LIT
from tools.threed.snow import Swept
from tools.threed.solids import Frame, add_block
from tools.threed.way import HEX_OPPOSITE_EDGE, edge_midpoint
from tools.threed.way_bake import bake_way_atlases, dat_image_lines

# Markers keep pak128's colours on their dark side too.
# No snow lies on what the pilot looks for.
PAINTED, SHINING = Swept(glow=0.85), Swept(glow=1.0)

AIRWAYS_DIR = Path(__file__).resolve().parent.parent

# The concrete and the strip's dots are medians of pak128's cells.
CONCRETE = (123, 117, 111)
SHOULDER = (96, 90, 78)
STRIP = (114, 92, 54)
YELLOW = (194, 174, 4)
PAINT = (224, 224, 224)
# Lights, in the colours the engine keeps lit at night.
GREEN = (1, 221, 1)
RED = (255, 33, 29)
BLUE = (1, 1, 255)
AMBER = (255, 255, 83)

HALF_W = 0.5
LINE_W = 0.012                 # half-width of a painted line
SHOULDER_W = 0.04              # dark rim of the concrete
EDGE_LINE = HALF_W - SHOULDER_W - 0.015
RUBBER_W = 0.19                # half the band the tyres blacken

# What stands along the edges, and how far apart: pak128's marker
# boards of a strip, its posts beside a grass taxiway and its blue
# lamps beside a paved one.
MARKER_LINE = HALF_W - 0.03
MARKER_STEP = ws.STRAIGHT / 5
BOARD = ((230, 230, 230), (230, 0, 0), (230, 230, 230))
POST = ((222, 200, 17), (51, 51, 51)) * 2 + ((222, 200, 17),)

# A threshold, measured back from the runway's end.
END_LIGHTS = 0.015
BAR = (0.03, 0.08)
KEYS = (0.12, 0.42)
DIGIT_PX = 0.06                # one pixel of the font, in world units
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
NUMBER = (0.49, 0.49 + DIGIT_ROWS * DIGIT_PX)
THRESHOLD = NUMBER[1] + 0.06
BLOCKS = (0.9, 1.1)            # the aiming point
BLOCK_ACROSS = (0.2, 0.36)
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


def _tyre_wear(v):
    """How much the tyres darken the concrete at lateral offset `v`:
    one black band, thinning out at its edges in streaks along the
    runway."""
    lane = np.floor(v / 0.012).astype(np.int64)
    streak = hash_noise01(lane.astype(np.uint32), np.uint32(7))
    return 0.58 * (np.abs(v) < RUBBER_W - 0.05 * streak) * \
        (0.85 + 0.15 * streak)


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


def _markers(edges):
    """Where something stands along the edges of the way through `edges`:
    ground frames whose first axis runs along the edge."""
    a, b, out = ws.band_outline(edges, MARKER_LINE)
    fa, fb = (ws.centreline_field(edges, *pts.T) for pts in (a, b))
    for i in range(len(a)):
        # Counted along the way, or across it where it ends.
        mx, my = edge_midpoint(edges[0])
        ends = len(edges) == 1 and \
            -(out[i, 0] * mx + out[i, 1] * my) > 0.5 * math.hypot(mx, my)
        ta, tb = (fa.v[i], fb.v[i]) if ends else (fa.s[i], fb.s[i])
        lo, hi = sorted((ta, tb))
        k = math.floor(hi / MARKER_STEP - 0.5)
        at = (k + 0.5) * MARKER_STEP
        if lo < at <= hi:
            x, y = a[i] + (b[i] - a[i]) * (at - ta) / (tb - ta)
            yield Frame(tuple(b[i] - a[i]), origin=(x, y))


def _board(m, fr) -> None:
    """A marker board: a ridge striped along, a lamp on top."""
    w = 0.028
    for i, colour in enumerate(BOARD):
        s0, s1 = (i - 1.5) * w, (i - 0.5) * w
        for side in (-1, 1):
            q = [fr.world(s0, side * 0.03, 0.0), fr.world(s1, side * 0.03, 0.0),
                 fr.world(s1, 0.0, 0.05), fr.world(s0, 0.0, 0.05)]
            m.add_quad(q if side < 0 else q[::-1], colour, material=PAINTED)
    add_block(m, fr, -0.007, 0.007, -0.007, 0.007, 0.05, 0.066, AMBER,
              material=SHINING)


def _post(m, fr) -> None:
    for i, colour in enumerate(POST):
        add_block(m, fr, -0.012, 0.012, -0.012, 0.012, i * 0.018,
                  (i + 1) * 0.018, colour, material=PAINTED)


def _lamp(m, fr) -> None:
    add_block(m, fr, -0.007, 0.007, -0.007, 0.007, 0.0, 0.055, BLUE,
              material=SHINING)


class AirwaySurface(wt.CrossSection):

    def __init__(self, airway: Airway):
        self.airway = airway

    def paint_edges(self, model, edges) -> None:
        a = self.airway
        runs = _runs(edges) if a.runway else []

        def field(e, wx, wy):
            return ws.centreline_field(e, wx, wy)

        def shader(wx, wy, sx, sy):
            return self.paint(field(edges, wx, wy),
                              [(field(e, wx, wy), end) for e, end in runs],
                              sx, sy, legs=len(edges))

        model.add_quad(ws.hex_cover_quad(0.01), (0, 0, 0), shader=shader)
        if not edges:
            return
        if a.grass or not runs:
            marker = _lamp if not a.grass else _board if a.runway else _post
            for fr in _markers(edges):
                marker(model, fr)
        elif len(edges) == 1:
            _end_lights(model, edges[0])

    def paint(self, f, runs, sx, sy, *, legs):
        """Colour and draw mask of the cell of field `f` with `runs`,
        which the way leaves through `legs` edges."""
        noise = [ws.pixel_noise(sx, sy, k) for k in (1, 2)]
        on = f.d < HALF_W
        rgb = np.empty(f.d.shape + (3,))
        if self.airway.grass:
            rgb[:] = STRIP
            return rgb / ws.FLAT_SHADE, on & _strip_dots(sx, sy)
        rgb[:] = CONCRETE
        rgb[f.d > HALF_W - SHOULDER_W] = SHOULDER
        rgb *= (1 + 0.08 * (noise[0] - 0.5))[:, None]
        rgb[noise[1] < 0.04] *= 0.92

        def put(mask, colour):
            rgb[mask & on] = colour

        def darken(mask, by):
            rgb[mask] *= (1 - by[mask])[:, None]

        on_run = [r.d < HALF_W for r, _ in runs]
        runs_over = sum(on_run, np.zeros(on.shape, int))
        if legs:
            # The line of a dead end stops at the cell's centre.
            self._taxiway(f, runs_over == 0,
                          (legs > 1) | (f.s < ws.APOTHEM), put)
        for (r, end), mine in zip(runs, on_run):
            self._run(r, end, mine, runs_over - mine > 0, put, darken)
        return rgb / ws.FLAT_SHADE, on

    def _taxiway(self, f, where, lined, put):
        put(where & (np.abs(f.d - EDGE_LINE) < LINE_W), YELLOW)
        line = where & lined & (np.abs(f.v) < LINE_W)
        put(line, YELLOW)
        put(line & ws.dashes(f.s, f.length, period=ws.STRAIGHT / 12,
                             duty=0.4), GREEN)

    def _run(self, f, end, where, crossed, put, darken):
        """The run of field `f` over the pixels `where`, its edges broken
        where another run `crossed` it; `end` is a threshold's edge."""
        put(where & ~crossed & (np.abs(f.d - EDGE_LINE) < LINE_W), PAINT)
        if end is not None:
            where = where & self._threshold(f, end, put)
        darken(where, _tyre_wear(f.v))
        put(where & (np.abs(f.v) < LINE_W) &
            ws.dashes(f.s, f.length, period=ws.STRAIGHT / 3, duty=0.6), PAINT)

    def _threshold(self, f, edge, put):
        """The bar across the end, the piano keys, the number and the
        blocks of the aiming point; returns the mask of the run before
        the number.  A dead end's leg runs from its edge (`s = 0`) to
        `HALF_W` past the centre; `u` measures back from there, the way a
        pilot reads it."""
        u = ws.APOTHEM + HALF_W - f.s
        across = np.abs(f.v)
        put((u > BAR[0]) & (u < BAR[1]) & (across < EDGE_LINE), PAINT)
        put((u > KEYS[0]) & (u < KEYS[1]) & (across > 0.05) &
            (across < 0.41) & ((across - 0.05) / 0.09 % 1 < 0.55), PAINT)
        put((u > BLOCKS[0]) & (u < BLOCKS[1]) & (across > BLOCK_ACROSS[0]) &
            (across < BLOCK_ACROSS[1]), PAINT)
        # Read facing away from the end: the top row is furthest out,
        # and the pilot's right is +v (see `way_surface._legs`).
        put(_number(BEARING[edge], NUMBER[1] - u, f.v), PAINT)
        return u > THRESHOLD


def _end_lights(m, edge) -> None:
    """The row of lamps across a runway's end, green for who lands over
    it and red where pak128 shows the far side of them."""
    mx, my = edge_midpoint(edge)
    fr = Frame((-mx, -my))
    colour = GREEN if edge in ("N", "NE", "SE") else RED
    s, r, n = HALF_W - END_LIGHTS, 0.013, 7
    for i in range(n):
        p = (2 * i / (n - 1) - 1) * EDGE_LINE
        m.add_quad([fr.world(s + a * r, p + b * r, 0.014)
                    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
                   colour, material=LIT)


def bake_pakset() -> None:
    for a in WAYS:
        # The concrete is cleared in winter; pak128 has no snow on it.
        kw = dict(lone=True, slopes=False, winter=a.grass)
        bake_way_atlases(AirwaySurface(a), out_dir=AIRWAYS_DIR, name=a.stem,
                         **kw)
        rewrite_images(AIRWAYS_DIR / f"{a.stem}.dat",
                       {a.way: dat_image_lines(a.stem, **kw)})


if __name__ == "__main__":
    bake_pakset()
