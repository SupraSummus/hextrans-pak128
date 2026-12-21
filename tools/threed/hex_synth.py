"""Shared utilities for the parametric hex synth pipeline.

Mirror of the engine's slope geometry (`display/hex_proj.h`) and plane
partition (`ground/ground_surface.h`), and the polygon fill convention
of its former `synth_overlay` rasteriser.  Keeping a single Python copy
here means the per-asset bakers (lightmap, borders, marker, alpha,
back_wall) all share one definition of "what is a hex slope" and one
implementation of the integer math the engine bakes into its PIXVAL
buffers.

Asset-specific renderers (per-region shading for the lightmap,
6-edge outline for borders, …) live next to the asset they bake; this
module only carries what's universal across them.

An earlier crash-fast probe validated bit-for-bit that the lightmap
renderer reproduces the engine's flat-tile output across all 8
climates, so the constants here (`HexGeom`, fill convention)
are known reproducible.  Border / marker / alpha bakers reuse the same
geometry without re-validating each time.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np


# ---- Engine constants (from `src/simutrans/descriptor/synth_geometry.h`) ----

# pak128 raster width.  `u = W/4` is the natural lattice unit and
# drops into the pakset's 128x128 cell layout.  Override via --w when
# producing pak64 (W=64) or other sizes.
DEFAULT_W = 128

# Per-step logical height.  Matches `tile_height` in
# `pak128.prototype/config/simuconf.tab` (8 since the 2013 "Pak128 Half
# Height Conversion") and the engine's `env_t::pak_tile_height_step`.
# Combined with the unhalved `hex_height_raster_scale_y` this gives a
# 16-pixel screen lift per step at `W = 128`, the legacy pre-hex pak128
# z scale.
HEIGHT_STEP = 8


def tile_raster_scale_y(v: int, rh: int) -> int:
    # `simconst.h`: `tile_raster_scale_y(v, rh)   (((v)*(rh)) >> 6)`
    return (v * rh) >> 6


def hex_height_raster_scale_y(height_steps: int, w: int) -> int:
    # `display/hex_proj.h`: matches the legacy square
    # `tile_raster_scale_y` so base-elevation, per-corner relief and
    # object z-offsets share one projection.  An earlier revision
    # halved this for the synthetic ground bbox; that motivation
    # lapsed once pakset-owned `HexLightTexture` replaced synth ground.
    return tile_raster_scale_y(height_steps, w)


# ---- Hex corner indices (matching `hex_corner_t::type` in dataobj/ribi.h) --

E, SE, SW, W_C, NW, NE = 0, 1, 2, 3, 4, 5
CORNER_COUNT = 6


# ---- Hex way axes (matching `hex_way_axis_t::type` in display/hex_proj.h) --

NS, NE_SW, NW_SE = 0, 1, 2


# Depth-clip plane normals (Front-side, in world coords).
#
# Per the engine spec in `display/hex_proj.h` ("Depth-clip plane spec"):
# multi-layer way assets split at the vertical world plane containing
# the way axis line through the tile centre.  Way / bridge pixels with
# `n·p > 0` go to Front; the rest (deck, axis line) go to Back so
# vehicles draw on top of the deck.  Front = south half of the axis
# line; N-S degenerate, tie-broken to +x to match pak128's NS bridge
# convention.
#
# World coords match `tools/threed/render.py`: +x east, +y north, +z up;
# hex tile centred at origin, corners at radius 0.5.  See
# `front_back_split` below.

_SQRT3 = math.sqrt(3.0)

HEX_DEPTH_CLIP_NORMAL = {
    NS:    ( 1.0,           0.0          ),
    NE_SW: ( 0.5,          -_SQRT3 / 2.0 ),
    NW_SE: (-0.5,          -_SQRT3 / 2.0 ),
}


def front_back_split(world_x, world_y, axis: int):
    """True for the Front layer, False for Back.  Vectorises over numpy.

    Per `display/hex_proj.h`: Front = `n·p > 0`, Back = `≤ 0`.  Caller
    converts to whatever layer label its baker uses (`"back"` /
    `"front"` strings for `Scene.add_box(layer=...)`, an enum, etc.).
    """
    nx, ny = HEX_DEPTH_CLIP_NORMAL[axis]
    return nx * np.asarray(world_x) + ny * np.asarray(world_y) > 0.0


# Raw slope_t per-corner weights.  `slope = sum(ch[i] * CORNER_WEIGHTS[i])`.
CORNER_WEIGHTS = (1, 4, 16, 64, 256, 1024)


def decode_corner_heights(slope: int) -> list[int]:
    return [(slope // CORNER_WEIGHTS[i]) % 4 for i in range(CORNER_COUNT)]


# ---- synth_hex_geometry replication (from synth_geometry.h) ---------------

class HexGeom:
    """The output of `synth_overlay::synth_hex_geometry(u, height_step)`.

    Mirrors the C++ struct field for field — kept verbose rather than
    folded into a function so the call sites read like the engine's.
    """

    def __init__(self, raster_w: int = DEFAULT_W, height_step: int = HEIGHT_STEP):
        u = raster_w // 4
        self.u = u
        self.w = 4 * u
        self.lift = hex_height_raster_scale_y(height_step, self.w)
        self.top_pad = 4 * self.lift
        self.h = 2 * u + self.top_pad
        self.top_y = self.top_pad
        self.mid_y = self.top_pad + u
        self.bot_y = self.top_pad + 2 * u - 1

        # Vertex screen X (independent of slope) and Y baseline (no lift).
        self.vx = [0] * CORNER_COUNT
        self.vy_base = [0] * CORNER_COUNT
        self.vx[E ] = self.w - 1; self.vy_base[E ] = self.mid_y
        self.vx[SE] = 3 * u;      self.vy_base[SE] = self.bot_y
        self.vx[SW] = u;          self.vy_base[SW] = self.bot_y
        self.vx[W_C] = 0;         self.vy_base[W_C] = self.mid_y
        self.vx[NW] = u;          self.vy_base[NW] = self.top_y
        self.vx[NE] = 3 * u;      self.vy_base[NE] = self.top_y

    def lifted_vy(self, slope: int) -> list[int]:
        """All 6 corner screen-y values for `slope`, with corner lift applied.

        Y grows down; corner height lifts UP, so subtract `ch[i]*lift`.
        Single decode of `slope` into corner heights, vs. one decode per
        `vy(slope, corner)` call — the loop callers in
        `synth_overlay.cc::rasterise_outline` and `iter_region_polygons`
        both want the full vector, not one corner at a time.
        """
        ch = decode_corner_heights(slope)
        return [self.vy_base[i] - ch[i] * self.lift for i in range(CORNER_COUNT)]


# Elevation of the hex camera.  `HexGeom` draws the flat tile `w` wide
# and `w / 2` tall: a regular hexagon, √3/2 as deep as it is wide,
# foreshortened by sin(elev) = (1/2) / (√3/2).
HEX_ELEV = math.asin(1.0 / math.sqrt(3.0))


# Canonical corner traversal paths matching `synth_overlay.cc`:
#
#   FULL_PATH  — closed 6-edge hex outline (engine debug-grid).
#   BACK_PATH  — open polyline of the 3 north-side edges
#                (E → NE → NW → W).  Pakset border + marker back-half.
#   FRONT_PATH — open polyline of the 3 south-side edges
#                (E → SE → SW → W).  Marker front-half.
#
# Each shared edge is owned by exactly one tile under the BACK_PATH
# convention (this tile's NW edge = the NW neighbour's SE edge in
# their FRONT, etc.), so painting BACK_PATH per tile across the world
# covers every grid line once.  Square pak128 `borders.png` uses the
# same single-side convention, just rotated for the square topology.
HEX_FULL_PATH  = (E, SE, SW, W_C, NW, NE)
HEX_BACK_PATH  = (E, NE, NW, W_C)
HEX_FRONT_PATH = (E, SE, SW, W_C)


# ---- Cliff cells ----------------------------------------------------------
#
# A cliff cell is a quad rendered at one of the tile's six hex edges:
# lower edge at the unlifted vertex y in screen space, upper edge
# lifted by `h1 * geom.lift` at vertex `a` and `h2 * geom.lift` at
# vertex `b` (y grows down, lift subtracts).  Consumed by the
# inter-tile back-wall baker (walls 0..2 — the three camera-far hex
# edges that face the camera as a cliff).
#
# `(h1, h2)` packs into `index = h1 + 3*h2` for `h1, h2 in {0, 1, 2}`
# (indices 1..8 = single-step cliffs), with indices 9..10 reserved as
# placeholder half-cliffs for the legacy double-height notch (one
# corner at 0, one at 1; see hextrans `TODO.md` for the missing notch
# shape).  Index 0 = "no cliff" and is not emitted.
#
# Six entries kept (one per hex edge) even though only 0..2 have a
# consumer today, so the (wall ↔ edge) mapping stays topologically
# complete for any future camera-near cliff baker.
CLIFF_WALL_ENDPOINTS = (
    (W_C, NW),  # wall 0: NW edge
    (NW,  NE),  # wall 1: N  edge
    (NE,  E ),  # wall 2: NE edge
    (E,   SE),  # wall 3: SE edge
    (SE,  SW),  # wall 4: S  edge
    (SW,  W_C), # wall 5: SW edge
)
CLIFF_IMAGE_COUNT = 11  # per-wall image slots; index 0 = "no cliff"

# Walls 0..2 are the engine's back-wall slots (`grund_t::BACK_WALL_COUNT`,
# `back_wall_geometry` in `ground/grund.cc`): the screen-up edges shared
# with the NW, N and NE neighbours.  Cliff faces and fences are both
# keyed per back wall.
BACK_WALL_COUNT = 3
BACK_WALL_EDGE_NAMES = ("NW", "N", "NE")


def decode_cliff_index(index: int) -> tuple[int, int]:
    """`(h1, h2)` for a cliff cell's two endpoint lifts.

    Indices 1..8 are the standard `index = h1 + 3*h2` encoding;
    indices 9 and 10 are placeholder half-cliffs for the legacy
    double-height notch.
    """
    if index == 10:
        return 1, 0
    if index == 9:
        return 0, 1
    return index % 3, index // 3


def render_cliff_cell(wall: int, h1: int, h2: int, color,
                      geom: HexGeom | None = None) -> "np.ndarray":
    """Render one cliff-face cell into a HxWx4 RGBA buffer.

    `(h1, h2)` are the endpoint lifts in height-steps; `color` is the
    flat fill (RGB or RGBA tuple).  Returns an all-transparent buffer
    for `(0, 0)` — the engine's "no cliff" cell.
    """
    if geom is None:
        geom = HexGeom()

    buf = np.zeros((geom.h, geom.w, 4), dtype=np.uint8)
    if h1 == 0 and h2 == 0:
        return buf

    a, b = CLIFF_WALL_ENDPOINTS[wall]
    ax, ay = geom.vx[a], geom.vy_base[a]
    bx, by = geom.vx[b], geom.vy_base[b]

    xs = [ax, bx, bx,                   ax                  ]
    ys = [ay, by, by - h2 * geom.lift,  ay - h1 * geom.lift ]
    fill_polygon(buf, xs, ys, color)
    seal_horizontal_edges(buf, xs, ys, color)
    return buf


# ---- Way-axis geometry (nasyp / way-cut) ----------------------------------
#
# A way running through a hex tile on one of the three axes occupies a
# chord strip of half-width `WAY_HALF_WIDTH` from one touched edge
# midpoint to the opposite midpoint, at chord height `h_way`.  Outside
# the strip is natural ground at the slope's corner heights.  With
# `WAY_HALF_WIDTH = 0.5` (one edge length wide, matching the touched
# edge), the strip exactly spans corner-to-corner along the touched
# edges — i.e. the central rectangle of the hex.  The two off-axis
# corner triangles of the hex (apex at the off-axis corner, base
# along the chord strip's long edge) carry natural ground at the
# slope's corner heights.  Where the chord plane differs from the
# corner the corner triangle slants — a *cut* if the corner rises
# above the chord, a *nasyp* (embankment) if it sinks below.  Sized
# this way so any way fits inside the strip regardless of its own
# painted width.

WAY_HALF_WIDTH = 0.5

# Tile corner positions in world XY.  Hex circumradius matches
# `tools/threed/way.py::HEX_TILE_RADIUS = 1.0` so corners sit at
# distance 1 from origin and 1 world unit = 1 entry-edge length.
_S3 = math.sqrt(3.0)
HEX_CORNER_XY = [
    ( 1.0,        0.0      ),  # E   (0)
    ( 0.5,       -_S3 / 2.0),  # SE  (1)
    (-0.5,       -_S3 / 2.0),  # SW  (2)
    (-1.0,        0.0      ),  # W_C (3)
    (-0.5,        _S3 / 2.0),  # NW  (4)
    ( 0.5,        _S3 / 2.0),  # NE  (5)
]

# Touched-edge corner indices per axis: `((a0, a1), (b0, b1))` where
# (a0, a1) are the two corners of the first touched edge and (b0, b1)
# the two corners of the opposite touched edge.  Matches the engine's
# `slope_t::is_way` axis triples in `dataobj/ribi.h`.
AXIS_EDGE_CORNERS = {
    NS:    ((NW,  NE), (SE, SW )),
    NE_SW: ((NE,  E ), (SW, W_C)),
    NW_SE: ((W_C, NW), (E,  SE )),
}

# Off-axis corners per axis: `(off_pos, off_neg)`.  `off_pos` sits on
# the axis's +perp side (perpendicular obtained by 90° CCW rotation of
# the axis direction edge1_mp → edge2_mp); `off_neg` on the -perp
# side.  Hand-verified per axis.
AXIS_OFF_AXIS_CORNERS = {
    NS:    (E,  W_C),
    NE_SW: (SE, NW ),
    NW_SE: (NE, SW ),
}


def axis_corners(slope: int, axis: int):
    """Return `(a0, a1, b0, b1)` corner heights for `axis` on `slope`."""
    ch = decode_corner_heights(slope)
    (a0_i, a1_i), (b0_i, b1_i) = AXIS_EDGE_CORNERS[axis]
    return ch[a0_i], ch[a1_i], ch[b0_i], ch[b1_i]


def axis_h_way(slope: int, axis: int):
    """Return `(h_edge1, h_edge2)` for the way's chord on `axis`, or
    `None` if the axis is not way-buildable on `slope`.

    Both touched edges must be internally level (`a0 == a1` and
    `b0 == b1`).  This is the "terrain-way height must match at the
    tile edge" rule from `dataobj/ribi.h::slope_level_edge_h`: a way
    crossing an edge midpoint must have its chord height match
    `(a0 + a1) / 2`, which under single-step slopes is integer only
    when `a0 == a1`.  Mixed-corner edges where one corner equals the
    chord height but the other doesn't are admitted by the engine's
    `chord_h_axis` for the placement check ("the way rests on the
    level corner") but produce a way/terrain step at the edge
    midpoint that the way_ground baker can't represent honestly —
    and the user-facing rendering of those configurations doesn't
    read right anyway.

    Within the level-edge constraint:
      * Flat chord when `a0 == b0`, both edges at the same H.
      * Narrow ramp when `|a0 - b0| == 1`.
      * Planar double-edge ramp when `|a0 - b0| == 2` (`*_double`
        slopes only).
    """
    a0, a1, b0, b1 = axis_corners(slope, axis)
    if a0 != a1 or b0 != b1:
        return None
    if abs(a0 - b0) <= 2:
        return a0, b0
    return None


def axis_edge_midpoints(axis: int):
    """`(mp1, mp2)` for the touched-edge midpoints (world XY)."""
    (a0_i, a1_i), (b0_i, b1_i) = AXIS_EDGE_CORNERS[axis]
    mp1 = ((HEX_CORNER_XY[a0_i][0] + HEX_CORNER_XY[a1_i][0]) / 2.0,
           (HEX_CORNER_XY[a0_i][1] + HEX_CORNER_XY[a1_i][1]) / 2.0)
    mp2 = ((HEX_CORNER_XY[b0_i][0] + HEX_CORNER_XY[b1_i][0]) / 2.0,
           (HEX_CORNER_XY[b0_i][1] + HEX_CORNER_XY[b1_i][1]) / 2.0)
    return mp1, mp2


def axis_unit_vector(axis: int):
    mp1, mp2 = axis_edge_midpoints(axis)
    dx, dy = mp2[0] - mp1[0], mp2[1] - mp1[1]
    n = math.sqrt(dx * dx + dy * dy)
    return (dx / n, dy / n)


def axis_perp_vector(axis: int):
    """Unit perpendicular (90° CCW from the axis direction)."""
    ux, uy = axis_unit_vector(axis)
    return (-uy, ux)


# ---- Slope validity -------------------------------------------------------

def slope_is_valid(slope: int) -> bool:
    """Whether a raw slope_t encoding is a normalised pakset slope.

    Two constraints:

    * **Per-edge delta ≤ 1.** The constraint `synth_overlay::init`
      enforces — slopes with a steeper jump can't appear on real
      terrain.

    * **min(corner_heights) == 0.** Base elevation lives in the tile's
      `hgt` field, not in the slope encoding, so e.g. (1,1,1,0,0,0)
      and (2,2,2,1,1,1) describe the same shape at different absolute
      heights.  The pakset only emits one cell per shape; the engine's
      hex-aware ground lookup is responsible for normalising
      `slope_t` → `slope_t - min(ch)` before indexing the atlas.

    Yields 141 distinct shapes out of 4096 raw slope_t values.
    """
    ch = decode_corner_heights(slope)
    if min(ch) != 0:
        return False
    for i in range(CORNER_COUNT):
        j = (i + 1) % CORNER_COUNT
        if ch[i] > ch[j] + 1 or ch[j] > ch[i] + 1:
            return False
    return True


def iter_valid_slopes():
    for slope in range(4096):
        if slope_is_valid(slope):
            yield slope


def slope_is_way(slope: int) -> bool:
    """Whether a way (road, rail, …) can be laid across this hex slope.

    Mirrors `slope_t::is_way` in `dataobj/ribi.h`: a way running through
    the tile enters at one edge midpoint and exits at the opposite
    edge midpoint, so for at least one of the three hex axes the
    crossed corners must admit either a uniform ramp (both edges
    internally level, |delta| ≤ 1) or a flat chord at some height H
    (each edge has a corner at H; double-corner slopes excluded).

    Used by way-keyed bakers (sidewalk, …) to skip slopes the engine
    will never request a sprite for.
    """
    ch = decode_corner_heights(slope)
    return (_is_way_axis(ch, ch[NW], ch[NE], ch[SE], ch[SW]) or
            _is_way_axis(ch, ch[NE], ch[E],  ch[SW], ch[W_C]) or
            _is_way_axis(ch, ch[W_C], ch[NW], ch[E], ch[SE]))


def _is_way_axis(ch: list[int], a0: int, a1: int, b0: int, b1: int) -> bool:
    if a0 == a1 and b0 == b1 and abs(a0 - b0) <= 1:
        return True  # ramp
    if any(c >= 2 for c in ch):
        return False  # double-corner: only the ramp case admits a way
    a_lo, a_hi = min(a0, a1), max(a0, a1)
    b_lo, b_hi = min(b0, b1), max(b0, b1)
    return max(a_lo, b_lo) <= min(a_hi, b_hi)


# ---- Ground shading ------------------------------------------------------
#
# The ground is shaded to show its relief, as a hill-shaded map is.
# A height step rises only a third of a tile radius,
# and under the buildings' sun (`render.HEX_SUN_DIR`)
# most slopes would stay within one lightmap grey of flat ground.
# So the sun comes from the same side but lower,
# the relief is drawn steeper than it stands,
# and a slope is darker by its steepness,
# so one at right angles to the sun still shows.
# Along a slope the ground is lighter at its top than at its foot,
# so a slope shows its direction whichever way it faces the sun.

# Towards the sun: south-west, 45 deg up; +x east, +y north.
GROUND_SUN = (-0.5, -0.5, math.sqrt(0.5))
GROUND_AMBIENT = 0.2
# One height step in tile radii: the engine's lift over the tile's
# screen half-width, seen from the camera's elevation.
HEIGHT_STEP_RADII = (hex_height_raster_scale_y(HEIGHT_STEP, DEFAULT_W)
                     / (DEFAULT_W / 2 * math.cos(HEX_ELEV)))
RELIEF = 1.6
# Share of the light a vertical face loses, chosen so that the slope
# closest to flat ground in brightness is as far from it as can be.
SLOPE_DARKENING = 0.65
# Brightness gained per height step up a face.  The bake is per tile,
# so along a chain of ramp tiles the shade starts again on each one:
# stronger than this, the chain reads as terraces.
SLOPE_GRADIENT = 0.15


def face_normal(face) -> tuple[float, float, float]:
    """Unit upward normal of the planar face `face`, a list of
    `(x, y, h)`: world plan coordinates (`HEX_CORNER_XY`'s frame) and
    the height in steps.  Its first three points span it: in plan they
    are hex corners or points on distinct hex edges, never in a line."""
    (x0, y0, h0), (x1, y1, h1), (x2, y2, h2) = face[:3]
    k = HEIGHT_STEP_RADII * RELIEF
    ax, ay, az = x1 - x0, y1 - y0, (h1 - h0) * k
    bx, by, bz = x2 - x0, y2 - y0, (h2 - h0) * k
    n = (ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)
    norm = math.copysign(math.hypot(*n), n[2])
    return (n[0] / norm, n[1] / norm, n[2] / norm)


def face_brightness(face) -> float:
    """Brightness of the planar face `face` (see `face_normal`): 1.0 on
    flat ground, the factor the lightmap grey carries
    (`lightmap.brightness_to_grey`)."""
    n = face_normal(face)
    sun = max(0.0, math.sumprod(n, GROUND_SUN))
    lit = ((GROUND_AMBIENT + (1.0 - GROUND_AMBIENT) * sun)
           / (GROUND_AMBIENT + (1.0 - GROUND_AMBIENT) * GROUND_SUN[2]))
    return lit * (1.0 - SLOPE_DARKENING * (1.0 - n[2]))


def face_shading(face, h) -> np.ndarray:
    """Brightness of the planar face `face` (see `face_normal`) at
    points of it at heights `h`, in steps: `face_brightness` at its
    mid height, `SLOPE_GRADIENT` more per step up."""
    hs = [p[2] for p in face]
    mid = 0.5 * (max(hs) + min(hs))
    return face_brightness(face) * (1.0 + SLOPE_GRADIENT * (np.asarray(h) - mid))


def plane_height(points, x, y) -> np.ndarray:
    """Height at `(x, y)` of the plane through `points`, `(x, y, h)`
    in a frame in which it is affine; its first three points span it,
    as `face_normal`'s do."""
    (x0, y0, h0), (x1, y1, h1), (x2, y2, h2) = points[:3]
    ax, ay, ah = x1 - x0, y1 - y0, h1 - h0
    bx, by, bh = x2 - x0, y2 - y0, h2 - h0
    nx, ny, nh = ay * bh - ah * by, ah * bx - ax * bh, ax * by - ay * bx
    return h0 - (nx * (np.asarray(x) - x0) + ny * (np.asarray(y) - y0)) / nh


# ---- Plane partitioning (engine mirror: ground/ground_surface.h) ----------
#
# The hex tile is cut along chords between its corners into coplanar
# polygonal regions.  Of the cuts that every turn and mirror keeping the
# corner heights keeps, the ground takes the one with the **fewest**
# regions, then the most level area, then the lowest level area.  So the
# ground of a turned or mirrored slope is the turned or mirrored ground;
# the two slopes with alternating corners pay a fourth plane for it.
# The engine stands trees on this ground (`ground_surface.h`), so the two
# change together.  Each region then gets one face normal in renderers
# that care about per-region shading.

# 9 candidate chords between non-adjacent hex corners.
HEX_ALL_CHORDS = [
    (0, 2), (0, 3), (0, 4),
    (1, 3), (1, 4), (1, 5),
    (2, 4), (2, 5), (3, 5),
]

# Top-down projected (x, y) for each corner — used by the coplanarity
# determinant and the level-area tiebreaks; an affine image of the
# engine's `ground_surface::corner_x`, `corner_y`, which picks the same.
HEX_CORNER_PROJECTED_X = [ 1,  0, -1, -1,  0,  1]
HEX_CORNER_PROJECTED_Y = [ 0,  1,  1,  0, -1, -1]


def _chords_cross(c1, c2) -> bool:
    a, b = sorted(c1)
    c, d = sorted(c2)
    return (a < c < b < d) or (c < a < d < b)


def _compute_regions_from_chord_mask(mask: int):
    regions: list[list[int]] = [[0, 1, 2, 3, 4, 5]]
    for ci in range(9):
        if not (mask & (1 << ci)):
            continue
        a, b = HEX_ALL_CHORDS[ci]
        split_idx = -1
        for ri, reg in enumerate(regions):
            if a in reg and b in reg:
                split_idx = ri
                break
        if split_idx < 0 or len(regions) >= 4:
            return None
        reg = regions[split_idx]
        ai = reg.index(a)
        bi = reg.index(b)
        s = min(ai, bi)
        e = max(ai, bi)
        r1 = reg[s:e + 1]
        r2 = reg[e:] + reg[:s + 1]
        if len(r1) > CORNER_COUNT or len(r2) > CORNER_COUNT:
            return None
        regions[split_idx] = r1
        regions.append(r2)
    return regions


def _region_coplanar(region: list[int], ch: list[int]) -> bool:
    n = len(region)
    if n <= 3:
        return True
    for a in range(n):
        for b in range(a + 1, n):
            for c in range(b + 1, n):
                for d in range(c + 1, n):
                    ia, ib, ic, id_ = region[a], region[b], region[c], region[d]
                    v1x = HEX_CORNER_PROJECTED_X[ib] - HEX_CORNER_PROJECTED_X[ia]
                    v1y = HEX_CORNER_PROJECTED_Y[ib] - HEX_CORNER_PROJECTED_Y[ia]
                    v1z = ch[ib] - ch[ia]
                    v2x = HEX_CORNER_PROJECTED_X[ic] - HEX_CORNER_PROJECTED_X[ia]
                    v2y = HEX_CORNER_PROJECTED_Y[ic] - HEX_CORNER_PROJECTED_Y[ia]
                    v2z = ch[ic] - ch[ia]
                    v3x = HEX_CORNER_PROJECTED_X[id_] - HEX_CORNER_PROJECTED_X[ia]
                    v3y = HEX_CORNER_PROJECTED_Y[id_] - HEX_CORNER_PROJECTED_Y[ia]
                    v3z = ch[id_] - ch[ia]
                    det = (v1x * (v2y * v3z - v2z * v3y)
                           - v1y * (v2x * v3z - v2z * v3x)
                           + v1z * (v2x * v3y - v2y * v3x))
                    if det != 0:
                        return False
    return True


def _region_flat_horizontal(region: list[int], ch: list[int]) -> bool:
    return all(ch[v] == ch[region[0]] for v in region)


def _region_projected_area2(region: list[int]) -> int:
    a2 = 0
    n = len(region)
    for i in range(n):
        j = (i + 1) % n
        a2 += (HEX_CORNER_PROJECTED_X[region[i]] * HEX_CORNER_PROJECTED_Y[region[j]]
               - HEX_CORNER_PROJECTED_X[region[j]] * HEX_CORNER_PROJECTED_Y[region[i]])
    return abs(a2)


def _keeps_symmetries(chords_set, ch: list[int]) -> bool:
    """Whether every turn and mirror of the hexagon that keeps the corner
    heights `ch` keeps the cut along `chords_set`."""
    cut = {frozenset(c) for c in chords_set}
    for k in range(CORNER_COUNT):
        for mirror in (False, True):
            to = [((k - i) if mirror else (k + i)) % CORNER_COUNT
                  for i in range(CORNER_COUNT)]
            if all(ch[to[i]] == ch[i] for i in range(CORNER_COUNT)):
                if {frozenset((to[a], to[b])) for a, b in chords_set} != cut:
                    return False
    return True


def find_min_partition(slope: int) -> list[list[int]]:
    """Return the regions of the ground of `slope`, as the engine's
    `ground_surface::ground_cut` picks them (see the section comment).

    Falls back to a single-region cover only if no valid partition is
    found (which shouldn't happen for any valid slope, but keeps the
    renderer well-defined if a future encoding produces one).
    """
    ch = decode_corner_heights(slope)
    best: list[list[int]] | None = None
    best_key = None

    for mask in range(1 << 9):
        chords_set = [HEX_ALL_CHORDS[i] for i in range(9) if mask & (1 << i)]
        ok = True
        for i in range(len(chords_set)):
            for j in range(i + 1, len(chords_set)):
                if _chords_cross(chords_set[i], chords_set[j]):
                    ok = False
                    break
            if not ok:
                break
        if not ok or not _keeps_symmetries(chords_set, ch):
            continue

        cand = _compute_regions_from_chord_mask(mask)
        if cand is None:
            continue
        if not all(_region_coplanar(r, ch) for r in cand):
            continue

        level = [r for r in cand if _region_flat_horizontal(r, ch)]
        key = (len(cand),
               -sum(_region_projected_area2(r) for r in level),
               sum(_region_projected_area2(r) * ch[r[0]] for r in level))
        if best_key is None or key < best_key:
            best = cand
            best_key = key
            if len(cand) == 1:
                break

    return best if best is not None else [[0, 1, 2, 3, 4, 5]]


def trivial_partition() -> list[list[int]]:
    """Single-region cover used as a no-op partition (e.g. for callers
    that don't care about per-region shading).  `find_min_partition` is
    the right call for canonical pakset output."""
    return [[E, SE, SW, W_C, NW, NE]]


# ---- Polygon fill (independent re-implementation of synth_overlay.cc) -----

def fill_polygon(buf: np.ndarray, xs: list[int], ys: list[int],
                 color_rgb: tuple[int, int, int]):
    """Even-odd half-open scanline fill into an HxWx4 RGBA buffer.

    Independent re-implementation — not copied from synth_overlay.cc.  The
    crash-fast question is whether two from-scratch fills produce the
    same pixels under the same vertices and conventions.
    """
    h, w, _ = buf.shape
    n = len(xs)
    y_min = max(0, min(ys))
    y_max = min(h - 1, max(ys))

    for y in range(y_min, y_max + 1):
        xints: list[int] = []
        for i in range(n):
            j = (i + 1) % n
            ya, yb = ys[i], ys[j]
            if ya == yb:
                continue  # skip horizontal edges (parity)
            y_lo = min(ya, yb)
            y_hi = max(ya, yb)
            if y < y_lo or y >= y_hi:
                continue
            xa, xb = xs[i], xs[j]
            num = (y - ya) * (xb - xa)
            den = (yb - ya)
            q = abs(num) // abs(den)
            if (num < 0) ^ (den < 0):
                q = -q
            xints.append(xa + q)
        xints.sort()
        for k in range(0, len(xints) - 1, 2):
            x0 = max(0, xints[k])
            x1 = min(w - 1, xints[k + 1])
            if x0 <= x1:
                buf[y, x0:x1 + 1, 0] = color_rgb[0]
                buf[y, x0:x1 + 1, 1] = color_rgb[1]
                buf[y, x0:x1 + 1, 2] = color_rgb[2]
                buf[y, x0:x1 + 1, 3] = 255


def seal_horizontal_edges(buf: np.ndarray, xs: list[int], ys: list[int],
                          color_rgb: tuple[int, int, int]):
    """Fill horizontal polygon edges that the parity scanline skips."""
    h, w, _ = buf.shape
    n = len(xs)
    for i in range(n):
        j = (i + 1) % n
        if ys[i] != ys[j]:
            continue
        y = ys[i]
        if y < 0 or y >= h:
            continue
        x0 = min(xs[i], xs[j])
        x1 = max(xs[i], xs[j])
        x0 = max(0, x0)
        x1 = min(w - 1, x1)
        buf[y, x0:x1 + 1, 0] = color_rgb[0]
        buf[y, x0:x1 + 1, 1] = color_rgb[1]
        buf[y, x0:x1 + 1, 2] = color_rgb[2]
        buf[y, x0:x1 + 1, 3] = 255


# ---- Line drawing (from synth_overlay.cc draw_line) -----------------------

def draw_line(buf: np.ndarray, x0: int, y0: int, x1: int, y1: int,
              color_rgb: tuple[int, int, int]):
    """Bresenham line into an HxWx4 RGBA buffer with full-alpha output.

    Mirrors `synth_overlay.cc::draw_line` — same dy negation trick and
    same `2*err` step decisions, so two callers (engine and bake) lay
    pixels along identical integer paths.
    """
    h, w, _ = buf.shape
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    while True:
        if 0 <= x0 < w and 0 <= y0 < h:
            buf[y0, x0, 0] = color_rgb[0]
            buf[y0, x0, 1] = color_rgb[1]
            buf[y0, x0, 2] = color_rgb[2]
            buf[y0, x0, 3] = 255
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


# ---- Per-pixel barycentric helpers (shared by alpha-bake renderers) -------

def hash_noise01(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Vectorised position-deterministic noise in `[0.0, 1.0)`.

    Pure function of `(x, y)` so dithered bakes stay byte-stable
    across runs and across parametric families (shore + slope-trans
    align grain when overlaid on the same tile).
    """
    h = ((x.astype(np.uint32) * np.uint32(73856093))
         ^ (y.astype(np.uint32) * np.uint32(19349663)))
    h ^= h >> np.uint32(13)
    h *= np.uint32(1274126177)
    h ^= h >> np.uint32(16)
    return ((h & np.uint32(0xFFFF)).astype(np.float32)
            / np.float32(65536.0))


def centre_fan_field(slope: int, corner_values,
                     geom: HexGeom) -> np.ndarray:
    """Per-pixel barycentric mix over the slope's 6 centre-fan triangles.

    Each triangle `(corner_i, corner_(i+1), centre)` gets a 2D
    barycentric interpolation of `(corner_values[i],
    corner_values[i+1], 0)`.  Pixels outside every
    centre-fan triangle (rare slivers near the silhouette boundary)
    are 0 — only `silhouette_mask` decides
    whether they get painted at all.

    The centre stays 0, so a tile keeps its own ground there,
    and a mask draws as its `corner_atoms`.
    """
    vx = np.array(geom.vx, dtype=np.float32)
    vy = np.array(geom.lifted_vy(slope), dtype=np.float32)
    weight = np.asarray(corner_values, dtype=np.float32)

    cx = float(vx.mean())
    cy = float(vy.mean())

    xs = np.arange(geom.w, dtype=np.float32) + 0.5
    ys = np.arange(geom.h, dtype=np.float32) + 0.5
    px, py = np.meshgrid(xs, ys)

    field = np.zeros((geom.h, geom.w), dtype=np.float32)
    assigned = np.zeros((geom.h, geom.w), dtype=bool)

    for i in range(CORNER_COUNT):
        j = (i + 1) % CORNER_COUNT
        ax, ay, aw = vx[i], vy[i], weight[i]
        bx, by, bw = vx[j], vy[j], weight[j]
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if denom == 0.0:
            continue
        u = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / denom
        v = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / denom
        w = 1.0 - u - v
        in_tri = (u >= 0) & (v >= 0) & (w >= 0) & ~assigned
        field[in_tri] = u[in_tri] * aw + v[in_tri] * bw
        assigned |= in_tri

    return field


def iter_region_polygons(slope: int, geom: HexGeom):
    """Yield `(region, xs, ys)` for each polygon in `find_min_partition(slope)`.

    Single source of truth for "which polygons cover a slope's hex tile":
    `silhouette_mask` paints them with a sentinel and reads the alpha
    mask; per-region shading bakers (lightmap, sidewalk, …) paint them
    through `iter_region_shading`.  Sharing the iterator means
    silhouette_mask can't drift away from those bakers' silhouettes
    by construction.

    Skips degenerate `< 3`-vertex regions (the engine partitioner
    occasionally emits them on collinear-corner slopes).
    """
    vy = geom.lifted_vy(slope)
    for region in find_min_partition(slope):
        if len(region) < 3:
            continue
        xs = [geom.vx[i] for i in region]
        ys = [vy[i] for i in region]
        yield region, xs, ys


def iter_region_shading(slope: int, geom: HexGeom):
    """Yield `(mask, brightness)` per region of `slope`: the (H, W)
    pixels `iter_region_polygons` fills for it and their
    `face_shading`, one value per pixel of the mask."""
    ch = decode_corner_heights(slope)
    iy, ix = np.mgrid[0:geom.h, 0:geom.w]
    for region, xs, ys in iter_region_polygons(slope, geom):
        buf = np.zeros((geom.h, geom.w, 4), dtype=np.uint8)
        fill_polygon(buf, xs, ys, (1, 1, 1))
        seal_horizontal_edges(buf, xs, ys, (1, 1, 1))
        mask = buf[..., 3] != 0
        # the camera is orthographic, so a face's height is affine on screen
        h = plane_height([(x, y, ch[i]) for i, x, y in zip(region, xs, ys)],
                         ix[mask], iy[mask])
        yield mask, face_shading(region_face(region, slope), h)


def region_face(region: list[int], slope: int):
    """The region's corners as a face for `face_brightness`."""
    ch = decode_corner_heights(slope)
    return [(HEX_CORNER_XY[i][0], HEX_CORNER_XY[i][1], ch[i]) for i in region]


def silhouette_mask(slope: int, geom: HexGeom) -> np.ndarray:
    """Boolean (H, W) mask of pixels inside the slope's hex silhouette.

    Defined as the union of polygon fills over `find_min_partition(slope)`
    regions — exactly the pixels the lightmap baker paints (both go
    through `iter_region_polygons`).  Other bakers (shore, future
    alpha) call this so their alpha channel is bit-identical to the
    lightmap's, which keeps the engine's `draw_alpha` source/alpha
    RLE walks in lockstep without a runtime normalisation cache.
    """
    buf = np.zeros((geom.h, geom.w, 4), dtype=np.uint8)
    sentinel = (1, 1, 1)
    for _region, xs, ys in iter_region_polygons(slope, geom):
        fill_polygon(buf, xs, ys, sentinel)
        seal_horizontal_edges(buf, xs, ys, sentinel)
    return buf[..., 3] != 0


def rasterise_outline(buf: np.ndarray, geom: HexGeom, slope: int,
                      path, color_rgb: tuple[int, int, int],
                      closed: bool):
    """Walk `path` (a sequence of corner indices), drawing each edge
    via `draw_line` at the slope's lifted vertices.  Mirrors
    `synth_overlay.cc::rasterise_outline`'s edge loop.
    """
    vy = geom.lifted_vy(slope)
    n_edges = len(path) if closed else len(path) - 1
    for i in range(n_edges):
        a = path[i]
        b = path[(i + 1) % len(path)]
        draw_line(buf, geom.vx[a], vy[a], geom.vx[b], vy[b], color_rgb)


# ---- Atlas + bake helpers -------------------------------------------------
#
# `bake_pakset` runs the bake → atlas + .dat pipeline shared by every
# parametric ground family.  Each entry yielded by `iter_entries(geom)`
# becomes one atlas cell + one `Image[<dat_typ>][<dat_stage>]` line:
#
#     (dat_typ, dat_stage, render_args, comment)
#
# `render_cell(*render_args, geom)` produces the cell pixels.  The
# split keeps the .dat-side index space (`dat_typ` / `dat_stage`)
# orthogonal to the renderer's input space (`render_args`), so an
# asset that wants a different first/second axis (shore: `(slope,
# water_mask)` rather than `(slope, half)`; future back_wall:
# `(wall, index)`) just yields different tuples — no changes here.
#
# Slope-keyed callers (lightmap / borders / marker) use
# `slope_keyed_entries(halves)` to get the legacy iteration; new
# variable-axis families pass their own `iter_entries`.


def slope_keyed_entries(halves: int = 1, slope_filter=None):
    """Default `iter_entries` for slope-keyed assets.

    Yields `(slope, half, (slope, half), comment)` for `slope` in
    `iter_valid_slopes()` × `half` in `range(halves)` — half-major,
    matching the legacy emission order.  For `halves == 1` the
    `dat_stage` axis collapses to 0 and the comment shows only
    corner heights; for `halves == 2` it carries the front/back
    label.

    `slope_filter`: optional `callable(slope) -> bool` that drops
    slopes the asset will never render — e.g. sidewalk passes
    `slope_is_way` to skip non-way-buildable shapes.  Defaults to
    every valid slope.

    The renderer signature stays `render_cell(slope, half, geom)`
    via the `(slope, half)` `render_args` tuple, so existing
    lightmap / borders / marker bakers keep their current call
    convention without changes.
    """
    def gen(geom):
        for half in range(halves):
            for slope in iter_valid_slopes():
                if slope_filter is not None and not slope_filter(slope):
                    continue
                ch = decode_corner_heights(slope)
                side = "" if halves == 1 else ("front " if half == 0 else "back ")
                comment = (f"{side}corners=(E={ch[E]} SE={ch[SE]} "
                           f"SW={ch[SW]} W={ch[W_C]} "
                           f"NW={ch[NW]} NE={ch[NE]})")
                yield slope, half, (slope, half), comment
    return gen


def corner_atoms():
    """The corner masks a `(slope, corner_mask)` alpha family bakes:
    each corner alone, then the two corners of each edge.

    The engine draws any other mask as the union of its largest atoms
    (`ground_desc_t::for_each_corner_atom`).
    With `centre_fan_field` dry at the centre,
    the union is what a cell for the whole mask would show:
    each fan triangle reads only the two corners of its edge.
    """
    for i in range(CORNER_COUNT):
        yield 1 << i
    for i in range(CORNER_COUNT):
        yield 1 << i | 1 << ((i + 1) % CORNER_COUNT)


def corner_atom_entries(geom):
    """`iter_entries` for `(slope, corner_mask)` alpha families:
    every valid slope × `corner_atoms()`."""
    for slope in iter_valid_slopes():
        ch = decode_corner_heights(slope)
        for mask in corner_atoms():
            bits = [(mask >> i) & 1 for i in range(CORNER_COUNT)]
            comment = (f"corners=(E={ch[E]} SE={ch[SE]} SW={ch[SW]} "
                       f"W={ch[W_C]} NW={ch[NW]} NE={ch[NE]}) "
                       f"mask=(E={bits[E]} SE={bits[SE]} SW={bits[SW]} "
                       f"W={bits[W_C]} NW={bits[NW]} NE={bits[NE]})")
            yield slope, mask, (slope, mask), comment


def bake_pakset(*, script_path: Path, asset_name: str, obj_name: str,
                header_doc: str, render_cell, iter_entries,
                default_cols: int = 12, argv=None):
    """Run argparse, bake atlas + .dat for one synth-overlay family.

    Each per-asset `build_pakset.py` shrinks to a single call to this
    helper plus its asset-specific `HEADER_DOC` template,
    `render_cell` callback, and `iter_entries` callback.  Common
    boilerplate (CLI, output-dir resolution, atlas write, .dat
    header / per-line emission, stderr summary) lives here.

    Args:
        script_path: caller's `Path(__file__).resolve()`.  Used to
            derive the default `--out-dir` (the script's own
            directory — the deliverable lives co-located with the
            renderer) and the relative path shown in the stderr
            summary.
        asset_name: filename basename for the deliverable
            (`borders`, `marker`, `texture_lightmap`, …).  Usually
            equal to `script_path.parent.name` (the co-location
            convention) but may differ for multi-flavor families
            that bake several deliverables from one script (e.g.
            `back_wall` baking `back_wall.{png,dat}` and
            `back_wall_fundament.{png,dat}`).
        obj_name: pakset `Name=…` field
            (`Borders`, `Marker`, `LightTexture`, `ShoreTrans`, …).
        header_doc: per-asset doc paragraph for the .dat header,
            inserted between the auto-generated boilerplate and
            `Obj=ground`.  Each input line gets a `# ` prefix; blank
            lines become `#`.  The string is `.format()`-substituted
            with `n_entries` and `n_slots` available.
        render_cell: `callable(*render_args, geom) -> HxWx4 ndarray`.
            The `render_args` tuple comes from `iter_entries` — for
            slope-keyed callers via `slope_keyed_entries` it's
            `(slope, half)`, for `corner_atom_entries` it's
            `(slope, corner_mask)`.
        iter_entries: `callable(geom) -> iterable[(dat_typ, dat_stage,
            render_args, comment)]`.  One yield per atlas cell; the
            cell is placed in row-major emission order at
            `(idx // cols, idx % cols)`.  Slope-keyed callers pass
            `slope_keyed_entries(halves)`; new families write their
            own.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--w", type=int, default=DEFAULT_W,
                   help=f"raster tile width (default {DEFAULT_W})")
    p.add_argument("--cols", type=int, default=default_cols,
                   help=f"atlas columns (default {default_cols})")
    p.add_argument("--out-dir", type=Path, default=script_path.parent,
                   help="output directory (default: the script's own dir)")
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    geom = HexGeom(raster_w=args.w)
    entries = list(iter_entries(geom))
    n_entries = len(entries)
    rows = (n_entries + args.cols - 1) // args.cols
    cell_w, cell_h = geom.w, geom.h
    atlas = np.zeros((rows * cell_h, args.cols * cell_w, 4), dtype=np.uint8)

    n_slots = max((dat_typ for dat_typ, _, _, _ in entries), default=0) + 1
    doc_body = header_doc.format(n_entries=n_entries,
                                 n_slots=n_slots).rstrip("\n")
    doc_lines = [(f"# {ln}" if ln else "#") for ln in doc_body.split("\n")]

    dat_lines = [
        "#",
        f"# Generated by landscape/grounds/{script_path.parent.name}/{script_path.name}.",
        "# Do not edit by hand — regenerate after changing the canonical renderer.",
        "#",
        *doc_lines,
        "#",
        "Obj=ground",
        f"Name={obj_name}",
        "",
        f"# atlas: {args.cols} cols x {rows} rows, "
        f"cells named {asset_name}.<row>.<col>",
        "",
    ]

    for idx, (dat_typ, dat_stage, render_args, comment) in enumerate(entries):
        r, c = divmod(idx, args.cols)
        cell = render_cell(*render_args, geom=geom)
        atlas[r * cell_h:(r + 1) * cell_h,
              c * cell_w:(c + 1) * cell_w] = cell
        dat_lines.append(
            f"Image[{dat_typ}][{dat_stage}]={asset_name}.{r}.{c}\t# {comment}"
        )
    dat_lines.append("")

    png_path = args.out_dir / f"{asset_name}.png"
    dat_path = args.out_dir / f"{asset_name}.dat"
    from PIL import Image
    Image.fromarray(atlas, mode="RGBA").save(str(png_path))
    dat_path.write_text("\n".join(dat_lines))

    rel_root = script_path.parents[3]
    print(f"build_pakset.py: wrote {n_entries} cells into "
          f"{png_path.relative_to(rel_root)} "
          f"({args.cols}x{rows} atlas, {atlas.shape[1]}x{atlas.shape[0]} px)",
          file=sys.stderr)
    print(f"build_pakset.py: wrote .dat with {n_entries} entries -> "
          f"{dat_path.relative_to(rel_root)}",
          file=sys.stderr)
