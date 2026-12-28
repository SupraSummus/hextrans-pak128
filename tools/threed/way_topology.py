"""Which pieces of way a hex tile has, by the edges the way leaves through.

An asset says how a straight piece looks (`CrossSection.paint_straight`);
a way painted as one surface overrides `paint_edges` instead
(`way_surface.Painted`).  Every shape is made of straight pieces: a bend
between neighbouring edges is two legs, not an arc.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations

from .render import HexCamera, engine_z_per_step
from .way import (
    HEX_CORNERS, HEX_EDGES, HEX_OPPOSITE_EDGE,
    edge_midpoint, edge_unit_dir, shared_corner,
)


# ---- Shared chord/caps slab emitter ---------------------------------------

def make_slab_emitter(model, path: "StraightPath"):
    """`(add_slab, length)` of one straight segment.

    `add_slab(s0, s1, perp0, perp1, z0, z1, color, ...)` adds a slab, or
    its top alone without `sides`: `s` runs from 0 at `path.start` to 1 at
    `path.end`, `perp` is the distance from the line between them, left
    positive.  The slab ends along the caps, which must not be parallel
    to the path, and its long edges are straight between them: what is
    interpolated is how far a cap shears an edge, not the caps' directions,
    since one between them may be parallel to the path.
    """
    sx, sy = path.start
    ex, ey = path.end
    cx_, cy_ = ex - sx, ey - sy
    chord_len = math.hypot(cx_, cy_)
    cux, cuy = cx_ / chord_len, cy_ / chord_len
    pux, puy = -cuy, cux  # left perpendicular

    def _unit_offset(cap):
        dot = cap[0] * pux + cap[1] * puy
        assert abs(dot) > 1e-9, (
            f"cap {cap} is parallel to its path ({cux:.3f}, {cuy:.3f})")
        return cap[0] / dot, cap[1] / dot

    ox_a, oy_a = _unit_offset(path.cap_a)
    ox_b, oy_b = _unit_offset(path.cap_b)

    def world(s, perp, z):
        bx = (1 - s) * sx + s * ex
        by = (1 - s) * sy + s * ey
        ox = ((1 - s) * ox_a + s * ox_b) * perp
        oy = ((1 - s) * oy_a + s * oy_b) * perp
        return (bx + ox, by + oy, z)

    def add_slab(s0, s1, perp0, perp1, z0, z1, color,
                 dither_keep=1.0, layer="back", shader=None,
                 sides=True, material=None):
        corners = [
            world(s0, perp0, z0), world(s1, perp0, z0),
            world(s1, perp1, z0), world(s0, perp1, z0),
            world(s0, perp0, z1), world(s1, perp0, z1),
            world(s1, perp1, z1), world(s0, perp1, z1),
        ]
        kw = {"layer": layer, "dither_keep": dither_keep, "shader": shader,
              "material": material}
        for shown, face in ((True, (4, 5, 6, 7)), (sides, (0, 1, 5, 4)),
                            (sides, (2, 3, 7, 6)),
                            (sides and not path.skip_cap_b, (1, 2, 6, 5)),
                            (sides and not path.skip_cap_a, (0, 4, 7, 3))):
            if shown:
                model.add_quad([corners[k] for k in face], color, **kw)

    return add_slab, chord_len


# ---- Cross-section interface ----------------------------------------------

@dataclass
class StraightPath:
    """A straight piece of way and the directions it is cut along at its
    ends.  `skip_cap_a` and `skip_cap_b` leave out the faces there, as
    where the two legs of a bend meet: one of them would lie in the
    other."""
    start: tuple[float, float]
    end: tuple[float, float]
    cap_a: tuple[float, float]
    cap_b: tuple[float, float]
    skip_cap_a: bool = False
    skip_cap_b: bool = False


class CrossSection:
    """What a way looks like: `paint_straight` lays one straight piece,
    and the topology decides which pieces a tile has.

    `ambient` is the light the quads are painted for, that of the ways'
    camera unless a way is mostly walls (`viaduct.Viaduct`).
    `run_on` is how far a way with one neighbour goes on over the middle
    of the tile (`ending_paths`).
    """
    ambient = HexCamera.ambient
    run_on = 0.72

    def paint_straight(self, model, path: StraightPath) -> None:
        raise NotImplementedError

    def paint_edges(self, model, edges) -> None:
        """Paint the way leaving the tile through `edges`."""
        self.paint(model, for_edges_paths(edges, self.run_on))

    def climbing(self) -> "CrossSection":
        """What the way looks like where it climbs."""
        return self

    def paint_climb(self, model, edges, low_edge: str, steps: int) -> None:
        """Add what the way through `edges` has only on a slope `steps`
        high up from `low_edge`, at its height there."""

    def paint(self, model, paths) -> None:
        for p in paths:
            self.paint_straight(model, p)


# ---- Path builders --------------------------------------------------------

def curve_paths(edge_a: str, edge_b: str) -> list[StraightPath]:
    """The way between two edges, cut along both so that it meets that of
    the next tiles: straight between their middles, or for neighbours, two
    legs, each square to its edge, which meet half way to their shared
    corner."""
    (a, cap_a), (b, cap_b) = ((edge_midpoint(e), edge_unit_dir(e))
                              for e in (edge_a, edge_b))
    if not set(HEX_EDGES[edge_a]) & set(HEX_EDGES[edge_b]):
        return [StraightPath(a, b, cap_a, cap_b)]
    x, y = corner = HEX_CORNERS[shared_corner(edge_a, edge_b)]
    apex = (x / 2.0, y / 2.0)
    return [StraightPath(a, apex, cap_a, corner, skip_cap_b=True),
            StraightPath(apex, b, corner, cap_b, skip_cap_a=True)]


def ending_paths(edges, run_on: float) -> list[StraightPath]:
    """The way through one edge, which runs on over the middle of the tile
    for `run_on` of the way to the far edge and starts there; through none,
    the three axes, each with two such ends."""
    paths = []
    for edge in edges or ("N", "NE", "SE"):
        (x, y), cap = edge_midpoint(edge), edge_unit_dir(edge)
        out = 1.0 if edges else run_on
        paths.append(StraightPath((-run_on * x, -run_on * y),
                                  (out * x, out * y), cap, cap))
    return paths


def for_edges_paths(edges, run_on: float) -> list[StraightPath]:
    """The way through `edges`: a junction is all the ways between two of
    them, so a through route runs on across it."""
    if len(edges) < 2:
        return ending_paths(edges, run_on)
    return [path for a, b in combinations(edges, 2)
            for path in curve_paths(a, b)]


def slope_face(low_edge: str, steps: int) -> tuple:
    """The ground that climbs `steps` from `low_edge` to the opposite
    edge, as `hex_synth.face_normal` takes it."""
    (a, b), (c, d) = (HEX_EDGES[e] for e in
                      (low_edge, HEX_OPPOSITE_EDGE[low_edge]))
    return tuple((*HEX_CORNERS[k], h) for k, h in (
        (a, 0), (b, 0), (c, steps), (d, steps)))


def lay_slope(cs: CrossSection, model, edges, low_edge: str,
              steps: int) -> None:
    """The way through `edges`, tilted to climb `steps` height steps from
    the middle of `low_edge` to that of the opposite one."""
    cs = cs.climbing()
    cs.paint_edges(model, edges)
    (x0, y0), (x1, y1) = (edge_midpoint(e) for e in
                          (low_edge, HEX_OPPOSITE_EDGE[low_edge]))
    dx, dy = x1 - x0, y1 - y0
    length_sq, high = dx * dx + dy * dy, engine_z_per_step(steps)
    model.verts = [
        (x, y, z + ((x - x0) * dx + (y - y0) * dy) / length_sq * high)
        for x, y, z in model.verts]
    cs.paint_climb(model, edges, low_edge, steps)
