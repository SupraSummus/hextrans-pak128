"""Centreline fields for ways painted as one flat surface per cell.

A painted way (see `devdocs/hex-road-style.md`) colours every pixel
from where it sits relative to the way's centreline, measured in plan
view.  This module owns the centreline shapes; the asset decides what
the bands look like.

Shapes, by the set of edges the way leaves the tile through:

- no edge: the centre point, `s` and `v` as on the N-S straight;
- one edge: a leg from the midpoint to the centre, cut square there,
  or ending round (`round_end`);
- two or more: the paths between them in turn around the tile,
  and the area they close, filled;
  a junction's through routes lie within it.
  The path between two edges is
  a straight between their midpoints when they are 120° or 180° apart,
  so a street of 120° bends runs straight along the chords
  the vehicles take (the engine's `vehicle/screen_chord.h`),
  through junctions too;
  between neighbouring edges it is a circular arc
  tangent to the radial legs at both midpoints,
  as in pak128's curve cells.

`Field` holds, per pixel:

- `d` — distance to the centreline, so `d < w` is a band of
  half-width `w` that meets every edge it leaves through at exactly
  `w` either side of the midpoint (which keeps neighbouring cells
  seamless);
- `s` — distance along the nearest path from its first edge midpoint;
- `length` — the path length dash patterns are fitted to; a leg
  counts as the straight it continues beyond its edge;
- `v` — signed lateral offset from that path (left positive),
  measured along the edges a straight crosses.

What is laid out from an edge rather than along a path,
such as a crossing at the mouth of a junction,
takes `edge_frame`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import partial
from typing import NamedTuple

import numpy as np

from .building_kit import AMBIENT
from .frame import Frame
from .hex_synth import HexGeom, hash_noise01, value_noise
from .render import (
    HEX_SUN_DIR, SQUARE_VIEW, SUN_DIR, face_shade, hex_plan_clip, hex_view)
from .snow import drift, whitened
from .way import HEX_CORNERS, HEX_EDGES, edge_midpoint, shared_corner
from .way_topology import CrossSection

APOTHEM = math.sqrt(3) / 2
STRAIGHT = 2 * APOTHEM

FLAT_SHADE = face_shade((0.0, 0.0, 1.0))
HEX_TO_CAMERA = hex_view(HexGeom()).to_camera()


def _behind(wx, wy, z, to_camera):
    """The points seen through `(wx, wy)` from `z` higher."""
    return wx - z * to_camera[0] / to_camera[2], \
        wy - z * to_camera[1] / to_camera[2]


@dataclass
class Field:
    d: np.ndarray
    s: np.ndarray
    v: np.ndarray
    length: np.ndarray
    # The point of the tile's ground hidden behind each, for what goes on
    # in the pavement under the way.
    ground: tuple | None = None
    # Of a way with a `Painted.depth`, the `d` of what the camera sees that
    # far below this point of the ground, and the light on a wall there.
    beyond: np.ndarray | None = None
    lit: np.ndarray | None = None

    def __post_init__(self):
        """Rounded, since a band's edge that falls on a pixel must fall on
        the same side of it on every CPU."""
        self.d, self.s, self.v, self.length = (
            np.round(a, 9) for a in (self.d, self.s, self.v, self.length))
        if self.beyond is not None:
            self.beyond = np.round(self.beyond, 9)

    def seen_down(self, dist, px, py, depth, to_camera, sun) -> "Field":
        """With `beyond` and `lit`, where `dist(px, py)` gives `d`."""
        px, py = _behind(px, py, depth, to_camera)
        eps = 1e-3
        d = dist(px, py)
        faces = (sun[0] * (dist(px + eps, py) - d)
                 + sun[1] * (dist(px, py + eps) - d)) / eps
        return replace(self, beyond=d, lit=AMBIENT
                       + (1 - AMBIENT) * np.maximum(faces, 0.0))


def _from_way(edges, px, py):
    """The `d` of `centreline_field`, but beyond the tile, where the way
    runs on square to the edge it leaves by."""
    d = centreline_field(edges, px, py).d
    if not edges:
        return d
    s, v = edge_frame(edges, px, py)
    return np.where((s < 0) & (np.abs(v) < 0.5), np.abs(v), d)


def _segment(px, py, a, b):
    """Distance, along-coordinate and signed lateral offset to segment a→b."""
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    length = math.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    rx, ry = px - ax, py - ay
    t = np.clip(rx * ux + ry * uy, 0.0, length)
    d = np.hypot(px - (ax + ux * t), py - (ay + uy * t))
    v = ux * ry - uy * rx
    return d, t, v, length


def _chord(px, py, edge_a, edge_b):
    """Straight between the midpoints of two non-neighbouring edges.
    Its lateral offset is measured along the edges it crosses, not
    across the chord, so a band meets each edge at exactly its
    half-width either side of the midpoint, and a 120° bend joins a
    straight without a step; across the chord it is cos 30° as wide."""
    ma, mb = edge_midpoint(edge_a), edge_midpoint(edge_b)
    dx, dy = mb[0] - ma[0], mb[1] - ma[1]
    length = math.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    shear = -(ux * ma[0] + uy * ma[1]) / math.hypot(*ma)
    rx, ry = px - ma[0], py - ma[1]
    v = (ux * ry - uy * rx) / shear
    return np.abs(v), rx * ux + ry * uy, v, length


def _arc(px, py, edge_a, edge_b):
    """Arc tangent to the radial legs at both edge midpoints of two
    neighbouring edges; its centre is their shared corner."""
    ma, mb = edge_midpoint(edge_a), edge_midpoint(edge_b)
    ox, oy = HEX_CORNERS[shared_corner(edge_a, edge_b)]
    radius = math.hypot(ma[0] - ox, ma[1] - oy)
    ang_a = math.atan2(ma[1] - oy, ma[0] - ox)
    ang_b = math.atan2(mb[1] - oy, mb[0] - ox)
    turn = math.copysign(1.0, (ang_b - ang_a + math.pi) % math.tau - math.pi)
    rel = (np.arctan2(py - oy, px - ox) - ang_a + math.pi) % math.tau - math.pi
    r = np.hypot(px - ox, py - oy)
    sweep = abs((ang_b - ang_a + math.pi) % math.tau - math.pi)
    # Left of travel is towards the arc centre for a left turn.
    return (np.abs(r - radius), rel * turn * radius, (radius - r) * turn,
            sweep * radius)


def _path(px, py, edge_a, edge_b):
    """The path between two edges: an arc between neighbours, else a
    straight."""
    if set(HEX_EDGES[edge_a]) & set(HEX_EDGES[edge_b]):
        return _arc(px, py, edge_a, edge_b)
    return _chord(px, py, edge_a, edge_b)


def _nearest(distances):
    """Index of the least, the first of those as near."""
    return np.argmin(np.round(distances, 9), axis=0)


def _legs(edges, px, py):
    """Along and lateral coordinates of the leg in from the nearest of
    `edges`, and the square-ended distance to it.  A leg runs from its
    edge midpoint to the centre; its lateral offset is along the edge."""
    ts, vs, square = [], [], []
    for e in edges:
        m = edge_midpoint(e)
        n = math.hypot(*m)
        ux, uy = -m[0] / n, -m[1] / n
        rx, ry = px - m[0], py - m[1]
        t, v = rx * ux + ry * uy, ux * ry - uy * rx
        ts.append(t)
        vs.append(v)
        square.append(np.maximum(np.abs(v), t - n))
    nearest = _nearest(square)
    return (np.choose(nearest, ts), np.choose(nearest, vs),
            np.choose(nearest, square))


def centreline_field(edges, px, py, *, round_end: bool = False) -> Field:
    """Field for a way leaving the tile through `edges` (names from
    `HEX_EDGES`); `round_end` ends a dead end round instead of square."""
    px = np.asarray(px, dtype=np.float64)
    py = np.asarray(py, dtype=np.float64)
    ones = np.ones_like(px)
    if not edges:
        return Field(np.hypot(px, py), py + APOTHEM, px, ones * STRAIGHT)
    if len(edges) == 1:
        s, v, d = _legs(edges, px, py)
        if round_end:
            d = np.hypot(v, np.maximum(s - APOTHEM, 0.0))
        return Field(d, s, v, ones * STRAIGHT)

    # The paths between edges in turn anticlockwise close a loop with
    # the area it holds on their left; beyond the loop each path's band
    # lies on its right.  Two edges close no area: there the loop is
    # the path out and back, so both sides of it count.
    loop = sorted(edges, key=lambda e: math.atan2(*edge_midpoint(e)[::-1]))
    paths = [_path(px, py, a, b) for a, b in zip(loop, loop[1:] + loop[:1])]
    d = np.min([np.where(v <= 0, dist, np.inf) for dist, _, v, _ in paths],
               axis=0)
    d[np.isinf(d)] = 0.0
    # Coordinates come from the nearest path between any two edges,
    # the through routes of a junction among them.
    pairs = [_path(px, py, a, b) for i, a in enumerate(edges)
             for b in edges[i + 1:]]
    nearest = _nearest([path[0] for path in pairs])
    s, v = (np.choose(nearest, [path[k] for path in pairs]) for k in (1, 2))
    length = np.choose(nearest, [ones * path[3] for path in pairs])
    return Field(d, s, v, length)


def edge_frame(edges, px, py):
    """Depth in from the nearest of `edges` and offset along it, for
    what is laid out from an edge rather than along a path."""
    s, v, _ = _legs(edges, px, py)
    return np.round(s, 9), np.round(v, 9)


def straight_field(path, px, py) -> Field:
    """Field for one `way_topology.StraightPath` (square verification)."""
    d, s, v, length = _segment(np.asarray(px, float), np.asarray(py, float),
                               path.start, path.end)
    return Field(d, s, v, np.full_like(d, length))


def dashes(s, length, *, period: float, duty: float = 0.5):
    """Mask of a dash pattern along `s`, gaps centred on the path ends.
    The period is fitted to a whole number per `length`, so dashes meet
    the neighbouring cell's."""
    p = length / np.maximum(1, np.round(length / period))
    return np.abs((s / p) % 1.0 - 0.5) < duty / 2


def pixel_noise(sx, sy, salt: int):
    """Noise in [0, 1) per cell pixel, one independent field per `salt`,
    for the grain of a painted surface."""
    return hash_noise01(sx.astype(np.uint32) + np.uint32(salt * 7919),
                        sy.astype(np.uint32) + np.uint32(salt * 104729))


class Grain(NamedTuple):
    """The texture of loose stone or worn asphalt: the colour of its dark
    and of its light parts, as shares of the middle one by channel, how
    much the channels of a pixel stray each by itself, which makes stones
    of pink and green, and how much patches are warmer or cooler.  With a
    `joint` it is concrete, cast in slabs that long, a strip of them
    `SLAB_W` to either side of the middle."""
    dark: tuple[float, float, float]
    light: tuple[float, float, float]
    hue: float = 0.0
    warmth: float = 0.0
    joint: float = 0.0


SLAB_W = 0.18
WARM = np.array((1.0, 0.1, -1.0))


def grained(grain: Grain, s, v, length, sx, sy, *, cell: float,
            streak: float = 0.0):
    """Factors `(n, 3)` for the ground at `s` along a way `length` long
    and `v` across it: patches about `cell` wide and the grain of the
    pixels `sx`, `sy`, and stripes along the way for a share `streak` of
    it."""
    def patches(size, salt):
        """Between -1 and 1; whole along the way, to meet the next tile's."""
        n = np.maximum(1, np.round(length / (size * cell))).astype(np.int64)
        return 2 * value_noise(s * n / length, v / cell, salt, n) - 1

    t = 1.6 * patches(1, 5) + 1.5 * (pixel_noise(sx, sy, 4) - 0.5)
    if streak:
        t = t + 1.6 * streak * patches(6, 6)
    dark, light = (np.array(g) - 1 for g in (grain.dark, grain.light))
    out = 1 + np.where(t[:, None] < 0, -t[:, None] * dark, t[:, None] * light)
    if grain.hue:
        out += grain.hue * (2 * np.stack(
            [pixel_noise(sx, sy, k) for k in (5, 6, 7)], axis=1) - 1)
    if grain.warmth:
        out += grain.warmth * patches(1, 7)[:, None] * WARM
    if grain.joint:
        pitch = length / np.maximum(1, np.round(length / grain.joint))
        across = np.abs((s / pitch) % 1.0 - 0.5) * pitch
        out[np.minimum(across, np.abs(np.abs(v) - SLAB_W)) < 0.009] *= 0.93
    return out


# pak128's water, and how much a ripple lightens or darkens each channel.
WATER, RIPPLE = (82, 93, 118), (74, 69, 53)

# Width of the clumps of stones in a track's bed, and how much of it lies
# in stripes along the track.
STONES, STRIPES = 0.04, 0.4


def gravel(color, grain: Grain, fr, length: float,
           swept_w: float | None = None):
    """Shader of a bed of stones along the ground frame `fr`
    (`solids.Frame`), `length` long, clear of snow up to `swept_w` from its
    middle."""
    length = round(length, 9)

    def local(wx, wy):
        return (np.round(a, 9) for a in fr.local(wx, wy))

    def across(wx, wy):
        s, v = local(wx, wy)
        return np.abs(v), s, length

    def shader(wx, wy, sx, sy, wz):
        s, v = local(wx, wy)
        return np.array(color, float) * grained(
            grain, s, v, length, sx, sy, cell=STONES, streak=STRIPES), \
            np.ones(len(wx), bool)

    return swept(shader, swept_w, across) if swept_w else shader


def swept(shader, swept_w: float, across):
    """The `shader` of a bed that is clear of snow up to `swept_w` from its
    middle; `across(wx, wy)` gives how far from there a point is, how far
    along the way, and the length of that."""
    def at(*args):
        return shader(*args)

    def winter(wx, wy, sx, sy, wz):
        rgb, keep = shader(wx, wy, sx, sy, wz)
        lies = beside_swept(*across(wx, wy), wx, wy, swept_w)
        rgb[lies] = whitened(rgb[lies], light=FLAT_SHADE)
        return rgb, keep
    at.winter = winter
    return at


WANDER = 0.05       # of the edge of the snow beside what is swept


def beside_swept(d, s, length, wx, wy, swept_w: float,
                 wander: float = WANDER):
    """Where the snow lies along a way `length` long that is swept up to
    `swept_w` from its middle, at `d` from there and `s` along; its edge
    wanders so far."""
    # The next tile has a bank of its own: they meet midway.
    inside = np.minimum(s, length - s)
    bank = drift(wx, wy) * np.clip(inside / 0.15, 0, 1)
    return d > swept_w - wander * bank


def ripples(sx, sy):
    """The colour `(n, 3)` of pak128's water in the pixels `sx`, `sy`.  The
    ripples lie level in the picture, whichever way the water runs."""
    tone = 0.75 * value_noise(sx / 7, sy / 1.3, 1) \
        + 0.25 * pixel_noise(sx, sy, 2) - 0.5
    return np.array(WATER) + tone[:, None] * np.array(RIPPLE)


def hex_cover_quad(z: float):
    """A plan-view quad covering the whole hex at height `z`; the hex
    camera's plan clip trims it to the tile."""
    return [(-1.0, -1.0, z), (1.0, -1.0, z), (1.0, 1.0, z), (-1.0, 1.0, z)]


class Painted(CrossSection):
    """A way painted on one flat quad at the height `z`, up to
    `outer_w` from its centreline.  `shade` gives the colour and the draw
    mask of the pixels of a `Field`; `legs` is the number of edges the
    way leaves the cell through, `edge` the `edge_frame` of a junction."""
    z = 0.01
    layer = "back"
    outer_w: float
    # How far from the centreline the wheels keep the snow away; without
    # it the way is snowed over from side to side.
    swept_w: float | None = None
    wander: float = WANDER      # of the snow's edge
    # How far below its edges the way lies, for the side of a kerb or the
    # wall of a canal (`Field.seen_down`).
    depth: float = 0.0

    def shade(self, f: Field, sx, sy, *, legs: int = 2, edge=None):
        raise NotImplementedError

    def paint_edges(self, model, edges) -> None:
        def shade(wx, wy, sx, sy, wz):
            f = replace(centreline_field(edges, wx, wy),
                        ground=_behind(wx, wy, self.z, HEX_TO_CAMERA))
            if self.depth:
                f = f.seen_down(partial(_from_way, edges), wx, wy,
                                self.depth, HEX_TO_CAMERA, HEX_SUN_DIR)
            edge = edge_frame(edges, wx, wy) if len(edges) >= 3 else None
            return f, *self.shade(f, sx, sy, legs=len(edges), edge=edge)

        model.add_quad(hex_cover_quad(self.z), (0, 0, 0), layer=self.layer,
                       shader=self._shader(shade))

    def paint_straight(self, model, path) -> None:
        def shade(wx, wy, sx, sy, wz):
            f = replace(straight_field(path, wx, wy),
                        ground=_behind(wx, wy, self.z,
                                       SQUARE_VIEW.to_camera()))
            if self.depth:
                f = f.seen_down(lambda x, y: straight_field(path, x, y).d,
                                wx, wy, self.depth, SQUARE_VIEW.to_camera(),
                                SUN_DIR)
            return f, *self.shade(f, sx, sy)

        r = self.outer_w + 0.05
        fr = Frame((path.end[0] - path.start[0], path.end[1] - path.start[1]),
                   origin=path.start)
        length = math.dist(path.start, path.end)
        model.add_quad([fr.world(s, p, self.z) for s, p in
                        ((0, -r), (length, -r), (length, r), (0, r))],
                       (0, 0, 0), layer=self.layer,
                       shader=self._shader(shade))

    def _shader(self, shade):
        """The shader for `shade`, which gives the `Field` too, and its
        `winter`: snow, with a wavy edge beside what is swept."""
        def shader(*at):
            return shade(*at)[1:]
        def winter(*at):
            f, rgb, keep = shade(*at)
            if self.swept_w is None:
                lies = np.ones(len(rgb), bool)
            else:
                lies = beside_swept(f.d, f.s, f.length, *at[:2],
                                    self.swept_w, self.wander)
            rgb[lies] = whitened(rgb[lies], light=FLAT_SHADE)
            return rgb, self.covered(f, *at[2:4], keep)
        shader.winter = winter
        return shader

    def covered(self, f: Field, sx, sy, keep):
        """`keep` under snow: what of the way still shows in the snow of
        the ground."""
        return keep


def band_outline(edges, w: float, *, step: float = 0.02):
    """The line `d = w` of the way through `edges` inside the hex,
    for what stands along a band's edge.

    Returns `(a, b, out)`, `(n, 2)` arrays: the ends of each straight
    piece and its unit normal pointing away from the way.  The pieces
    come from marching squares on a grid of `step`, unordered; a wall
    built on each one closes up because neighbours share their ends.
    """
    xs = np.arange(-1.0, 1.0 + step / 2, step)
    ys = np.arange(-APOTHEM - step, APOTHEM + 1.5 * step, step)
    gx, gy = np.meshgrid(xs, ys)

    def excess(px, py):
        return centreline_field(edges, px, py).d - w

    f = excess(gx.ravel(), gy.ravel()).reshape(gx.shape)
    inside = f < 0
    corners_in = [inside[:-1, :-1], inside[:-1, 1:],
                  inside[1:, 1:], inside[1:, :-1]]
    mixed = np.any(corners_in, axis=0) & ~np.all(corners_in, axis=0)
    pieces = []
    for j, i in zip(*np.nonzero(mixed)):
        # Corners counter-clockwise from (i, j), and a cut on each side
        # whose two corners lie on either side of the line.
        corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
        cuts = []
        for (i0, j0), (i1, j1) in zip(corners, corners[1:] + corners[:1]):
            if inside[j0, i0] != inside[j1, i1]:
                t = f[j0, i0] / (f[j0, i0] - f[j1, i1])
                cuts.append((xs[i0] + t * (xs[i1] - xs[i0]),
                             ys[j0] + t * (ys[j1] - ys[j0])))
        if len(cuts) == 4 and \
                inside[j, i] != (f[j:j + 2, i:i + 2].mean() < 0):
            # A saddle whose centre is not on the side of the first
            # corner: that corner and the third are cut off, not the
            # second and the fourth.
            cuts = cuts[1:] + cuts[:1]
        pieces += [cuts[k:k + 2] for k in range(0, len(cuts), 2)]

    seg = np.round(np.array(pieces, dtype=np.float64).reshape(-1, 2, 2), 9)
    a, b = seg[:, 0], seg[:, 1]
    mid = (a + b) / 2
    keep = hex_plan_clip(mid[:, 0], mid[:, 1]) & \
        (np.hypot(*(b - a).T) > 1e-9)
    a, b, mid = a[keep], b[keep], mid[keep]
    d = b - a
    out = np.stack([d[:, 1], -d[:, 0]], axis=1) / np.hypot(*d.T)[:, None]
    probe = 0.25 * step
    away = excess(*(mid + probe * out).T) > excess(*(mid - probe * out).T)
    out[~away] *= -1
    return a, b, out
