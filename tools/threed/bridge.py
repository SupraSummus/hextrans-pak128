"""Bridge family generator: one `BridgeParams` per bridge tier.

A bridge tier is a small set of structural parts with per-tier
dimensions and materials, composed by one builder for every sheet
entry the engine reads (`descriptor/writer/bridge_writer.cc`):
segments and pillars on the 3 hex way axes, ramps / starts / start2 on
the 6 hex edges, each split into Back and Front layers by the engine's
depth-clip plane (`HEX_DEPTH_CLIP_NORMAL`).  The per-tier instances
live next to the assets (`infrastructure/rail_bridges/rail_bridge_params.py`);
this module holds the parts, the orientation frames and the bake.

Parts, emitted in this order (the order is the z-buffer tie-break, so
it is part of the output):

    deck     the slab the way lies on (`Deck`).
    support  what carries the deck down to the ground, under it
             (`Trestle` timber bents, ...); optional.
    sides    what stands along both deck edges (`Railing`, ...).
    track    the way surface on the deck top, supplied by the way
             family (`DeckTrack` from a rail tier's `RailParams`; a
             road deck would supply its carriageway the same way).
    pillar   the pillar image, alone in its tile: what stands under a
             span on the ground, the engine stacking one image per
             step of height (`BoxPillar`, or a support).

Every part builds in a canonical NS frame — length along world y over
`[-length_half, +length_half]`, width along x — and emits boxes through
an `add` callback (`Emit`) that rotates them onto the target axis or
edge (`Orient`), tags each face Back or Front and cuts away what lies
under the ground.  A part implements `build(add, span, deck)` once for
every tile the engine draws: the `Span` says how high the deck top and
the ground stand at the two ends of the tile (`TILES`).

Heights.  Model z=0 is the plane the engine draws the image on, the
ground of a way at the bridge's height: the deck top of every tier lies
on it mid-span, so a bridge upgraded to another tier doesn't tilt, and
the deck track stands on it at the heights of the same track on the
ground, so a ramp meets the track beside it.

Bridge length.  The chord between two opposite tile edges is 1.0 in
square and √3 in hex once world units match the entry edge
(`tools/threed/way.py::HEX_TILE_RADIUS`), hence the explicit
`length_half` per projection (TODO.md, "rail_060_bridge bypasses
way_topology").
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
from PIL import Image

from tools.threed.bespoke import bake_atlas
from tools.threed.building_kit import AMBIENT, rewrite_images
from tools.threed.frame import Frame
from tools.threed.hex_synth import (
    HEX_DEPTH_CLIP_NORMAL,
    NE_SW as HEX_NE_SW,
    NS as HEX_NS,
    NW_SE as HEX_NW_SE,
)
from tools.threed.render import (SCREEN_CENTER_Y_GROUND, HexCamera, Model,
                                  SquareCamera, dot, engine_z_per_step,
                                  render, unit)
from tools.threed.textures import masonry

RGB = tuple[int, int, int]

# --- Family constants -------------------------------------------------------

BRIDGE_LEN_HALF_SQUARE = 0.5
BRIDGE_LEN_HALF_HEX = math.sqrt(3.0) / 2.0


def length_half(projection: str) -> float:
    return BRIDGE_LEN_HALF_HEX if projection == "hex" else BRIDGE_LEN_HALF_SQUARE


# One engine height step in world z.
STEP_Z = engine_z_per_step(1)


# --- Orientation = (rotation around z, depth-clip-plane front normal) -----
# A bridge orientation is fully described by two facts: how to rotate
# the canonical NS-frame geometry so it lies along the target axis, and
# which world half-plane is "front" (the FrontImage layer).
#
# Square pak128 axes use the legacy compositing convention (NS:
# front=+x, EW: front=-y); hex axes pull `n` from the engine spec
# `display/hex_proj.h::HEX_DEPTH_CLIP_NORMAL`.  Hex way axes pair
# opposite edges (`NE_SW = NE edge ↔ SW edge`), so the rotations
# (0° / -60° / -120°) land world +y on the edge-midpoint axis line; `n`
# is then perpendicular to the bridge length, which makes the
# front/back split a clean perpendicular offset (constant `n·p` along a
# side rail — no mid-bar layer flips).

@dataclass(frozen=True)
class Orient:
    rot_deg: float
    front_normal: tuple[float, float]


ORIENT_NS    = Orient(   0.0, HEX_DEPTH_CLIP_NORMAL[HEX_NS])     # square + hex
ORIENT_EW    = Orient( -90.0, (0.0, -1.0))                       # square only
ORIENT_NE_SW = Orient( -60.0, HEX_DEPTH_CLIP_NORMAL[HEX_NE_SW])  # hex only
ORIENT_NW_SE = Orient(-120.0, HEX_DEPTH_CLIP_NORMAL[HEX_NW_SE])  # hex only

# End tiles: canonical +y points at the bridge edge the key names.
ORIENT_SQUARE_EDGE = {
    "N": Orient(0.0, ORIENT_NS.front_normal),
    "S": Orient(180.0, ORIENT_NS.front_normal),
    "E": Orient(-90.0, ORIENT_EW.front_normal),
    "W": Orient(90.0, ORIENT_EW.front_normal),
}

ORIENT_HEX_EDGE = {
    "n":  Orient(0.0, HEX_DEPTH_CLIP_NORMAL[HEX_NS]),
    "s":  Orient(180.0, HEX_DEPTH_CLIP_NORMAL[HEX_NS]),
    "ne": Orient(-60.0, HEX_DEPTH_CLIP_NORMAL[HEX_NE_SW]),
    "sw": Orient(120.0, HEX_DEPTH_CLIP_NORMAL[HEX_NE_SW]),
    "se": Orient(-120.0, HEX_DEPTH_CLIP_NORMAL[HEX_NW_SE]),
    "nw": Orient(60.0, HEX_DEPTH_CLIP_NORMAL[HEX_NW_SE]),
}

HEX_AXES = (("s_n", ORIENT_NS), ("sw_ne", ORIENT_NE_SW), ("se_nw", ORIENT_NW_SE))
HEX_EDGES = ("n", "s", "ne", "se", "sw", "nw")


# --- Span ---------------------------------------------------------------------

@dataclass(frozen=True)
class Span:
    """One tile of the bridge in the NS frame, over `[-length_half,
    +length_half]`: the height of the deck top and of the ground at the
    landward (-) and bridge (+) ends, linearly between.  `kind` names
    the tile (`TILES`); an end tile's +along points at the bridge edge
    its entry names (`n`, ...)."""
    length_half: float
    deck: tuple[float, float]
    ground: tuple[float, float]
    kind: str

    def _at(self, ends: tuple[float, float], along: float) -> float:
        t = (along + self.length_half) / (2.0 * self.length_half)
        return ends[0] + t * (ends[1] - ends[0])

    def deck_at(self, along: float) -> float:
        return self._at(self.deck, along)

    def ground_at(self, along: float) -> float:
        return self._at(self.ground, along)

    def z(self, z_mid: float) -> tuple[float, float]:
        """A mid-span height at both ends, for `add`'s climbing box."""
        return (z_mid + self.deck[0], z_mid + self.deck[1])


# The deck top and the ground at the landward and bridge ends of every
# tile the engine draws, in height steps over the plane it draws the
# image on.  A span is drawn at the bridge's height, at least a step
# over the ground; a ramp on the flat tile it climbs from; a start at
# the high side of the slope it stands on, one step high (start2: two)
# at the bridge edge; and under a span the engine stacks one pillar
# image per step of height, the top one a step below the span
# (`builder/brueckenbauer.cc`).
TILES = {
    "span":   ((0, 0), (-1, -1)),
    "ramp":   ((0, 1), (0, 0)),
    "start":  ((0, 0), (0, -1)),
    "start2": ((0, 0), (0, -2)),
    "pillar": ((1, 1), (0, 0)),
}


def tile_span(kind: str, length_half: float) -> Span:
    deck, ground = TILES[kind]
    return Span(length_half, deck=(deck[0] * STEP_Z, deck[1] * STEP_Z),
                ground=(ground[0] * STEP_Z, ground[1] * STEP_Z), kind=kind)


# --- Emit -------------------------------------------------------------------

def _clip_to_ground(face: list, ground: Callable[[float], float]) -> list:
    """The convex polygon `face` of NS-frame points `(side, along, z)`
    cut to its part on or over the ground, which is linear along the
    tile, so each crossing is exact."""
    out = []
    for p, q in zip(face, face[1:] + face[:1]):
        dp, dq = p[2] - ground(p[1]), q[2] - ground(q[1])
        if dp >= 0.0:
            out.append(p)
        if (dp > 0.0 and dq < 0.0) or (dp < 0.0 and dq > 0.0):
            t = dp / (dp - dq)
            out.append(tuple(a + t * (b - a) for a, b in zip(p, q)))
    return out


class Emit:
    """The `add` a part builds through: NS-frame solids rotated by
    `orient` onto the target axis or edge.  The ground of `span` is
    opaque, so whatever lies under it is cut away; a face's layer is
    `force_layer` when set, else the side of the depth-clip plane its
    centroid is on (`orient.front_normal`)."""

    def __init__(self, model: Model, orient: Orient, span: Span):
        self.model = model
        self.orient = orient
        self.span = span
        a = math.radians(orient.rot_deg)
        self._cos, self._sin = math.cos(a), math.sin(a)

    def _rot(self, p):
        x, y, z = p
        return (self._cos * x - self._sin * y, self._sin * x + self._cos * y, z)

    def stone(self, color, block):
        """Shader of blocks `(w, h)` in courses along the bridge."""
        if block is None:
            return None
        ax, ay, _ = self._rot((0.0, 1.0, 0.0))
        return masonry(Frame((ax, ay)), color, w=block[0], h=block[1],
                       vary=0.34, joint=0.8)

    def face(self, q, color, force_layer: str | None = None,
             dither_keep: float = 1.0, shader=None) -> None:
        """The NS-frame face `q`, its points counter-clockwise seen from
        outside, as `Model.add_quad` expects."""
        if force_layer is not None:
            layer = force_layer
        else:
            nx, ny = self.orient.front_normal
            cx, cy, _ = np.mean([self._rot(p) for p in q], axis=0)
            layer = "front" if nx * cx + ny * cy > 0.0 else "back"
        poly = [self._rot(p) for p in _clip_to_ground(list(q), self.span.ground_at)]
        # A cut quad has 3 to 5 corners; fan it into quads, a triangle
        # as a quad with its last corner doubled.
        for k in range(1, len(poly) - 1, 2):
            fan = [poly[0]] + poly[k:k + 3]
            fan += fan[-1:] * (4 - len(fan))
            self.model.add_quad(fan, color, layer=layer,
                                dither_keep=dither_keep, shader=shader)

    def __call__(self, along_lo: float, along_hi: float,
                 side_lo: float, side_hi: float, z_lo, z_hi, color,
                 force_layer: str | None = None,
                 dither_keep: float = 1.0, shader=None) -> None:
        """A box: `side` across, `along` the length, `z_lo` and `z_hi` a
        height or a pair of heights at `along_lo` and `along_hi` for a
        box that climbs along its length (a ramp).  Five faces, no
        bottom, as `Model.add_box`."""
        lo0, lo1 = z_lo if isinstance(z_lo, tuple) else (z_lo, z_lo)
        hi0, hi1 = z_hi if isinstance(z_hi, tuple) else (z_hi, z_hi)
        c = [
            (side_lo, along_lo, lo0), (side_hi, along_lo, lo0),
            (side_hi, along_hi, lo1), (side_lo, along_hi, lo1),
            (side_lo, along_lo, hi0), (side_hi, along_lo, hi0),
            (side_hi, along_hi, hi1), (side_lo, along_hi, hi1),
        ]
        for q in (
            (c[4], c[5], c[6], c[7]),  # top
            (c[0], c[1], c[5], c[4]),  # -along face
            (c[2], c[3], c[7], c[6]),  # +along face
            (c[1], c[2], c[6], c[5]),  # +side face
            (c[0], c[4], c[7], c[3]),  # -side face
        ):
            self.face(q, color, force_layer, dither_keep, shader)

    def prism(self, along_lo: float, along_hi: float, section, lift,
              color, force_layer: str | None = None) -> None:
        """The convex quadrilateral `section`, four `(side, z)` points,
        extruded from `along_lo` to `along_hi`, raised by the pair
        `lift` at the two ends."""
        self._solid([(x, along_lo, z + lift[0]) for x, z in section],
                    [(x, along_hi, z + lift[1]) for x, z in section],
                    color, force_layer)

    def beam(self, p0, p1, half: float, color,
             force_layer: str | None = None) -> None:
        """A square bar `2 * half` thick between the NS-frame points
        `p0` and `p1`, `(side, along, z)`, its faces turned to the
        vertical plane through it: a truss member, a chord, a strut."""
        p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
        d = p1 - p0
        if math.sqrt(dot(d, d)) < 1e-9:
            return  # a member of no length
        u = np.cross(d, (0.0, 0.0, 1.0))
        if math.hypot(*u) < 1e-9:
            u = np.array([1.0, 0.0, 0.0])
        u = half * unit(u)
        v = half * unit(np.cross(unit(d), u))
        ring = [u + v, u - v, -u - v, -u + v]
        self._solid([tuple(p0 + r) for r in ring],
                    [tuple(p1 + r) for r in ring], color, force_layer)

    def _solid(self, lo, hi, color, force_layer) -> None:
        """The prism between two quadrilaterals of NS-frame points, `hi`
        the translate of `lo`, each face wound to face away from its
        centre, which is what the shading reads."""
        faces = [lo, hi[::-1]] + [
            [lo[i], lo[(i + 1) % 4], hi[(i + 1) % 4], hi[i]]
            for i in range(4)]
        centre = np.mean(lo + hi, axis=0)
        for q in faces:
            v = np.asarray(q)
            normal = np.cross(v[1] - v[0], v[3] - v[0])
            if dot(normal, v.mean(axis=0) - centre) < 0.0:
                q = q[::-1]
            self.face(q, color, force_layer)



# --- Parts ------------------------------------------------------------------

class Part(Protocol):
    def build(self, add: Emit, span: Span, deck: "Deck") -> None: ...


@dataclass(frozen=True)
class Deck:
    """Slab from `bottom_z` to the deck top, `half_w` either side of
    the axis.  Back layer: the vehicle draws on top of it."""
    half_w: float
    bottom_z: float
    color: RGB

    def build(self, add, span, deck):
        add(-span.length_half, +span.length_half, -self.half_w, +self.half_w,
            span.z(self.bottom_z), span.z(0.0), self.color,
            force_layer="back")


@dataclass(frozen=True)
class Trestle:
    """Timber trestle: bents across the deck, a whole number per tile
    about `pitch` apart and set off the tile edges, so neighbouring
    tiles' bents do not double.  A bent is `n_posts` posts from the
    ground into the deck, a cap beam under the deck, and a girt and an
    X brace every step (`STEP_Z`) up from the ground, so the bents of
    stacked pillar images run on into each other; where less than
    `min_post` of post shows under the cap there is no bent.  As a pillar it
    is the same bents a step high.  Back layer: the viewer-side bent is
    part of the silhouette, not the FrontImage railing."""
    post_half: float
    color: RGB
    brace_color: RGB
    pitch: float = 0.29
    n_posts: int = 4
    brace_half: float = 0.009
    cap_half: float = 0.016
    min_post: float = 0.04

    def build(self, add, span, deck):
        n = max(1, round(2.0 * span.length_half / self.pitch))
        w = deck.half_w - self.post_half
        for i in range(n):
            along = (-span.length_half
                     + (i + 0.5) * 2.0 * span.length_half / n)
            ground, top = span.ground_at(along), span.deck_at(along)
            cap = top + deck.bottom_z - 2.0 * self.cap_half
            if cap - ground < self.min_post:
                continue
            for k in range(self.n_posts):
                side = -w + 2.0 * w * k / (self.n_posts - 1)
                add(along - self.post_half, along + self.post_half,
                    side - self.post_half, side + self.post_half,
                    ground, top, self.color, force_layer="back")
            add(along - self.cap_half, along + self.cap_half,
                -deck.half_w, +deck.half_w, cap, cap + 2.0 * self.cap_half,
                self.color, force_layer="back")
            lo = ground
            while lo < cap - self.min_post:
                hi = min(lo + STEP_Z, cap)
                for a, b in ((-w, w), (w, -w)):
                    add.beam((a, along, hi), (b, along, lo), self.brace_half,
                             self.brace_color, force_layer="back")
                add.beam((-w, along, lo), (w, along, lo), self.brace_half,
                         self.brace_color, force_layer="back")
                lo += STEP_Z


@dataclass(frozen=True)
class Railing:
    """Post-and-rail fence along both deck edges: `n_posts` posts per
    side from the deck top to `top_z`, a top bar `top_bar` thick under
    `top_z` and a bottom bar straddling the deck edge.  Layer per quad,
    so the viewer-side railing lands in the Front slice."""
    n_posts: int
    top_z: float
    color: RGB
    post_half: float = 0.016
    bar_half: float = 0.012
    top_bar: float = 0.030
    bottom_bar_lo: float = 0.010   # below the deck top
    bottom_bar_hi: float = 0.020   # above the deck top

    def build(self, add, span, deck):
        length_half = span.length_half
        for i in range(self.n_posts):
            along = -length_half + ((i + 0.5) / self.n_posts) * 2 * length_half
            lift = span.deck_at(along)
            for side in (-deck.half_w, +deck.half_w):
                add(along - self.post_half, along + self.post_half,
                    side - self.post_half, side + self.post_half,
                    lift, self.top_z + lift, self.color)
        for side in (-deck.half_w, +deck.half_w):
            add(-length_half, +length_half,
                side - self.bar_half, side + self.bar_half,
                span.z(self.top_z - self.top_bar), span.z(self.top_z),
                self.color)
            add(-length_half, +length_half,
                side - self.bar_half, side + self.bar_half,
                span.z(-self.bottom_bar_lo), span.z(self.bottom_bar_hi),
                self.color)


@dataclass(frozen=True)
class Parapet:
    """Posts every `post_pitch` along both deck edges, to `post_top_z`,
    and an infill panel between them from the deck top to `top_z`,
    kept at `panel_keep` so a lattice or balustrade reads as one.  The
    pitch rounds to a whole number of bays per tile, like `Shell`'s.
    Layer per quad, so the viewer-side parapet lands in the Front
    slice."""
    top_z: float
    post_top_z: float
    post_color: RGB
    panel_color: RGB
    post_pitch: float = 0.25
    post_half: float = 0.025
    panel_half: float = 0.008
    panel_keep: float = 0.6

    def build(self, add, span, deck):
        length_half = span.length_half
        n_bays = max(1, round(2.0 * length_half / self.post_pitch))
        line = deck.half_w - self.post_half
        for k in range(n_bays + 1):
            along = -length_half + k * 2.0 * length_half / n_bays
            lift = span.deck_at(along)
            for side in (-line, +line):
                add(along - self.post_half, along + self.post_half,
                    side - self.post_half, side + self.post_half,
                    lift, self.post_top_z + lift,
                    self.post_color)
        for side in (-line, +line):
            add(-length_half, +length_half,
                side - self.panel_half, side + self.panel_half,
                span.z(0.0), span.z(self.top_z), self.panel_color,
                dither_keep=self.panel_keep)


@dataclass(frozen=True)
class Arch:
    """Masonry under the deck: a solid between the deck edges from the
    deck bottom down to the intrados of an arch, `pier_half` long piers
    at the tile centres, where the arch springs at `spring_z`, and its
    crown, `crown_z`, at the tile edges, so the half arches of two
    tiles make one span.  A ring band `ring` deep stands proud along
    the intrados in `ring_color`.  Where the ground rises over the
    intrados, on an end tile, the masonry stands on it, an abutment.
    Back layer: it is under the deck, as pak128 draws it."""
    spring_z: float
    crown_z: float
    pier_half: float
    color: RGB
    ring_color: RGB
    ring: float = 0.035
    ring_proud: float = 0.008
    steps: int = 10
    block: tuple[float, float] | None = None    # `Emit.stone`

    def intrados(self, along: float, length_half: float) -> float:
        """Mid-span height of the arch's underside at `along`."""
        d = (length_half - abs(along)) / (length_half - self.pier_half)
        if d >= 1.0:
            return self.spring_z
        rise = self.crown_z - self.spring_z
        return self.spring_z + rise * math.sqrt(1.0 - d * d)

    def build(self, add, span, deck):
        length_half = span.length_half
        stone = add.stone(self.color, self.block)
        curve = [self.pier_half + (length_half - self.pier_half) * i / self.steps
                 for i in range(self.steps + 1)]
        cuts = [-a for a in curve[::-1]] + curve
        for a0, a1 in zip(cuts, cuts[1:]):
            top = (deck.bottom_z + span.deck_at(a0), deck.bottom_z + span.deck_at(a1))
            bottom = tuple(self.intrados(a, length_half) + span.deck_at(a)
                           for a in (a0, a1))
            add(a0, a1, -deck.half_w, +deck.half_w, bottom, top,
                self.color, force_layer="back", shader=stone)
            if a1 <= self.pier_half and a0 >= -self.pier_half:
                continue
            ring_top = tuple(min(z + self.ring, t) for z, t in zip(bottom, top))
            for sign in (-1.0, +1.0):
                lo, hi = sorted((sign * deck.half_w,
                                 sign * (deck.half_w + self.ring_proud)))
                add(a0, a1, lo, hi, bottom, ring_top, self.ring_color,
                    force_layer="back")


@dataclass(frozen=True)
class Wall:
    """Solid wall along both deck edges, its outer face `half_w` off
    the axis, `thickness` thick, from `bottom_z` to `top_z` at mid-span
    (a concrete trough's sides).  Layer per quad, so the viewer-side
    wall lands in the Front slice."""
    half_w: float
    thickness: float
    bottom_z: float
    top_z: float
    color: RGB

    def build(self, add, span, deck):
        bottom = span.z(self.bottom_z)
        for sign in (-1.0, +1.0):
            lo, hi = sorted((sign * self.half_w,
                             sign * (self.half_w - self.thickness)))
            add(-span.length_half, +span.length_half, lo, hi,
                bottom, span.z(self.top_z), self.color)


@dataclass(frozen=True)
class Shell:
    """A wall of constant `thickness` whose cross-section follows
    `profile`, the `(side, z)` polyline of its outer face on the +x side
    from the foot up, mirrored onto -x; a profile that ends on the axis
    closes over the deck into a vault.  `openings` cut windows through
    it, each `(t0, t1, share)`: between arc-length fractions `t0` and
    `t1` of the profile, `share` of every bay along the length is open.
    Bays repeat every `bay_pitch` world units, rounded to a whole number
    per tile so the pattern runs on into the next tile.  Layer per
    quad, so the viewer-side half lands in the Front slice."""
    profile: tuple[tuple[float, float], ...]
    thickness: float
    color: RGB
    openings: tuple[tuple[float, float, float], ...] = ()
    bay_pitch: float = 0.25

    def _section(self):
        """`(quad, share)` per piece of the cross-section, `share` the
        open part of a bay (0 for solid)."""
        pts = np.asarray(self.profile, dtype=float)
        seg = np.diff(pts, axis=0)
        seg_len = np.hypot(seg[:, 0], seg[:, 1])
        seg_n = np.stack([seg[:, 1], -seg[:, 0]], axis=1) / seg_len[:, None]
        # Vertex normals: the mean of the segments meeting there.
        vn = np.vstack([seg_n[:1], seg_n[:-1] + seg_n[1:], seg_n[-1:]])
        vn /= np.hypot(vn[:, 0], vn[:, 1])[:, None]
        arc = np.concatenate([[0.0], np.cumsum(seg_len)]) / seg_len.sum()
        cuts = sorted({t for o in self.openings for t in o[:2]}
                      | set(arc.tolist()))

        def at(t):
            return (np.array([np.interp(t, arc, pts[:, k]) for k in (0, 1)]),
                    np.array([np.interp(t, arc, vn[:, k]) for k in (0, 1)]))

        out = []
        for t0, t1 in zip(cuts, cuts[1:]):
            (p0, n0), (p1, n1) = at(t0), at(t1)
            inner0, inner1 = p0 - self.thickness * n0, p1 - self.thickness * n1
            mid = 0.5 * (t0 + t1)
            share = next((o[2] for o in self.openings if o[0] < mid < o[1]),
                         0.0)
            out.append(([tuple(p0), tuple(p1), tuple(inner1), tuple(inner0)],
                        share))
        return out

    def build(self, add, span, deck):
        length_half = span.length_half
        n_bays = max(1, round(2.0 * length_half / self.bay_pitch))
        bay = 2.0 * length_half / n_bays
        mids = [-length_half + (k + 0.5) * bay for k in range(n_bays)]
        for quad, share in self._section():
            if share > 0.0:
                h = 0.5 * share * bay
                edges = ([-length_half]
                         + [e for m in mids for e in (m - h, m + h)]
                         + [length_half])
                runs = list(zip(edges[::2], edges[1::2]))
            else:
                runs = [(-length_half, +length_half)]
            for sign in (+1.0, -1.0):
                section = [(sign * x, z) for x, z in quad]
                for a0, a1 in runs:
                    add.prism(a0, a1, section,
                              (span.deck_at(a0), span.deck_at(a1)), self.color)


def _lattice(add, chord_a, chord_b, web: str, verticals: bool,
             half: float, color, force_layer: str | None) -> None:
    """A planar lattice between two chords given as their node lists,
    one node per panel end: both chords, a post at each pair of nodes
    (only the end posts unless `verticals`), and the panel diagonals,
    a zigzag (`"warren"`) or a cross (`"x"`)."""
    n = len(chord_a) - 1
    for chord in (chord_a, chord_b):
        for p0, p1 in zip(chord, chord[1:]):
            add.beam(p0, p1, half, color, force_layer)
    for k in range(n + 1):
        if verticals or k in (0, n):
            add.beam(chord_a[k], chord_b[k], half, color, force_layer)
    for k in range(n):
        if web == "x" or k % 2 == 0:
            add.beam(chord_a[k], chord_b[k + 1], half, color, force_layer)
        if web == "x" or k % 2 == 1:
            add.beam(chord_b[k], chord_a[k + 1], half, color, force_layer)


@dataclass(frozen=True)
class Truss:
    """Two planar trusses `half_w` off the axis, chords at `bottom_z`
    and `top_z`, a panel every `pitch` (rounded per tile) with the
    `web` of `_lattice`.  `end_inset` stops the top chord short of both
    tile ends, so the end posts lean in: one truss per tile.
    `top_bracing` crosses the two top chords together.  Under the deck
    (a deck girder) set `force_layer` "back"; above it the viewer-side
    truss lands in the Front slice.  With `on_ramp` false a ramp tile,
    still on the land, has none."""
    half_w: float
    bottom_z: float
    top_z: float
    color: RGB
    pitch: float = 0.25
    web: str = "warren"
    verticals: bool = True
    end_inset: float = 0.0
    top_bracing: bool = False
    member: float = 0.012
    force_layer: str | None = None
    on_ramp: bool = True

    def build(self, add, span, deck):
        if span.kind == "ramp" and not self.on_ramp:
            return
        length_half = span.length_half
        n = max(1, round(2.0 * length_half / self.pitch))

        def node(side, along, z):
            return (side, along, z + span.deck_at(along))

        def chord(side, z, inset):
            return [node(side, -length_half + inset
                         + k * 2.0 * (length_half - inset) / n, z)
                    for k in range(n + 1)]

        tops = []
        for sign in (-1.0, +1.0):
            side = sign * self.half_w
            top = chord(side, self.top_z, self.end_inset)
            _lattice(add, chord(side, self.bottom_z, 0.0), top, self.web,
                     self.verticals, self.member, self.color,
                     self.force_layer)
            tops.append(top)
        if self.top_bracing:
            _lattice(add, tops[0], tops[1], "x", True, self.member,
                     self.color, self.force_layer)


@dataclass(frozen=True)
class LatticeFrame:
    """Built-up lattice members `depth` deep in the planes `half_w` off
    the axis, each `paths` entry a polyline of `(t, z)` nodes, `t` the
    fraction of the tile's half length (so a frame spans the tile in
    either projection); each segment a lattice strip of `_lattice`
    hanging `depth` below it, a post every `pitch`.  The nodes in
    `cross` are tied across the deck by a lattice beam.  Layer per
    quad; with `on_ramp` false a ramp tile has none."""
    half_w: float
    paths: tuple[tuple[tuple[float, float], ...], ...]
    depth: float
    color: RGB
    cross: tuple[tuple[float, float], ...] = ()
    pitch: float = 0.1
    member: float = 0.01
    on_ramp: bool = False

    def _member(self, add, span, p0, p1) -> None:
        """One lattice strip from `p0` to `p1`, NS-frame `(side, along,
        z)` points at mid-span height, hanging `depth` below the line."""
        p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
        d = p1 - p0
        if math.sqrt(dot(d, d)) < 1e-9:
            return  # a member clipped away to nothing
        n = max(1, round(math.hypot(*d) / self.pitch))
        # Down in the plane of the member and the vertical: a vertical
        # member has none, and hangs towards the axis instead.
        down = np.cross(np.cross(d, (0.0, 0.0, -1.0)), d)
        if math.hypot(*down) < 1e-9:
            down = np.array([-math.copysign(1.0, p0[0]), 0.0, 0.0])
        down = self.depth * unit(down)

        def chord(o):
            pts = [p0 + o + d * k / n for k in range(n + 1)]
            return [(x, a, z + span.deck_at(a)) for x, a, z in pts]

        _lattice(add, chord(np.zeros(3)), chord(down), "warren", True,
                 self.member, self.color, None)

    def build(self, add, span, deck):
        if span.kind == "ramp" and not self.on_ramp:
            return
        length_half = span.length_half
        for sign in (-1.0, +1.0):
            side = sign * self.half_w
            for path in self.paths:
                for (t0, z0), (t1, z1) in zip(path, path[1:]):
                    self._member(add, span, (side, t0 * length_half, z0),
                                 (side, t1 * length_half, z1))
        for t, z in self.cross:
            along = t * length_half
            self._member(add, span, (-self.half_w, along, z),
                         (+self.half_w, along, z))


@dataclass(frozen=True)
class TwinPillar:
    """A lattice leg under each deck edge, `half_w` off the axis: four
    corner posts `leg_half` either side of the tile centre, from the
    ground into the deck, each face crossed about every `pitch`, a
    whole number of times over the height, so stacked pillar images,
    each a step high, join.  Back layer."""
    half_w: float
    leg_half: float
    color: RGB
    pitch: float = 0.12
    member: float = 0.009

    def build(self, add, span, deck):
        ground, top = span.ground_at(0.0), span.deck_at(0.0)
        n = max(1, round((top - ground) / self.pitch))
        zs = [top - k * (top - ground) / n for k in range(n + 1)]
        h = self.leg_half
        for sign in (-1.0, +1.0):
            cx = sign * self.half_w
            corners = [(cx - h, -h), (cx + h, -h), (cx + h, +h), (cx - h, +h)]
            for (x0, a0), (x1, a1) in zip(corners, corners[1:] + corners[:1]):
                _lattice(add, [(x0, a0, z) for z in zs],
                         [(x1, a1, z) for z in zs], "x", True, self.member,
                         self.color, "back")


@dataclass(frozen=True)
class DeckTrack:
    """Rail on the deck: the joining track tier's cross-section
    (`rail_params.RailParams`) at the heights it has on the ground, so
    the deck track lines up with the standalone track.  `bed_half_w` 0
    stands undithered cross-ties straight on the deck top (an open
    timber or steel deck); otherwise the tier's ballast bands, cut at
    `bed_half_w` off the axis, carry the ties.  Tie count is the tier's
    `n_ties` across the bridge length, tie thickness along the track
    `tie_half_along`."""
    rail: object  # infrastructure.rail_tracks.rail_params.RailParams
    bed_half_w: float = 0.0
    tie_half_along: float = 0.025

    def build(self, add, span, deck):
        p = self.rail
        length_half = span.length_half
        bed = p.ballast_top_z if self.bed_half_w > 0.0 else 0.0
        for band in p.ballast_bands:
            if band.inner >= self.bed_half_w:
                continue
            outer = min(band.outer, self.bed_half_w)
            for sign in (-1.0, +1.0):
                lo, hi = sorted((sign * band.inner, sign * outer))
                add(-length_half, +length_half, lo, hi,
                    span.z(0.0), span.z(bed), band.color,
                    force_layer="back", dither_keep=band.keep)
        for i in range(p.n_ties):
            along = -length_half + ((i + 0.5) / p.n_ties) * 2 * length_half
            z = span.deck_at(along)
            add(along - self.tie_half_along, along + self.tie_half_along,
                -p.tie_half_w, +p.tie_half_w, z + bed, z + p.tie_top_z,
                p.tie_color, force_layer="back")
        for x in (-p.rail_gauge_half, +p.rail_gauge_half):
            add(-length_half, +length_half, x - p.rail_half_w, x + p.rail_half_w,
                span.z(p.tie_top_z), span.z(p.rail_top_z),
                p.rail_color, force_layer="back")


@dataclass(frozen=True)
class BoxPillar:
    """Single column centred on the tile, `half_side` either side of
    the axis and `half_side * along_aspect` along it (aspect < 1 turns
    the broad face to the viewer), from the ground into the deck.
    Back layer."""
    half_side: float
    along_aspect: float
    color: RGB
    block: tuple[float, float] | None = None    # `Emit.stone`

    def build(self, add, span, deck):
        along_half = self.half_side * self.along_aspect
        ends = (-along_half, +along_half)
        add(*ends, -self.half_side, +self.half_side,
            tuple(map(span.ground_at, ends)), tuple(map(span.deck_at, ends)),
            self.color, force_layer="back",
            shader=add.stone(self.color, self.block))


# --- Tier ---------------------------------------------------------------------

@dataclass(frozen=True)
class BridgeParams:
    """One bridge tier: the structural parts above, with this tier's
    dimensions and materials.  `name` is the asset stem; the hex atlas
    is `<name>_hex.png` next to the tier's `.dat`."""
    name: str
    track: Part
    sides: tuple[Part, ...] = ()
    deck: Deck | None = None
    support: Part | None = None
    pillar: Part | None = None

    def parts(self, kind: str) -> tuple:
        """The parts of a `TILES` tile, in emission order."""
        parts = (self.pillar,) if kind == "pillar" else (
            self.deck, self.support, *self.sides, self.track)
        return tuple(p for p in parts if p is not None)


def build_tile(model: Model, params: BridgeParams, orient: Orient,
               kind: str, length_half: float) -> None:
    span = tile_span(kind, length_half)
    add = Emit(model, orient, span)
    for part in params.parts(kind):
        part.build(add, span, params.deck)


# --- Cameras and render -------------------------------------------------------

# Model z=0 lands on the tile's ground plane: in hex the cell's
# `HexGeom.mid_y`, in square the pak128 cells' 32 px above it, which
# their `,0,32` draw offset adds back.  Lit as buildings are
# (`building_kit.AMBIENT`): a bridge is mostly walls, girders and piers.
_SQ_CAMERA = SquareCamera(screen_center_y=SCREEN_CENTER_Y_GROUND - 32,
                          ambient=AMBIENT)
_HEX_CAMERA = HexCamera(ambient=AMBIENT)


def camera(projection: str):
    return _HEX_CAMERA if projection == "hex" else _SQ_CAMERA


def render_tile(params: BridgeParams, orient: Orient, kind: str,
                projection: str) -> tuple[np.ndarray, np.ndarray]:
    """Render the `TILES` tile `kind` in `orient`; return `(back, front)`."""
    m = Model()
    build_tile(m, params, orient, kind, length_half(projection))
    cam = camera(projection)
    return (render(m, cam, layer_filter="back"),
            render(m, cam, layer_filter="front"))


# --- Square verification renders --------------------------------------------

def square_outputs(params: BridgeParams):
    """`(out filename, render fn)` for every pak128 square sheet entry
    the scene models: NS / EW segments, S / W pillars, and ramp / start
    / start2 at N / S / E / W."""
    out = [
        ("out_back_ns.png",  lambda: render_tile(params, ORIENT_NS, "span", "square")[0]),
        ("out_front_ns.png", lambda: render_tile(params, ORIENT_NS, "span", "square")[1]),
        ("out_back_ew.png",  lambda: render_tile(params, ORIENT_EW, "span", "square")[0]),
        ("out_front_ew.png", lambda: render_tile(params, ORIENT_EW, "span", "square")[1]),
        ("out_pillar_s.png", lambda: render_tile(params, ORIENT_NS, "pillar", "square")[0]),
        ("out_pillar_w.png", lambda: render_tile(params, ORIENT_EW, "pillar", "square")[0]),
    ]
    for kind in ("ramp", "start", "start2"):
        for d in ("N", "S", "E", "W"):
            orient = ORIENT_SQUARE_EDGE[d]
            stem = f"{kind}_{d.lower()}"
            out.extend([
                (f"out_back_{stem}.png",
                 lambda orient=orient, kind=kind:
                     render_tile(params, orient, kind, "square")[0]),
                (f"out_front_{stem}.png",
                 lambda orient=orient, kind=kind:
                     render_tile(params, orient, kind, "square")[1]),
            ])
    return out


def write_square_outputs(params: BridgeParams, here: Path) -> None:
    for name, fn in square_outputs(params):
        Image.fromarray(fn(), mode="RGBA").save(here / name)


# --- Hex bake -----------------------------------------------------------------

# Atlas layout, shared by every tier's .dat: 9 cells a row, entries in
# this order (row-major).
HEX_COLS = 9


def hex_entries(params: BridgeParams) -> list[tuple[str, Callable]]:
    """`(dat key, render fn)` for every hex sheet entry, in atlas order:
    Back/Front segment per axis, the 3 pillars, then Back/Front ramp,
    start, start2 per edge."""
    entries: list[tuple[str, Callable]] = []
    for key, orient in HEX_AXES:
        entries.extend([
            (f"BackImage[{key}][0]",
             lambda o=orient: render_tile(params, o, "span", "hex")[0]),
            (f"FrontImage[{key}][0]",
             lambda o=orient: render_tile(params, o, "span", "hex")[1]),
        ])
    for key, orient in HEX_AXES:
        entries.append((f"backPillar[{key}][0]",
                        lambda o=orient: render_tile(params, o, "pillar", "hex")[0]))
    for kind, dat_key in (("ramp", "Ramp"), ("start", "Start"),
                          ("start2", "Start2")):
        for edge in HEX_EDGES:
            orient = ORIENT_HEX_EDGE[edge]
            entries.extend([
                (f"Back{dat_key}[{edge}][0]",
                 lambda o=orient, k=kind: render_tile(params, o, k, "hex")[0]),
                (f"Front{dat_key}[{edge}][0]",
                 lambda o=orient, k=kind: render_tile(params, o, k, "hex")[1]),
            ])
    return entries


def dat_image_lines(params: BridgeParams) -> list[str]:
    """The `.dat` lines keying the cells `bake_pakset` writes."""
    return [f"{key}={params.name}_hex.{i // HEX_COLS}.{i % HEX_COLS}"
            for i, (key, _fn) in enumerate(hex_entries(params))]


def bake_pakset(params: BridgeParams, out_dir: Path,
                dat: str | None = None) -> None:
    """Write `<name>_hex.png` and key it in `<name>.dat`, or `dat`, whose
    the object of that name in any case."""
    bake_atlas(out_png=out_dir / f"{params.name}_hex.png",
               entries=hex_entries(params), cols_per_row=HEX_COLS)
    rewrite_images(out_dir / (dat or f"{params.name}.dat"),
                   {params.name: dat_image_lines(params)})
