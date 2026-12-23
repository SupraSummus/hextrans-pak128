"""Bridge family generator: one `BridgeParams` per bridge tier.

A bridge tier is a small set of structural parts with per-tier
dimensions and materials, composed by one builder for every sheet
entry the engine reads (`descriptor/writer/bridge_writer.cc`):
segments and pillars on the 3 hex way axes, ramps / starts / start2 on
the 6 hex edges, each split into Back and Front layers (`Emit`).  The
per-tier instances live next to the assets
(`infrastructure/rail_bridges/rail_bridge_params.py`); this module
holds the parts, the turns and the bake.

Parts, emitted in this order (the order is the z-buffer tie-break, so
it is part of the output):

    deck     the slab the way lies on (`Deck`).
    support  what carries the deck down to the ground, under it
             (`Trestle` timber bents, ...); optional.
    sides    what stands along both deck edges (`Railing`, ...).
    track    the way surface on the deck top, supplied by the way
             family (`DeckTrack` and `OpenDeck` from a rail tier's
             `RailParams`, `road_bridge.RoadDeck`).
    pillar   the pillar image, alone in its tile: what stands under a
             span on the ground, the engine stacking one image per
             step of height (`BoxPillar`, or a support).

Every part builds in a canonical NS frame — length along world y over
`[-length_half, +length_half]`, width along x — and emits boxes through
an `add` callback (`Emit`) that turns them onto the target axis or
edge, tags each face Back or Front and cuts away what lies under the
ground.  A part implements `build(add, span, deck)` once for
every tile the engine draws: the `Span` says how high the deck top and
the ground stand at the two ends of the tile (`TILES`).

Heights.  Model z=0 is the plane the engine draws the image on, the
ground of a way at the bridge's height: the deck top of every tier lies
on it mid-span, so a bridge upgraded to another tier doesn't tilt, and
the deck track stands on it at the heights of the same track on the
ground, so a ramp meets the track beside it.

The grid.  The same parts stand on a hex tile and, to compare them with
the original, on pak128's square one (`Grid`): a tile's length, a step's
height and the place of the piers are the grid's.  Whatever repeats
along the bridge does so at the same pitch on both, rounded to a whole
number per tile.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, NamedTuple, Protocol

import numpy as np

from tools.threed import way_surface as ws
from tools.threed.bespoke import bake_atlas
from tools.threed.building_kit import AMBIENT, rewrite_images
from tools.threed.frame import Frame
from tools.threed.hex_synth import HexGeom
from tools.threed.render import (ELEV, PIXELS_PER_UNIT, SQUARE_VIEW, HexCamera,
                                  Model, dot, engine_z_per_step, hex_view,
                                  quad_normal, render, unit)
from tools.threed.textures import masonry

RGB = tuple[int, int, int]

# --- Family constants -------------------------------------------------------


class Grid(NamedTuple):
    """What a tile of the bridge has from the grid it lies on, in world
    units: half its length, a height step, and where along it the piers
    stand."""
    length_half: float
    step: float
    pier: float
    to_camera: tuple[float, float, float]


GRIDS = {
    "hex": Grid(math.sqrt(3.0) / 2.0, engine_z_per_step(1), 0.0,
                hex_view(HexGeom()).to_camera()),
    # pak128's: a step is 16 px high, and the piers stand on the tile's edge.
    "square": Grid(0.5, 16.0 / (PIXELS_PER_UNIT * math.cos(ELEV)), -0.5,
                   SQUARE_VIEW.to_camera()),
}

# Half the height of a train over the deck.
TRAIN_MID_Z = 0.12


# --- Turns ------------------------------------------------------------------
# Degrees counterclockwise that take the canonical NS frame onto a way
# axis, or its +y onto the bridge edge an end tile's key names.

HEX_EDGE_TURNS = {"n": 0.0, "s": 180.0, "ne": -60.0, "se": -120.0,
                  "sw": 120.0, "nw": 60.0}
HEX_AXIS_TURNS = {"s_n": 0.0, "sw_ne": -60.0, "se_nw": -120.0}


# --- Span ---------------------------------------------------------------------

@dataclass(frozen=True)
class Span:
    """One tile of the bridge in the NS frame, over `[-length_half,
    +length_half]`: the height of the deck top and of the ground at the
    landward (-) and bridge (+) ends, linearly between.  `kind` names
    the tile (`TILES`); an end tile's +along points at the bridge edge
    its entry names (`n`, ...)."""
    grid: Grid
    deck: tuple[float, float]
    ground: tuple[float, float]
    kind: str

    @property
    def length_half(self) -> float:
        return self.grid.length_half

    @property
    def level(self) -> float:
        """The height of the spans' deck, which an end tile meets."""
        return self.deck[1]

    @property
    def lowest(self) -> float:
        return min(self.ground)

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


def tile_span(kind: str, grid: Grid) -> Span:
    deck, ground = (tuple(steps * grid.step for steps in ends)
                    for ends in TILES[kind])
    return Span(grid, deck, ground, kind)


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
    """The `add` a part builds through: NS-frame solids turned by `turn`
    degrees onto the target axis or edge.  The ground of `span` is
    opaque, so whatever lies under it is cut away.

    The engine draws Back, the train, then Front.  So a face is Front
    where its centroid is nearer the camera than the middle of the
    train, beside it or over it; how far along the way it lies does not
    count, as the train runs all along it.  `force_layer` overrides."""

    def __init__(self, model: Model, turn: float, span: Span):
        self.model = model
        self.turn = turn
        self.span = span
        a = math.radians(turn)
        self._cos, self._sin = math.cos(a), math.sin(a)
        to_camera = span.grid.to_camera
        # to_camera across the way and up
        self._nearer = (self._cos * to_camera[0] + self._sin * to_camera[1],
                        to_camera[2])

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

    def gravel(self, color, grain):
        """Shader of a track's bed along the bridge."""
        half = self.span.length_half
        (ax, ay, _), (ox, oy, _) = (
            self._rot((0.0, y, 0.0)) for y in (1.0, -half))
        return ws.gravel(color, grain, Frame((ax, ay), origin=(ox, oy)),
                         2 * half)

    def face(self, q, color, force_layer: str | None = None,
             dither_keep: float = 1.0, shader=None) -> None:
        """The NS-frame face `q`, its points counter-clockwise seen from
        outside, as `Model.add_quad` expects."""
        if force_layer is not None:
            layer = force_layer
        else:
            side, along, z = np.mean(q, axis=0)
            over = z - self.span.deck_at(along) - TRAIN_MID_Z
            across, up = self._nearer
            layer = "front" if across * side + up * over > 0.0 else "back"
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
            if dot(quad_normal(v), v.mean(axis=0) - centre) < 0.0:
                q = q[::-1]
            self.face(q, color, force_layer)


# --- Parts ------------------------------------------------------------------

class Part(Protocol):
    def build(self, add: Emit, span: Span, deck: "Deck") -> None: ...


@dataclass(frozen=True)
class Deck:
    """Slab from `bottom_z` to the deck top, `half_w` either side of
    the axis, its top in the colour `floor` if that is another, and
    gravel if it has a `grain`.  Back layer: the vehicle draws on top of
    it."""
    half_w: float
    bottom_z: float
    color: RGB
    floor: RGB | None = None
    grain: ws.Grain | None = None

    def build(self, add, span, deck):
        add(-span.length_half, +span.length_half, -self.half_w, +self.half_w,
            span.z(self.bottom_z), span.z(0.0), self.color,
            force_layer="back")
        if self.floor:
            add(-span.length_half, +span.length_half, -self.half_w,
                +self.half_w, span.z(0.0), span.z(0.002), self.floor,
                force_layer="back",
                shader=self.grain and add.gravel(self.floor, self.grain))


@dataclass(frozen=True)
class Trestle:
    """Timber trestle: bents across the deck, a whole number per tile
    about `pitch` apart and set off the tile edges, so neighbouring
    tiles' bents do not double.  A bent is `n_posts` posts from the
    ground into the deck, a cap beam under the deck, and a girt and an
    X brace, if there is a `brace_color`, every height step up from the
    ground, so the bents of stacked pillar images run on into each other; where less than
    `min_post` of post shows under the cap there is no bent.  As a pillar it
    is the same bents a step high.  Back layer: the viewer-side bent is
    part of the silhouette, not the FrontImage railing."""
    post_half: float
    color: RGB
    brace_color: RGB | None = None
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
            while self.brace_color and lo < cap - self.min_post:
                hi = min(lo + span.grid.step, cap)
                for a, b in ((-w, w), (w, -w)):
                    add.beam((a, along, hi), (b, along, lo), self.brace_half,
                             self.brace_color, force_layer="back")
                add.beam((-w, along, lo), (w, along, lo), self.brace_half,
                         self.brace_color, force_layer="back")
                lo += span.grid.step


@dataclass(frozen=True)
class Railing:
    """Post-and-rail fence along both deck edges: posts every `pitch`,
    rounded to a whole number per tile, from the deck top to `top_z`, and
    `bars`, each from one height to another.  Layer per quad, so the
    viewer-side railing lands in the Front slice."""
    top_z: float
    color: RGB
    bars: tuple[tuple[float, float], ...]
    pitch: float = 0.125
    post_half: float = 0.012
    bar_half: float = 0.012

    def build(self, add, span, deck):
        length_half = span.length_half
        n = max(1, round(2.0 * length_half / self.pitch))
        for side in (-deck.half_w, +deck.half_w):
            for i in range(n):
                along = ((i + 0.5) / n * 2.0 - 1.0) * length_half
                lift = span.deck_at(along)
                add(along - self.post_half, along + self.post_half,
                    side - self.post_half, side + self.post_half,
                    lift, self.top_z + lift, self.color)
            for lo, hi in self.bars:
                add(-length_half, +length_half,
                    side - self.bar_half, side + self.bar_half,
                    span.z(lo), span.z(hi), self.color)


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
    where the grid stands them, where the arch springs at `spring_z`, and
    its crown, `crown_z`, halfway to the next, so the half arches of two
    hex tiles make one span.  A ring band `ring` deep stands proud along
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

    def intrados(self, from_pier: float, length_half: float) -> float:
        """Mid-span height of the arch's underside so far from the
        middle of a pier."""
        d = (length_half - from_pier) / (length_half - self.pier_half)
        if d >= 1.0:
            return self.spring_z
        rise = self.crown_z - self.spring_z
        return self.spring_z + rise * math.sqrt(1.0 - d * d)

    def build(self, add, span, deck):
        length_half, pier = span.length_half, span.grid.pier
        stone = add.stone(self.color, self.block)

        def from_pier(along):
            d = abs(along - pier)
            return min(d, 2.0 * length_half - d)

        curve = [self.pier_half + (length_half - self.pier_half) * i / self.steps
                 for i in range(self.steps + 1)]
        cuts = {-length_half, length_half}
        for along in (pier + s * d for d in curve for s in (-1.0, 1.0)):
            if abs(along) > length_half:
                along -= math.copysign(2.0 * length_half, along)
            cuts.add(along)
        cuts = sorted(cuts)
        for a0, a1 in zip(cuts, cuts[1:]):
            top = (deck.bottom_z + span.deck_at(a0), deck.bottom_z + span.deck_at(a1))
            bottom = tuple(self.intrados(from_pier(a), length_half) + span.deck_at(a)
                           for a in (a0, a1))
            add(a0, a1, -deck.half_w, +deck.half_w, bottom, top,
                self.color, force_layer="back", shader=stone)
            if from_pier(0.5 * (a0 + a1)) < self.pier_half:
                continue
            ring_top = tuple(min(z + self.ring, t) for z, t in zip(bottom, top))
            for sign in (-1.0, +1.0):
                lo, hi = sorted((sign * deck.half_w,
                                 sign * (deck.half_w + self.ring_proud)))
                add(a0, a1, lo, hi, bottom, ring_top, self.ring_color,
                    force_layer="back")


@dataclass(frozen=True)
class Shell:
    """A wall along both deck edges, of constant `thickness`, whose
    cross-section follows `profile`, the `(side, z)` polyline of its
    outer face on the +x side from the foot up, mirrored onto -x; a
    profile that ends on the axis closes over the deck into a vault.  It
    runs level at the height of the bridge.  Below the deck it is as the
    profile has it on a span, and stands straight on the ground on the
    end tiles, an abutment.  `openings` cut windows through it, each
    `(z0, z1, share)`: between those heights `share` of every bay along
    the length is open.  Bays repeat every `bay_pitch` world units,
    rounded to a whole number per tile so the pattern runs on into the
    next tile.  Layer per quad, so the viewer-side half lands in the
    Front slice."""
    profile: tuple[tuple[float, float], ...]
    thickness: float
    color: RGB
    openings: tuple[tuple[float, float, float], ...] = ()
    bay_pitch: float = 0.25

    def _section(self, profile):
        """The points of the outer and of the inner face, `(side, z)`, at
        every height where the profile bends or a window begins or ends."""
        pts = np.asarray(profile, dtype=float)
        seg = np.diff(pts, axis=0)
        seg_n = np.stack([seg[:, 1], -seg[:, 0]], axis=1)
        seg_n /= np.hypot(seg_n[:, 0], seg_n[:, 1])[:, None]
        # Vertex normals: the mean of the segments meeting there.
        vn = np.vstack([seg_n[:1], seg_n[:-1] + seg_n[1:], seg_n[-1:]])
        vn /= np.hypot(vn[:, 0], vn[:, 1])[:, None]
        zs = sorted({z for o in self.openings for z in o[:2]}
                    | set(pts[:, 1].tolist()))
        out, normal = (np.stack([np.interp(zs, pts[:, 1], v[:, k])
                                 for k in (0, 1)], axis=1) for v in (pts, vn))
        return out, out - self.thickness * normal

    def build(self, add, span, deck):
        length_half = span.length_half
        profile = self.profile
        if span.kind != "span":
            above = tuple(p for p in profile if p[1] >= 0.0)
            profile = ((above[0][0], span.lowest - span.level),) + above
        outer, inner = self._section(profile)
        n_bays = max(1, round(2.0 * length_half / self.bay_pitch))
        bay = 2.0 * length_half / n_bays
        cuts = sorted({-length_half, length_half}
                      | {(k + 0.5 + s * share / 2.0) * bay - length_half
                         for k in range(n_bays) for s in (-1.0, 1.0)
                         for _, _, share in self.openings})

        def solid(i, j):
            """Whether there is wall between the cuts i and i + 1, the
            heights j and j + 1."""
            if not (0 <= i < len(cuts) - 1 and 0 <= j < len(outer) - 1):
                return False
            z = 0.5 * (outer[j][1] + outer[j + 1][1])
            off = abs((0.5 * (cuts[i] + cuts[i + 1]) + length_half) % bay
                      - 0.5 * bay)
            return not any(z0 < z < z1 and off < 0.5 * share * bay
                           for z0, z1, share in self.openings)

        def emit(sign, *points):
            face = [(sign * x, along, z + span.level)
                    for along, (x, z) in points]
            add.face(face[::int(sign)], self.color)

        # Only the faces that show: one between two pieces of wall would
        # come through as a dotted line.
        closed = outer[-1][0] <= 0.0
        for i, (a0, a1) in enumerate(zip(cuts, cuts[1:])):
            for j in range(len(outer) - 1):
                if not solid(i, j):
                    continue
                o0, o1, i0, i1 = outer[j], outer[j + 1], inner[j], inner[j + 1]
                faces = [((a0, o0), (a1, o0), (a1, o1), (a0, o1)),
                         ((a1, i0), (a0, i0), (a0, i1), (a1, i1))]
                if not solid(i, j + 1) and not (closed and j == len(outer) - 2):
                    faces.append(((a0, o1), (a1, o1), (a1, i1), (a0, i1)))
                if not solid(i, j - 1):
                    faces.append(((a0, i0), (a1, i0), (a1, o0), (a0, o0)))
                if not solid(i - 1, j):
                    faces.append(((a0, i0), (a0, o0), (a0, o1), (a0, i1)))
                if not solid(i + 1, j):
                    faces.append(((a1, o0), (a1, i0), (a1, i1), (a1, o1)))
                for face in faces:
                    for sign in (1.0, -1.0):
                        emit(sign, *face)


def _lattice(add, chord_a, chord_b, web: str, half: float, color,
             force_layer: str | None = None, web_half: float | None = None
             ) -> None:
    """A planar lattice between two chords given as their node lists,
    one node per panel end: both chords, a post at each pair of nodes,
    and the panel diagonals, `web_half` thick, a zigzag (`"warren"`) or a
    cross (`"x"`)."""
    for chord in (chord_a, chord_b):
        for p0, p1 in zip(chord, chord[1:]):
            add.beam(p0, p1, half, color, force_layer)
    for a, b in zip(chord_a, chord_b):
        add.beam(a, b, half, color, force_layer)
    for k in range(len(chord_a) - 1):
        for a, b, odd in ((chord_a, chord_b, 0), (chord_b, chord_a, 1)):
            if web == "x" or k % 2 == odd:
                add.beam(a[k], b[k + 1], web_half or half, color, force_layer)


@dataclass(frozen=True)
class Truss:
    """Two planar trusses `half_w` off the axis, chords at `bottom_z`
    and `top_z`, a panel every `pitch` (rounded per tile) with the
    `web` of `_lattice`.

    `leaning` says where the truss ends in a post that leans in over a
    panel: "" nowhere; "tile" at both ends of every tile, a truss of its
    own; "bridge" at both ends of the bridge.  `top_bracing` crosses the
    two top chords together.  Under the deck (a deck girder) set
    `force_layer` "back"; above it the viewer-side truss lands in the
    Front slice.  With `on_ramp` false a ramp tile, still on the land,
    has none, or only the leaning post of the bridge's truss."""
    half_w: float
    bottom_z: float
    top_z: float
    color: RGB
    pitch: float = 0.25
    web: str = "warren"
    leaning: str = ""
    top_bracing: bool = False
    member: float = 0.012
    web_half: float | None = None
    force_layer: str | None = None
    on_ramp: bool = True

    def build(self, add, span, deck):
        length_half = span.length_half
        n = max(1, round(2.0 * length_half / self.pitch))
        # The nodes between which the truss has its full height.
        lo, hi = 0, n
        if self.leaning == "tile":
            lo, hi = 1, n - 1
        elif self.leaning == "bridge" and span.kind != "span":
            lo = 1
        post_only = span.kind == "ramp" and not self.on_ramp
        if post_only:
            if self.leaning != "bridge":
                return
            lo = n

        def chord(side, z):
            return [(side, a, z + span.deck_at(a))
                    for a in (-length_half + k * 2.0 * length_half / n
                              for k in range(n + 1))]

        def bar(p0, p1):
            add.beam(p0, p1, self.member, self.color, self.force_layer)

        tops = []
        for side in (-self.half_w, +self.half_w):
            bottom, top = chord(side, self.bottom_z), chord(side, self.top_z)
            if not post_only:
                _lattice(add, bottom[lo:hi + 1], top[lo:hi + 1], self.web,
                         self.member, self.color, self.force_layer,
                         self.web_half)
            for foot, head in ((lo - 1, lo), (hi + 1, hi)):
                if 0 <= foot <= n:
                    bar(bottom[foot], top[head])
                    if not post_only:
                        bar(bottom[foot], bottom[head])
            tops.append(top[lo:hi + 1])
        if self.top_bracing:
            _lattice(add, *tops, "x", self.member, self.color,
                     self.force_layer, self.web_half)


@dataclass(frozen=True)
class Portals:
    """A frame of built-up lattice members, each a strip `depth` deep,
    in the planes `half_w` off the axis: legs in pairs that lean together,
    a pair about every `pitch`, from `foot_z` over the deck to a chord at
    `top_z` over the bridge.  A leg goes `lean` along the bridge for each
    unit up, at most to the middle of its pair, where a beam crosses the
    deck.  At the landward end of the bridge the chord begins with the
    first leg."""
    half_w: float
    foot_z: float
    top_z: float
    depth: float
    color: RGB
    pitch: float = 1.0
    lean: float = 0.65
    panel: float = 0.125
    member: float = 0.012

    def _strip(self, add, p0, p1, panel) -> None:
        """A lattice from `p0` to `p1`, `(side, along, z)` points, hanging
        `depth` below the line, a post about every `panel`."""
        p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
        d = p1 - p0
        n = max(1, round(math.hypot(*d) / panel))
        down = self.depth * unit(np.cross(np.cross(d, (0.0, 0.0, -1.0)), d))
        a, b = ([tuple(p + d * k / n) for k in range(n + 1)]
                for p in (p0, p0 + down))
        _lattice(add, a, b, "warren", self.member, self.color)

    def build(self, add, span, deck):
        length_half, top = span.length_half, self.top_z + span.level
        n = max(1, round(2.0 * length_half / self.pitch))
        bay = 2.0 * length_half / n
        feet = [-length_half + k * bay for k in range(n + 1)]

        def leg(foot, way):
            """The foot and the head of the leg from `foot`, `(along, z)`,
            leaning `way` along the bridge."""
            z = self.foot_z + span.deck_at(foot)
            run = min(self.lean * (top - z), 0.5 * bay)
            return (foot, z), (foot + way * run, top)

        legs = ([leg(foot, 1.0) for foot in feet[:-1]]
                + [leg(foot, -1.0) for foot in feet[1:]])
        begin = feet[0] if span.kind == "span" else legs[0][1][0]
        for side in (-self.half_w, +self.half_w):
            self._strip(add, (side, begin, top), (side, length_half, top),
                        self.panel)
            for foot, head in legs:
                self._strip(add, (side, *foot), (side, *head),
                            2.0 * self.panel)
        for foot in feet[:-1]:
            mid = foot + 0.5 * bay
            self._strip(add, (-self.half_w, mid, top), (+self.half_w, mid, top),
                        self.panel)


@dataclass(frozen=True)
class TwinPillar:
    """A lattice leg under each deck edge, `half_w` off the axis: four
    corner posts `leg_half` either side of the pier's place, from the
    ground into the deck, each face crossed about every `pitch`, a
    whole number of times over the height, so stacked pillar images,
    each a step high, join.  Back layer."""
    half_w: float
    leg_half: float
    color: RGB
    pitch: float = 0.12
    member: float = 0.009

    def build(self, add, span, deck):
        pier = span.grid.pier
        ground, top = span.ground_at(pier), span.deck_at(pier)
        n = max(1, round((top - ground) / self.pitch))
        zs = [top - k * (top - ground) / n for k in range(n + 1)]
        h = self.leg_half
        for sign in (-1.0, +1.0):
            cx = sign * self.half_w
            corners = [(cx + a * h, pier + b * h)
                       for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            for (x0, a0), (x1, a1) in zip(corners, corners[1:] + corners[:1]):
                _lattice(add, [(x0, a0, z) for z in zs],
                         [(x1, a1, z) for z in zs], "x", self.member,
                         self.color, "back")


@dataclass(frozen=True)
class DeckTrack:
    """Rail on the deck: the joining track tier's cross-section
    (`rail_params.RailParams`) at the heights it has on the ground, so
    the deck track lines up with the standalone track.  `bed_half_w` 0
    stands cross-ties straight on the deck top (an open
    timber or steel deck); otherwise the tier's ballast bands, cut at
    `bed_half_w` off the axis, carry the ties."""
    rail: object  # infrastructure.rail_tracks.rail_params.RailParams
    bed_half_w: float = 0.0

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
                    force_layer="back", dither_keep=band.keep,
                    shader=p.grain and add.gravel(band.color, p.grain))
        for lo, hi, x0, x1, z, color in p.track(2 * length_half, away=True):
            add.face([(x, along, z + span.deck_at(along)) for x, along in (
                (x0, lo - length_half), (x1, lo - length_half),
                (x1, hi - length_half), (x0, hi - length_half))],
                color, "back")


@dataclass(frozen=True)
class OpenDeck:
    """A steel deck without a floor, `half_w` either side of the axis:
    floor beams across it about every `pitch`, and on them a stringer
    under each rail, `stringer` wide, in place of sleepers.  On a ramp
    beams run along its edges too, on posts from the ground.  The rails
    are those of the joining track tier (`rail_params.RailParams`)."""
    half_w: float
    color: RGB
    rail: object  # infrastructure.rail_tracks.rail_params.RailParams
    stringer_color: RGB = (112, 118, 128)
    stringer: float = 0.045
    pitch: float = 0.25
    beam_half: float = 0.022
    depth: float = 0.05

    def build(self, add, span, deck):
        p, length_half = self.rail, span.length_half

        def along(lo, hi, side_lo, side_hi, z_lo, z_hi, color):
            add(lo, hi, side_lo, side_hi,
                *((z + span.deck_at(lo), z + span.deck_at(hi))
                  for z in (z_lo, z_hi)), color, force_layer="back")

        def both(side_lo, side_hi, z_lo, z_hi, color):
            along(-length_half, length_half, side_lo, side_hi, z_lo, z_hi, color)
            along(-length_half, length_half, -side_hi, -side_lo, z_lo, z_hi, color)

        n = max(1, round(2.0 * length_half / self.pitch))
        for k in range(n + 1):
            mid = -length_half + k * 2.0 * length_half / n
            along(max(mid - self.beam_half, -length_half),
                  min(mid + self.beam_half, length_half),
                  -self.half_w, self.half_w, -self.depth, 0.0, self.color)
            if span.kind == "ramp" and 0 < k < n:
                for side in (-self.half_w, self.half_w):
                    add.beam((side, mid, span.ground_at(mid)),
                             (side, mid, span.deck_at(mid) - self.depth),
                             self.beam_half * 0.7, self.color, "back")
        if span.kind == "ramp":
            both(self.half_w - 2.0 * self.beam_half, self.half_w,
                 -self.depth, 0.0, self.color)
        inner = p.rail_gauge_half - p.rail_half_w
        both(inner, inner + self.stringer, -self.depth, p.tie_top_z,
             self.stringer_color)
        both(inner, inner + 2.0 * p.rail_half_w, p.tie_top_z, p.rail_top_z,
             p.rail_colors[0])


@dataclass(frozen=True)
class BoxPillar:
    """Single column at the pier's place, `half_side` either side of
    the axis and `half_side * along_aspect` along it (aspect < 1 turns
    the broad face to the viewer), from the ground into the deck.
    Back layer."""
    half_side: float
    along_aspect: float
    color: RGB
    block: tuple[float, float] | None = None    # `Emit.stone`

    def build(self, add, span, deck):
        along_half = self.half_side * self.along_aspect
        pier = span.grid.pier
        ends = (pier - along_half, pier + along_half)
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


def build_tile(model: Model, params: BridgeParams, turn: float,
               kind: str, grid: Grid = GRIDS["hex"]) -> None:
    span = tile_span(kind, grid)
    add = Emit(model, turn, span)
    for part in params.parts(kind):
        part.build(add, span, params.deck)


def append(model: Model, other: Model, lift: Callable) -> None:
    """Add `other` to `model`, each point raised by `lift(x, y)`."""
    first = len(model.verts)
    model.verts += [(x, y, z + lift(x, y)) for x, y, z in other.verts]
    model.quads += [(*(first + v for v in q[:4]), *q[4:])
                    for q in other.quads]


def _with_neighbours(params: BridgeParams, turn: float, kind: str) -> Model:
    """The tile, and the spans it goes on to.  They are cut off with the
    rest of what leaves the tile, but the light and the edges at the seam
    are those of one bridge."""
    m = Model()
    build_tile(m, params, turn, kind)
    ends = {"span": (-1.0, 1.0), "pillar": ()}.get(kind, (1.0,))
    span = tile_span(kind, GRIDS["hex"])
    for end in ends:
        beside = Model()
        build_tile(beside, params, turn, "span")
        a, along = math.radians(turn), end * 2.0 * span.length_half
        append(m, beside.turned(0.0, (0.0, 0.0), (-math.sin(a) * along,
                                                  math.cos(a) * along)),
               lambda x, y: span.level)
    return m


def render_tile(params: BridgeParams, turn: float, kind: str,
                layer: str) -> tuple[np.ndarray, int]:
    """A layer of the `TILES` tile `kind` turned by `turn`: its cell, and
    how many pixels lower the engine is to draw it (`_cell`)."""
    return _cell(render(_with_neighbours(params, turn, kind), _CAMERA,
                        layer_filter=layer))


# Lit as buildings are (`building_kit.AMBIENT`): a bridge is mostly
# walls, girders and piers.  Two cells high, with `_ROOM` rows more under
# the tile than its cell has, for what stands on lower ground.
_ROOM = 32
_CAMERA = HexCamera(ambient=AMBIENT, anchor_y=HexGeom().mid_y - _ROOM, levels=2)


def _cell(image: np.ndarray) -> tuple[np.ndarray, int]:
    """The cell of `image`, a render through `_CAMERA`, moved down as far
    as what it shows reaches under the tile, and by how much."""
    h = HexGeom().h
    rows = np.flatnonzero(image[..., 3].any(axis=1))
    if not len(rows):
        return image[-h:], 0
    drop = max(0, rows[-1] + 1 - (len(image) - _ROOM))
    top = len(image) - _ROOM + drop - h
    assert rows[0] >= top, "higher than a cell"
    return image[top:top + h], drop


# --- Hex bake -----------------------------------------------------------------

# Atlas layout, shared by every tier's .dat: 9 cells a row, entries in
# this order (row-major).
HEX_COLS = 9


def hex_entries() -> list[tuple[str, str, float, str]]:
    """`(dat key, kind, turn, layer)` of every hex sheet entry, in atlas
    order: Back/Front segment per axis, the 3 pillars, then Back/Front
    ramp, start, start2 per edge."""
    def back_front(kind, name, turns):
        return [(f"{layer}{name}[{key}][0]", kind, turn, layer.lower())
                for key, turn in turns.items() for layer in ("Back", "Front")]

    return [*back_front("span", "Image", HEX_AXIS_TURNS),
            *((f"backPillar[{key}][0]", "pillar", turn, "back")
              for key, turn in HEX_AXIS_TURNS.items()),
            *back_front("ramp", "Ramp", HEX_EDGE_TURNS),
            *back_front("start", "Start", HEX_EDGE_TURNS),
            *back_front("start2", "Start2", HEX_EDGE_TURNS)]


def bake_pakset(params: BridgeParams, out_dir: Path,
                dat: str | None = None) -> None:
    """Write `<name>_hex.png` and key it in `<name>.dat`, or `dat`, whose
    the object of that name in any case."""
    entries, lines = [], []
    for i, (key, kind, turn, layer) in enumerate(hex_entries()):
        cell, drop = render_tile(params, turn, kind, layer)
        entries.append((key, lambda cell=cell: cell))
        lines.append(f"{key}={params.name}_hex.{i // HEX_COLS}.{i % HEX_COLS}"
                     + (f",0,{drop}" if drop else ""))
    bake_atlas(out_png=out_dir / f"{params.name}_hex.png",
               entries=entries, cols_per_row=HEX_COLS)
    rewrite_images(out_dir / (dat or f"{params.name}.dat"),
                   {params.name: lines})
