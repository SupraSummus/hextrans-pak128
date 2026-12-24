"""Bridge family generator: one `BridgeParams` per bridge tier.

A bridge tier is a small set of structural parts with per-tier
dimensions and materials, composed by one builder for every sheet
entry the engine reads (`descriptor/writer/bridge_writer.cc`):
segments and pillars on the 3 hex way axes, ramps and starts, one and
two steps high, on the 6 hex edges, each split into Back and Front
layers (`Emit`).  The per-tier instances live next to the assets
(`infrastructure/rail_bridges/rail_bridge_params.py`); this module
holds the parts, the turns and the bake.

Parts, emitted in this order (the order is the z-buffer tie-break, so
it is part of the output):

    deck     the slab the way lies on (`Deck`).
    support  what carries the deck down to the ground, under it
             (`Trestle` timber bents, ...); optional.
    ends     what an end tile stands on besides: a pillar under the
             bridge's end, or `road_bridge.Abutment`.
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
from functools import partial
from pathlib import Path
from typing import Callable, NamedTuple, Protocol

import numpy as np

from tools.threed import way_surface as ws
from tools.threed.bespoke import bake_atlas
from tools.threed.building_kit import AMBIENT, rewrite_images
from tools.threed.frame import Frame
from tools.threed.hex_synth import HexGeom, hash_noise01
from tools.threed.livery import render_owned
from tools.threed.old_sheets import REPO
from tools.threed.render import (ELEV, PIXELS_PER_UNIT, SQUARE_VIEW, HexCamera,
                                  Model, dot, engine_z_per_step, hex_view,
                                  quad_normal, unit)
from tools.threed.snow import Swept, on_bar, snowed
from tools.threed.solids import steady
from tools.threed.square_diff import View
from tools.threed.stonework import Stone
from tools.threed.way_bake import WINTER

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
    def climbs(self) -> bool:
        """Whether the deck rises along the tile, as on a ramp."""
        return self.deck[0] != self.deck[1]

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

    def pier(self, half: float) -> float:
        """Where along the tile a pier stands, `half` long either way: at
        the grid's place, on an end tile under the bridge's end."""
        if self.kind == "pillar":
            return self.grid.pier
        return self.length_half - half

    def under(self, along: float) -> float:
        """The head of a pier: under the deck, or for a pillar image as
        high as the foot of the next one."""
        return self.deck_at(along) - (0.0 if self.kind == "pillar" else 0.05)

    def z(self, z_mid: float) -> tuple[float, float]:
        """A mid-span height at both ends, for `add`'s climbing box."""
        return (z_mid + self.deck[0], z_mid + self.deck[1])


# The deck top and the ground at the landward and bridge ends of every
# tile the engine draws, in height steps over the plane it draws the
# image on.  A span is drawn at the bridge's height, at least a step
# over the ground; a ramp on the flat tile it climbs from, one step
# (ramp2: two); a start at the high side of the slope it stands on, one
# step high (start2: two) at the bridge edge; and under a span the
# engine stacks one pillar image per step of height, the top one a step
# below the span (`builder/brueckenbauer.cc`).
TILES = {
    "span":   ((0, 0), (-1, -1)),
    "span2":  ((0, 0), (-2, -2)),
    "ramp":   ((0, 1), (0, 0)),
    "ramp2":  ((0, 2), (0, 0)),
    "start":  ((0, 0), (0, -1)),
    "start2": ((0, 0), (0, -2)),
    "pillar": ((1, 1), (0, 0)),
}

SPANS = ("span", "span2")


def tile_span(kind: str, grid: Grid) -> Span:
    deck, ground = (tuple(steps * grid.step for steps in ends)
                    for ends in TILES[kind])
    return Span(grid, deck, ground, kind)


# --- Emit -------------------------------------------------------------------

def clip(face: list, over: Callable) -> list:
    """The convex polygon `face` cut to its part where `over(p)`, linear
    over the face, is not negative."""
    out = []
    for p, q in zip(face, face[1:] + face[:1]):
        dp, dq = over(p), over(q)
        if dp >= 0.0:
            out.append(p)
        if (dp > 0.0 and dq < 0.0) or (dp < 0.0 and dq > 0.0):
            t = dp / (dp - dq)
            out.append(tuple(a + t * (b - a) for a, b in zip(p, q)))
    return out


def fan(poly: list) -> list:
    """Quads that cover a convex polygon, a triangle as one with its last
    corner doubled."""
    out = []
    for k in range(1, len(poly) - 1, 2):
        quad = [poly[0]] + poly[k:k + 3]
        out.append(quad + quad[-1:] * (4 - len(quad)))
    return out


def cut(face: list, over: Callable) -> list:
    """`face` as it is, or the quads of its part where `over(p)`, linear
    over it, is not negative."""
    if all(over(p) >= 0.0 for p in face):
        return [face]
    return fan(clip(face, over))


def ring(r: float, n: int) -> list:
    """The `n` walls of a round post, `(from, to)`, counter-clockwise."""
    line = [(r * math.cos(a), r * math.sin(a))
            for a in (k * math.tau / n for k in range(n + 1))]
    return list(zip(line, line[1:]))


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
        # to_camera across the way, along it and up
        self._nearer = (self._cos * to_camera[0] + self._sin * to_camera[1],
                        self._cos * to_camera[1] - self._sin * to_camera[0],
                        to_camera[2])

    def seen(self, across: float, along: float) -> bool:
        """Whether an upright wall looking that way shows to the camera."""
        return across * self._nearer[0] + along * self._nearer[1] > 1e-6

    def _rot(self, p):
        x, y, z = p
        return (self._cos * x - self._sin * y, self._sin * x + self._cos * y, z)

    def coat(self, stone: Stone):
        """Shader of a wall of `stone`, its courses along the bridge."""
        return stone.coat(Frame(self._rot((0.0, 1.0, 0.0))[:2]))

    def gravel(self, color, grain):
        """Shader of a track's bed along the bridge."""
        half = self.span.length_half
        (ax, ay, _), (ox, oy, _) = (
            self._rot((0.0, y, 0.0)) for y in (1.0, -half))
        return ws.gravel(color, grain, Frame((ax, ay), origin=(ox, oy)),
                         2 * half)

    def face(self, q, color, force_layer: str | None = None,
             dither_keep: float = 1.0, shader=None, material=None) -> None:
        """The NS-frame face `q`, its points counter-clockwise seen from
        outside, as `Model.add_quad` expects."""
        if force_layer is not None:
            layer = force_layer
        else:
            side, along, z = np.mean(q, axis=0)
            over = z - self.span.deck_at(along) - TRAIN_MID_Z
            across, _, up = self._nearer
            layer = "front" if across * side + up * over > 0.0 else "back"
        for quad in cut(list(q), lambda p: p[2] - self.span.ground_at(p[1])):
            self.model.add_quad([self._rot(p) for p in quad], color, layer=layer,
                                dither_keep=dither_keep, shader=shader,
                                material=material)

    def __call__(self, along_lo: float, along_hi: float,
                 side_lo: float, side_hi: float, z_lo, z_hi, color,
                 force_layer: str | None = None,
                 dither_keep: float = 1.0, shader=None, material=None) -> None:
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
            self.face(q, color, force_layer, dither_keep, shader, material)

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
                    [tuple(p1 + r) for r in ring], color, force_layer,
                    on_bar(p0, p1))

    def _solid(self, lo, hi, color, force_layer, material) -> None:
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
            self.face(q, color, force_layer, material=material)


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
class Logs(Deck):
    """A deck of logs from edge to edge, one about every `log`: their round
    backs on top, dark between them, darkest under the rails of a track,
    `track_half` from the axis.  From the side it shows beams under them,
    the sawn end of one about every `pitch`."""
    log: float = 1 / 15
    pitch: float = 0.125
    end_color: RGB = (232, 198, 116)
    track_half: float = 0.0

    def build(self, add, span, deck):
        half = span.length_half
        (ax, ay, _), (ox, oy, _) = (
            add._rot((0.0, y, 0.0)) for y in (1.0, -half))
        fr = Frame((ax, ay), origin=(ox, oy))
        base, end = (np.array(c, float) for c in (self.color, self.end_color))
        log, pitch = (2 * half / round(2 * half / d)
                      for d in (self.log, self.pitch))
        track, thick, climb = self.track_half, -self.bottom_z, span.deck_at

        def top(wx, wy, sx, sy):
            s, p = fr.local(wx, wy)
            n, at = np.floor(s / log), s / log % 1.0
            k = np.where(at < 0.3, 0.74, np.where(at < 0.7, 1.16, 1.0))
            k = np.where((at < 0.3) & (np.abs(p) < track), 0.5, k)
            k = k * (0.92 + 0.16 * _grain(n + 50, np.floor(p / 0.05) + 50))
            return base * k[:, None], np.ones(len(wx), bool)

        def side(wx, wy, sx, sy, wz):
            s, p = fr.local(wx, wy)
            down = (climb(s - half) - wz) / thick
            sawn = (np.abs(s / pitch % 1.0 - 0.5) * pitch < 0.021) \
                & (np.abs(down - 0.6) < 0.32) & (np.abs(p) > self.half_w - 0.01)
            k = np.where(np.abs(p) < self.half_w - 0.01, 0.6, 1.0) \
                + 0.5 * _grain(np.floor(s / 0.03) + 50,
                                   np.floor(down * 4) + 50)
            return np.where(sawn[:, None], end, base * k[:, None]), \
                np.ones(len(wx), bool)
        side.wants_z = True
        add(-half, half, -self.half_w, self.half_w, span.z(self.bottom_z),
            span.z(-0.002), self.color, force_layer="back", shader=side)
        add(-half, half, -self.half_w, self.half_w, span.z(-0.002),
            span.z(0.0), self.color, force_layer="back", shader=top)


def _grain(a, b):
    return hash_noise01(a.astype(np.uint32), b.astype(np.uint32))


@dataclass(frozen=True)
class Trestle:
    """Timber trestle: bents across the deck, a whole number per tile
    about `pitch` apart, one at the pier's place.  A bent is `n_posts`
    round posts from the ground into the deck and a cap beam; where less
    than `min_post` of post shows under the cap there is no bent.  Back
    layer."""
    post_half: float = 0.028
    color: RGB = (142, 120, 74)
    cap_color: RGB = (86, 68, 28)
    pitch: float = 0.5
    n_posts: int = 5
    cap_half: float = 0.016
    min_post: float = 0.04

    def build(self, add, span, deck):
        half = span.length_half
        n = max(1, round(2.0 * half / self.pitch))
        w = deck.half_w - self.post_half
        thick = self.post_half + 0.006  # the cap clasps the posts
        for i in range(n):
            along = span.pier(thick) - i * 2.0 * half / n
            if along < -half:
                along += 2.0 * half
            ground, top = span.ground_at(along), span.deck_at(along)
            cap = top + deck.bottom_z - 2.0 * self.cap_half
            if cap - ground < self.min_post:
                continue
            for k in range(self.n_posts):
                side = -w + 2.0 * w * k / (self.n_posts - 1)
                for p, q in ring(self.post_half, 8):
                    if add.seen(p[0] + q[0], p[1] + q[1]):
                        add.face([(side + x, along + y, z) for (x, y), z in (
                            (p, ground), (q, ground), (q, top), (p, top))],
                            self.color, "back")
            add(along - thick, along + thick, -deck.half_w, deck.half_w,
                cap, cap + 2.0 * self.cap_half, self.cap_color,
                force_layer="back")


@dataclass(frozen=True)
class Railing:
    """Timber fence along both deck edges: posts every `pitch`, rounded to
    a whole number per tile, from `foot_z`, down the side of the deck, to
    a light rail at `top_z` over a dark one, both on two struts from each
    post, and a bar between.  Layer per quad, so the viewer-side railing
    lands in the Front slice."""
    top_z: float
    color: RGB
    rail_color: RGB
    foot_z: float = 0.0
    pitch: float = 0.125
    half: float = 0.011

    def build(self, add, span, deck):
        length_half, h, top = span.length_half, self.half, self.top_z
        n = max(1, round(2.0 * length_half / self.pitch))
        bay = 2.0 * length_half / n
        for side in (-deck.half_w - h, deck.half_w + h):
            def at(along, z):
                return (side, along, z + span.deck_at(along))
            for i in range(n + 1):
                along = i * bay - length_half
                lo, hi = max(along - h, -length_half), min(along + h,
                                                           length_half)
                lift = span.deck_at(along)
                add(lo, hi, side - h, side + h, self.foot_z + lift,
                    top + lift, self.color)
                for way in (-1, 1):
                    if 0 <= i + way <= n:
                        for foot, head, reach in ((0.35, 0.6, 0.35),
                                                  (0.6, 0.9, 0.5)):
                            add.beam(at(along, foot * top),
                                     at(along + way * reach * bay, head * top),
                                     0.6 * h, self.color)
            for z, c in ((0.65 * top, self.color), (top, self.rail_color)):
                add(-length_half, length_half, side - h, side + h,
                    span.z(z - 0.015), span.z(z), c)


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
    own; "bridge" at both ends of the bridge.  `bracing` joins the two
    top chords, "x" crosswise all along, "ends" by a bar at each end.
    Under the deck (a deck girder) "top" is the chord further down, and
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
    bracing: str = ""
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
        elif self.leaning == "bridge" and span.kind not in SPANS:
            lo = 1
        post_only = span.climbs and not self.on_ramp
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
        if self.bracing == "ends":
            for k in (0, -1):
                bar(tops[0][k], tops[1][k])
        elif self.bracing:
            _lattice(add, *tops, self.bracing, self.member, self.color,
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
        begin = feet[0] if span.kind in SPANS else legs[0][1][0]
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
        pier = span.pier(self.leg_half)
        ground, top = span.ground_at(pier), span.under(pier)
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
        for lo, hi, x0, x1, z, color, material in p.track(
                2 * length_half, away=True):
            add.face([(x, along, z + span.deck_at(along)) for x, along in (
                (x0, lo - length_half), (x1, lo - length_half),
                (x1, hi - length_half), (x0, hi - length_half))],
                color, "back", material=material)


@dataclass(frozen=True)
class OpenDeck:
    """A steel deck without a floor, `half_w` either side of the axis:
    floor beams across it about every `pitch`, and on them a stringer
    under each rail, `stringer` wide, in place of sleepers.  On a ramp
    beams run along its edges too, on posts that stand on `foot`.  The rails
    are those of the joining track tier (`rail_params.RailParams`)."""
    half_w: float
    color: RGB
    rail: object  # infrastructure.rail_tracks.rail_params.RailParams
    stringer_color: RGB = (112, 118, 128)
    stringer: float = 0.045
    pitch: float = 0.25
    beam_half: float = 0.022
    depth: float = 0.05
    foot: RGB = (112, 108, 108)

    def build(self, add, span, deck):
        p, length_half = self.rail, span.length_half

        def along(lo, hi, side_lo, side_hi, z_lo, z_hi, color,
                  material=None):
            add(lo, hi, side_lo, side_hi,
                *((z + span.deck_at(lo), z + span.deck_at(hi))
                  for z in (z_lo, z_hi)), color, force_layer="back",
                material=material)

        def both(side_lo, side_hi, *rest):
            for lo, hi in ((side_lo, side_hi), (-side_hi, -side_lo)):
                along(-length_half, length_half, lo, hi, *rest)

        n = max(1, round(2.0 * length_half / self.pitch))
        for k in range(n + 1):
            mid = -length_half + k * 2.0 * length_half / n
            along(max(mid - self.beam_half, -length_half),
                  min(mid + self.beam_half, length_half),
                  -self.half_w, self.half_w, -self.depth, 0.0, self.color)
            if span.climbs and 0 < k < n:
                for side in (-self.half_w, self.half_w):
                    add.beam((side, mid, span.ground_at(mid)),
                             (side, mid, span.deck_at(mid) - self.depth),
                             self.beam_half * 0.7, self.color, "back")
                    ground, half = span.ground_at(mid), self.beam_half
                    add(mid - half, mid + half, side - half, side + half,
                        ground, ground + 0.015, self.foot, force_layer="back")
        if span.climbs:
            both(self.half_w - 2.0 * self.beam_half, self.half_w,
                 -self.depth, 0.0, self.color)
        inner = p.rail_gauge_half - p.rail_half_w
        both(inner, inner + self.stringer, -self.depth, p.tie_top_z,
             self.stringer_color)
        both(inner, inner + 2.0 * p.rail_half_w, p.tie_top_z, p.rail_top_z,
             p.rail_colors[0], Swept())


@dataclass(frozen=True)
class BoxPillar:
    """Columns in a row across the bridge at the pier's place, one at each
    of `at` from the axis, `half_side` either way across and `half_along`
    along it, from the ground into the deck; round ones have the radius
    `half_side`.  With `ends` a wall stands between two pillars of that
    stone, a quarter of its width each, a little proud of it.  Back
    layer, and only the walls that show: the engine stands the pillars on
    one another, and draws the lower one last."""
    half_side: float
    half_along: float
    stone: Stone
    at: tuple[float, ...] = (0.0,)
    ends: Stone | None = None
    round_: bool = False

    def build(self, add, span, deck):
        pier = span.pier(self.half_along)
        for at in self.at:
            for (x0, y0), (x1, y1), stone in self._outline(add.seen(0.0, 1.0)):
                if not add.seen(y1 - y0, x0 - x1):
                    continue
                ends = [(at + x0, pier + y0), (at + x1, pier + y1)]
                add.face([*((x, y, span.ground_at(y)) for x, y in ends),
                          *((x, y, span.under(y)) for x, y in ends[::-1])],
                         stone.colour, "back", shader=add.coat(stone))

    def _outline(self, north: bool):
        """The walls of one, `(from, to, stone)`, counter-clockwise.  The
        wall between the `ends` is set back on the side that shows, the
        `north` one or the other."""
        w, h = self.half_side, self.half_along
        if self.round_:
            return [(*wall, self.stone) for wall in ring(w, 12)]
        if self.ends:
            q, n = w / 2, 0.8 * h
            turn = -1 if north else 1
            line = [(turn * x, turn * y) for x, y in (
                (-q, -n), (q, -n), (q, -h), (w, -h), (w, h), (-w, h),
                (-w, -h), (-q, -h))]
        else:
            line = [(-w, -h), (w, -h), (w, h), (-w, h)]
        return [(p, q, self.ends if self.ends and k
                 else self.stone)
                for k, (p, q) in enumerate(zip(line, line[1:] + line[:1]))]


# --- Tier ---------------------------------------------------------------------

@dataclass(frozen=True)
class BridgeParams:
    """One bridge tier: the structural parts above, with this tier's
    dimensions and materials, and whether its spans two steps and more
    over the ground have images of their own (`high`).  Only a bridge with
    images of ramps two steps high (`ramp2`) climbs that far from flat
    ground.  `name` is the asset stem; the hex atlas is `<name>_hex.png`
    next to the tier's `.dat`."""
    name: str
    track: Part | None = None
    sides: tuple[Part, ...] = ()
    deck: Deck | None = None
    support: Part | None = None
    high_support: Part | None = None    # in its place on a high span
    ends: tuple[Part, ...] = ()
    pillar: Part | None = None
    high: bool = False
    ramp2: bool = False

    def parts(self, kind: str) -> tuple:
        """The parts of a `TILES` tile, in emission order."""
        if kind == "pillar":
            parts = (self.pillar,)
        else:
            ends = () if kind in SPANS else self.ends
            support = (kind == "span2" and self.high_support) or self.support
            parts = (self.deck, support, *ends, *self.sides, self.track)
        return tuple(p for p in parts if p is not None)


def build_tile(model: Model, params: BridgeParams, turn: float,
               kind: str, grid: Grid = GRIDS["hex"]) -> None:
    span = tile_span(kind, grid)
    add = Emit(model, turn, span)
    for part in params.parts(kind):
        part.build(add, span, params.deck)


def _with_neighbours(params: BridgeParams, turn: float, kind: str,
                     winter: bool) -> Model:
    """The tile, under snow in `winter`, and the spans it goes on to from
    its edges.  They are cut off with the rest of what leaves the
    tile, but the light and the edges at the seam are those of one
    bridge."""
    def tile(kind):
        m = Model()
        build_tile(m, params, turn, kind)
        return snowed(m) if winter else m

    m = tile(kind)
    ends = {"span": (-1.0, 1.0), "span2": (-1.0, 1.0),
            "pillar": ()}.get(kind, (1.0,))
    span = tile_span(kind, GRIDS["hex"])
    for end in ends:
        a = math.radians(turn)
        ax, ay = -math.sin(a) * end, math.cos(a) * end
        beside = tile("span").turned(0.0, (0.0, 0.0), (
            2.0 * span.length_half * ax, 2.0 * span.length_half * ay))
        for *corners, colour, layer, keep, shader, material, normals \
                in beside.quads:
            face = [beside.verts[v] for v in corners]
            for q in cut(face, lambda p: p[0] * ax + p[1] * ay
                         - span.length_half + 1e-9):
                m.add_quad([(x, y, z + span.level) for x, y, z in q], colour,
                           layer, keep, shader=shader, material=material,
                           normals=normals if q is face else None)
    return steady(m)


def render_tile(params: BridgeParams, turn: float, kind: str,
                layer: str, winter: bool = False
                ) -> tuple[np.ndarray, int]:
    """A layer of the `TILES` tile `kind` turned by `turn`: its cell, and
    how many pixels lower the engine is to draw it (`_cell`)."""
    return _cell(render_owned(_with_neighbours(params, turn, kind, winter),
                              _CAMERA, layer))


# Lit as buildings are (`building_kit.AMBIENT`): a bridge is mostly
# walls, girders and piers.  Two cells high, with `_ROOM` rows more under
# the tile than its cell has, for what stands on lower ground.
_ROOM = 32
_CAMERA = HexCamera(ambient=AMBIENT, anchor_y=HexGeom().mid_y - _ROOM, levels=2)


def _cell(image: np.ndarray) -> tuple[np.ndarray, int]:
    """The cell of `image`, a render through `_CAMERA`, moved down as far
    as what it shows reaches under the tile, or up as far as it is too
    high for the cell, and by how much."""
    h = HexGeom().h
    rows = np.flatnonzero(image[..., 3].any(axis=1))
    if not len(rows):
        return image[-h:], 0
    top = len(image) - _ROOM - h
    drop = max(0, rows[-1] + 1 - h - top) or min(0, rows[0] - top)
    cell = image[top + drop:][:h]
    assert cell[..., 3].any(axis=1).sum() == len(rows), \
        "higher than a cell"
    return cell, drop


# --- On pak128's grid ---------------------------------------------------------

# (`.dat` key less Back or Front, `TILES` kind, turn): the straights and
# what pak128 drew of the ends along one of them.
SQUARE_TILES = (
    ("image[ns]", "span", 0.0), ("image[ew]", "span", -90.0),
    ("image2[ns]", "span2", 0.0), ("image2[ew]", "span2", -90.0),
    ("ramp[n]", "ramp", 0.0), ("ramp[s]", "ramp", 180.0),
    ("start[n]", "start", 0.0), ("start[s]", "start", 180.0),
    ("start2[n]", "start2", 0.0), ("pillar[s]", "pillar", 0.0))


def _square_tile(params: BridgeParams, turn: float, kind: str,
                 grid: Grid) -> Model:
    m = Model()
    build_tile(m, params, turn, kind, grid)
    return m


def square_views(tiers, root: Path, dat: str | None = None,
                 grid: Grid = GRIDS["square"]) -> list[View]:
    """What `square_diff` compares of the bridges `tiers`, each in its own
    `.dat` or all in `dat`."""
    return [View(f"{root.relative_to(REPO)}/{dat or p.name + '.dat'}/{p.name}",
                 partial(_square_tile, p, turn, kind, grid), 0, 1, key=key)
            for p in tiers for key, kind, turn in SQUARE_TILES
            if p.parts(kind) and (p.high or kind != "span2")]


# --- Hex bake -----------------------------------------------------------------

# Atlas layout, shared by every tier's .dat: 9 cells a row, entries in
# this order (row-major).
HEX_COLS = 9


def hex_entries(params: BridgeParams) -> list[tuple[str, str, float, str]]:
    """`(dat key less its season, kind, turn, layer)` of every hex sheet
    entry, in atlas order: Back/Front segment per axis, the 3 pillars,
    Back/Front ramp, start, start2 per edge, then what only some tiers
    have, `ramp2` per edge and the `high` segments."""
    def back_front(kind, name, turns):
        return [(f"{layer}{name}[{key}]", kind, turn, layer.lower())
                for key, turn in turns.items() for layer in ("Back", "Front")]

    return [*back_front("span", "Image", HEX_AXIS_TURNS),
            *((f"backPillar[{key}]", "pillar", turn, "back")
              for key, turn in HEX_AXIS_TURNS.items()),
            *back_front("ramp", "Ramp", HEX_EDGE_TURNS),
            *back_front("start", "Start", HEX_EDGE_TURNS),
            *back_front("start2", "Start2", HEX_EDGE_TURNS),
            *(back_front("ramp2", "Ramp2", HEX_EDGE_TURNS)
              if params.ramp2 else ()),
            *(back_front("span2", "Image2", HEX_AXIS_TURNS)
              if params.high else ())]


def bake_pakset(params: BridgeParams, out_dir: Path,
                dat: str | None = None, winter: bool = True) -> None:
    """Write `<name>_hex.png`, and with `winter` the same under snow,
    `<name>_hex_winter.png`, and key them in `<name>.dat`, or `dat`, whose
    the object of that name in any case."""
    lines = []
    for season, suffix in enumerate(("", WINTER)[:1 + winter]):
        entries, stem = [], f"{params.name}_hex{suffix}"
        for i, (key, kind, turn, layer) in enumerate(hex_entries(params)):
            cell, drop = render_tile(params, turn, kind, layer, season == 1)
            key += f"[{season}]"
            entries.append((key, lambda cell=cell: cell))
            lines.append(f"{key}={stem}.{i // HEX_COLS}.{i % HEX_COLS}"
                         + (f",0,{drop}" if drop else ""))
        bake_atlas(out_png=out_dir / f"{stem}.png",
                   entries=entries, cols_per_row=HEX_COLS)
    rewrite_images(out_dir / (dat or f"{params.name}.dat"),
                   {params.name: lines})
