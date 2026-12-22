"""Ways on viaducts: a way surface, the deck it lies on, and what
carries the deck to the ground two height steps below.

`Viaduct` is a `CrossSection`: it paints the way it carries at z=0,
as on the ground, so the two meet, and builds its parts along the
sides of the deck.  A side is the line at some half-width from the
centreline between two edges the way leaves through
(`way_surface.centreline_field`'s `d = w`), found here as a polyline:
`Plan.sides(w)` gives the same sides at every `w`, so a part may join
lines at several, as the shell of a tube does.  A part spaces its
members in whole numbers along a side, which starts and ends on the
tile's edge, so they meet the neighbour's.

What stands above the deck on the camera's side of it goes to the
"front" layer, drawn over the vehicles.
"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from . import way_surface as ws
from . import way_topology as wt
from .building_kit import AMBIENT, rewrite_images
from .frame import Frame
from .render import (
    HexCamera, Model, dot, engine_z_per_step, face_shade)
from .solids import add_block, add_face, add_solid
from .textures import masonry, render_coat
from .way import HEX_CORNERS, HEX_EDGES, edge_midpoint, edge_unit_dir
from .way_bake import back_front, bake_way_atlases, dat_image_lines

RGB = tuple[int, int, int]

# What pak128 builds them of.
CONCRETE = (236, 236, 232)
STONE, STONE_TRIM = (236, 200, 156), (212, 206, 194)
BLUE = (62, 124, 168)

# The deck's height over the ground, pak128's `way_height_clearance`
# of two steps, in pixels of the image and in world units.
DROP = 32
GROUND = -engine_z_per_step(2)

ARC_STEPS = 16


@dataclass
class Side:
    """One side of the deck, a polyline from tile edge to tile edge
    with the deck on its left; `end` closes a dead end instead."""
    pts: np.ndarray
    end: bool = False

    def __post_init__(self):
        d = np.diff(self.pts, axis=0)
        self.at = np.concatenate([[0.0], np.cumsum(np.hypot(*d.T))])
        self.length = float(self.at[-1])

    def point(self, t):
        """Plan point at the fraction `t` of the side."""
        s = t * self.length
        return np.array([np.interp(s, self.at, self.pts[:, k])
                         for k in (0, 1)])

    def outward(self, t):
        """Unit normal there, away from the deck."""
        a, b = self.point(max(t - 1e-3, 0.0)), self.point(min(t + 1e-3, 1.0))
        dx, dy = (b - a) / math.hypot(*(b - a))
        return np.array([dy, -dx])

    def layer(self, t):
        """Layer of what stands above the deck there.  A side along the
        view hides nothing and stays behind."""
        return "front" if self.outward(t)[1] < -1e-6 else "back"

    def nodes(self, pitch):
        n = max(1, round(self.length / pitch))
        return [k / n for k in range(n + 1)]

    @property
    def curved(self):
        return len(self.pts) > 2


class Plan:
    """The deck of the way through `edges`."""

    def __init__(self, edges):
        self.edges = sorted(
            edges, key=lambda e: math.atan2(*edge_midpoint(e)[::-1]))

    def sides(self, w) -> list[Side]:
        if not self.edges:
            a = np.arange(13) * math.tau / 12
            return [Side(w * np.stack([np.cos(a), np.sin(a)], 1), end=True)]
        if len(self.edges) == 1:
            m = np.array(edge_midpoint(self.edges[0]))
            along = np.array(edge_unit_dir(self.edges[0]))
            back = -m / math.hypot(*m) * w
            ring = [m + along * w, back + along * w,
                    back - along * w, m - along * w]
            return [Side(np.array(ring[k:k + 2]), end=k == 1)
                    for k in range(3)]
        loop = self.edges
        return [self._side(a, b, w)
                for a, b in zip(loop, loop[1:] + loop[:1])]

    @staticmethod
    def _side(a, b, w) -> Side:
        """The side on the right of the path from edge `a` to `b`."""
        ma, mb = np.array(edge_midpoint(a)), np.array(edge_midpoint(b))
        # HEX_EDGES runs an edge anticlockwise: its second corner is on
        # the right of traffic in, its first on that of traffic out.
        p = ma + w * np.array(edge_unit_dir(a))
        q = mb - w * np.array(edge_unit_dir(b))
        shared = set(HEX_EDGES[a]) & set(HEX_EDGES[b])
        if not shared:
            return Side(np.array([p, q]))
        c = np.array(HEX_CORNERS[shared.pop()])
        r = math.hypot(*(p - c))
        a0, a1 = math.atan2(*(p - c)[::-1]), math.atan2(*(q - c)[::-1])
        turn = (a1 - a0 + math.pi) % math.tau - math.pi
        ang = a0 + turn * np.arange(ARC_STEPS + 1) / ARC_STEPS
        return Side(c + r * np.stack([np.cos(ang), np.sin(ang)], 1))


# --- Solids -------------------------------------------------------------------

def beam(model: Model, p0, p1, half, colour, layer="back") -> None:
    """A square bar `2 * half` thick between two world points."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    if math.hypot(*d) < 1e-6:
        return
    u = np.cross(d, (0.0, 0.0, 1.0))
    if math.hypot(*u) < 1e-6:
        u = np.array((1.0, 0.0, 0.0))
    u = half * u / math.hypot(*u)
    v = np.cross(d, u)
    v = half * v / math.hypot(*v)
    ring = [u + v, u - v, -u - v, -u + v]
    add_solid(model, [tuple(p0 + r) for r in ring],
              [tuple(p1 + r) for r in ring], colour, layer)


def _run(side: Side, t0, t1) -> Frame:
    """Frame along the side from `t0` to `t1`, `s` counted from the
    side's start, so a pattern runs on from piece to piece."""
    a, b = side.point(t0), side.point(t1)
    u = (b - a) / math.hypot(*(b - a))
    return Frame(u, origin=tuple(a - u * t0 * side.length))


def strip(model, side: Side, bottom, top, colour, *, shader=None, thick=0.0,
          pitch=0.09, layer="back") -> None:
    """A wall along the whole side between the heights `bottom(t)` and
    `top(t)`, functions of the fraction along it or numbers, `thick`
    inwards.  `shader(frame)` makes its shader."""
    lo = bottom if callable(bottom) else lambda t: bottom
    hi = top if callable(top) else lambda t: top
    # A straight wall of one height is one piece.
    plain = not (callable(bottom) or callable(top) or side.curved)
    nodes = [0.0, 1.0] if plain else side.nodes(pitch)
    for t0, t1 in zip(nodes, nodes[1:]):
        fr = _run(side, t0, t1)
        lay = side.layer((t0 + t1) / 2) if layer is None else layer
        a, b = t0 * side.length, t1 * side.length
        sh = shader(fr) if shader else None
        out = [fr.world(a, 0, lo(t0)), fr.world(b, 0, lo(t1)),
               fr.world(b, 0, hi(t1)), fr.world(a, 0, hi(t0))]
        add_face(model, out, colour, lay, shader=sh,
                 outward=np.array(fr.world((a + b) / 2, 1.0, 0.0)))
        if thick:
            inn = [fr.world(s, thick, z) for s, z in (
                (a, lo(t0)), (b, lo(t1)), (b, hi(t1)), (a, hi(t0)))]
            mid = np.mean(out + inn, axis=0)
            add_face(model, inn, colour, lay, shader=sh, outward=mid)
            add_face(model, [out[3], out[2], inn[2], inn[3]], colour, lay,
                     outward=mid)


# --- Parts --------------------------------------------------------------------

class Part(Protocol):
    def build(self, model: Model, plan: Plan, half_w: float) -> None: ...


@dataclass(frozen=True)
class Slab:
    """The edge of the deck, `depth` high."""
    depth: float
    colour: RGB

    def build(self, model, plan, half_w):
        for side in plan.sides(half_w):
            strip(model, side, -self.depth, 0.006, self.colour,
                  shader=lambda fr: render_coat(fr, self.colour))


@dataclass(frozen=True)
class Arcade:
    """One arch to a side, on piers `pier` thick at the tile's edges,
    which the next tile's double: a wall down from the deck, `ring`
    the colour of the arch stones.  `block` is the size `(w, h)` of the
    stones, None for concrete."""
    colour: RGB
    ring: RGB
    pier: float = 0.16
    crown: float = -0.1
    spring: float = -0.42
    block: tuple[float, float] | None = (0.085, 0.045)
    ring_w: float = 0.035

    def _coat(self, colour):
        if self.block is None:
            return lambda fr: render_coat(fr, colour)
        w, h = self.block
        return lambda fr: masonry(fr, colour, w=w, h=h, vary=0.34, joint=0.8)

    def build(self, model, plan, half_w):
        for side in plan.sides(half_w):
            self._wall(model, side)
        for e in plan.edges:
            self._pier(model, e, half_w)

    def _pier(self, model, edge, half_w):
        """The pier across the way: its flanks show through the arch."""
        m = np.array(edge_midpoint(edge))
        fr = Frame(-m, origin=tuple(m))
        w = half_w - 0.004
        add_block(model, fr, 0.0, self.pier, -w, w, GROUND, -0.02,
                  self.colour, side_shader=self._coat(self.colour)(fr))

    def _wall(self, model, side):
        length, pier = side.length, self.pier
        coat = self._coat(self.colour)
        if side.end or length < 2 * pier + 0.2:
            strip(model, side, GROUND, 0.0, self.colour, shader=coat)
            return
        half = length / 2

        def soffit(t):
            x = min(1.0, abs(t * length - half) / (half - pier))
            return self.spring + (self.crown - self.spring) * \
                math.sqrt(1 - x * x)

        # The arch in steps of equal angle, steep where it springs.
        n = 18
        xs = [half - (half - pier) * math.cos(math.pi * k / n)
              for k in range(n + 1)]
        for a, b in ((0.0, pier), (length - pier, length)):
            self._panel(model, side, a, b, GROUND, GROUND, coat)
        for a, b in zip(xs, xs[1:]):
            za, zb = soffit(a / length), soffit(b / length)
            self._panel(model, side, a, b, za, zb, coat)
            self._ring(model, side, half, (a, za), (b, zb))
        # The impost the arch springs from.
        for a, b in ((0.0, pier), (length - pier, length)):
            self._panel(model, side, a, b, self.spring - 0.03,
                        self.spring - 0.03, None, top=self.spring, out=0.012,
                        colour=self.ring)

    def _panel(self, model, side, a, b, za, zb, coat, *, top=0.0, out=0.0,
               colour=None):
        # Straight pieces of a curve, short enough to follow it.
        n = max(1, math.ceil((b - a) / 0.09)) if side.curved else 1
        for k in range(n):
            f0, f1 = k / n, (k + 1) / n
            s0, s1 = a + (b - a) * f0, a + (b - a) * f1
            fr = _run(side, s0 / side.length, s1 / side.length)
            colour_ = colour or self.colour
            add_face(model, [
                fr.world(s0, -out, za + (zb - za) * f0),
                fr.world(s1, -out, za + (zb - za) * f1),
                fr.world(s1, -out, top), fr.world(s0, -out, top)],
                colour_, shader=coat(fr) if coat else None,
                outward=np.array(fr.world((s0 + s1) / 2, 1.0, 0.0)))

    def _ring(self, model, side, half, p0, p1):
        """One arch stone, standing proud of the wall."""
        fr = _run(side, p0[0] / side.length, p1[0] / side.length)

        def outer(s, z):
            d = np.array([s - half, (z - self.spring) + 0.12])
            d = d / math.hypot(*d) * self.ring_w
            return s + d[0], min(z + d[1], -0.012)

        q0, q1 = outer(*p0), outer(*p1)
        add_face(model, [fr.world(s, -0.008, z) for s, z in
                         (p0, p1, q1, q0)], self.ring,
                 outward=np.array(fr.world(half, 1.0, 0.0)))


@dataclass(frozen=True)
class Columns:
    """Piers under the deck, `inset` from its sides, one to every
    `pitch` of a side: square ones, or round with `round_`."""
    half: float
    colour: RGB
    inset: float = 0.13
    pitch: float = ws.STRAIGHT
    round_: bool = False

    def build(self, model, plan, half_w):
        for side in plan.sides(half_w):
            if side.length < 0.35:
                continue
            n = max(1, round(side.length / self.pitch))
            for k in range(n):
                t = (k + 0.5) / n
                out = side.outward(t)
                c = side.point(t) - out * (self.inset + self.half)
                fr = Frame((-out[1], out[0]), origin=tuple(c))
                h = self.half
                poly = [(h * math.cos(a), h * math.sin(a)) for a in
                        np.arange(10) * math.tau / 10] if self.round_ else \
                    [(-h, -h), (h, -h), (h, h), (-h, h)]
                add_solid(model, [fr.world(*p, GROUND) for p in poly],
                          [fr.world(*p, -0.02) for p in poly], self.colour,
                          side_shader=render_coat(fr, self.colour),
                          smooth=self.round_)


@dataclass(frozen=True)
class Stem:
    """One pier under the middle of the tile, `foot` and `head` its
    half sizes along and across the way, widening from `neck` up."""
    foot: tuple[float, float]
    head: tuple[float, float]
    colour: RGB
    neck: float = -0.3

    def build(self, model, plan, half_w):
        if len(plan.edges) == 2:
            a, b = (np.array(edge_midpoint(e)) for e in plan.edges)
            mid = (a + b) / 2
            straight = math.hypot(*(a - b)) > 1.0
            # A sharp bend passes half-way to its corner.
            centre = mid if straight else mid / math.hypot(*mid) * 0.5
            fr, square = Frame(b - a, origin=tuple(centre)), False
        elif len(plan.edges) == 1:
            m = np.array(edge_midpoint(plan.edges[0]))
            fr, square = Frame(m, origin=tuple(m * 0.25)), False
        else:
            # Under the middle of the junction, off the tile's when its
            # ways leave on one side.
            mids = [edge_midpoint(e) for e in plan.edges] or [(0.0, 0.0)]
            fr, square = Frame((0.0, 1.0), origin=tuple(
                sum(m[k] for m in mids) / len(mids) for k in (0, 1))), True

        def ring(size, z):
            s, p = (size[1], size[1]) if square else size
            # Chamfered, so that light picks out the faces.
            c = 0.35 * min(s, p)
            return [fr.world(x, y, z) for x, y in (
                (s, -p + c), (s, p - c), (s - c, p), (-s + c, p),
                (-s, p - c), (-s, -p + c), (-s + c, -p), (s - c, -p))]

        coat = render_coat(fr, self.colour)
        rings = [ring(self.foot, GROUND), ring(self.foot, self.neck),
                 ring(self.head, -0.05)]
        for lo, hi in zip(rings, rings[1:]):
            add_solid(model, lo, hi, self.colour, side_shader=coat)


@dataclass(frozen=True)
class Legs:
    """A leg under each side where the way crosses the tile's edge, its
    other half the next tile's, and a cross-beam between them.  Of
    masonry of `block`s, of concrete, or a lattice of `steel`."""
    half: float
    colour: RGB
    beam_colour: RGB
    block: tuple[float, float] | None = None
    steel: bool = False
    top: float = -0.1

    def build(self, model, plan, half_w):
        for e in plan.edges:
            m = np.array(edge_midpoint(e))
            fr = Frame(-m, origin=tuple(m))
            for sign in (-1, 1):
                self._leg(model, fr, 0.0, sign * (half_w - self.half))
            add_block(model, fr, 0.0, 0.03, -half_w, half_w,
                      self.top, -0.03, self.beam_colour)
        if len(plan.edges) == 1:
            # `fr` is the frame of that edge; the dead end needs legs too.
            end = next(s for s in plan.sides(half_w) if s.end)
            for t in (0.0, 1.0):
                s, p = fr.local(*end.point(t))
                self._leg(model, fr, s - self.half,
                          p - math.copysign(self.half, p))

    def _leg(self, model, fr, s, p):
        h = self.half
        if not self.steel:
            shader = masonry(fr, self.colour, w=self.block[0],
                             h=self.block[1], vary=0.4, joint=0.75) \
                if self.block else render_coat(fr, self.colour)
            add_block(model, fr, s - h, s + h, p - h, p + h, GROUND, self.top,
                      self.colour, side_shader=shader)
            return
        corners = [(s - h, p - h), (s + h, p - h), (s + h, p + h),
                   (s - h, p + h)]
        zs = np.linspace(GROUND, self.top, 6)
        for (s0, p0), (s1, p1) in zip(corners, corners[1:] + corners[:1]):
            beam(model, fr.world(s0, p0, zs[0]), fr.world(s0, p0, zs[-1]),
                 0.014, self.colour)
            for k, (z0, z1) in enumerate(zip(zs, zs[1:])):
                a, b = ((s0, p0), (s1, p1))[::1 if k % 2 else -1]
                beam(model, fr.world(*a, z0), fr.world(*b, z1), 0.009,
                     self.colour)


@dataclass(frozen=True)
class Lattice:
    """A lattice girder along each side between the heights `bottom`
    and `top`, a panel every `pitch`, crossed once (`"warren"`) or
    twice (`"x"`).  `lean` lets the top chord start that far from the
    tile's edge, for a truss to each tile."""
    bottom: float
    top: float
    colour: RGB
    pitch: float = 0.14
    member: float = 0.011
    web: str = "warren"
    posts: bool = True
    lean: float = 0.0
    inset: float = 0.0
    shortest: float = 0.1

    def build(self, model, plan, half_w):
        for side in plan.sides(half_w - self.inset):
            if side.length < self.shortest or (self.lean and side.end):
                continue
            above = self.top > 0.02
            ts = side.nodes(self.pitch)
            n = len(ts) - 1

            def low(t):
                return (*side.point(t), self.bottom)

            def high(t):
                f = self.lean / side.length
                return (*side.point(f + t * (1 - 2 * f)), self.top)

            for k, (t0, t1) in enumerate(zip(ts, ts[1:])):
                layer = side.layer((t0 + t1) / 2) if above else "back"

                def bar(p, q, half=self.member):
                    beam(model, p, q, half, self.colour, layer)

                bar(low(t0), low(t1), self.member * 1.3)
                bar(high(t0), high(t1), self.member * 1.3)
                if self.posts or k == 0:
                    bar(low(t0), high(t0))
                if k == n - 1:
                    bar(low(t1), high(t1))
                if self.web == "x" or k % 2 == 0:
                    bar(low(t0), high(t1))
                if self.web == "x" or k % 2:
                    bar(high(t0), low(t1))


@dataclass(frozen=True)
class Portals:
    """Beams over the way between the tops of the lattices on its two
    sides, `z` high, at the fractions `at` of a straight or a bend."""
    z: float
    colour: RGB
    at: tuple[float, ...] = (0.2, 0.5, 0.8)
    half: float = 0.014
    depth: float = 0.05

    def build(self, model, plan, half_w):
        if len(plan.edges) != 2:
            return
        one, two = plan.sides(half_w)
        for t in self.at:
            a, b = one.point(t), two.point(1 - t)
            for z in (self.z, self.z - self.depth):
                beam(model, (*a, z), (*b, z), self.half, self.colour, "front")
            n = 6
            for k in range(n):
                p, q = (a + (b - a) * f for f in (k / n, (k + 1) / n))
                z0, z1 = (self.z, self.z - self.depth)[::1 if k % 2 else -1]
                beam(model, (*p, z0), (*q, z1), self.half * 0.6, self.colour,
                     "front")


@dataclass(frozen=True)
class Parapet:
    """Stone posts every `pitch` with iron panels between."""
    post: RGB
    panel: RGB
    height: float = 0.1
    pitch: float = 0.29
    half: float = 0.022
    kerb: RGB | None = None

    def build(self, model, plan, half_w):
        for side in plan.sides(half_w - self.half):
            if side.length < 0.1:
                continue
            strip(model, side, 0.0, 0.028, self.kerb or self.post,
                  thick=self.half, layer=None)
            ts = side.nodes(self.pitch)
            for t in ts:
                self._post(model, side, t)
            for t0, t1 in zip(ts, ts[1:]):
                self._panel(model, side, t0, t1)

    def _post(self, model, side, t):
        out, h = side.outward(t), self.half
        fr = Frame((-out[1], out[0]), origin=tuple(side.point(t)))
        layer = side.layer(t)
        add_block(model, fr, -h, h, -h, h, 0.0, self.height + 0.012,
                  self.post, layer)
        h *= 1.25
        add_block(model, fr, -h, h, -h, h, self.height + 0.012,
                  self.height + 0.026, self.post, layer)

    def _panel(self, model, side, t0, t1):
        layer = side.layer((t0 + t1) / 2)
        lo, hi = 0.036, self.height - 0.004

        def bar(f0, z0, f1, z1, half):
            a, b = (side.point(t0 + (t1 - t0) * f) for f in (f0, f1))
            beam(model, (*a, z0), (*b, z1), half, self.panel, layer)

        for z in (lo, hi):
            bar(0, z, 1, z, 0.008)
        for k in range(3):
            f0, f1 = k / 3, (k + 1) / 3
            bar(f1, lo, f1, hi, 0.006)
            bar(f0, lo, f1, hi, 0.005)
            bar(f0, hi, f1, lo, 0.005)


@dataclass(frozen=True)
class Rail:
    """A steel railing or guard rail: bars at the heights `bars` on a
    post every `pitch`, on a kerb.  `end` colours a dead end's, taken
    in turn."""
    colour: RGB
    post: RGB
    bars: tuple[float, ...] = (0.05, 0.095)
    pitch: float = 0.145
    half: float = 0.009
    kerb: RGB | None = None
    end: tuple[RGB, RGB] | None = None

    def build(self, model, plan, half_w):
        for side in plan.sides(half_w - 0.025):
            if side.length < 0.1:
                continue
            if self.kerb:
                strip(model, side, 0.0, 0.03, self.kerb, thick=0.03,
                      layer=None)
            stripes = self.end if side.end else None
            ts = side.nodes(0.08 if stripes else self.pitch)
            for k, (t0, t1) in enumerate(zip(ts, ts[1:])):
                layer = side.layer((t0 + t1) / 2)
                a, b = side.point(t0), side.point(t1)
                colour = stripes[k % 2] if stripes else self.colour
                for z in self.bars:
                    beam(model, (*a, z), (*b, z), self.half, colour, layer)
                if not stripes or k % 3 == 1:
                    m = (a + b) / 2
                    beam(model, (*m, 0.0), (*m, self.bars[-1]),
                         self.half * 0.9, self.post, layer)


@dataclass(frozen=True)
class Wall:
    """A solid wall on the deck's edge down to `foot`; `panels` colours
    it in turn, `back` those on the far side."""
    top: float
    colour: RGB
    foot: float = 0.0
    thick: float = 0.03
    far: tuple[RGB, ...] | None = None
    joint: float = 0.29

    def build(self, model, plan, half_w):
        for side in plan.sides(half_w):
            if side.length < 0.08:
                continue
            colours = self.far if self.far and \
                side.layer(0.5) == "back" else (self.colour,)
            strip(model, side, self.foot, self.top, self.colour,
                  shader=lambda fr: panelled(fr, colours, self.joint),
                  thick=self.thick, layer=None)


def panelled(fr: Frame, colours, joint):
    """Wall panels `joint` long in `colours` taken in turn, a dark joint
    between them.  Several colours are paint, those pak128 shows, so the
    shade of the side facing the camera is divided out."""
    table = np.array(colours, float)
    if len(colours) > 1:
        side = 1.0 if fr.v[1] < 0.0 else -1.0
        table /= face_shade((side * fr.v[0], side * fr.v[1], 0.0), AMBIENT)

    def shader(wx, wy, sx, sy):
        s, _ = fr.local(wx, wy)
        n = np.floor(s / joint + 1e-6).astype(int)
        rgb = table[n % len(table)]
        dark = (s / joint) % 1.0 < 0.07
        return np.clip(np.where(dark[:, None], rgb * 0.82, rgb), 0, 255), \
            np.ones(len(wx), bool)
    return shader


@dataclass(frozen=True)
class Shell:
    """A concrete shell over the way, from its foot under the deck's
    edge up: `profile` of `(half_w, z)`.  Between the heights of
    `windows`, pairs of profile fractions, it is open between ribs that
    take `rib` of every `pitch`."""
    profile: tuple[tuple[float, float], ...]
    colour: RGB
    windows: tuple[tuple[int, int], ...] = ()
    pitch: float = 0.29
    rib: float = 0.4

    def build(self, model, plan, half_w):
        lines = [plan.sides(w) for w, _ in self.profile]
        zs = [z for _, z in self.profile]
        for i, base in enumerate(lines[0]):
            n = max(1, round(lines[0][i].length / self.pitch))
            r = self.rib / 2
            # Half a rib at both ends of a panel.
            cuts = [(k + f) / n for k in range(n) for f in (0, r, 1 - r)]
            cuts.append(1.0)
            for j in range(len(zs) - 1):
                open_ = any(a <= j < b for a, b in self.windows)
                lo, hi = lines[j][i], lines[j + 1][i]
                for k, (t0, t1) in enumerate(zip(cuts, cuts[1:])):
                    if open_ and k % 3 == 1:
                        continue
                    self._facet(model, lo, hi, zs[j], zs[j + 1], t0, t1)

    def _facet(self, model, lo, hi, z0, z1, t0, t1):
        a, b = lo.point(t0), lo.point(t1)
        c, d = hi.point(t1), hi.point(t0)
        if min(math.hypot(*(b - a)), math.hypot(*(c - d))) < 1e-4 and \
                math.hypot(*(d - a)) < 1e-4:
            return
        layer = "back" if z1 <= 0.0 else lo.layer((t0 + t1) / 2)
        out = np.append(lo.outward((t0 + t1) / 2), 0.0)
        quad = [(*a, z0), (*b, z0), (*c, z1), (*d, z1)]
        mid = np.mean(quad, axis=0)
        # Its outside and, a little further in, its inside.
        n = np.cross(np.subtract(quad[1], quad[0]),
                     np.subtract(quad[3], quad[0]))
        if math.hypot(*n) < 1e-9:
            n = np.cross(np.subtract(quad[2], quad[1]),
                         np.subtract(quad[3], quad[1]))
        n = n / math.hypot(*n)
        n = n if dot(n, out + np.array((0.0, 0.0, 0.3))) > 0 else -n
        fr = Frame((-out[1], out[0]))
        coat = render_coat(fr, self.colour)
        add_face(model, quad, self.colour, layer, outward=mid - n,
                 shader=coat)
        inner = [tuple(np.subtract(q, n * 0.014)) for q in quad]
        add_face(model, inner, shade(self.colour, 0.86), layer,
                 outward=mid + n)


def shade(colour, k):
    return tuple(min(255, round(c * k)) for c in colour)


# --- The way ------------------------------------------------------------------

class Viaduct(wt.CrossSection):
    """`way`, a `CrossSection`, on a deck `half_w` wide either side,
    painted by `floor` (`(field, sx, sy) -> rgb`) where the way leaves it
    bare, or open where that is None.  Lit as the bridges and buildings
    are, for it is mostly walls, girders and piers."""
    ambient = AMBIENT

    def __init__(self, way: wt.CrossSection, half_w: float, parts, *,
                 floor=None):
        self.way, self.half_w, self.parts = way, half_w, parts
        self.floor = floor

    def paint_edges(self, model, edges) -> None:
        edges = tuple(edges)
        first = len(model.quads)
        if self.floor is not None:
            floor, half_w = self.floor, self.half_w

            def shader(wx, wy, sx, sy):
                f = ws.centreline_field(edges, wx, wy)
                return floor(f, sx, sy), f.d < half_w
            model.add_quad(ws.hex_cover_quad(0.004), (0, 0, 0), shader=shader)
        self.way.paint_edges(model, edges)
        relight(model, first)
        plan = Plan(edges)
        for part in self.parts:
            part.build(model, plan, self.half_w)


def relight(model, first: int) -> None:
    """Repaint the quads from `first` on, a way's, painted for the ways'
    camera, so that the structures' camera shows them alike."""
    for i in range(first, len(model.quads)):
        q = model.quads[i]
        a, b, _, d = (np.array(model.verts[v]) for v in q[:4])
        n = np.cross(b - a, d - a)
        size = math.hypot(*n)
        if size < 1e-12:
            continue
        n = n / size
        k = face_shade(n, HexCamera.ambient) / face_shade(n, AMBIENT)
        shader = None if q[7] is None else _scaled(q[7], k)
        model.quads[i] = (*q[:4], tuple(c * k for c in q[4]), *q[5:7],
                          shader, *q[8:])


def _scaled(shader, k):
    def at(*args):
        rgb, keep = shader(*args)
        return rgb * k, keep
    at.wants_z = getattr(shader, "wants_z", False)
    return at


@dataclass(frozen=True)
class Ballast:
    """A `Viaduct.floor` of gravel from side to side."""
    colour: RGB

    def __call__(self, f, sx, sy):
        n1, n2 = (ws.pixel_noise(sx, sy, k) for k in (1, 2))
        k = 0.9 + 0.16 * n1
        k = np.where(n2 < 0.06, k * 0.84, np.where(n2 > 0.95, k * 1.1, k))
        return np.clip(np.array(self.colour, float) * k[:, None], 0, 255)


# --- Bake ---------------------------------------------------------------------

def bake(tiers, root: Path) -> None:
    """The atlases and `.dat` image lines of `tiers`, `{name: Viaduct}`,
    with double ramps where the way on it has them.  `way_preview` shows
    them."""
    kws = {name: dict(has_double_slopes=tier.way.params.has_double_slopes,
                      lone=True, layers=back_front(DROP, DROP))
           for name, tier in tiers.items()}
    with ProcessPoolExecutor() as pool:
        done = [pool.submit(bake_way_atlases, tier, out_dir=root, name=name,
                            **kws[name]) for name, tier in tiers.items()]
        for job in done:
            job.result()
    for name, kw in kws.items():
        rewrite_images(root / f"{name}.dat",
                       {name: dat_image_lines(name, **kw)})
