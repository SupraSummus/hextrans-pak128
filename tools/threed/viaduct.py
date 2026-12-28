"""Ways on viaducts and bridges: a way surface, the deck it lies on, and
what stands beside it and carries it.

`Viaduct` is a `CrossSection`: it paints the way it carries at z=0,
as on the ground, so the two meet, and builds its parts along the
sides of the deck.  A tile of an elevated way lies two height steps over
the ground, one of a bridge (`bridge.py`) as its `Lie` says, on a climb
perhaps; a part sees the heights through the `Plan`.

A side is the line at some half-width from the centreline between two
edges the way leaves through (`way_surface.centreline_field`'s `d = w`),
found here as a polyline: `Plan.sides(w)` gives the same sides at every
`w`, so a part may join lines at several, as the shell of a tube does.
A part spaces its members in whole numbers along a side, which starts
and ends on the tile's edge, so they meet the neighbour's.

What stands above the deck on the camera's side of it goes to the
"front" layer, drawn over the vehicles.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, NamedTuple, Protocol

import numpy as np

from . import way_surface as ws
from . import way_topology as wt
from .building_kit import AMBIENT
from .frame import Frame
from .hex_synth import hash_noise01
from .render import (
    ELEV, LIT, PIXELS_PER_UNIT, SQUARE_VIEW, HexCamera, Model, cross,
    engine_z_per_step, face_shade, quad_normal)
from .snow import on_bar
from .solids import add_block, add_face, add_solid, ngon
from .special_colours import OWNER, PLAYER
from .stonework import TRIM, PLINTH, Stone
from .textures import render_coat
from .way import (
    HEX_CORNERS, HEX_EDGES, HEX_OPPOSITE_EDGE, edge_midpoint, edge_unit_dir)
from .way_bake import back_front

RGB = tuple[int, int, int]

# The owner's colours, as light and as dark as pak128 has them in this
# light: steel, its darker members and the panels of a parapet.
STEEL, STEEL_DARK = PLAYER[0][5], PLAYER[0][4]
STEEL_FAR = PLAYER[0][3]    # seen from inside, through a frame
RAILING = PLAYER[0][6]

# The deck's height over the ground, pak128's `way_height_clearance`
# of two steps, in pixels of the image.
DROP = 32
LAYERS = back_front(DROP, DROP)
STEP = engine_z_per_step(1)

# On pak128's square grid: the direction to its camera, and the height of
# a step, 16 px, in shares of that on the hexes.
SQUARE_TO_CAMERA = tuple(SQUARE_VIEW.to_camera()[:2])
SQUARE_STEP = 16 / (PIXELS_PER_UNIT * math.cos(ELEV)) / STEP

ARC_STEPS = 16


@dataclass
class Side:
    """One side of the deck, a polyline from tile edge to tile edge
    with the deck on its left; `end` closes a dead end instead."""
    pts: np.ndarray
    end: bool = False
    to_camera: tuple[float, float] = (0.0, -1.0)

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
        out, to = self.outward(t), self.to_camera
        return "front" if out[0] * to[0] + out[1] * to[1] > 1e-6 else "back"

    def nodes(self, pitch):
        n = max(1, round(self.length / pitch))
        return [k / n for k in range(n + 1)]

    @property
    def curved(self):
        return len(self.pts) > 2


LOWEST = 0.14       # deck over the ground that stands on bents


class Lie(NamedTuple):
    """How high the deck and the ground lie at the two ends of a straight,
    linearly between, in height steps over the plane the engine draws the
    image on, and where along it `piers` stand, from 0 to 1: at every end of
    an elevated way, in the middle of a span and under the end of a
    bridge.  They reach up to `head` under the deck; a pillar the engine
    draws without one, to the foot of the next."""
    deck: tuple[int, int] = (0, 0)
    ground: tuple[int, int] = (-2, -2)
    piers: tuple[float, ...] = (0.0, 1.0)
    head: float = -0.05


class Plan:
    """The deck of the way through `edges`.  `ends` has the middle of
    each and the direction of the tile's side there, `axis` is the frame of
    a straight from the middle of the tile to the second of its `edges`,
    `reach` away.  `ground` says how far down the ground lies, and `lands`
    whether it is the last tile of a bridge, with that at the second end."""
    to_camera = (0.0, -1.0)
    step = STEP

    def __init__(self, edges, lie: Lie = Lie()):
        self.edges = sorted(
            edges, key=lambda e: math.atan2(*edge_midpoint(e)[::-1]))
        self.ends = [(np.array(edge_midpoint(e)), np.array(edge_unit_dir(e)))
                     for e in self.edges]
        self.way = tuple(edges)
        first = edge_midpoint(edges[0] if edges else "S")
        second = edge_midpoint(edges[1]) if len(edges) > 1 else \
            (-first[0], -first[1])
        self._lay(lie, first, second)

    def _lay(self, lie, first, second) -> None:
        self.lie, self.pier = lie, lie.piers[0]
        self.lands = lie.piers == (1.0,)
        self.ground = STEP * min(g - d for g, d in zip(lie.ground, lie.deck))
        self.axis = Frame(np.subtract(second, first))
        self.reach = math.dist(first, second) / 2

    def _at(self, ends, x, y):
        s, _ = self.axis.local(x, y)
        t = (s + self.reach) / (2 * self.reach)
        return ends[0] + t * (ends[1] - ends[0])

    def deck_at(self, x, y):
        """The height of the deck over the plane of the image."""
        return self.step * self._at(self.lie.deck, x, y)

    def land_at(self, x, y):
        """That of the ground."""
        return self.step * self._at(self.lie.ground, x, y)

    def climb(self, x, y):
        """The height of the deck from that at its second end, as the parts
        count it."""
        return STEP * (self._at(self.lie.deck, x, y) - self.lie.deck[1])

    def ground_at(self, x, y):
        """The height of the ground from the deck, as the parts count it."""
        return STEP * (self._at(self.lie.ground, x, y)
                       - self._at(self.lie.deck, x, y))

    def piers(self, half: float) -> list[Frame]:
        """The middles of the piers, `half` long either way, `s` along the
        way: the one under the end of a bridge ends with it."""
        if self.lie.piers == (0.0, 1.0):
            return [Frame(-m, origin=tuple(m)) for m, _ in self.ends] \
                or [self.axis]
        s = (2 * self.pier - 1) * self.reach - half * self.lands
        return [Frame(self.axis.u, self.axis.world(s, 0.0, 0.0)[:2])]

    def rows(self, half: float, apart: float) -> list[Frame]:
        """The middles of bents `half` long either way, a whole number to
        the tile about `apart` along it, one where the pier stands; none
        where the deck is `LOWEST` over the ground or less."""
        (pier, *other), length = self.piers(half), 2 * self.reach
        n = max(1, round(length / apart))
        foot, _ = self.axis.local(*pier.origin)
        at = [Frame(self.axis.u, self.axis.world(
            (foot - k * length / n + self.reach) % length - self.reach,
            0.0, 0.0)[:2]) for k in range(n)]
        at += [Frame(self.axis.u, fr.origin) for fr in other]
        return [fr for fr in at if self.ground_at(*fr.origin) <= -LOWEST]

    def within(self, fr: Frame, line) -> list:
        """What of the closed `line` of `(s, p)` points of `fr` lies on the
        tile: of a pier on its edge the next tile draws the other half."""
        for e in HEX_EDGES:
            x, y = edge_midpoint(e)
            line = clipped(line, lambda q: x * x + y * y - sum(
                c * d for c, d in zip(fr.world(*q, 0.0), (x, y))))
        return line

    def shows(self, fr: Frame, a, b) -> bool:
        """Whether the camera sees the wall from `a` to `b`, `(s, p)` points
        of `fr`, that a solid has on its left."""
        ds, dp = b[0] - a[0], b[1] - a[1]
        out = fr.world(dp, -ds, 0.0)
        return (out[0] - fr.origin[0]) * self.to_camera[0] \
            + (out[1] - fr.origin[1]) * self.to_camera[1] > 1e-6

    def onward(self, side: "Side", ts: list) -> list:
        """The fractions `ts` of a side in the order they come in from the
        first end of a straight to the second."""
        u = side.point(1.0) - side.point(0.0)
        back = len(self.ends) == 2 and \
            u[0] * self.axis.u[0] + u[1] * self.axis.u[1] < 0.0
        return ts[::-1] if back else ts

    def field(self, px, py) -> ws.Field:
        return ws.centreline_field(self.way, px, py)

    def cover(self, w, z):
        """A quad at the height `z` that the deck lies in."""
        return ws.hex_cover_quad(z)

    def lay(self, way, model) -> None:
        way.paint_edges(model, self.way)

    def sides(self, w) -> list[Side]:
        if not self.edges:
            a = np.arange(13) * math.tau / 12
            return [Side(w * np.stack([np.cos(a), np.sin(a)], 1), end=True)]
        if len(self.edges) == 1:
            (m, along), = self.ends
            back = -m / math.hypot(*m) * w
            ring = [m + along * w, back + along * w,
                    back - along * w, m - along * w]
            return [Side(np.array(ring[k:k + 2]), end=k == 1)
                    for k in range(3)]
        loop = self.edges
        return [self._side(a, b, w)
                for a, b in zip(loop, loop[1:] + loop[:1])]

    def through(self, w) -> list[Side]:
        """The sides of what leaves a dead end open."""
        return [s for s in self.sides(w) if not s.end]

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


class Terminus(Plan):
    """The deck of a way that runs on over the middle of the tile: through
    one edge it lies over the whole tile and is closed at the far edge, and
    through none it lies north to south and is closed at both.  A line lies
    as far in from its ends as from its sides, `half_w` from the centreline,
    and none passes the edge of the tile."""

    def __init__(self, edges, lie: Lie, half_w: float):
        near = edges[0] if edges else "S"
        super().__init__((near, HEX_OPPOSITE_EDGE[near]), lie)
        self.joined = tuple(edges) or self.way
        self.half_w = half_w

    def lay(self, way, model) -> None:
        way.paint_edges(model, self.joined)

    def sides(self, w) -> list[Side]:
        lone = len(self.joined) == 2
        far = self.reach - max(self.half_w - w, 0.0)
        near = -far if lone else -self.reach
        ring = [np.array(self.axis.world(s, p, 0.0)[:2]) for s, p in (
            (near, -w), (far, -w), (far, w), (near, w), (near, -w))]
        return [Side(np.array(ring[k:k + 2]), end=k % 2 == 1)
                for k in range(3 + lone)]

    def through(self, w) -> list[Side]:
        return super().sides(w)


class Straight(Plan):
    """The deck of the way along a `StraightPath` on pak128's square grid
    (`square_diff`)."""
    to_camera = SQUARE_TO_CAMERA
    step = SQUARE_STEP * STEP

    def __init__(self, path: wt.StraightPath, lie: Lie = Lie()):
        self.path = path
        self._lay(lie, path.start, path.end)
        self.ends = [(np.array(p), np.array(cap)) for p, cap in
                     ((path.start, path.cap_a), (path.end, path.cap_b))]

    def within(self, fr, line):
        """All of it: pak128 draws a pier on the edge whole."""
        return line

    def field(self, px, py):
        return ws.straight_field(self.path, px, py)

    def cover(self, w, z):
        return [(*side.point(t), z)
                for side in self.sides(w) for t in (0.0, 1.0)]

    def lay(self, way, model) -> None:
        way.paint_straight(model, self.path)

    def sides(self, w):
        (a, u), (b, v) = self.ends
        u, v = (c if c[0] * (b - a)[1] - c[1] * (b - a)[0] > 0 else -c
                for c in (u, v))
        return [Side(np.array(pts), to_camera=self.to_camera) for pts in (
            [a + w * u, b + w * v], [b - w * v, a - w * u])]


# --- Solids -------------------------------------------------------------------

def beam(model: Model, p0, p1, half, colour, layer="back") -> None:
    """A square bar `2 * half` thick between two world points."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    if math.hypot(*d) < 1e-6:
        return
    u = cross(d, (0.0, 0.0, 1.0))
    if math.hypot(*u) < 1e-6:
        u = np.array((1.0, 0.0, 0.0))
    u = half * u / math.hypot(*u)
    v = cross(d, u)
    v = half * v / math.hypot(*v)
    ring = [u + v, u - v, -u - v, -u + v]
    add_solid(model, [tuple(p0 + r) for r in ring],
              [tuple(p1 + r) for r in ring], colour, layer,
              material=on_bar(p0, p1))


def _run(side: Side, t0, t1) -> Frame:
    """Frame along the side from `t0` to `t1`, `s` counted from the
    side's start, so a pattern runs on from piece to piece."""
    a, b = side.point(t0), side.point(t1)
    u = (b - a) / math.hypot(*(b - a))
    return Frame(u, origin=tuple(a - u * t0 * side.length))


def strip(model, side: Side, bottom, top, colour, *, shader=None, thick=0.0,
          pitch=0.09, layer="back", material=None) -> None:
    """A wall along the whole side between the heights `bottom(t)` and
    `top(t)`, functions of the fraction along it or numbers, `thick`
    inwards.  `shader(frame)` makes its shader; its faces, but for the
    top, are of `material`."""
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
        add_face(model, out, colour, lay, shader=sh, material=material,
                 outward=np.array(fr.world((a + b) / 2, 1.0, 0.0)))
        if thick:
            inn = [fr.world(s, thick, z) for s, z in (
                (a, lo(t0)), (b, lo(t1)), (b, hi(t1)), (a, hi(t0)))]
            mid = np.mean(out + inn, axis=0)
            add_face(model, inn, colour, lay, shader=sh, outward=mid,
                     material=material)
            add_face(model, [out[3], out[2], inn[2], inn[3]], colour, lay,
                     outward=mid)


# --- Parts --------------------------------------------------------------------

class Part(Protocol):
    """What stands along, on or under a deck `half_w` wide either side of
    the way, whose top is z=0.  It climbs with the deck, but one that is
    `level` lies at the height of the deck's second end all along."""
    def build(self, model: Model, plan: Plan, half_w: float) -> None: ...


# How far the walls reach over the edge of the deck, so that no pixel
# between the two stays open.
LAP = 0.006


@dataclass(frozen=True)
class Slab:
    """The edge of the deck, `depth` high."""
    depth: float
    colour: RGB

    def build(self, model, plan, half_w):
        for side in plan.sides(half_w):
            strip(model, side, -self.depth, LAP, self.colour,
                  shader=lambda fr: render_coat(fr, self.colour))


def sunk(wall, edges):
    """`wall` with panels let into it.  `edges(x, y, z)` gives, for
    each panel, how far a point lies in from each of its edges, those
    that catch the light last."""
    def shader(wx, wy, sx, sy, wz):
        rgb, keep = wall(wx, wy, sx, sy, wz)
        for dark, light in edges(wx, wy, wz):
            dark, light = (np.minimum.reduce(e) for e in (dark, light))
            rim = np.minimum(dark, light)
            rgb = np.where(((rim > 0) & (rim < 0.018))[:, None],
                           rgb * np.where(dark < light, 0.4, 1.35)[:, None],
                           rgb)
        return rgb, keep
    shader.wants_z = True
    return shader


@dataclass(frozen=True)
class Panels:
    """What a wall is divided into, one every `pitch` between ribs `rib`
    either way: sunk into it, or filled flush with another stone, `of`."""
    pitch: float
    rib: float
    of: Stone | None = None

    def let(self, wall, fr: Frame, edges):
        """`wall` with panels where `edges` says, as in `sunk`."""
        if not self.of:
            return sunk(wall, edges)
        fill = self.of.coat(fr)

        def shader(wx, wy, sx, sy, wz):
            rgb, keep = wall(wx, wy, sx, sy, wz)
            other, _ = fill(wx, wy, sx, sy, wz)
            for dark, light in edges(wx, wy, wz):
                inside = np.minimum.reduce((*dark, *light)) > 0
                rgb = np.where(inside[:, None], other, rgb)
            return rgb, keep
        shader.wants_z = True
        return shader

    def bays(self, fr: Frame, length: float, plan):
        """`edges` of a row along a wall `length` long from the ground up
        to the deck."""
        bay = length / max(1, round(length / self.pitch))

        def edges(x, y, z):
            s, _ = fr.local(x, y)
            foot = z - plan.ground_at(x, y) - 0.05
            yield (-0.06 - z, s % bay - self.rib), \
                (foot, bay - self.rib - s % bay)
        return edges


SUNK = Panels(1 / 3, 0.085)


@dataclass(frozen=True)
class Arcade:
    """One arch to a side, from pier to pier (`Plan.pier`), which are
    `pier` long either side of their middle: a wall of `stone` down from
    the deck.  Masonry stands on a plinth and has a ring of dressed stones
    round the arch; concrete has one of its `panels` in each spandrel.  The
    wall that closes a dead end is a pier: two feet `leg` wide, which are of
    `feet` if not of the same stone, and open between them unless `closed`
    by a wall a little behind."""
    stone: Stone
    pier: float = 0.115
    crown: float = -0.13
    foot: float = 0.07
    ring_w: float = 0.08
    leg: float = 0.25
    feet: Stone | None = None
    closed: bool = False
    panels: Panels | None = None

    def build(self, model, plan, half_w):
        spring = plan.ground + self.foot
        sides = plan.sides(half_w)
        for side in sides:
            soffit = self._soffit(side, plan, spring)
            self._wall(model, side, soffit, spring, plan)
            if soffit and self.stone.coursed:
                self._plinths(model, side, plan)
        if plan.pier:
            (a, _), (b, _) = plan.ends
            piers = [(Frame(b - a, origin=tuple((a + b) / 2)), -self.pier)]
        else:
            at = [(m, -m) for m, _ in plan.ends]
            at += [(side.point(0.5), at[0][0] - side.point(0.5))
                   for side in sides if side.end and len(at) == 1]
            piers = [(Frame(u, origin=tuple(m)), 0.0) for m, u in at]
        for fr, s in piers:
            self._pier(model, fr, s, half_w, plan.ground)
        if len(plan.ends) == 2:
            self._vault(model, [s for s in sides if not s.end], plan, spring)

    def _soffit(self, side, plan, spring):
        """The height of the arch over a fraction of the side, or None if
        that is too short for one."""
        length, (middle, foot) = side.length, self._foot(side, plan)
        reach = length / 2 - foot
        if not plan.ends or reach < 0.1:
            return None

        def at(t):
            off = (t - middle) % 1.0
            x = abs(off - 0.5) * length / reach
            if side.end and not self.stone.coursed and x < 1.0:
                return self.crown
            return spring + (self.crown - spring) * math.sqrt(1 - x * x) \
                if x < 1.0 else plan.ground
        return at

    def _foot(self, side, plan):
        """Where along the side the wall comes down, as a fraction, and
        how far it reaches either way."""
        return (0.0, self.leg) if side.end else (plan.pier, self.pier)

    def _wall(self, model, side, soffit, spring, plan):
        if soffit is None:
            strip(model, side, spring - self.foot, LAP, self.stone.colour,
                  shader=self.stone.coat)
            return
        cuts = self._cuts(side, soffit)
        for t0, t1 in zip(cuts, cuts[1:]):
            fr = _run(side, t0, t1)
            a, b = t0 * side.length, t1 * side.length
            eps = 1e-6
            add_face(model, [
                fr.world(a, 0.0, soffit(t0 + eps)),
                fr.world(b, 0.0, soffit(t1 - eps)),
                fr.world(b, 0.0, LAP), fr.world(a, 0.0, LAP)],
                self.stone.colour, shader=self._coat(fr, side, soffit, plan),
                outward=np.array(fr.world((a + b) / 2, 1.0, 0.0)))

    def _cuts(self, side, soffit):
        """Fractions of the side, close together where the arch is steep."""
        ts = [k / 400 for k in range(401)]
        out = [0.0]
        for t, u in zip(ts, ts[1:]):
            if abs(soffit(u) - soffit(out[-1])) > 0.02 or \
                    (u - out[-1]) * side.length > 0.09:
                out += [t] if t > out[-1] else []
        return out + [1.0]

    def _coat(self, fr, side, soffit, plan):
        """The wall's stone, the ring along the arch and the panels."""
        length, stone = side.length, self.stone.coat(fr)
        if side.end:
            return stone
        # The arch as a polyline, for the distance to it.
        ts = np.linspace(0.0, 1.0, 97)
        curve = np.array([(t * length, soffit(t)) for t in ts])
        ring, w = np.array(TRIM, float), self.ring_w
        pier = plan.pier * length

        def over_arch(s, z):
            return np.sqrt(np.min((s[:, None] - curve[:, 0]) ** 2
                                  + (z[:, None] - curve[:, 1]) ** 2, axis=1))

        def spandrels(x, y, z):
            """One on either side of a pier, along the arch."""
            s, _ = fr.local(x, y)
            off = (s - pier + length / 2) % length - length / 2
            top, arch = -0.06 - z, over_arch(s, z) - 0.08
            near = np.abs(off) - 0.75 * self.pier
            yield (top, np.where(off > 0, near, 1.0)), \
                (arch, np.where(off > 0, 1.0, near))

        if self.panels:
            return self.panels.let(stone, fr, spandrels)

        def shader(wx, wy, sx, sy, wz):
            rgb, keep = stone(wx, wy, sx, sy, wz)
            s, _ = fr.local(wx, wy)
            stones = ring * (0.94 + 0.1 * ws.pixel_noise(sx, sy, 3))[:, None]
            return np.where((over_arch(s, wz) < w)[:, None], stones, rgb), keep
        shader.wants_z = True
        return shader

    def _plinths(self, model, side, plan):
        spring = plan.ground + self.foot
        middle, foot = self._foot(side, plan)
        at = middle * side.length
        for a, b in ((at - foot, at + foot),
                     (at + side.length - foot, at + side.length)):
            a, b = max(a, 0.0), min(b, side.length)
            if b - a < 0.01:
                continue
            fr = _run(side, a / side.length, b / side.length)
            for lo, hi, out, colour, shader in (
                    (plan.ground, spring - 0.022, 0.006, PLINTH.colour,
                     PLINTH.coat(fr)),
                    (spring - 0.022, spring, 0.014, TRIM, None)):
                add_face(model, [fr.world(a, -out, lo), fr.world(b, -out, lo),
                                 fr.world(b, -out, hi), fr.world(a, -out, hi)],
                         colour, shader=shader,
                         outward=np.array(fr.world(a, 1.0, 0.0)))

    def _pier(self, model, fr, s, half_w, ground):
        """The two feet of the pier across the way, one under either
        wall: their flanks show through the arch."""
        w, stone = half_w - 0.004, self.feet or self.stone
        for a, b in ((-w, self.leg - w), (w - self.leg, w)):
            add_block(model, fr, s, self.pier, a, b, ground, -0.02,
                      stone.colour, side_shader=stone.coat(fr))
        if self.closed:
            add_block(model, fr, s + 0.02, self.pier - 0.02, self.leg - w,
                      w - self.leg, ground, -0.02, self.stone.colour,
                      side_shader=self.stone.coat(fr))

    def _vault(self, model, sides, plan, spring):
        """The underside of the arch."""
        one, two = sides
        under, over = (self._soffit(side, plan, spring) for side in sides)
        if not (under and over):
            return
        ts = [k / 24 for k in range(25)]
        for t0, t1 in zip(ts, ts[1:]):
            if min(under(t0), under(t1)) <= plan.ground:
                continue
            p, q = (np.append(one.point(t), under(t)) for t in (t0, t1))
            r, s = (np.append(two.point(1 - t), under(t)) for t in (t1, t0))
            add_face(model, [p, q, r, s], shade(self.stone.colour, 0.8),
                     outward=np.array((0.0, 0.0, 9.0)))


def upright(model, plan, fr: Frame, line, colour, shader=None) -> None:
    """The walls of a pier over the closed `line` of `(s, p)` points of
    `fr`, anticlockwise: those that show and no lid, for the engine stands
    the pillars of a bridge on one another and draws the lower one last."""
    line = plan.within(fr, line)
    for a, b in zip(line, line[1:] + line[:1]):
        if plan.shows(fr, a, b):
            add_face(model, [fr.world(*a, plan.ground),
                             fr.world(*b, plan.ground),
                             fr.world(*b, plan.lie.head),
                             fr.world(*a, plan.lie.head)],
                     colour, shader=shader)


@dataclass(frozen=True)
class Pier:
    """Columns in a row across the way where the piers stand
    (`Plan.piers`), one at each of `at` from the centreline: `half` either
    way along and across, its corners `cut` off so far along either face,
    or round of the radius `half[0]`."""
    half: tuple[float, float]
    stone: Stone
    at: tuple[float, ...] = (0.0,)
    round_: bool = False
    cut: float = 0.0

    def build(self, model, plan, half_w):
        h, w = self.half
        a, b = h - self.cut, w - self.cut
        line = ngon(0.0, 0.0, h, 16) if self.round_ else \
            [(-a, -w), (a, -w), (h, -b), (h, b),
             (a, w), (-a, w), (-h, b), (-h, -b)]
        for fr in plan.piers(h):
            for at in self.at:
                upright(model, plan, fr, [(s, at + p) for s, p in line],
                        self.stone.colour, self.stone.coat(Frame(fr.u)))


@dataclass(frozen=True)
class Towers:
    """Lattice legs under either edge of the deck, `at` from the centreline
    and `half` either way, in rows about `apart`."""
    at: float
    half: float
    colour: RGB
    pitch: float = 0.18
    member: float = 0.0085
    apart: float = 2.0

    def build(self, model, plan, half_w):
        h = self.half
        for fr in plan.rows(h, self.apart):
            for p in (-self.at, self.at):
                tower(model, plan, fr, (0.0, p), (h, h),
                      plan.lie.head, self.colour, pitch=self.pitch, web="x",
                      half=self.member, thin=self.member)


@dataclass(frozen=True)
class Abutment:
    """A solid between the ground and the deck, on a plinth with a band of
    dressed stone if it is of masonry, with `panels` in its sides, and one
    from post to post in the wall across the way if they are filled."""
    stone: Stone
    panels: Panels | None = None

    def build(self, model, plan, half_w):
        r, w, wall = plan.reach, half_w, self._coat(plan)
        corners = [(-r, -w), (r, -w), (r, w), (-r, w)]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            (ax, ay, _), (bx, by, _) = (plan.axis.world(*q, 0.0)
                                        for q in (a, b))
            fr = Frame((bx - ax, by - ay), origin=(ax, ay))
            length, panels, shader = math.dist(a, b), self.panels, wall
            if panels and a[0] == b[0]:
                panels = panels.of and replace(panels, pitch=length, rib=0.1)
            if panels:
                shader = panels.let(wall, fr, panels.bays(fr, length, plan))
            add_face(model, [fr.world(s, 0.0, z) for s, z in (
                (0.0, plan.ground), (length, plan.ground),
                (length, LAP), (0.0, LAP))], self.stone.colour,
                shader=shader, outward=plan.axis.world(0.0, 0.0, 0.0))

    def _coat(self, plan):
        wall, foot = (s.coat(plan.axis) for s in (self.stone, PLINTH))
        if not self.stone.coursed:
            return wall
        trim = np.array(TRIM, float)

        def shader(wx, wy, sx, sy, wz):
            over = wz - plan.ground_at(wx, wy)
            rgb, keep = wall(wx, wy, sx, sy, wz)
            low, _ = foot(wx, wy, sx, sy, wz)
            rgb = np.where((over < 0.07)[:, None], trim, rgb)
            return np.where((over < 0.045)[:, None], low, rgb), keep
        shader.wants_z = True
        return shader


@dataclass(frozen=True)
class Trestle:
    """Timber bents across the deck about `apart`, `n_posts` round posts
    under a cap beam."""
    n_posts: int = 5
    colour: RGB = (142, 120, 74)
    cap: RGB = (86, 68, 28)
    apart: float = 0.5
    half: float = 0.028

    def build(self, model, plan, half_w):
        h, w = self.half, half_w
        for fr in plan.rows(h, self.apart):
            for i in range(self.n_posts):
                p = (w - h) * (2 * i / (self.n_posts - 1) - 1)
                upright(model, plan, fr, ngon(0.0, p, h, 8), self.colour)
            add_block(model, fr, -h - 0.006, h + 0.006, -w, w, -0.1, -0.068,
                      self.cap)


@dataclass(frozen=True)
class Stem:
    """One pier under the middle of the tile, `foot` and `head` its
    half sizes along and across the way, widening from `neck` up."""
    foot: tuple[float, float]
    head: tuple[float, float]
    colour: RGB
    neck: float = -0.3

    def build(self, model, plan, half_w):
        mids = [m for m, _ in plan.ends]
        if len(mids) == 2:
            a, b = mids
            mid = (a + b) / 2
            straight = math.hypot(*mid) < 0.45
            # A sharp bend passes half-way to its corner.
            centre = mid if straight else mid / math.hypot(*mid) * 0.5
            fr, square = Frame(b - a, origin=tuple(centre)), False
        elif len(mids) == 1:
            m, = mids
            fr, square = Frame(m, origin=tuple(m * 0.25)), False
        else:
            # Under the middle of the junction, off the tile's when its
            # ways leave on one side.
            mids = mids or [(0.0, 0.0)]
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
        rings = [ring(self.foot, plan.ground), ring(self.foot, self.neck),
                 ring(self.head, -0.05)]
        for lo, hi in zip(rings, rings[1:]):
            add_solid(model, lo, hi, self.colour, side_shader=coat)


@dataclass(frozen=True)
class Legs:
    """A beam across the way where it crosses the tile's edge, `out` from
    the middle, and a leg under either end of it, of `stone` or a lattice
    of steel of that colour.  The legs at an edge are those of the tile
    behind it, as in pak128: a tile further to the front is drawn later
    and would cover them, and one's own behind the far edge would show
    over the next deck."""
    half: float
    stone: Stone | RGB
    beam_colour: RGB
    top: float = -0.06
    out: float = 0.49
    split: bool = False

    def build(self, model, plan, deck_w):
        half_w = self.out
        for m, _ in plan.ends:
            fr = Frame(-m, origin=tuple(m))
            near = m @ np.array(plan.to_camera) > 0
            for sign in (-1, 1) if near or self.split else ():
                self._leg(model, fr, (1 - 0.5 * self.split) * self.half,
                          sign * (half_w - self.half), plan)
            add_block(model, fr, 0.0, 0.03, -half_w, half_w,
                      self.top, 0.0, self.beam_colour)
        if len(plan.ends) == 1:
            # `fr` is the frame of that edge; the dead end needs legs too.
            end = next(s for s in plan.sides(deck_w) if s.end)
            s, _ = fr.local(*end.point(0.5))
            for sign in (-1, 1):
                self._leg(model, fr, s - self.half,
                          sign * (half_w - self.half), plan)
            add_block(model, fr, s - 0.03, s, -half_w, half_w, self.top, 0.0,
                      self.beam_colour)

    def _leg(self, model, fr, s, p, plan):
        h, ground = self.half, plan.ground
        if isinstance(self.stone, Stone):
            add_block(model, fr, s - h, s + h, p - h, p + h, ground, self.top,
                      self.stone.colour, side_shader=self.stone.coat(fr))
            return
        # Across the way a half tower is two panels wide.
        d = h / 2 if self.split else h
        tower(model, plan, fr, (s, p), (d, h), self.top, self.stone,
              pitch=3.0 * d, web="warren", half=0.014, thin=0.012,
              abreast=1 + self.split)


def tower(model, plan, fr: Frame, at, half_size, top, colour, *, pitch, web,
          half, thin, abreast=1) -> None:
    """A lattice leg from the ground to `top`, `half_size` either way along
    and across the way round `at` in `fr`, a panel about every `pitch` up
    and across the way so many `abreast`.  The sides seen from inside,
    through it, are darker."""
    (s, p), (ds, dp) = at, half_size
    line = [(s - ds, p - dp), (s + ds, p - dp), (s + ds, p + dp),
            (s - ds, p + dp)]
    zs = np.linspace(plan.ground, top, 1 + max(
        1, round((top - plan.ground) / pitch)))
    for a, b in zip(line, line[1:] + line[:1]):
        steel = colour if plan.shows(fr, a, b) else STEEL_FAR
        n = abreast if a[0] == b[0] else 1
        posts = [[fr.world(*q, z) for z in zs]
                 for q in np.linspace(a, b, n + 1)]
        for c, d in zip(posts, posts[1:]):
            lattice(model, c, d, web, half, thin, steel, "back")


def lattice(model, a, b, web: str, half, thin, colour, layer) -> None:
    """A flat lattice between two chords given as their nodes: both, a post
    at each pair of nodes and across each panel a diagonal, `thin`, in a
    zigzag (`"warren"`) or two (`"x"`).  `layer` is that of all of it or a
    list, a panel each."""
    panels = len(a) - 1
    layers = [layer] * panels if isinstance(layer, str) else layer
    for chord in (a, b):
        for p, q, lay in zip(chord, chord[1:], layers):
            beam(model, p, q, half, colour, lay)
    for p, q, lay in zip(a, b, [*layers, layers[-1]]):
        beam(model, p, q, half, colour, lay)
    for k, lay in enumerate(layers):
        for p, q, odd in ((a, b, 0), (b, a, 1)):
            if web == "x" or k % 2 == odd:
                beam(model, p[k], q[k + 1], thin, colour, lay)


@dataclass(frozen=True)
class Lattice:
    """A lattice girder along each side between the heights `bottom` and
    `top`, a panel every `pitch` with the `web` of `lattice`.  Of its nodes
    from end to end those in the slice `full` have the whole height, and
    over the panel before and after them a bar leans from the chord at the
    deck to the other.  From side to side that other chord is `tied` by a
    bar at either end, or `braced` by a lattice all along, but on a lone
    tile there are no two sides to brace, and nothing stands."""
    bottom: float
    top: float
    colour: RGB
    pitch: float = 0.25
    web: str = "warren"
    member: float = 0.012
    thin: float = 0.01
    full: tuple[int | None, int | None] = (0, None)
    inset: float = 0.012
    shortest: float = 0.1
    braced: bool = False
    tied: bool = False

    def build(self, model, plan, half_w):
        if self.braced and not plan.ends:
            return
        half_w -= self.inset
        near, far = sorted((self.bottom, self.top), key=abs)
        for side in plan.sides(half_w):
            if side.length >= self.shortest:
                self._girder(model, side, plan, near, far)
        across = [((*p, far), (*q, far)) for p, q in
                  crossways(plan, half_w, self.pitch)[slice(*self.full)]]
        for p, q in across[:1] + across[-1:] if self.tied else ():
            beam(model, p, q, self.member, self.colour)
        if self.braced and across:
            lattice(model, *zip(*across), "x", self.member, self.thin,
                    self.colour, "front")

    def _girder(self, model, side, plan, near, far):
        ts = plan.onward(side, side.nodes(self.pitch))
        layers = [side.layer((t0 + t1) / 2) if self.top > 0.02 else "back"
                  for t0, t1 in zip(ts, ts[1:])]
        near, far = ([(*side.point(t), z) for t in ts] for z in (near, far))
        full = range(len(ts))[slice(*self.full)]
        if len(full) > 1:       # else the post is the next tile's
            lattice(model, *(c[slice(*self.full)] for c in (near, far)),
                    self.web, self.member, self.thin, self.colour,
                    layers[full[0]:full[-1]])
        for foot, head in ((full[0] - 1, full[0]), (full[-1] + 1, full[-1])):
            if 0 <= foot < len(ts):
                for end in (near, far):
                    beam(model, near[foot], end[head], self.member,
                         self.colour, layers[min(foot, head)])


def crossways(plan, half_w, pitch, at=0.0) -> list:
    """Pairs of points across the way from each other on its two sides,
    a pair about every `pitch`, or if `at` is not 0 one so far along each
    of the bays between them: none in a junction."""
    if len(plan.ends) not in (1, 2):
        return []
    one, two = (s for s in plan.sides(half_w) if not s.end)
    length = max(one.length, two.length)
    n = max(1, round(length / pitch))
    return [(one.point(t), two.point(1 - t)) for t in
            plan.onward(one, [(k + at) / n for k in range(n + (at == 0))])]


@dataclass(frozen=True)
class Floor:
    """The bare steel frame of a deck: beams across it, a pair of points
    of its two edges about every `pitch`, and one along either edge."""
    colour: RGB
    pitch: float = 0.25
    depth: float = 0.06

    def build(self, model, plan, half_w):
        for side in plan.sides(half_w):
            strip(model, side, -self.depth, 0.0, self.colour,
                  thick=0.04)
        for a, b in crossways(plan, half_w, self.pitch):
            beam(model, (*a, -0.018), (*b, -0.018), 0.022, self.colour)


@dataclass(frozen=True)
class Stilts:
    """What stands under the edges of a `Floor` on a ramp: a post on a foot
    at every beam."""
    colour: RGB
    foot: RGB = (112, 108, 108)

    def build(self, model, plan, half_w):
        for pair in crossways(plan, half_w, Floor.pitch)[1:-1]:
            for at in pair:
                fr, ground = Frame(plan.axis.u, tuple(at)), \
                    plan.ground_at(*at)
                beam(model, (*at, ground), (*at, -Floor.depth), 0.015,
                     self.colour)
                add_block(model, fr, -0.022, 0.022, -0.022, 0.022, ground,
                          ground + 0.015, self.foot)


@dataclass(frozen=True)
class Portals:
    """A frame of built-up lattice members over the way, each a strip
    `depth` deep: along either side a chord at `top` and legs in pairs, a
    pair about every `pitch`, that lean together from `foot`, `lean`
    along for each unit up; over the middle of each pair a beam across.
    The chord is level and the feet are on the deck, so up a ramp the legs
    grow shorter, and where a bridge lands the chord begins with the first
    of them."""
    level = True
    foot: float
    top: float
    depth: float
    colour: RGB
    pitch: float = 1.0
    lean: float = 0.65
    panel: float = 0.125
    member: float = 0.012

    def build(self, model, plan, half_w):
        for side in plan.sides(half_w):
            if side.length < 0.5:
                continue
            n = max(1, round(side.length / self.pitch))
            legs = [(k / n + way, 0.5 / n * (1 if way == 0 else -1))
                    for k in range(n) for way in (0, 1 / n)]
            heads = []
            for t, half_bay in legs:
                foot = side.point(t)
                z = self.foot + plan.climb(*foot)
                run = min(self.lean * (self.top - z) / side.length,
                          abs(half_bay))
                heads.append(t + math.copysign(run, half_bay))
                self._strip(model, (*foot, z),
                            (*side.point(heads[-1]), self.top),
                            side.layer(t), 2 * self.panel)
            ts = plan.onward(side, [0.0, 1.0] if not side.curved else
                             [k / (2 * n) for k in range(2 * n + 1)])
            if plan.lands:
                ts[0] = plan.onward(side, heads)[0]
            for t0, t1 in zip(ts, ts[1:]):
                self._strip(model, (*side.point(t0), self.top),
                            (*side.point(t1), self.top),
                            side.layer((t0 + t1) / 2))
        for a, b in crossways(plan, half_w, self.pitch, 0.5):
            self._strip(model, (*a, self.top), (*b, self.top), "front")

    def _strip(self, model, p0, p1, layer, panel=None) -> None:
        lattice_strip(model, p0, p1, self.depth, panel or self.panel,
                      self.member, self.colour, layer)


def lattice_strip(model, p0, p1, depth, panel, member, colour, layer):
    """A flat lattice from `p0` to `p1`, hanging `depth` below the line, a
    post about every `panel`."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    n = max(1, round(math.hypot(*d) / panel))
    down = cross(cross(d, (0.0, 0.0, -1.0)), d)
    down = depth * down / math.hypot(*down)
    upper = [p0 + d * k / n for k in range(n + 1)]
    lattice(model, [p + down for p in upper], upper, "warren", member,
            0.75 * member, colour, layer)


@dataclass(frozen=True)
class Knees:
    """Struts of lattice from the legs at the piers, `depth` under the
    deck, up to its edge `reach` further on, either way."""
    reach: float
    depth: float
    colour: RGB

    def build(self, model, plan, half_w):
        for side in plan.sides(half_w):
            if side.length < 2.5 * self.reach:
                continue
            f, (first, _) = self.reach / side.length, \
                plan.onward(side, [0.0, 1.0])
            for foot in (abs(p - first) for p in plan.lie.piers):
                for head in (foot - f, foot + f):
                    if not 0.0 <= head <= 1.0:
                        continue
                    lattice_strip(model, (*side.point(foot), -self.depth),
                                  (*side.point(head), -0.02), 0.12, 0.13,
                                  0.012, self.colour, "back")


# Cast iron and its ornaments, as dark as pak128 has them on either side of
# a way.
IRON = PLAYER[0][0], PLAYER[0][2]


@dataclass(frozen=True)
class Parapet:
    """Pillars of `post` stone, the `share` of every `pitch`, under a
    `coping`, and iron `panels` between them under a rail,
    on a kerb if it has a colour for one; at a dead end a plain wall."""
    post: Stone
    iron: tuple[RGB, RGB] = IRON
    rail: RGB = RAILING
    coping: RGB = TRIM
    share: float = 0.38
    height: float = 0.115
    pitch: float = 0.25
    half: float = 0.02
    kerb: RGB | None = None

    def build(self, model, plan, half_w):
        for side in plan.sides(half_w - self.half):
            if side.length < 0.1:
                continue
            if self.kerb:
                strip(model, side, 0.0, 0.02, self.kerb, layer=None,
                      thick=2.5 * self.half)
            if side.end:
                self._post(model, side, 0.0, 1.0)
                continue
            ts = side.nodes(self.pitch)
            r = 0.5 * self.share * (ts[1] - ts[0])
            for t in ts:
                self._post(model, side, max(t - r, 0.0), min(t + r, 1.0))
            for t0, t1 in zip(ts, ts[1:]):
                self._panel(model, side, t0 + r, t1 - r)

    def _post(self, model, side, t0, t1):
        fr = _run(side, t0, t1)
        a, b = t0 * side.length, t1 * side.length
        layer, h, top = side.layer((t0 + t1) / 2), self.half, self.height
        add_block(model, fr, a, b, -h, h, 0.0, top, self.post.colour, layer,
                  side_shader=self.post.coat(fr))
        add_block(model, fr, a, b, -h - 0.006, h + 0.006, top, top + 0.015,
                  self.coping, layer)

    def _panel(self, model, side, t0, t1):
        fr = _run(side, t0, t1)
        a, b = t0 * side.length, t1 * side.length
        lo, hi = 0.012, self.height
        layer = side.layer((t0 + t1) / 2)
        add_face(model, [fr.world(a, 0, lo), fr.world(b, 0, lo),
                         fr.world(b, 0, hi), fr.world(a, 0, hi)], self.iron[0],
                 layer, shader=ironwork(self.iron), material=LIT,
                 outward=np.array(fr.world(a, 1.0, 0.0)))
        beam(model, fr.world(a, 0, hi), fr.world(b, 0, hi), 0.008, self.rail,
             layer)


# The pattern of cast iron: a dark bar, then one with holes and lighter
# ornaments.
PATTERN = np.array([[1, 1, 1, 1], [1, 2, 0, 2], [1, 0, 2, 0], [1, 2, 1, 2]])


def ironwork(colours):
    table = np.array((colours[0], *colours), float)

    def shader(wx, wy, sx, sy):
        kind = PATTERN[(sy + sx // 4) % 4, sx % 4]
        return table[kind], kind > 0
    return shader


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
    kerb_size: tuple[float, float] = (0.04, 0.03)
    end: tuple[RGB, RGB] | None = None

    def build(self, model, plan, half_w):
        for side in plan.sides(half_w - 0.015):
            self.stand(model, side)

    def _posts(self, model, side, top):
        """One in the middle of every `pitch`."""
        ts = side.nodes(self.pitch)
        for t0, t1 in zip(ts, ts[1:]):
            m = side.point((t0 + t1) / 2)
            beam(model, (*m, 0.0), (*m, top), self.half * 0.9, self.post,
                 side.layer((t0 + t1) / 2))

    def stand(self, model, side):
        if side.length < 0.1:
            return
        if self.kerb:
            strip(model, side, 0.0, self.kerb_size[1], self.kerb,
                  thick=self.kerb_size[0], layer=None)
        stripes = self.end if side.end else None
        if not stripes:
            ts = side.nodes(self.pitch)
            for t0, t1 in zip(ts, ts[1:]):
                a, b = side.point(t0), side.point(t1)
                for z in self.bars:
                    beam(model, (*a, z), (*b, z), self.half, self.colour,
                         side.layer((t0 + t1) / 2))
            self._posts(model, side, self.bars[-1])
            return
        ts = side.nodes(0.08)
        for k, (t0, t1) in enumerate(zip(ts, ts[1:])):
            layer = side.layer((t0 + t1) / 2)
            a, b = side.point(t0), side.point(t1)
            for z in self.bars:
                beam(model, (*a, z), (*b, z), self.half, stripes[k % 2], layer)
            if k % 3 == 1:
                m = (a + b) / 2
                beam(model, (*m, 0.0), (*m, self.bars[-1]),
                     self.half * 0.9, self.post, layer)


@dataclass(frozen=True)
class GuardRail(Rail):
    """A guard rail of sheet steel, two ridges between the heights
    `sheet`, before its posts: they stand on the side away from the way,
    so the sheet hides those beyond the way but for their feet.  A dead
    end has `bars` in the colours of `end`."""
    sheet: tuple[float, float] = (0.028, 0.08)

    def stand(self, model, side):
        if side.end:
            super().stand(model, side)
            return
        if side.length < 0.1:
            return
        self._posts(model, side, self.sheet[1] - 0.015)
        self._sheet(model, side)

    def _sheet(self, model, side):
        lo, hi = self.sheet
        table = np.array((PLAYER[0][2], PLAYER[0][4]), float)

        def shader(wx, wy, sx, sy, wz):
            k = np.floor((wz - lo) / (hi - lo) * 4).astype(int)
            return table[k % 2], np.ones(len(wx), bool)
        shader.wants_z = True
        nodes = side.nodes(0.09) if side.curved else [0.0, 1.0]
        for t0, t1 in zip(nodes, nodes[1:]):
            fr = _run(side, t0, t1)
            a, b, p = t0 * side.length, t1 * side.length, 1.5 * self.half
            add_face(model, [fr.world(a, p, lo), fr.world(b, p, lo),
                             fr.world(b, p, hi), fr.world(a, p, hi)],
                     table[1], side.layer((t0 + t1) / 2), shader=shader,
                     material=LIT)
            add_face(model, [fr.world(a, p, hi), fr.world(b, p, hi),
                             fr.world(b, p + 0.02, hi),
                             fr.world(a, p + 0.02, hi)],
                     table[1], side.layer((t0 + t1) / 2), material=LIT)


@dataclass(frozen=True)
class Wall:
    """A solid wall on the deck's edge down to `foot`.  On the far side
    the pairs of `far` take turns, the first of each over the second, in
    paint as bright as pak128 shows it.  The rail `end` closes a dead end."""
    top: float
    colour: RGB
    foot: float = 0.0
    thick: float = 0.03
    far: tuple[tuple[RGB, RGB], ...] | None = None
    joint: float = 0.29
    end: Rail | None = None

    def build(self, model, plan, half_w):
        for side in plan.sides(half_w):
            if self.end and side.end:
                self.end.stand(model, side)
                continue
            if side.length < 0.08:
                continue
            far = self.far and side.layer(0.5) == "back"
            colours = self.far if far else ((self.colour, self.colour),)
            strip(model, side, self.foot, self.top, self.colour,
                  shader=lambda fr: panelled(fr, colours, self.joint,
                                            0.55 * self.top),
                  thick=self.thick, layer=None,
                  material=LIT if far else None)


def panelled(fr: Frame, colours, joint, split):
    """Wall panels `joint` long, in the pairs of `colours` taken in turn,
    the first over the height `split`, and a dark joint between them."""
    table = np.array(colours, float)

    def shader(wx, wy, sx, sy, wz):
        s, _ = fr.local(wx, wy)
        n = np.floor(s / joint + 1e-6).astype(int)
        rgb = table[n % len(table), (wz < split).astype(int)]
        dark = (s / joint) % 1.0 < 0.07
        return np.where(dark[:, None], rgb * 0.9, rgb), np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


@dataclass(frozen=True)
class Shell:
    """A wall of `stone` along the deck, `thick`, whose outer face follows
    `profile` of `(half_w, z)` from the foot up; one that ends on the
    middle of the way closes over it into a vault, but not over a junction,
    where no half of it meets another: that is open from the foot of the
    ribs, the last of the `openings`.  These cut windows through it, each `(z0, z1, share)`: between those heights `share` of
    every bay, `pitch` long, is open.  It is as level as a tunnel, one that
    `stands` goes from the deck straight down to the ground, and one that
    runs `through` does not close a dead end."""
    level = True
    profile: tuple[tuple[float, float], ...]
    stone: Stone
    openings: tuple[tuple[float, float, float], ...] = ()
    pitch: float = 0.25
    thick: float = 0.06
    stands: bool = False
    through: bool = False

    def _section(self, ground):
        """The points of the outer and of the inner face, `(half_w, z)`,
        wherever the profile bends or a window begins or ends."""
        pts = np.asarray(self.profile, dtype=float)
        if self.stands:
            pts = pts[pts[:, 1] >= 0.0]
            pts = np.vstack([(pts[0, 0], ground), pts])
        seg = np.diff(pts, axis=0)
        n = np.stack([seg[:, 1], -seg[:, 0]], axis=1)
        n /= np.hypot(n[:, 0], n[:, 1])[:, None]
        # Vertex normals: the mean of the segments meeting there.
        n = np.vstack([n[:1], n[:-1] + n[1:], n[-1:]])
        n /= np.hypot(n[:, 0], n[:, 1])[:, None]
        zs = sorted({z for o in self.openings for z in o[:2]}
                    | set(pts[:, 1].tolist()))
        out, normal = (np.stack([np.interp(zs, pts[:, 1], v[:, k])
                                 for k in (0, 1)], axis=1) for v in (pts, n))
        return out, out - self.thick * normal

    def build(self, model, plan, half_w):
        outer, inner = self._section(plan.ground)
        closed = outer[-1][0] < 0.02
        if closed and len(plan.ends) > 2:
            closed, low = False, outer[:, 1] <= self.openings[-1][0]
            outer, inner = outer[low], inner[low]
        sides = plan.through if self.through else plan.sides
        faces = [[sides(max(w, 0.002)) for w, _ in line]
                 for line in (outer, inner)]
        for i, side in enumerate(faces[1][0]):
            n = max(1, round(side.length / self.pitch))
            cuts = sorted({0.0, 1.0} | {
                (k + 0.5 + r * share / 2) / n for k in range(n)
                for r in (-1, 1) for _, _, share in self.openings})
            if side.curved:
                cuts = sorted(set(cuts) | {k / 12 for k in range(13)})
            self._wall(model, [[lines[i] for lines in f] for f in faces],
                       (outer[:, 1], inner[:, 1]), cuts, n, closed)

    def _wall(self, model, lines, heights, cuts, n, closed):
        """One side: `lines` and `heights` of the outer face and of the
        inner one at each point of the section.  It runs as the foot of the
        inner one does: the outer has no length inside a tight bend."""
        zs, last = heights[0], len(heights[0]) - 1

        def solid(i, j):
            if not (0 <= i < len(cuts) - 1 and 0 <= j < last):
                return False
            z = 0.5 * (zs[j] + zs[j + 1])
            off = abs(0.5 * (cuts[i] + cuts[i + 1]) * n % 1.0 - 0.5)
            return not any(z0 < z < z1 and off < 0.5 * share
                           for z0, z1, share in self.openings)

        def at(face, i, j):
            return (*lines[face][j].point(cuts[i]), heights[face][j])

        for i in range(len(cuts) - 1):
            t = 0.5 * (cuts[i] + cuts[i + 1])
            out = lines[1][0].outward(t)
            fr = Frame((-out[1], out[0]))
            coat = self.stone.coat(fr)
            for j in range(last):
                if not solid(i, j):
                    continue
                # Inside, to the camera's eye: the middle of the wall.
                mid = np.mean([at(f, a, b) for f in (0, 1) for a in (i, i + 1)
                               for b in (j, j + 1)], axis=0)
                w = lines[0][j].point(t) - lines[0][last].point(t) \
                    if closed else out * 0.5
                tx, ty = lines[1][0].to_camera
                near = float(w[0] * tx + w[1] * ty)
                layer = "back" if zs[j + 1] <= 0.0 or \
                    near + 0.577 * (mid[2] - 0.12) <= 0.0 else "front"
                quads = [[(0, i, j), (0, i + 1, j), (0, i + 1, j + 1),
                          (0, i, j + 1)],
                         [(1, i, j), (1, i + 1, j), (1, i + 1, j + 1),
                          (1, i, j + 1)]]
                if not solid(i, j + 1) and not (closed and j == last - 1):
                    quads.append([(0, i, j + 1), (0, i + 1, j + 1),
                                  (1, i + 1, j + 1), (1, i, j + 1)])
                if not solid(i, j - 1):
                    quads.append([(0, i, j), (0, i + 1, j), (1, i + 1, j),
                                  (1, i, j)])
                for k, beside in ((i, i - 1), (i + 1, i + 1)):
                    if not solid(beside, j):
                        quads.append([(0, k, j), (1, k, j), (1, k, j + 1),
                                      (0, k, j + 1)])
                for q in quads:
                    add_face(model, [at(*p) for p in q], self.stone.colour,
                             layer, outward=mid, shader=coat)


@dataclass(frozen=True)
class Bow:
    """A tied arch over each side of the deck, one to a tile, `rise`
    high, with a hanger every `pitch`, and struts over the way between
    the two where it is highest."""
    rise: float
    colour: RGB
    pitch: float = 0.125
    half: float = 0.03
    inset: float = 0.03

    def build(self, model, plan, half_w) -> None:
        sides = plan.sides(half_w - self.inset)
        for side in sides:
            ts = [k / 20 for k in range(21)]
            layer = side.layer(0.5)
            tops = [(*side.point(t), self.height(t)) for t in ts]
            for p, q in zip(tops, tops[1:]):
                beam(model, p, q, self.half, self.colour, layer)
            for t in side.nodes(self.pitch)[1:-1]:
                p = side.point(t)
                beam(model, (*p, 0.0), (*p, self.height(t)),
                     self.half * 0.5, self.colour, layer)
        for t in (0.3, 0.5, 0.7):
            a, b = sides[0].point(t), sides[1].point(1 - t)
            z = self.height(t)
            beam(model, (*a, z), (*b, z), self.half * 0.7, self.colour,
                 "front")

    def height(self, t):
        return self.rise * float(np.sqrt(1.0 - (2.0 * t - 1.0) ** 2))


@dataclass(frozen=True)
class Logs:
    """A deck of logs from edge to edge, one about every `log`: their round
    backs on top, dark between them, darkest under the rails of a track,
    `track_half` from the axis.  From the side it shows beams under them,
    the sawn `end` of one about every `pitch`."""
    depth: float
    colour: RGB
    pitch: float = 0.125
    track_half: float = 0.0
    log: float = 1 / 15
    end: RGB = (232, 198, 116)

    def build(self, model, plan, half_w):
        length, fr = 2 * plan.reach, Frame(plan.axis.u, plan.axis.world(
            -plan.reach, 0.0, 0.0)[:2])
        base, end = (np.array(c, float) for c in (self.colour, self.end))
        log, pitch = (length / round(length / d)
                      for d in (self.log, self.pitch))
        track, thick = self.track_half, self.depth

        def top(wx, wy, sx, sy):
            s, p = fr.local(wx, wy)
            n, at = np.floor(s / log), s / log % 1.0
            k = np.where(at < 0.3, 0.74, np.where(at < 0.7, 1.16, 1.0))
            k = np.where((at < 0.3) & (np.abs(p) < track), 0.5, k)
            k = k * (0.92 + 0.16 * _grain(n + 50, np.floor(p / 0.05) + 50))
            return base * k[:, None], np.ones(len(wx), bool)

        def side(wx, wy, sx, sy, wz):
            s, p = fr.local(wx, wy)
            down = -wz / thick
            sawn = (np.abs(s / pitch % 1.0 - 0.5) * pitch < 0.021) \
                & (np.abs(down - 0.6) < 0.32) & (np.abs(p) > half_w - 0.01)
            k = np.where(np.abs(p) < half_w - 0.01, 0.6, 1.0) \
                + 0.5 * _grain(np.floor(s / 0.03) + 50,
                               np.floor(down * 4) + 50)
            return np.where(sawn[:, None], end, base * k[:, None]), \
                np.ones(len(wx), bool)
        side.wants_z = True
        add_block(model, fr, 0.0, length, -half_w, half_w, -thick, 0.0,
                  self.colour, side_shader=side, top_shader=top)


def _grain(a, b):
    return hash_noise01(a.astype(np.uint32), b.astype(np.uint32))


@dataclass(frozen=True)
class Fence:
    """A timber fence along the edges of the deck: posts every `pitch`, from
    `foot`, down the side of the deck, to a light rail at `top` over a dark
    one, both on two struts from each post."""
    top: float
    colour: RGB
    rail: RGB
    foot: float
    pitch: float = 0.125
    half: float = 0.011

    def build(self, model, plan, half_w):
        h, top = self.half, self.top
        for side in plan.sides(half_w + h):
            ts, layer = side.nodes(self.pitch), side.layer(0.5)

            def bar(t0, z0, t1, z1, half, colour):
                beam(model, (*side.point(t0), z0), (*side.point(t1), z1),
                     half, colour, layer)
            for t in ts:
                bar(t, self.foot, t, top, h, self.colour)
            for t0, t1 in zip(ts, ts[1:]):
                for a, b in ((t0, t1), (t1, t0)):
                    bar(a, 0.35 * top, a + 0.35 * (b - a), 0.6 * top, 0.6 * h,
                        self.colour)
                    bar(a, 0.6 * top, a + 0.5 * (b - a), 0.9 * top, 0.6 * h,
                        self.colour)
                for z, colour in ((0.65 * top, self.colour),
                                  (top, self.rail)):
                    bar(t0, z - 0.0075, t1, z - 0.0075, 0.0095, colour)


# The trestles of rail_060 and road_030.
TIMBER = (102, 86, 54)


def timber_fence(depth: float) -> Fence:
    """The fence along a deck of `Logs`."""
    return Fence(0.115, (84, 62, 26), (128, 102, 50), foot=-depth)


def shade(colour, k):
    return tuple(round(c * k) for c in colour)


# --- The way ------------------------------------------------------------------

@dataclass(frozen=True)
class Viaduct(wt.CrossSection):
    """`way`, a `CrossSection` if there is one, on a deck `half_w` wide
    either side with its `parts`, covered by the `floor` where the way
    leaves it bare, or open where there is none.  Lit as
    buildings are, for it is mostly walls, girders and piers.  On pak128's
    grid what is under the deck is as much of the steps down to the ground
    as on the hexes, and what is over it too if the vehicles are `hung`.
    A way that ends `runs_on` or stops in the middle of the tile."""
    way: wt.CrossSection | None
    half_w: float
    parts: tuple[Part, ...] = ()
    floor: "Ballast | None" = None
    lie: Lie = Lie()
    hung: bool = False
    runs_on: bool = False
    ambient = AMBIENT

    def plus(self, *parts) -> "Viaduct":
        """The same with more parts."""
        return replace(self, parts=(*self.parts, *parts))

    def climbing(self) -> "Viaduct":
        return replace(self, way=self.way and self.way.climbing())

    def paint_edges(self, model, edges) -> None:
        self.paint_on(model, Terminus(edges, self.lie, self.half_w)
                      if self.runs_on and len(edges) < 2
                      else Plan(tuple(edges), self.lie))

    def paint_straight(self, model, path) -> None:
        self.paint_on(model, Straight(path, self.lie))

    def paint_on(self, model, plan: Plan) -> None:
        """Lay it on `plan`: built round z=0, then set at the height of the
        deck and cut off at the ground."""
        height = plan.step * plan.lie.deck[1]

        def over(p):
            return p[2] - plan.land_at(*p[:2])
        for level in (False, True):
            m = Model()
            if not level:
                self._lay_way(m, plan)
            build(m, plan, self.half_w, [
                p for p in self.parts if getattr(p, "level", False) == level])
            if plan.step != STEP:
                squash(m, plan.step / STEP, self.hung)
            put(model, m, (lambda x, y: height) if level else plan.deck_at,
                over)

    def _lay_way(self, model, plan) -> None:
        if self.floor is not None:
            floor, half_w = self.floor, self.half_w

            def shader(wx, wy, sx, sy):
                f = plan.field(wx, wy)
                return floor(f, sx, sy), f.d < half_w

            def across(wx, wy):
                f = plan.field(wx, wy)
                return f.d, f.s, f.length
            if floor.swept_w:
                shader = ws.swept(shader, floor.swept_w, across)
            model.add_quad(plan.cover(half_w, 0.004), (0, 0, 0),
                           shader=shader)
        if self.way is not None:
            plan.lay(self.way, model)
            relight(model, 0, self.way.ambient)


def build(model, plan: Plan, half_w: float, parts) -> None:
    """Add the `parts` of a deck."""
    for part in parts:
        part.build(model, plan, half_w)


def squash(model, k: float, above: bool) -> None:
    """Make what is under the deck `k` as high, and what is `above` it."""
    def squashed(z):
        return z * k if above or z < 0.0 else z

    def painted(shader):
        if not getattr(shader, "wants_z", False):
            return shader

        def at(wx, wy, sx, sy, wz):
            return shader(wx, wy, sx, sy,
                          np.where(above | (wz < 0), wz / k, wz))
        at.wants_z = True
        return at
    model.verts = [(x, y, squashed(z)) for x, y, z in model.verts]
    model.quads = [(*q[:7], painted(q[7]), *q[8:]) for q in model.quads]


def put(model, m, deck, over) -> None:
    """Add `m`, built round z=0, to `model` at the height `deck(x, y)`, but
    only the part of it where `over(p)` is not negative (`cut`)."""
    for *corners, colour, layer, keep, shader, material, normals in m.quads:
        face = [(x, y, z + deck(x, y))
                for x, y, z in (m.verts[v] for v in corners)]
        for quad in cut(face, over):
            model.add_quad(quad, colour, layer, keep,
                           _lifted(shader, deck), material=material,
                           normals=normals if quad is face else None)


def _lifted(shader, deck):
    """`shader` for a wall that climbs with the deck."""
    if not getattr(shader, "wants_z", False):
        return shader

    def at(wx, wy, sx, sy, wz):
        return shader(wx, wy, sx, sy, wz - deck(wx, wy))
    at.wants_z = True
    return at


def clipped(face: list, over: Callable) -> list:
    """The outline `face` as it is, or that of its part where `over(p)`,
    linear over it, is not negative."""
    at = [over(p) for p in face]
    if min(at) >= -1e-6:
        return face
    line = []
    for p, q, dp, dq in zip(face, face[1:] + face[:1], at, at[1:] + at[:1]):
        if dp >= 0.0:
            line.append(p)
        if dp * dq < 0.0:
            t = dp / (dp - dq)
            line.append(tuple(a + t * (b - a) for a, b in zip(p, q)))
    return line


def cut(face: list, over: Callable) -> list:
    """The quads of what is left of `face` (`clipped`)."""
    line = clipped(face, over)
    if line is face:
        return [face]
    # A fan of quads, a triangle as one with its last corner doubled.
    fan = [line[:1] + line[k:k + 3] for k in range(1, len(line) - 1, 2)]
    return [q + q[-1:] * (4 - len(q)) for q in fan]


def relight(model, first: int, made: float = HexCamera.ambient,
            shown: float = AMBIENT) -> None:
    """Repaint the quads from `first` on, a way's, painted for the ambient
    light `made` of the ways' camera, so that the structures' `shown`
    shows them alike.  What glows and the owner's colours, which
    `render` finds by their value, stay as they are."""
    for i in range(first, len(model.quads)):
        q = model.quads[i]
        if q[8] == LIT or (q[7] is None and tuple(q[4]) in OWNER):
            continue
        n = quad_normal([model.verts[v] for v in q[:4]])
        k = face_shade(n, made) / face_shade(n, shown)
        shader = None if q[7] is None else scaled(q[7], k)
        model.quads[i] = (*q[:4], tuple(c * k for c in q[4]), *q[5:7],
                          shader, *q[8:])


def scaled(shader, k):
    def at(*args):
        rgb, keep = shader(*args)
        return rgb * k, keep
    at.wants_z = getattr(shader, "wants_z", False)
    if hasattr(shader, "winter"):
        at.winter = scaled(shader.winter, k)
    return at


@dataclass(frozen=True)
class Ballast:
    """A `Viaduct.floor` of gravel from side to side, clear of snow up to
    `swept_w` from its middle."""
    colour: RGB
    grain: ws.Grain
    swept_w: float | None = None

    def __call__(self, f, sx, sy):
        return np.array(self.colour, float) * ws.grained(
            self.grain, f.s, f.v, f.length, sx, sy,
            cell=ws.STONES, streak=ws.STRIPES)
