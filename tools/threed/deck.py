"""The deck of a way above the ground: where its sides run, how high it and
the ground lie and where its piers stand, on the hexes and on pak128's
squares; and what is built along a side.

A side is the line at some half-width from the centreline between two
edges the way leaves through (`way_surface.centreline_field`'s `d = w`),
found here as a polyline: `Plan.sides(w)` gives the same sides at every
`w`, so a part may join lines at several, as the shell of a tube does.
A part spaces its members in whole numbers along a side, which starts
and ends on the tile's edge, so they meet the neighbour's.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, NamedTuple

import numpy as np

from . import way_surface as ws
from . import way_topology as wt
from .frame import Frame
from .render import (
    ELEV, PIXELS_PER_UNIT, SQUARE_VIEW, Model, engine_z_per_step)
from .snow import on_bar
from .solids import add_beam, add_face
from .special_colours import OWNER
from .way import (
    HEX_CORNERS, HEX_EDGES, HEX_OPPOSITE_EDGE, edge_midpoint, edge_unit_dir)


# The owner's colours, as light and as dark as pak128 has them in this
# light: steel, its darker members and the panels of a parapet.
STEEL, STEEL_DARK = OWNER[5], OWNER[4]
STEEL_FAR = OWNER[3]    # seen from inside, through a frame
RAILING = OWNER[6]
STEP = engine_z_per_step(1)

# On pak128's square grid: the direction to its camera, and the height of
# a step, 16 px, in shares of that on the hexes.
SQUARE_TO_CAMERA = tuple(SQUARE_VIEW.to_camera()[:2])
SQUARE_STEP = 16 / (PIXELS_PER_UNIT * math.cos(ELEV)) / STEP
ARC_STEPS = 16
LOWEST = 0.14       # deck over the ground that stands on bents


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


def beam(model: Model, p0, p1, half, colour, layer="back") -> None:
    """A bar `2 * half` thick between two world points, the steep ones clear
    of snow."""
    add_beam(model, p0, p1, 2 * half, colour, layer, material=on_bar(p0, p1))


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
