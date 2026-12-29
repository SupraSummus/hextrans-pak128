"""What carries the deck of a `Viaduct` over the ground, a `Part` each:
arches, piers, legs and trestles, and the struts between them."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from . import way_surface as ws
from .deck import STEEL_FAR, _run, beam, strip
from .frame import Frame
from .girders import LAP, Floor, crossways, lattice_strip, truss
from .render import DULL
from .solids import add_block, add_face, add_post, add_solid, ngon
from .special_colours import shade
from .stonework import PLINTH, RGB, TRIM, Stone
from .textures import render_coat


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
        return shader

    def bays(self, fr: Frame, length: float, plan=None):
        """`edges` of a row along a wall `length` long, from the ground up
        to the deck of `plan`, or on into the walls over and under it."""
        bay = length / max(1, round(length / self.pitch))

        def edges(x, y, z):
            s = fr.local(x, y)[0] % bay
            dark, light = (s - self.rib,), (bay - self.rib - s,)
            if plan:
                dark += (-0.06 - z,)
                light += (z - plan.ground_at(x, y) - 0.05,)
            yield dark, light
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
    pier: float = 0.125
    crown = -0.13
    foot = 0.07
    ring_w = 0.08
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
        # The arch as points, for the distance to it: many, as it springs
        # up steeply.
        ts = np.linspace(0.0, 1.0, 385)
        curve = np.array([(t * length, soffit(t)) for t in ts])
        ring, w = np.array(TRIM, float), self.ring_w
        pier = plan.pier * length

        def over_arch(s, z):
            return np.sqrt(np.min((s[:, None] - curve[:, 0]) ** 2
                                  + (z[:, None] - curve[:, 1]) ** 2, axis=1))

        def spandrels(x, y, z):
            """One on either side of a pier, along the arch for a third of
            its span: over the crown the wall is too low for one."""
            s, _ = fr.local(x, y)
            off = (s - pier + length / 2) % length - length / 2
            top = np.minimum(-0.055 - z, length / 3 - np.abs(off))
            arch = over_arch(s, z) - 0.07
            near = np.abs(off) - 0.65 * self.pier
            yield (top, np.where(off > 0, near, 1.0)), \
                (arch, np.where(off > 0, 1.0, near))

        if self.panels:
            return self.panels.let(stone, fr, spandrels)

        def shader(wx, wy, sx, sy, wz):
            rgb, keep = stone(wx, wy, sx, sy, wz)
            s, _ = fr.local(wx, wy)
            stones = ring * (0.94 + 0.1 * ws.pixel_noise(sx, sy, 3))[:, None]
            return np.where((over_arch(s, wz) < w)[:, None], stones, rgb), keep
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
    or round of the radius `half[0]`, with `panels` across the way."""
    half: tuple[float, float]
    stone: Stone
    at: tuple[float, ...] = (0.0,)
    round_: bool = False
    cut: float = 0.0
    panels: Panels | None = None

    def build(self, model, plan, half_w):
        h, w = self.half
        a, b = h - self.cut, w - self.cut
        line = ngon(0.0, 0.0, h, 16) if self.round_ else \
            [(-a, -w), (a, -w), (h, -b), (h, b),
             (a, w), (-a, w), (-h, b), (-h, -b)]
        for fr in plan.piers(h):
            coat = self.stone.coat(Frame(fr.u))
            if self.panels:
                face = Frame(fr.v, origin=fr.world(0.0, -w, 0.0)[:2])
                coat = self.panels.let(coat, face,
                                       self.panels.bays(face, 2 * w))
            for at in self.at:
                upright(model, plan, fr, [(s, at + p) for s, p in line],
                        self.stone.colour, coat)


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
        return shader


@dataclass(frozen=True)
class Trestle:
    """Timber bents about `apart` that carry the deck, each of two rows of
    four round posts across the way in a frame of beams."""
    colour = (128, 108, 60)
    cap = (86, 68, 28)
    apart = 0.5
    half = 0.028
    rows, posts = (-0.055, 0.055), (-0.165, -0.055, 0.055, 0.165)

    def build(self, model, plan, half_w):
        h, t = self.half, 0.008
        s, p = self.rows[-1] + h, self.posts[-1] + h
        for fr in plan.rows(s, self.apart):
            for at in product(self.rows, self.posts):
                upright(model, plan, fr, ngon(*at, h, 8), self.colour)
            for k in (-1, 1):
                for a, b in (((k * s - t, k * s + t), (-p - t, p + t)),
                             ((-s - t, s + t), (k * p - t, k * p + t))):
                    add_block(model, fr, *a, *b, -0.095, -0.07, self.cap)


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
    """A beam across the way where it crosses the tile's edge, and a leg
    under either end of it, `out` from the middle, of `stone` or a lattice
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
        beam = min(self.out + 0.03, 0.5)
        for m, _ in plan.ends:
            fr = Frame(-m, origin=tuple(m))
            near = m @ np.array(plan.to_camera) > 0
            for sign in (-1, 1) if near or self.split else ():
                self._leg(model, fr, (1 - 0.5 * self.split) * self.half,
                          sign * (self.out - self.half), plan)
            add_block(model, fr, 0.0, 0.03, -beam, beam,
                      self.top, 0.0, self.beam_colour, material=DULL)
        if len(plan.ends) == 1:
            # `fr` is the frame of that edge; the dead end needs legs too.
            end = next(s for s in plan.sides(deck_w) if s.end)
            s, _ = fr.local(*end.point(0.5))
            for sign in (-1, 1):
                self._leg(model, fr, s - self.half,
                          sign * (self.out - self.half), plan)
            add_block(model, fr, s - 0.03, s, -beam, beam, self.top, 0.0,
                      self.beam_colour, material=DULL)

    def _leg(self, model, fr, s, p, plan):
        h, ground = self.half, plan.ground
        if isinstance(self.stone, Stone):
            add_post(model, fr, s, p, h, ground, self.top, self.stone.colour,
                     side_shader=self.stone.coat(fr))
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
            truss(model, c, d, web, half, thin, steel, "back")


@dataclass(frozen=True)
class Stilts:
    """What stands under the edges of a `Floor` on a ramp: a post on a foot
    at every beam."""
    colour: RGB
    foot = (112, 108, 108)

    def build(self, model, plan, half_w):
        for pair in crossways(plan, half_w, Floor.pitch)[1:-1]:
            for at in pair:
                fr, ground = Frame(plan.axis.u, tuple(at)), \
                    plan.ground_at(*at)
                beam(model, (*at, ground), (*at, -Floor.depth), 0.015,
                     self.colour)
                add_post(model, fr, 0.0, 0.0, 0.022, ground, ground + 0.015,
                         self.foot)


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
