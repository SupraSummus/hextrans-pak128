"""What a deck is made of, and what spans it, a `Part` each of a `Viaduct`:
slabs, logs and floors, lattice girders, portals, bows and shells."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .deck import beam, strip
from .frame import Frame
from .lattice import braces
from .render import cross
from .shaders import cell_noise, everywhere
from .solids import add_block, add_face
from .stonework import RGB, Stone
from .textures import render_coat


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


def truss(model, a, b, web: str, half, thin, colour, layer) -> None:
    """A flat lattice between two chords given as their nodes: both, a post
    at each pair of nodes and across each panel the `braces` of its `web`,
    `thin`.  `layer` is that of all of it or a list, a panel each."""
    panels = len(a) - 1
    layers = [layer] * panels if isinstance(layer, str) else layer
    for chord in (a, b):
        for p, q, lay in zip(chord, chord[1:], layers):
            beam(model, p, q, half, colour, lay)
    for p, q, lay in zip(a, b, [*layers, layers[-1]]):
        beam(model, p, q, half, colour, lay)
    for k, p, q in braces(a, b, web):
        beam(model, p, q, thin, colour, layers[k])


@dataclass(frozen=True)
class Lattice:
    """A lattice girder along each side between the heights `bottom` and
    `top`, a panel every `pitch` with the `web` of `truss`.  Of its nodes
    from end to end those in the slice `full` have the whole height, and
    over the panel before and after them a bar leans from the chord at the
    deck to the other.  From side to side that other chord is `tied` by a
    bar at either end, or `braced` by a lattice all along, but on a lone
    tile there are no two sides to brace, and nothing stands.  A kerb along
    its foot, if it has a colour for one, keeps the ballast in."""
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
    kerb: RGB | None = None

    def build(self, model, plan, half_w):
        if self.braced and not plan.ends:
            return
        for side in plan.sides(half_w) if self.kerb else ():
            if side.length >= self.shortest:
                strip(model, side, 0.0, 0.015, self.kerb, layer=None,
                      thick=0.04)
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
            truss(model, *zip(*across), "x", self.member, self.thin,
                    self.colour, "front")

    def _girder(self, model, side, plan, near, far):
        ts = plan.onward(side, side.nodes(self.pitch))
        layers = [side.layer((t0 + t1) / 2) if self.top > 0.02 else "back"
                  for t0, t1 in zip(ts, ts[1:])]
        near, far = ([(*side.point(t), z) for t in ts] for z in (near, far))
        full = range(len(ts))[slice(*self.full)]
        if len(full) > 1:       # else the post is the next tile's
            truss(model, *(c[slice(*self.full)] for c in (near, far)),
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
    truss(model, [p + down for p in upper], upper, "warren", member,
            0.75 * member, colour, layer)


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
class Shell:
    """A wall of `stone` along the deck, `thick`, whose outer face follows
    `profile` of `(half_w, z)` from the foot up; one that ends on the
    middle of the way closes over it into a vault, but not over a junction,
    where no half of it meets another: that is open from the foot of the
    ribs, the last of the `openings`.  These cut windows through it, each
    `(z0, z1, share)`: between those heights `share` of every bay, `pitch`
    long, is open.  It is as level as a tunnel, one that `stands` goes from
    the deck straight down to the ground, and one that runs `through` does
    not close a dead end."""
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

        def top(wx, wy, sx, sy, wz):
            s, p = fr.local(wx, wy)
            n, at = np.floor(s / log), s / log % 1.0
            k = np.where(at < 0.3, 0.74, np.where(at < 0.7, 1.16, 1.0))
            k = np.where((at < 0.3) & (np.abs(p) < track), 0.5, k)
            k = k * (0.92 + 0.16 * cell_noise(n, p / 0.05))
            return everywhere(base * k[:, None])

        def side(wx, wy, sx, sy, wz):
            s, p = fr.local(wx, wy)
            down = -wz / thick
            sawn = (np.abs(s / pitch % 1.0 - 0.5) * pitch < 0.021) \
                & (np.abs(down - 0.6) < 0.32) & (np.abs(p) > half_w - 0.01)
            k = np.where(np.abs(p) < half_w - 0.01, 0.6, 1.0) \
                + 0.5 * cell_noise(s / 0.03, down * 4)
            return everywhere(np.where(sawn[:, None], end, base * k[:, None]))
        add_block(model, fr, 0.0, length, -half_w, half_w, -thick, 0.0,
                  self.colour, side_shader=side, top_shader=top)
