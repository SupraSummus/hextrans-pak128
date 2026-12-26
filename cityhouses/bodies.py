"""The bodies of city buildings, walls, windows and roof, from the tables of
`named.py`; what a word of theirs means says the function of that name.

`a` runs to the right of one looking at the front, `b` to the front and `h`
up, in pixels of pak128's drawing.  The pixel `(x, y)` of its cell shows

    x = 64 + a - b,    y = 96 + (a + b) / 2 - h

so a width measured in pixels across is the length of a wall.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from tools.threed.building_kit import add_beam
from tools.threed.hex_synth import hash_noise01
from tools.threed.plot import PLOT
from tools.threed.render import ELEV, PIXELS_PER_UNIT
from tools.threed.solids import Frame, add_block, add_face
from tools.threed.special_colours import grained
from tools.threed.textures import cloud, felt, roofing

PX = 2 * PLOT / 64
UP = float(2 * PLOT / (PIXELS_PER_UNIT * np.cos(ELEV)))
RIM = 1.0
# The centre of a pixel often falls on the edge of a window: on one side it
# is in and on the other out, whatever the last bit says.
TIE = 0.01
SIDES = ("front", "right", "back", "left")
CORNERS = ("front left", "front right", "back right", "back left")
ROWS = {"faces": ("front", "back"), "sides": ("right", "left"),
        "all": SIDES}


def stem(name: str, some) -> str:
    """The one of `some` that a part of that name is: "chimney_tall" is a
    "chimney"."""
    while name not in some and "_" in name:
        name = name.rpartition("_")[0]
    return name


# --- Plans -------------------------------------------------------------------

class Wall:
    """The one from `c` to `d`, seen from outside: `d` is on the right."""

    def __init__(self, c, d):
        self.c, self.d = c, d
        self.length = math.dist(c, d)
        self.along = [(q - p) / self.length for p, q in zip(c, d)]
        # Inward, the outline running with the clock as `(a, b)`.
        self.inn = self.along[1], -self.along[0]

    def point(self, u, inn=0.0):
        return tuple(p + u * v + inn * n
                     for p, v, n in zip(self.c, self.along, self.inn))

    def depth(self, q):
        return sum((x - p) * n for x, p, n in zip(q, self.c, self.inn))

    def moved(self, out):
        return Wall(*(self.point(u, -out) for u in (0, self.length)))


def walls_of(ring) -> list[Wall]:
    return [Wall(c, d) for c, d in zip(ring, ring[1:] + ring[:1])]


def drum(a, b, r, n=12) -> list[tuple[float, float]]:
    """A round plan, its walls outside a circle."""
    r /= math.cos(math.pi / n)
    return [(a + r * math.sin(t), b + r * math.cos(t)) for t in (
        2 * math.pi * (k + 0.5) / n for k in range(n))]


def quarter(p, q, r, size, n):
    """The points where a corner `q` between `p` and `r` is cut off by so
    much, in `n` chords of a round one."""
    u, v = ([(b - a) / math.dist(p, q) for a, b in zip(p, q)],
            [(b - a) / math.dist(q, r) for a, b in zip(q, r)])
    return [[c - size * (1 - math.sin(t)) * d + size * (1 - math.cos(t)) * e
             for c, d, e in zip(q, u, v)]
            for t in (math.pi / 2 * i / n for i in range(n + 1))]


def grown(ring, out: float):
    """The convex `ring` with every side `out` further out."""
    some = walls_of(ring)
    corners = []
    for w, v in zip(some[-1:] + some[:-1], some):
        # Where the two sides that meet here do now.
        (a, b), (c, d) = w.inn, v.inn
        det = a * d - b * c
        if abs(det) < 1e-9:
            # They run straight on.
            corners.append(v.point(0, -out))
            continue
        corners.append((v.c[0] - out * (d - b) / det,
                        v.c[1] - out * (a - c) / det))
    return corners


def cut(poly, depth):
    """The part of the convex `poly` where the linear `depth` is positive."""
    kept = []
    for q, r in zip(poly, poly[1:] + poly[:1]):
        m, n = round(depth(q), 9), round(depth(r), 9)
        if m >= 0:
            kept.append(q)
        if m * n < 0:
            kept.append(tuple(x + (y - x) * m / (m - n) for x, y in zip(q, r)))
    return kept


# --- What roofs and walls look like ------------------------------------------

def slates(fr: Frame, colour):
    """Small ones, whose courses hardly show from afar."""
    colour = np.array(colour, float)

    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
        k = 0.88 + 0.1 * n + 0.1 * cloud(s, p, 0.3)
        k[np.abs(p) / 0.04 % 1 > 0.7] *= 0.93
        return grained(colour, k), np.ones(len(s), bool)
    return shader


def sheets(fr: Frame, colour):
    """Corrugated iron, some lengths of it rustier or newer."""
    colour = np.array(colour, float)

    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        length = np.floor(s / (6 * PX) + 99).astype(np.uint32)
        k = 0.82 + 0.3 * hash_noise01(length, length // 5)
        k[s / (2 * PX) % 1 > 0.5] *= 0.9
        rust = 0.1 * hash_noise01(length + 7, length // 3) - 0.05
        return colour * (k[:, None] + rust[:, None] * (1, 0, -1)), \
            np.ones(len(s), bool)
    return shader


def rafters(fr: Frame, colour, pitch, under):
    """Timbers down the slope with a batten across them here and there, over
    something of the colour `under`, or over nothing."""
    colour = np.array(colour, float)

    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        on = (s / PX % pitch < 1.6) | (np.abs(p) / PX % 6 < 0.8)
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
        rgb = np.where(on[:, None], colour, colour if under is None else under)
        return rgb * (0.88 + 0.24 * n)[:, None], on | (under is not None)
    return shader


def framed(u, h, length, low, across, up, brace):
    """Where the timbers of a wall `length` long are."""
    w = 1.2
    n = max(1, round((length - w) / across))
    x, y = (u - w / 2) / (length - w) * n, (h - low) / up
    col, row = np.floor(x), np.floor(y)
    fx, fy = x - col, y - row
    wx, wy = w * n / (length - w), w / up
    on = (np.minimum(fx, 1 - fx) < wx / 2) | (fy < wy)
    if brace:
        # The two ends of a wall lean against each other.
        lean = np.where(x < n / 2, fx, 1 - fx)
        on |= ((col + 2 * row) % brace == 0) & (
            np.abs(lean - fy) < 0.6 * (wx + wy))
    return on & (h > low)


def patch(u0, u1, low, high, colour, arched=False):
    """Of a wall, from and to, that is painted over."""
    return u0, u1, low, high, colour, arched


@dataclass
class Windows:
    """Some that are alike: `at` their places on each wall, `lows` their
    sills, and what `windows` says of them, in colours."""
    at: dict
    lows: list
    wide: float
    high: float
    glass: tuple
    rim: tuple = None
    bar: tuple = None
    panes: int = 1
    lit: float = 1
    deep: float = 0
    arch: bool = False
    shutters: tuple = None
    hood: tuple = None

    def places(self, i: int):
        """`(from, to, low, high)` of those on the wall `i`."""
        w, h = self.wide, self.high
        return [(u - w / 2 - TIE, u + w / 2 - TIE, low - TIE, low + h - TIE)
                for low in self.lows for u in self.at.get(i, ())]

    def patches(self, i: int):
        return [q for place in self.places(i) for q in self.parts(*place)]

    def parts(self, u0, u1, low, high):
        out, top = (u0 - RIM, u1 + RIM), high + RIM
        if self.hood:
            yield patch(u0 - 2, u1 + 2, top, top + 2, self.hood)
        if self.shutters:
            yield patch(out[0] - 2, out[1] + 2, low - RIM, top, self.shutters)
        if self.rim:
            yield patch(*out, low - RIM, top, self.rim, self.arch)
        if self.deep:
            yield patch(u0, u1, low, high, None, self.arch)
            return
        yield patch(u0, u1, low, high, self.pane(u0, low), self.arch)
        yield from self.bars(u0, u1, low, high)

    def pane(self, u, low):
        """The colour of one; if it is not in the share that is `lit`, one
        that no grain makes that of a lit one."""
        dark = self.lit < 1 and hash_noise01(
            *(np.array([int(v)]) for v in (u, low)))[0] >= self.lit
        return (*self.glass[:2], self.glass[2] - 4) if dark else self.glass

    def bars(self, u0, u1, low, high):
        """A transom, and as many posts as there are `panes` but one."""
        if not self.bar:
            return
        up, n = low + 0.65 * (high - low), self.panes
        yield patch(u0, u1, up, up + 1, self.bar)
        for k in range(1, n):
            u = u0 + (u1 - u0) * k / n
            yield patch(u - 0.6, u + 0.6, low, high, self.bar)


# --- Bodies ------------------------------------------------------------------

@dataclass
class Look:
    """What the fittings of a body come to, in the order it is drawn."""
    boxes: list = field(default_factory=list)
    bands: list = field(default_factory=list)       # low, high, colour
    windows: list = field(default_factory=list)
    ledges: list = field(default_factory=list)      # low, high, out, colour
    balconies: list = field(default_factory=list)
    corners: tuple = None                           # wide, colour
    timber: tuple = None
    brick: tuple = None                             # colour, share
    rail: tuple = None                              # high, colour
    parapet: tuple = None
    roof: "Roof" = None


class Body:
    """One of a `plot`, from its table `k`."""

    def __init__(self, plot, k: dict, at):
        self.plot, self.k = plot, k
        self.model, self.fr = plot.model, plot.fr
        self.wide, self.deep = k["wide"], k.get("deep", k["wide"])
        self.a, self.b = at
        self.foot = plot.foot(k)
        n, storey = k.get("storeys", 1), k.get("storey", 12)
        plinth = k.get("plinth", 0)
        self.floors = [self.foot + plinth + storey * i for i in range(n)]
        self.top = self.foot + k["high"] if "high" in k \
            else self.floors[-1] + storey
        self.floors = [z for z in self.floors if z < self.top] or [self.foot]
        self.sides, self.plan = self.outline()
        self.paint = self.colour(k.get("paint", "wall"))
        self.deck = plot.paint(k.get("deck", "felt"))
        self.open = []
        self.look = Look()

    def colour(self, name):
        return self.plot.paint(name, wall=True)

    def outline(self):
        """The names of the walls and the left end of each, a corner `cut`
        off or `rounded` by so much, or some `shape`, by its points."""
        k, a, b = self.k, self.wide / 2, self.deep / 2
        if "shape" in k:
            names, ring = list(map(str, range(len(k["shape"])))), k["shape"]
        else:
            names, ring = [], []
            square = [(-a, b), (a, b), (a, -b), (-a, -b)]
            for i, (corner, side) in enumerate(zip(CORNERS, SIDES)):
                p, q = square[i - 1], square[i]
                off = k.get("cut", {}).get(corner), \
                    k.get("rounded", {}).get(corner)
                if any(off):
                    some = quarter(p, q, square[(i + 1) % 4],
                                   *(off[0], 1) if off[0] else (off[1], 4))
                    names += [corner] * (len(some) - 1)
                    ring += some
                else:
                    ring.append(q)
                names.append(side)
        # Turned by so many degrees, `askew` on its plot.
        s, c = (f(math.radians(k.get("askew", 0))) for f in (
            math.sin, math.cos))
        return names, [[self.a + c * a + s * b, self.b + c * b - s * a]
                       for a, b in ring]

    def rings(self):
        """Its plan as convex ones: with a `bay`, `[wide, deep]`, the front
        right corner is hollow, a quarter of an ellipse."""
        if self.k.get("round"):
            return [drum(self.a, self.b, self.wide / 2)]
        if "bay" not in self.k:
            return [[tuple(q) for q in self.plan]]
        (r, s), n = self.k["bay"], 8
        (a0, b1), (a1, _), (_, b0), _ = self.plan
        ring = [(a0, b1), *((a1 - r * math.cos(t), b1 - s * math.sin(t))
                            for t in (math.pi / 2 * i / n
                                      for i in range(n + 1))), (a1, b0)]
        return [[p, q, (a0, b0)] for p, q in zip(ring, ring[1:])]

    def walls(self):
        """Side -> the plane, from where to where and how high it goes."""
        a, b, z = self.wide / 2, self.deep / 2, (self.foot, self.top)
        across, along = ((self.a - a, self.a + a), (self.b - b, self.b + b))
        return {"front": ("front", self.b + b, across, z),
                "right": ("right", self.a + a, along, z),
                "back": ("back", self.b - b, across, z),
                "left": ("left", self.a - a, along, z)}

    def hidden(self):
        """The walls that lie within a longer one in the same plane."""
        def within(q, p):
            return p[0] <= q[0] and q[1] <= p[1]

        return [i for i, side in enumerate(self.sides) if side in SIDES
                for _, place, span, z in [self.walls()[side]]
                if any(s == side and abs(q - place) < 0.3 and within(span, p)
                       and within(z, h) and (p, h) != (span, z)
                       for s, q, p, h in self.plot.walls)]

    # What the fittings ask.

    def rows(self, k):
        """Wall -> places, of what stands in rows."""
        at = {}
        for name, some in k.items():
            for side in ROWS.get(name, (name,)):
                if side in self.sides:
                    at[self.sides.index(side)] = [
                        self.long(side) * (i + 0.5) / some
                        for i in range(some)
                    ] if isinstance(some, int) else some
        return at

    def long(self, side):
        """How long that wall is."""
        i = self.sides.index(side)
        return math.dist(self.plan[i], self.plan[(i + 1) % len(self.plan)])

    def heights(self, k):
        """Of the `floors` of a fitting."""
        some = {"ground": self.floors[:1], "upper": self.floors[1:],
                "top": self.floors[-1:], None: self.floors}
        floors = k.get("floors")
        return [self.floors[i] for i in floors] if isinstance(floors, list) \
            else some[floors]

    def box(self, wide, deep, low, high, colour, places):
        """One from each of the `places` of its back left corner."""
        if not (wide > 0 and deep > 0 and low < high):
            raise ValueError(f"no such box: {wide, deep, low, high}")
        self.look.boxes += [(b * PX, (b + deep) * PX, a * PX, (a + wide) * PX,
                             low * UP, high * UP, colour) for a, b in places]

    # Drawing.

    def at(self, q, h):
        return self.fr.world(q[1] * PX, q[0] * PX, h * UP)

    def face(self, ring, colour, inside, shader=None):
        """Any convex face, `inside` a point behind it."""
        ring = [self.at(q, h) for q, h in ring]
        for i in range(1, len(ring) - 1, 2):
            add_face(self.model, [ring[0], *ring[i:i + 3]], colour,
                     outward=self.at(*inside), shader=shader)

    def draw(self) -> None:
        for ring in self.rings():
            self.draw_on(ring)

    def draw_on(self, ring) -> None:
        look = self.look
        for box in look.boxes:
            add_block(self.model, self.fr, *box)
        self.middle = tuple(sum(v) / len(ring) for v in zip(*ring))
        foot = self.foot
        for i, w in enumerate(walls_of(ring)):
            if i in self.open or foot == self.top:
                continue    # there is only a roof
            self.face([(w.c, foot), (w.d, foot), (w.d, self.top),
                       (w.c, self.top)], self.paint, (self.middle, foot),
                      self.wall(i, w))
            for some in look.windows:
                if some.deep:
                    self.recesses(i, w, some)
        for low, high, out, colour in look.ledges:
            self.prism(grown(ring, out), low, high, colour)
        for g in look.balconies:
            self.balconies(ring, *g)
        if look.rail:
            self.rail(ring, *look.rail)
        if look.parapet:
            self.parapet(ring, *look.parapet)
        if look.roof:
            look.roof.draw(self, ring)
        else:
            self.ends(ring, foot, self.top, self.paint, self.deck)

    def ends(self, ring, h0, h1, colour, deck=None):
        """What is under and over it, that a `deck` of felt."""
        self.face([(q, h0) for q in ring], colour, (self.middle, h0 + 9))
        self.face([(q, h1) for q in ring], deck or colour,
                  (self.middle, h1 - 9), deck and felt(self.fr, deck))

    def prism(self, ring, h0, h1, colour):
        for w in walls_of(ring):
            self.face([(w.c, h0), (w.d, h0), (w.d, h1), (w.c, h1)],
                      colour, (self.middle, h0))
        self.ends(ring, h0, h1, colour)

    def parapet(self, ring, high, colour):
        # Behind the wall of a body that goes on above.
        ring, top = grown(ring, -0.05), self.top + high
        inner = grown(ring, -RIM)
        for i, (w, v) in enumerate(zip(walls_of(ring), walls_of(inner))):
            if i in self.open:
                continue
            for h0, h1, c in ((self.top, top - RIM, self.paint),
                              (top - RIM, top, colour)):
                for q, r, behind in ((w.c, w.d, v.c), (v.c, v.d, w.c)):
                    self.face([(q, h0), (r, h0), (r, h1), (q, h1)],
                              c, (behind, h0))
            self.face([(q, top) for q in (w.c, w.d, v.d, v.c)], colour,
                      (w.c, self.top))

    def balconies(self, ring, at, lows, wide, high, out, floor, rail):
        for i, wall in enumerate(walls_of(ring)):
            for u in at.get(i, ()):
                a, b = u - wide / 2, u + wide / 2
                for h in lows:
                    # The floor, then the front and the two ends of the rail.
                    for u0, u1, d0, d1, low, top, colour in (
                            (a, b, 0, out, h - 1.5, h, floor),
                            (a, b, out - 1, out, h, h + high, rail),
                            (a, a + 1, 0, out, h, h + high, rail),
                            (b - 1, b, 0, out, h, h + high, rail)):
                        self.prism([wall.point(u, -d) for u, d in (
                            (u0, d1), (u1, d1), (u1, d0), (u0, d0))],
                            low, top, colour)

    def rail(self, ring, high, colour):
        colour, local = np.array(colour, float), self.fr.local
        for i, w in enumerate(walls_of(ring)):
            if i in self.open:
                continue

            def shader(wx, wy, sx, sy, wz, w=w):
                b, a = local(wx, wy)
                u = (a / PX - w.c[0]) * w.along[0] \
                    + (b / PX - w.c[1]) * w.along[1]
                h = wz / UP - self.top
                return np.tile(colour, (len(u), 1)), \
                    (u / 2.6 % 1 < 0.55) | (h > high - 2) | (h < 1)
            shader.wants_z = True
            face = [(w.c, self.top), (w.d, self.top), (w.d, self.top + high),
                    (w.c, self.top + high)]
            # Seen from both sides.
            for q in (self.middle, w.point(w.length / 2, -9)):
                self.face(face, colour, (q, self.top), shader)

    def wall(self, i: int, wall: Wall):
        """The shader of the wall `i`."""
        look = self.look
        some = [patch(0, 99, low, high, colour)
                for low, high, colour in look.bands]
        if look.corners:
            w, colour = look.corners
            some += [patch(u, u + w, 0, 999, colour)
                     for u in (0, wall.length - w)]
        some += [q for one in look.windows for q in one.patches(i)]
        return self.painted(wall, self.paint, some, look.timber,
                            look.brick and (*look.brick, i))

    def painted(self, wall: Wall, base, patches, timber=None, brick=None):
        """The shader of one in the colour `base` under some `patches`."""
        some = [(*q[:4], q[4] and np.array(q[4], float), q[5])
                for q in patches]
        base, local = np.array(base, float), self.fr.local
        (a0, b0), (da, db) = wall.c, wall.along

        def shader(wx, wy, sx, sy, wz):
            b, a = local(wx, wy)
            u = (a / PX - a0) * da + (b / PX - b0) * db
            h = wz / UP
            rgb, solid = np.tile(base, (len(u), 1)), np.ones(len(u), bool)
            if brick:
                colour, share, i = brick
                row = np.floor(h / 1.6)
                burnt = hash_noise01(
                    (u / 0.9 + row % 2 / 2 + 99).astype(np.uint32),
                    (row + 7 * i).astype(np.uint32))
                rgb *= (1.0 + 0.27 * (cloud(u + 40 * i, h, 14.0) - 0.74)
                        )[:, None]
                rgb[burnt < share] = colour
            if timber:
                colour, *frame = timber
                rgb[framed(u, h, wall.length, *frame)] = colour
            for u0, u1, low, high, colour, arch in some:
                m = (u > u0) & (u < u1) & (h > low) & (h < high)
                if arch:
                    r = (u1 - u0) / 2
                    m &= np.hypot(u - u0 - r, np.maximum(
                        h - high + r, 0)) < r
                solid[m] = colour is not None
                if colour is not None:
                    rgb[m] = colour
            n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
            return grained(rgb, 0.94 + 0.12 * n), solid
        shader.wants_z = True
        return shader

    def recesses(self, i: int, wall: Wall, some: Windows) -> None:
        """What is seen through the deep ones: the jambs, and the pane."""
        for u0, u1, low, high in some.places(i):
            pane = Wall(*(wall.point(u, some.deep) for u in (u0, u1)))
            c, d = wall.point(u0), wall.point(u1)
            for e, q, out in ((c, pane.c, u0 - 9), (d, pane.d, u1 + 9)):
                self.face([(e, low), (q, low), (q, high), (e, high)],
                          self.paint, (wall.point(out), low))
            # One on the ground lies on the floor of the body.
            for h, inside in ((low + 2 * TIE, low - 9), (high, high + 9)):
                self.face([(q, h) for q in (c, d, pane.d, pane.c)],
                          self.paint, (c, inside))
            self.face([(pane.c, low), (pane.d, low), (pane.d, high),
                       (pane.c, high)], some.glass, (pane.point(0, 9), low),
                      self.painted(pane, some.glass, some.bars(
                          0, u1 - u0, low, high)))


# --- Roofs -------------------------------------------------------------------

@dataclass
class Dormers:
    """`at` places along each wall, `out` from the eaves, under a gable or, a
    row of `panes`, under one slope."""
    at: dict
    wide: float
    high: float
    out: float
    wall: tuple
    glass: tuple
    panes: int = 0


@dataclass
class Roof:
    """`line`, `(in, up)` from the eaves, on all walls but the `gables`, flat
    over its end; `clips`, `(gable, h)`, hip one from `h` over the eaves on;
    `trim` and `verge` the colours of its hips and gables; `rafters`
    `(pitch, colour under them)` for the bare timbers."""
    line: list
    eaves: float
    gables: list
    colour: tuple
    clips: list = ()
    sheets: bool = False
    rafters: tuple = None
    trim: tuple = None
    verge: tuple = None
    dormers: Dormers = None

    def draw(self, body: Body, plan) -> None:
        ring = grown(plan, self.eaves)
        sides = walls_of(ring)
        slopes = [w for i, w in enumerate(sides) if i not in self.gables]
        line = [(d, body.top + up) for d, up in self.line]
        ds, hs = zip(*line)
        # A hip over a gable is the slope of a wall further out.
        slopes += [sides[i].moved(float(np.interp(body.top + up, hs, ds)))
                   for i, up in self.clips]
        low = body.middle, body.top - 9
        for w in slopes:
            tiles = self.tiles(Frame([y - x for x, y in zip(
                body.at(w.c, 0), body.at(w.d, 0))][:2], body.at(w.c, 0)[:2]))
            mine = ring
            for v in slopes:
                if v is not w:
                    mine = cut(mine, lambda q, v=v: v.depth(q) - w.depth(q))
            for (d0, h0), (d1, h1) in zip(line, line[1:]):
                part = cut(cut(mine, lambda q: w.depth(q) - d0),
                           lambda q: d1 - w.depth(q))
                if len(part) > 2:
                    body.face([(q, h0 + (h1 - h0) * (w.depth(q) - d0)
                                / (d1 - d0)) for q in part], self.colour,
                              low, tiles)
        flat = ring
        for w in slopes:
            flat = cut(flat, lambda q, w=w: w.depth(q) - ds[-1])
        if len(flat) > 2:
            body.face([(q, hs[-1]) for q in flat], self.colour, low,
                      felt(body.fr, self.colour))
        for i in self.gables:
            self.gable(body, i, sides[i], walls_of(plan)[i], slopes, ds, hs)
        if self.trim:
            # Lead on the hips.
            for (d0, h0), (d1, h1) in zip(line, line[1:]):
                for q, r in zip(grown(ring, -d0), grown(ring, -d1)):
                    add_beam(body.model, body.at(q, h0), body.at(r, h1),
                             1.2 * PX, self.trim)
        if self.dormers:
            for i, places in self.dormers.at.items():
                self.dormers_on(body, sides[i], places)

    def tiles(self, along: Frame):
        if self.rafters:
            return rafters(along, self.colour, *self.rafters)
        return (sheets if self.sheets else slates)(along, self.colour)

    def gable(self, body, i, side: Wall, wall: Wall, slopes, ds, hs) -> None:
        """The `wall` up to the roof, whose edge is over the `side`."""
        us = {0.0, side.length}
        # It bends where the slopes meet or bend themselves.
        for v in slopes:
            d0, d1 = v.depth(side.c), v.depth(side.d)
            us |= {side.length * (d - d0) / (d1 - d0) for d in ds
                   if min(d0, d1) < d < max(d0, d1)}
            for x in slopes:
                e0, e1 = d0 - x.depth(side.c), d1 - x.depth(side.d)
                if e0 * e1 < -1e-9:
                    us.add(side.length * e0 / (e0 - e1))

        def high(u):
            q = side.point(u)
            return float(np.interp(min(w.depth(q) for w in slopes), ds, hs))
        k, us = wall.length / side.length, sorted(us)
        for u, v in zip(us, us[1:]):
            if v - u < 1e-6:    # one bend, computed twice
                continue
            p, q = wall.point(u * k), wall.point(v * k)
            body.face([(p, body.top), (q, body.top), (q, high(v)),
                       (p, high(u))], body.paint, (body.middle, body.top - 9),
                      body.wall(i, wall))
            if self.verge:
                add_beam(body.model, body.at(p, high(u)), body.at(q, high(v)),
                         1.5 * PX, self.verge)

    def dormers_on(self, body, wall: Wall, places) -> None:
        deep = self.line[-1][0]
        o, e, out = (body.at(q, 0)[:2] for q in (
            wall.point(0, deep), wall.point(1, deep), wall.point(0)))
        rf = Frame([y - x for x, y in zip(o, e)], o)
        side = 1 if rf.local(*out)[1] > 0 else -1
        slope = [((deep - x) * PX, (body.top + h - body.top) * UP)
                 for x, h in self.line]
        for u in places:
            self.dormer(body.model, rf, side, u * PX, slope, body.top * UP)

    def dormer(self, model, rf: Frame, side: int, at, line, z) -> None:
        """One `at` along the axis of `rf`, on its `side`; it runs back into
        the slope `line`, `(out, up)` from the eaves at `z`."""
        d, colour = self.dormers, self.colour
        half, up, n = PX * d.wide / 2, UP * d.high, d.panes
        front = line[0][0] - PX * d.out
        qs, hs = zip(*line[::-1])
        foot = z + float(np.interp(front, qs, hs))
        ridge = min(foot + up + (5 * PX if n else 0.6 * (UP / PX) * half),
                    z + line[-1][1])
        eave = min(foot + up, ridge - 0.01)
        # Where the slope is as high as the ridge.
        back = float(np.interp(ridge - z, hs[::-1], qs[::-1]))

        def pt(a, q, h):
            return rf.world(at + a, side * q, h)
        inside, low = pt(0, (front + back) / 2, foot), foot - 0.01

        def face(ring, paint, shader=None):
            add_face(model, [pt(*q) for q in ring], paint, outward=inside,
                     shader=shader)
        wide, out = half + 0.012, front + 0.015
        if n:
            face([(-wide, out, eave), (wide, out, eave), (wide, back, ridge),
                  (-wide, back, ridge)], colour, roofing(rf, colour))
        for s in (-1, 1):
            face([(0, front, low), (s * half, front, low),
                  (s * half, front, eave), (0, front, eave if n else ridge)],
                 d.wall)
            face([(s * half, front, low), (s * half, back, low),
                  (s * half, back, ridge if n else eave),
                  (s * half, front, eave)], d.wall)
            if not n:
                face([(s * wide, out, eave - 0.01),
                      (s * wide, back, eave - 0.01), (0, back, ridge),
                      (0, out, ridge)], colour,
                     roofing(Frame(rf.v, rf.world(at, 0, 0)[:2]), colour))
        part = half / max(n, 1)
        pane = (0.3 if n else 0.55) * part
        for i in range(max(n, 1)):
            a = (2 * i + 1) * part - half
            face([(a + u, front + 0.004, h) for u, h in (
                (-pane, foot + 0.2 * up), (pane, foot + 0.2 * up),
                (pane, eave - 0.05 * up), (-pane, eave - 0.05 * up))],
                 d.glass)


def bent(kind, deep, high):
    """How a roof climbs, `[in, up]`, over the `deep` of its slope."""
    if kind == "mansard":
        return [[2, 0.6 * high], [4, high]]
    if kind == "dome":
        return [[deep * (1 - math.cos(t)), high * math.sin(t)] for t in (
            math.pi / 12 * i for i in range(1, 7))]
    return [[deep, high]]


# --- Fittings ----------------------------------------------------------------

def windows(body: Body, k):
    """`wide`, from `low` to `high`, in a `rim`, of `panes`
    between `posts`; `deep` in the wall, with an `arch`, `shutters`, or a
    `hood` over them, or so many `abreast` at each place.  By night all are
    lit, or a share of them, `lit`."""
    wide, low, n = k.get("wide", 4), k.get("low", 4), k.get("abreast", 1)
    rows = {side: [u + (i - (n - 1) / 2) * (wide + 1)
                   for u in at for i in range(n)]
            for side, at in body.rows(k).items()}
    paints = {q: body.colour(k[q]) for q in ("rim", "shutters", "hood")
              if q in k}
    if "panes" in k:
        paints["bar"] = body.colour(k.get("posts", k.get("rim", "white")))
    body.look.windows.append(Windows(
        rows, [f + low for f in body.heights(k)], wide,
        k.get("high", low + 7) - low, body.colour(k.get("paint", "glass")),
        **paints, **{q: k[q] for q in ("panes", "lit", "deep", "arch")
                     if q in k}))


def door(body: Body, k):
    """`front = 1` puts it in the middle, `front = [9]` there; an "arch" is
    open."""
    windows(body, {"paint": "wood", "low": 0, "high": 11, "wide": 6,
                   "floors": "ground"} | k)


def shop(body: Body, k):
    """A front of glass on the ground floor, from end to end of the `sides`,
    `high`, with a post every five pixels."""
    high = k.get("high", 10)
    post = body.colour(k.get("paint", "white"))
    for side in k["sides"]:
        long, at = body.long(side), body.sides.index(side)
        n = round(long / 5)
        body.look.windows += [
            Windows({at: [long / 2]}, [body.foot + 1], long - 1, high,
                    body.colour("glass")),
            Windows({at: [long * i / n for i in range(1, n)]},
                    [body.foot + 1], 0.8, high, post)]


def grid(body: Body, k):
    """The joints of a curtain wall, `wide` and `high` apart."""
    paint, high = body.colour(k["paint"]), body.top - body.foot
    n = round(high / k["high"])
    body.look.bands += [
        (z, z + 1, paint) for z in (body.foot + high / n * i
                                    for i in range(1, n))]
    joints = {}
    for i, side in enumerate(body.sides):
        long = body.long(side)
        m = max(1, round(long / k["wide"]))
        joints[i] = [long * j / m for j in range(1, m)]
    body.look.windows.append(Windows(joints, [body.foot], 1, high, paint))


def stripe(body: Body, k):
    """Paint round it, from `low` to `high` over each floor, or to the top."""
    body.look.bands += [(f + k["low"], f + k.get("high", 99),
                         body.colour(k["paint"])) for f in body.heights(k)]


def gable(body: Body, k):
    """The wall above the eaves."""
    body.look.bands.append((body.top, 999, body.colour(k["paint"])))


def pilasters(body: Body, k):
    """`wide`, from the ground to the eaves."""
    body.look.windows.append(Windows(
        body.rows(k), [body.foot], k["wide"], body.top - body.foot,
        body.colour(k["paint"])))


def corners(body: Body, k):
    """Of another paint, so `wide`."""
    body.look.corners = k["wide"], body.colour(k["paint"])


def ledge(body: Body, k):
    """That stands `out`, `high`, at `low` over each floor, and does not cover
    the roof."""
    high = k.get("high", 2)
    for f in body.heights(k):
        low = min(f + k.get("low", -1), body.top - high - 0.05)
        body.look.ledges.append((low, low + high, k.get("out", 1),
                                 body.colour(k["paint"])))


def timber(body: Body, k):
    """Half-timbered, from `low` up: posts `apart` and rails between the
    `rows`, a brace in each `brace`th field."""
    body.look.timber = (body.colour(k["paint"]), k.get("low", 0) + body.foot,
                        k["apart"], k.get("rows", 8), k.get("brace", 0))


def brick(body: Body, k):
    """A `share` of them burnt darker, and the wall stained."""
    body.look.brick = body.colour(k["paint"]), k.get("share", 0.05)


def balconies(body: Body, k):
    """`wide` and `out`, with a rail `high`, solid or of bars `apart`."""
    if "apart" in k:
        return railings(body, k)
    body.look.balconies.append((
        body.rows(k), body.heights(k), k["wide"], k.get("high", 4),
        k.get("out", 4), body.colour(k.get("floor", "stone")),
        body.colour(k["paint"])))


def railings(body: Body, k):
    """Before the windows, bars with a rail over them."""
    paint, wide, high = body.colour(k["paint"]), k["wide"], k.get("high", 4)
    n = max(1, round(wide / k["apart"]))
    for i, places in body.rows(k).items():
        p, q = (body.plan[(i + j) % len(body.plan)] for j in (0, 1))
        u, v = ((b - a) / math.dist(p, q) for a, b in zip(p, q))
        for f in body.heights(k):
            low = f + k.get("low", 0)
            for size, z0, z1, some in (
                    (0.8, low, low + high, [j / n for j in range(n + 1)]),
                    (wide, low + high - 1, low + high, [0.5])):
                body.box(
                    max(size * abs(u), 0.6), max(size * abs(v), 0.6), z0, z1,
                    paint, [[c + e * (t + wide * (s - 0.5)) + d * k["out"]
                             - max(size * abs(e), 0.6) / 2 for c, e, d in (
                                 (p[0], u, -v), (p[1], v, u))]
                            for t in places for s in some])


def rail(body: Body, k):
    """A balustrade round the top."""
    body.look.rail = k.get("high", 5), body.colour(k["paint"])


def parapet(body: Body, k):
    """The wall goes on over the roof, with a coping of this `paint`."""
    body.look.parapet = k.get("high", 2), body.colour(k["paint"])


def on_roof(body: Body, k):
    """Blocks at `at` of the middle of the body, from the top of the walls up
    to `high`: chimneys, vents, a hut over the stairs."""
    blocks(body, {"wide": 3, "paint": "soot"} | k, body.top - 1,
           body.top + k["high"])


def bars(body: Body, k):
    """Blocks at `at` of the middle of the body from `low` to `high` over
    each of the `floors`: canopies, sills, beams, posts."""
    for z in body.heights(k):
        blocks(body, k, z + k.get("low", 0), z + k["high"])


def blocks(body: Body, k, low, high):
    wide = k["wide"]
    deep = k.get("deep", wide)
    body.box(wide, deep, low, high, body.colour(k["paint"]),
             [[body.a + a - wide / 2, body.b + b - deep / 2]
              for a, b in body.plot.spots(k["at"])])


def roof(body: Body, k):
    """"flat", with `eaves` a slab, its edge the `trim`, or up to `high` over
    the walls: a "gable" with its ridge `along` "wide" or "deep", a "hip", a
    "half-hip", a "mansard" with a flat top, a "dome", or a "shed" that falls
    to one `side`; or it bends at each `[in, up]` of its `slope` and is flat
    over the last.  `gables` are the walls that go up to it, if not those one
    expects.  It is of slates, of `sheets` of iron, or bare `rafters` so far
    apart with a paint `under` them."""
    kind = k.get("kind", "gable")
    paint = body.plot.paint(k.get("paint", "roof"))
    if kind == "flat":
        body.deck = paint
        if "eaves" in k:
            a, b = body.wide / 2 + k["eaves"], body.deep / 2 + k["eaves"]
            top = body.top + k.get("high", 2)
            for low, high, one in (
                    (body.top - 0.5, top, body.colour(k["trim"])
                     if "trim" in k else paint), (top, top + 0.2, paint)):
                body.box(2 * a, 2 * b, low, high, one,
                         [[body.a - a, body.b - b]])
        return
    eaves = k.get("eaves", 1.5)
    across = k.get("along", "wide") == "wide"
    if kind == "shed":
        gables = [q for q in body.sides if q != k["side"]]
        span = body.wide if k["side"] in ROWS["sides"] else body.deep
    else:
        gables = [] if kind not in ("gable", "half-hip") else \
            ROWS["sides" if across else "faces"]
        span = (body.deep if across else body.wide) / 2 if gables \
            else min(body.wide, body.deep) / 2
    gables = [body.sides.index(q) for q in k.get("gables", gables)
              if q in body.sides]
    line = k.get("slope") or bent(kind, span + eaves, k["high"])
    # It is over the walls, and lower at the eaves.
    (deep, up), pitched = line[0], kind not in ("mansard", "dome")
    drop = up * eaves / (deep - eaves) if pitched and deep > 2 * eaves else 0
    out = body.look.roof = Roof([[0, -drop], *line], eaves, gables, paint,
                                sheets="sheets" in k)
    if kind == "half-hip":
        out.clips = [[i, k.get("clip", 0.5) * line[-1][1]] for i in gables]
    if "rafters" in k:
        out.rafters = k["rafters"], \
            k.get("under") and body.plot.paint(k["under"])
    if "trim" in k:
        setattr(out, "verge" if gables else "trim", body.colour(k["trim"]))
    if "dormers" in k:
        d = k["dormers"]
        out.dormers = Dormers(
            {i: [u + eaves for u in at] for i, at in body.rows(d).items()},
            d["wide"], d["high"], d.get("in", 2),
            body.colour(d.get("paint", "wall")),
            body.colour(d.get("glass", "glass")), d.get("panes", 0))


FITTINGS = {
    "windows": windows, "door": door, "doors": door, "shop": shop,
    "grid": grid, "stripe": stripe, "ledge": ledge, "timber": timber,
    "brick": brick, "balconies": balconies, "rail": rail, "parapet": parapet,
    "gable": gable, "corners": corners, "pilasters": pilasters,
    "roof": roof, "chimney": on_roof, "vents": on_roof, "hut": on_roof,
    "bars": bars}


def each_body(plot, k):
    """One of the table `k` at each `at`."""
    if "shape" in k:
        k = {q: 2 * max(abs(p[i]) for p in k["shape"])
             for i, q in enumerate(("wide", "deep"))} | k
    return [Body(plot, k, at) for at in plot.spots(
        k.get("at", [0, 0]), k["wide"], k.get("deep", k["wide"]))]


def bodies(plot, k):
    for body in each_body(plot, k):
        body.open = body.hidden()
        plot.shrink += 0.004    # of two walls in one plane the first is seen
        body.wide, body.deep = (v - plot.shrink for v in (body.wide, body.deep))
        body.sides, body.plan = body.outline()
        for name, how in k.items():
            if stem(name, FITTINGS) in FITTINGS:
                FITTINGS[stem(name, FITTINGS)](body, how)
        body.draw()
