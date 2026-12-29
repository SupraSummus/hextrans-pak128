"""The bodies of buildings, walls, windows and roof, from the tables of
`words.py`; what a word of theirs means says the function of that name.

`a` runs to the right of one looking at the front, `b` to the front and `h`
up, in pixels of pak128's drawing.  The pixel `(x, y)` of its cell shows

    x = 64 + a - b,    y = 96 + (a + b) / 2 - h

so a width measured in pixels across is the length of a wall.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from itertools import product

import numpy as np

from .building_kit import add_beam
from .laid import PX, ROOFS, UP, bond, gable_wall, gravel
from .panes import panes
from .shaders import cell_noise, everywhere, pixel_noise
from .snow import sweep
from .solids import Frame, add_block, add_face
from .special_colours import grained
from .textures import cloud, flowers

RIM = 1.0
# The centre of a pixel often falls on the edge of a window: on one side it
# is in and on the other out, whatever the last bit says.
TIE = 0.01
BAND = 6               # panes across, and a window is that of several rooms
SHELF = 6              # in a shop window, one over the other
SIDES = ("front", "right", "back", "left")
CORNERS = ("front left", "front right", "back right", "back left")
BLOSSOM = "red_bloom", "red_bloom", "yellow_bloom"
ROWS = {"faces": ("front", "back"), "sides": ("right", "left")}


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

    def within(self, other):
        """Whether it lies in the plane of the `other`, and not beside it."""
        u0, u1 = (sum((x - p) * v for x, p, v in zip(q, other.c, other.along))
                  for q in (self.c, self.d))
        return -TIE < u0 < u1 < other.length + TIE and all(
            abs(other.depth(q)) < 0.3 for q in (self.c, self.d))

    def beside(self, plan, out=0.3):
        """From where to where the convex `plan` lies against it outside."""
        u0, u1 = 0, self.length
        for v in walls_of(plan):
            d0, d1 = (v.depth(self.point(u, -out)) for u in (0, self.length))
            if max(d0, d1) <= 0:
                return 0, 0
            if d0 * d1 < 0:
                u = self.length * d0 / (d0 - d1)
                u0, u1 = (max(u0, u), u1) if d0 < 0 else (u0, min(u1, u))
        return u0, u1

    def moved(self, out):
        return Wall(*(self.point(u, -out) for u in (0, self.length)))


def walls_of(ring) -> list[Wall]:
    return [Wall(c, d) for c, d in zip(ring, ring[1:] + ring[:1])]


def drum(r, n):
    """A plan of `n` walls round a circle, and their names: that of the side
    one faces, or its number from the front on."""
    r /= math.cos(math.pi / n)
    return [SIDES[4 * k // n % 4] if 4 * k % n == 0 else str(k)
            for k in range(1, n + 1)], [
        (r * math.sin(t), r * math.cos(t)) for t in (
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

def rafters(fr: Frame, colour, pitch, under):
    """Timbers down the slope with a batten across them here and there, over
    something of the colour `under`, or over nothing."""
    colour = np.array(colour, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        on = (s / PX % pitch < 1.6) | (np.abs(p) / PX % 6 < 0.8)
        n = pixel_noise(sx, sy)
        rgb = np.where(on[:, None], colour, colour if under is None else under)
        return grained(rgb, 0.88 + 0.24 * n), on | (under is not None)
    return shader


def glazed(shader, fr: Frame, places, wide, high, glass):
    """The slope of the `shader` with windows in it."""
    def through(wx, wy, sx, sy, *wz):
        rgb, solid = shader(wx, wy, sx, sy, *wz)
        s, p = (v / PX for v in fr.local(wx, wy))
        for u, up in places:
            rgb[(np.abs(s - u) < wide / 2) & (np.abs(p) > up)
                & (np.abs(p) < up + high)] = panes(glass, [u], [up])[0]
        return rgb, solid
    return through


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


def patch(u0, u1, low, high, colour, shape=None):
    """Of a wall, from and to, that is painted over: under an "arch" or a
    "pointed" one, "round", a "curtain" gathered to either side, a "gable",
    or only what is "braced" in it."""
    return u0, u1, low, high, colour, shape


@dataclass
class Windows:
    """Some that are alike: `at` their places on each wall, `lows` their
    sills, and what `windows` says of them, in colours."""
    at: dict
    lows: list
    wide: float
    high: float
    glass: tuple                                    # or `SomeLit`
    rim: tuple = None
    bar: tuple = None
    panes: tuple = None                             # across, up
    deep: float = 0
    reveal: tuple = None
    shape: str = None
    shutters: tuple = None
    hood: tuple = None
    gabled: bool = False
    sill: tuple = None
    curtain: tuple = None
    goods: tuple = ()

    def places(self, i: int):
        """`(from, to, low, high)` of those on the wall `i`."""
        w, h = self.wide, self.high
        return [(u - w / 2 - TIE, u + w / 2 - TIE, low - TIE, low + h - TIE)
                for low in self.lows for u in self.at.get(i, ())]

    def patches(self, i: int):
        return [q for place in self.places(i) for q in self.parts(*place)]

    def parts(self, u0, u1, low, high):
        rim = RIM if self.rim else 0
        out, over = (u0 - RIM, u1 + RIM), (u0 - rim - 1, u1 + rim + 1)
        foot, top = low - rim, high + rim
        if self.hood:
            rise = 0.4 * (over[1] - over[0]) if self.gabled else 1
            yield patch(*over, top, top + 1 + rise, self.hood,
                        "gable" if self.gabled else None)
        if self.sill:
            yield patch(*over, foot - 1, foot, self.sill)
        if self.shutters:
            yield patch(out[0] - 2, out[1] + 2, low - RIM, high + RIM,
                        self.shutters)
        if self.rim:
            yield patch(*out, foot, top, self.rim, self.shape)
        if self.deep:
            yield patch(u0, u1, low, high, None, self.shape)
            return
        yield from self.glazed(u0, u1, low, high)
        yield from self.bars(u0, u1, low, high)

    def glazed(self, u0, u1, low, high):
        """The glass of one, lit or dark as a whole; behind a band of many
        panes there are several rooms, and each pane is for itself."""
        n = self.panes[0] if self.panes else 0
        n = n if n >= BAND else 1
        for k in range(n):
            a, b = (u0 + (u1 - u0) * i / n for i in (k, k + 1))
            lot = panes(self.glass, [int(a)], [int(low)])[0]
            yield patch(a, b, low, high, tuple(lot.tolist()), self.shape)

    def bars(self, u0, u1, low, high):
        """What one sees in the pane: goods on their shelves, a curtain, and
        the bars between the `panes`; a single transom is above the middle."""
        if self.goods:
            for z, u in product(np.arange(low, high - 2, SHELF),
                                np.arange(u0, u1 - 1, 2)):
                tall, kind = (cell_noise(np.array([u]), np.array([z + k]))[0]
                              for k in (0, 99))
                yield patch(u, u + 2, z, min(z + 1 + 4 * tall, high),
                            self.goods[int(kind * len(self.goods))])
        if self.curtain:
            yield patch(u0, u1, low, high, self.curtain, "curtain")
        if not self.bar:
            return
        n, rows = self.panes
        for up in [0.65] if rows == 2 else [k / rows for k in range(1, rows)]:
            up = low + up * (high - low)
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
    railings: list = field(default_factory=list)
    flowers: list = field(default_factory=list)
    corners: tuple = None                           # wide, colour
    timber: tuple = None
    brick: tuple = None                             # colour, share
    stones: tuple = None                     # colour, soot, wide, high
    stain: float = 0
    blotches: tuple = None                          # colour, share
    rail: tuple = None                              # high, colour
    parapet: tuple = None
    gable: tuple = None                             # outline, side, edge
    roof: "Roof" = None


class Body:
    """One of a `plot`, `at` its middle, and its `fittings`; its `deck` is
    the paint of a flat top, `laid` with gravel or as some ground is."""

    def __init__(self, plot, at, *, wide, deep, high=None, storeys=1,
                 storey=12, plinth=0, foot=0, on=None, paint="wall",
                 deck="felt", laid="gravel", round=False, shape=None, cut={},
                 rounded={}, askew=0, **fittings):
        self.plot, self.model, self.fr = plot, plot.model, plot.fr
        self.wide, self.deep = wide, deep
        self.a, self.b = at
        self.round, self.shape, self.askew = round, shape, askew
        self.cut, self.rounded = cut, rounded
        self.fittings = [(FITTINGS[stem(name, FITTINGS)], how)
                         for name, how in fittings.items()]
        self.foot = plot.foot(foot, on)
        self.floors = [self.foot + plinth + storey * i for i in range(storeys)]
        self.top = self.floors[-1] + storey if high is None \
            else self.foot + high
        self.floors = [z for z in self.floors if z < self.top] or [self.foot]
        self.sides, self.plan = self.outline()
        self.paint = self.colour(paint)
        self.deck, self.laid = plot.paint(deck), plot.laid(laid)
        self.open = []
        self.look = Look()

    def colour(self, name):
        return self.plot.paint(name, wall=True)

    def outline(self):
        """The names of the walls and the left end of each: a square, a
        corner of it `cut` off or `rounded` by so much, a `round` plan, or
        some `shape`, by its points.  A `round` one has twelve walls, or as
        many as it says."""
        a, b = self.wide / 2, self.deep / 2
        if self.round:
            names, ring = drum(a, 12 if self.round is True else self.round)
        elif self.shape:
            names, ring = list(map(str, range(len(self.shape)))), self.shape
        else:
            names, ring = [], []
            square = [(-a, b), (a, b), (a, -b), (-a, -b)]
            for i, (corner, side) in enumerate(zip(CORNERS, SIDES)):
                p, q = square[i - 1], square[i]
                off = self.cut.get(corner), self.rounded.get(corner)
                if any(off):
                    some = quarter(p, q, square[(i + 1) % 4],
                                   *(off[0], 1) if off[0] else (off[1], 4))
                    names += [corner] * (len(some) - 1)
                    ring += some
                else:
                    ring.append(q)
                names.append(side)
        # Turned by so many degrees, `askew` on its plot.
        s, c = (f(math.radians(self.askew)) for f in (
            math.sin, math.cos))
        return names, [[self.a + c * a + s * b, self.b + c * b - s * a]
                       for a, b in ring]

    def walls(self):
        """Each, from where to where and how high it goes."""
        return [(w, self.foot, self.top) for w in walls_of(self.plan)]

    def hidden(self):
        """Those that lie within a larger one in the same plane."""
        return [i for i, (w, low, high) in enumerate(self.walls())
                if any(w.within(v) and foot <= low and high <= top
                       and v.length * (top - foot) > w.length * (high - low)
                       + TIE for body in self.plot.bodies
                       for v, foot, top in body.walls())]

    def edges(self, ring, thick):
        """The strips so `thick` along the edges of the roof, but for where
        it goes on over another body, or against the wall of a higher one."""
        inner = grown(ring, -thick)
        for w, c, d in zip(walls_of(ring), inner, inner[1:] + inner[:1]):
            free = [(0, w.length)]
            for body in self.plot.bodies:
                if not body.foot < self.top < body.top + TIE:
                    continue
                u0, u1 = w.beside(body.plan)
                if u0 < u1:
                    free = [(a, b) for lo, hi in free
                            for a, b in ((lo, min(hi, u0)), (max(lo, u1), hi))
                            if b - a > thick]
            for a, b in free:
                # In a corner between two bodies it meets the other's.
                p, c = (w.c, c) if a == 0 else (
                    w.point(a - thick), w.point(a - thick, thick))
                q, e = (w.d, d) if b == w.length else (
                    w.point(b + thick), w.point(b + thick, thick))
                yield [p, q, e, c]

    # What the fittings ask.

    def rows(self, sides: dict):
        """Wall -> places, of what stands in rows on some `sides`."""
        at = {}
        for name, some in sides.items():
            for side in self.sides if name == "all" \
                    else ROWS.get(name, (name,)):
                at[self.sides.index(side)] = [
                    self.long(side) * (i + 0.5) / some for i in range(some)
                ] if isinstance(some, int) else some
        return at

    def long(self, side):
        """How long that wall is."""
        i = self.sides.index(side)
        return math.dist(self.plan[i], self.plan[(i + 1) % len(self.plan)])

    def heights(self, floors):
        """Of the `floors` of a fitting."""
        some = {"ground": self.floors[:1], "upper": self.floors[1:],
                "lower": self.floors[:-1], "top": self.floors[-1:],
                None: self.floors}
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
        look, ring = self.look, self.plan
        for box in look.boxes:
            add_block(self.model, self.fr, *box)
        self.middle = tuple(sum(v) / len(ring) for v in zip(*ring))
        foot = self.foot
        top = self.top - (look.roof.short if look.roof else 0)
        for i, w in enumerate(walls_of(ring)):
            if i in self.open or foot >= top:
                continue    # there is only a roof
            self.face([(w.c, foot), (w.d, foot), (w.d, top),
                       (w.c, top)], self.paint, (self.middle, foot),
                      self.wall(i, w))
            for some in look.windows:
                if some.deep:
                    self.recesses(i, w, some)
        for low, high, out, colour in look.ledges:
            self.prism(grown(ring, out), low, high, colour)
        for g in look.balconies:
            self.balconies(ring, *g)
        for g in look.railings:
            self.railings(ring, *g)
        for g in look.flowers:
            self.flowers(ring, *g)
        if look.rail:
            self.rail(ring, *look.rail)
        if look.parapet:
            self.parapet(ring, *look.parapet)
        if look.roof:
            look.roof.draw(self, ring)
            if look.gable:
                self.shaped_gables(ring, *look.gable)
        else:
            # The deck does not show before the foot of a parapet.
            self.ends(grown(ring, -0.1) if look.parapet else ring, foot,
                      self.top, self.paint, self.deck)

    def ends(self, ring, h0, h1, colour, deck=None, look=None):
        """What is under and over it, that a `deck` or as the shader `look`
        has it."""
        self.face([(q, h0) for q in ring], colour, (self.middle, h0 + 9))
        self.face([(q, h1) for q in ring], deck or colour,
                  (self.middle, h1 - 9),
                  self.laid(self.fr, deck) if deck else look)

    def prism(self, ring, h0, h1, colour, look=None):
        middle = tuple(sum(v) / len(ring) for v in zip(*ring))
        for w in walls_of(ring):
            self.face([(w.c, h0), (w.d, h0), (w.d, h1), (w.c, h1)],
                      colour, (middle, h0), look)
        self.ends(ring, h0, h1, colour, look=look)

    def parapet(self, ring, high, coping, colour):
        # Behind the wall of a body that goes on above.
        top = self.top + high
        for strip in self.edges(grown(ring, -0.05), RIM):
            self.prism(strip, self.top - RIM, top - coping, self.paint)
            self.prism(strip, top - coping, top, colour)

    def shaped_gables(self, ring, outline, side, edge):
        """Before the ends of the roof, whose eaves they hide."""
        for i in self.look.roof.gables:
            if side and self.sides[i] != side:
                continue
            wall = walls_of(ring)[i]
            (x, y, _), (x1, y1, _) = (self.at(wall.point(
                wall.length / 2, inn), 0) for inn in (0, -1))
            gable_wall(self.model, Frame((x1 - x, y1 - y), (x, y)), 0,
                       (self.look.roof.eaves + 0.4) * PX,
                       [(half * PX, (self.top + up) * UP)
                        for half, up in outline],
                       self.paint, shader=self.wall(i, wall), edge=edge)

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

    def flowers(self, ring, at, lows, wide, high, out, colour, look):
        for i, wall in enumerate(walls_of(ring)):
            for u, h in product(at.get(i, ()), lows):
                self.prism([wall.point(u + e * wide / 2, -d) for e, d in (
                    (-1, out), (1, out), (1, out - 2), (-1, out - 2))],
                    h, h + high, colour, look)

    def rail(self, ring, high, colour):
        for c, d, *_ in self.edges(ring, RIM):
            self.barred(Wall(c, d), self.top, high, 2, colour)

    def railings(self, ring, at, lows, wide, high, out, apart, colour):
        """Round three sides of a balcony."""
        for i, wall in enumerate(walls_of(ring)):
            for u, h in product(at.get(i, ()), lows):
                a, b, c, d = (wall.point(u + e * wide / 2, -o) for e, o in (
                    (-1, 0), (-1, out), (1, out), (1, 0)))
                for side in ((a, b), (b, c), (c, d)):
                    self.barred(Wall(*side), h, high, apart, colour)

    def barred(self, w: Wall, low, high, apart, colour):
        """Upright bars, so far `apart`, under a rail."""
        colour, local = np.array(colour, float), self.fr.local

        def shader(wx, wy, sx, sy, wz):
            b, a = local(wx, wy)
            u = (a / PX - w.c[0]) * w.along[0] \
                + (b / PX - w.c[1]) * w.along[1]
            return np.tile(colour, (len(u), 1)), \
                (u % apart < 1) | (wz / UP > low + high - 1)
        # Seen from both sides.
        for q in (w.point(w.length / 2, 9), w.point(w.length / 2, -9)):
            self.face([(w.c, low), (w.d, low), (w.d, low + high),
                       (w.c, low + high)], colour, (q, low), shader)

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
        return self.painted(wall, self.paint, some, look, i)

    def painted(self, wall: Wall, base, patches, look=None, i=0):
        """The shader of one in the colour `base` under some `patches`, with
        the timbers, bricks, stones, stains and blotches of the `look`."""
        look = look or Look()
        some = [(*q[:4], q[4] and np.array(q[4], float), q[5])
                for q in patches]
        base, local = np.array(base, float), self.fr.local
        (a0, b0), (da, db) = wall.c, wall.along

        def shader(wx, wy, sx, sy, wz):
            b, a = local(wx, wy)
            u = (a / PX - a0) * da + (b / PX - b0) * db
            h = wz / UP
            rgb, solid = everywhere(np.tile(base, (len(u), 1)))
            if look.stain:
                rgb *= (1 + look.stain * (cloud(u + 40 * i, h, 5.0) - 0.74)
                        )[:, None]
            if look.brick:
                colour, share = look.brick
                # Of a joint shows the point where it meets the next course.
                joints = (h % 2 < 1) & ((u + h // 2) % 2 < 1)
                rgb[joints & (bond(u + 40 * i, h)[0] < 4 * share)] = colour
            if look.stones:
                colour, (black, share), *size = look.stones
                one, joints = bond(u + 40 * i, h, *size)
                rgb *= (0.8 + 0.4 * one)[:, None]
                rgb[joints] = colour
                rgb[one < share] = black
            if look.blotches:
                colour, share = look.blotches
                rgb[cloud(u + 40 * i, h, 1.6) < share] = colour
            if look.timber:
                colour, *frame = look.timber
                rgb[framed(u, h, wall.length, *frame)] = colour
            for u0, u1, low, high, colour, shape in some:
                m = (u > u0) & (u < u1) & (h > low) & (h < high)
                r = (u1 - u0) / 2
                if shape == "arch":
                    m &= np.hypot(u - u0 - r, np.maximum(
                        h - high + r, 0)) < r
                elif shape == "pointed":
                    m &= np.hypot(np.abs(u - u0 - r) + r, np.maximum(
                        h - high + math.sqrt(3) * r, 0)) < 2 * r
                elif shape == "round":
                    m &= np.hypot((u - u0 - r) / r, 2 * (h - low) / (
                        high - low) - 1) < 1
                elif shape == "gable":
                    # Two boards that lean against each other.
                    m &= np.abs(high - h - np.abs(u - u0 - r)
                                * (high - low) / r - 0.8) < 0.8
                elif shape == "braced":
                    m &= (h > high - 1.5) | (np.abs(np.abs(u - u0 - r) - r * (
                        high - h) / (high - low)) < 1)
                elif shape == "curtain":
                    m &= np.abs(u - u0 - r) > \
                        0.75 * r * (high - h) / (high - low)
                solid[m] = colour is not None
                if colour is not None:
                    rgb[m] = colour
            n = pixel_noise(sx, sy)
            return grained(rgb, 0.94 + 0.12 * n), solid
        return shader

    def recesses(self, i: int, wall: Wall, some: Windows) -> None:
        """What is seen through the deep ones: the jambs, and the pane.  No
        snow blows in."""
        n = len(self.model.quads)
        reveal = some.reveal or self.paint
        gable = self.look.roof and i in self.look.roof.gables
        for u0, u1, low, high in some.places(i):
            # What goes past the end of the wall or its eaves is not there.
            u1 = min(u1, wall.length)
            if not gable:
                high = min(high, self.top)
            if u0 >= u1 or low >= high:
                continue
            pane = Wall(*(wall.point(u, some.deep) for u in (u0, u1)))
            c, d = wall.point(u0), wall.point(u1)
            for e, q, out in ((c, pane.c, u0 - 9), (d, pane.d, u1 + 9)):
                self.face([(e, low), (q, low), (q, high), (e, high)],
                          reveal, (wall.point(out), low))
            # One on the ground lies on the floor of the body.
            for h, inside in ((low + 2 * TIE, low - 9), (high, high + 9)):
                self.face([(q, h) for q in (c, d, pane.d, pane.c)],
                          some.sill or reveal, (c, inside))
            glass = [patch(a - u0, b - u0, *how) for a, b, *how
                     in some.glazed(u0, u1, low, high)]
            colour = glass[0][4]
            self.face([(pane.c, low), (pane.d, low), (pane.d, high),
                       (pane.c, high)], colour, (pane.point(0, 9), low),
                      self.painted(pane, colour, [
                          *glass, *some.bars(0, u1 - u0, low, high)]))
        sweep(self.model, n)


# --- Roofs -------------------------------------------------------------------

@dataclass
class Dormers:
    """`at` places along each wall, `inset` from the eaves, its front a `wall`
    with a `window`, under a gable, a round roof if the window is an arch, or,
    with a `row` of several, under one slope."""
    at: dict
    wide: float
    high: float
    inset: float
    wall: tuple
    window: Windows
    row: bool
    roof: tuple = None                              # if not as the house

    def outline(self):
        """The top of the front, `(along it, over its eaves)`."""
        r = self.wide / 2
        if self.row:
            return [(0, 0), (2 * r, 0)]
        if self.window.shape == "arch":
            return [(r - r * math.cos(t), r * math.sin(t))
                    for t in np.linspace(0, math.pi, 7).tolist()]
        return [(0, 0), (r, 0.6 * r), (2 * r, 0)]


@dataclass
class Roof:
    """`line`, `(in, up)` from the eaves, on all walls but the `gables`, flat
    over its end; `clips`, `(gable, h)`, hip one from `h` over the eaves on;
    `trim` and `verge` the colours of its hips and gables; `slopes` those of
    a slope over a wall that has its own; `rafters`
    `(pitch, colour under them)` for the bare timbers; `windows`, `glazed`
    with what a dict has for the wall."""
    line: list
    eaves: float
    gables: list
    colour: tuple
    clips: list = ()
    laid: str = "slates"
    rafters: tuple = None
    trim: tuple = None
    verge: tuple = None
    slopes: dict = field(default_factory=dict)
    dormers: Dormers = None
    windows: tuple = None

    @property
    def short(self):
        """How far under the tiles the walls end, which would show between
        them if both met in one line.  Only eaves hide such a gap."""
        return 0.4 if self.eaves else 0

    def draw(self, body: Body, plan) -> None:
        ring = grown(plan, self.eaves)
        sides = walls_of(ring)
        slopes = {w: i for i, w in enumerate(sides) if i not in self.gables}
        line = [(d, body.top + up) for d, up in self.line]
        ds, hs = zip(*line)
        # A hip over a gable is the slope of a wall further out.
        slopes |= {sides[i].moved(float(np.interp(body.top + up, hs, ds))): i
                   for i, up in self.clips}
        low = body.middle, body.top - 9
        for w, i in slopes.items():
            colour = self.slopes.get(i, self.colour)
            along = Frame([y - x for x, y in zip(
                body.at(w.c, 0), body.at(w.d, 0))][:2], body.at(w.c, 0)[:2])
            tiles = self.tiles(along, colour)
            if self.windows and w in sides:
                at, *panes = self.windows
                tiles = glazed(tiles, along, at.get(sides.index(w), ()),
                               *panes)
            mine = ring
            for v in slopes:
                if v is not w:
                    mine = cut(mine, lambda q, v=v: v.depth(q) - w.depth(q))
            for (d0, h0), (d1, h1) in zip(line, line[1:]):
                part = cut(cut(mine, lambda q: w.depth(q) - d0),
                           lambda q: d1 - w.depth(q))
                if len(part) > 2:
                    body.face([(q, h0 + (h1 - h0) * (w.depth(q) - d0)
                                / (d1 - d0)) for q in part], colour,
                              low, tiles)
        flat = ring
        for w in slopes:
            flat = cut(flat, lambda q, w=w: w.depth(q) - ds[-1])
        if len(flat) > 2:
            body.face([(q, hs[-1]) for q in flat], self.colour, low,
                      gravel(body.fr, self.colour))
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
                for u in places:
                    self.dormer(body, sides[i], u - self.dormers.wide / 2)

    def tiles(self, along: Frame, colour=None):
        colour = colour or self.colour
        if self.rafters:
            return rafters(along, colour, *self.rafters)
        return ROOFS[self.laid](along, colour)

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
            return float(np.interp(min(w.depth(q) for w in slopes), ds, hs)
                         ) - self.short
        k, us = wall.length / side.length, sorted(us)
        for u, v in zip(us, us[1:]):
            if v - u < 1e-6:    # one bend, computed twice
                continue
            p, q = wall.point(u * k), wall.point(v * k)
            low = body.top - self.short
            body.face([(p, low), (q, low), (q, high(v)),
                       (p, high(u))], body.paint, (body.middle, body.top - 9),
                      body.wall(i, wall))
            if self.verge:
                add_beam(body.model, body.at(p, high(u)), body.at(q, high(v)),
                         1.5 * PX, self.verge)

    def dormer(self, body, wall: Wall, u) -> None:
        """One at `u` along the `wall`; it runs back into the slope."""
        d, (ds, hs) = self.dormers, zip(*self.line)
        out = d.inset - 0.5
        foot = float(np.interp(d.inset, ds, hs))
        eave = min(foot + d.high, hs[-1] - 0.1)
        top = [(x, min(eave + up, hs[-1])) for x, up in d.outline()]
        front = Wall(*(wall.point(u + x, d.inset) for x in (0, d.wide)))

        def point(x, inn, h):
            return front.point(x, inn - d.inset), body.top + h

        def back(h):
            return float(np.interp(h, hs, ds))      # where the slope is as high
        inside = point(d.wide / 2, d.inset + 1, foot)
        sill = body.top + foot + 0.2 * d.high
        body.face([point(0, d.inset, foot), point(d.wide, d.inset, foot)]
                  + [point(x, d.inset, h) for x, h in top[::-1]], d.wall,
                  inside, body.painted(front, d.wall, replace(
                      d.window, lows=[sill]).patches(0)))
        end = min(eave + 4, hs[-1]) if d.row else eave
        for x in (0, d.wide):
            body.face([point(x, d.inset, foot), point(x, d.inset, eave),
                       point(x, back(end), end)], d.wall, inside)
        # The eaves of a gable run back into the slope.
        o, e = (body.at(q, 0)[:2] for q in (
            front.c, front.d if d.row else front.point(0, 1)))
        colour = d.roof or self.colour
        tiles = self.tiles(Frame([y - x for x, y in zip(o, e)], o), colour)
        for (x0, h0), (x1, h1) in zip(top, top[1:]):
            r0, r1 = (end, end) if d.row else (h0, h1)
            body.face([point(x0, out, h0), point(x1, out, h1),
                       point(x1, back(r1), r1), point(x0, back(r0), r0)],
                      colour, inside, tiles)


def bent(kind, deep, high):
    """How a roof climbs, `[in, up]`, over the `deep` of its slope."""
    if kind == "mansard":
        return [[2, 0.6 * high], [4, high]]
    if kind == "dome":
        return [[deep * (1 - math.cos(t)), high * math.sin(t)] for t in (
            math.pi / 12 * i for i in range(1, 7))]
    return [[deep, high]]


# --- Fittings ----------------------------------------------------------------

def windows(body: Body, *, wide=4, low=4, high=None, floors=None, abreast=1,
            paint="glass", rim=None, shutters=None, hood=None,
            gabled=False, sill=None, panes=0, posts=None, lit=None, deep=None,
            reveal=None, arch=False, round=False, curtain=None, goods=(),
            **sides):
    """`wide`, from `low` to `high`, in a `rim`, of so many `panes` across
    between `posts` under a transom, or of `[across, up]` small ones; `deep`
    in the wall, a pixel if the `reveal`, the sides of the opening, has a
    paint of its own; with an `arch`, maybe a "pointed" one, or `round`, with
    `shutters`, a `sill` under them, a
    `hood` over them, flat or `gabled`; behind them a `curtain`, gathered, or
    the `goods` of a shop in several paints; or so many `abreast` at each
    place.  At night a share of them is `lit`."""
    rows = {side: [u + (i - (abreast - 1) / 2) * (wide + 1)
                   for u in at for i in range(abreast)]
            for side, at in body.rows(sides).items()}
    if deep is None:
        deep = 1 if reveal else 0
    rim, shutters, hood, sill, curtain, bar, reveal = (
        p and body.colour(p) for p in (
            rim, shutters, hood, sill, curtain,
            panes and (posts or rim or "white"), reveal))
    panes = panes if isinstance(panes, list) else [panes, 2]
    body.look.windows.append(Windows(
        rows, [f + low for f in body.heights(floors)], wide,
        7 if high is None else high - low, body.plot.glass(paint, lit), rim,
        bar, panes, deep, reveal, "round" if round else
        "arch" if arch is True else arch or None, shutters, hood,
        gabled, sill, curtain, tuple(map(body.colour, goods))))


def painted(body: Body, *, paint, **k):
    """A patch of `paint`, as a sign, a mural, or a plain ledge is one; its
    words are those of `windows`."""
    windows(body, paint=paint, **k)


def door(body: Body, *, paint="wood", low=0, high=11, wide=6, floors="ground",
         lit=0, **k):
    """`front = 1` puts it in the middle, `front = [9]` there; an "arch" is
    open.  At night it is dark, unless it is `lit`."""
    windows(body, paint=paint, low=low, high=high, wide=wide, floors=floors,
            lit=lit, **k)


def shop(body: Body, *, sides, high=10, paint="white", goods=(), lit=None):
    """A front of glass on the ground floor, from end to end of the `sides`,
    `high`, with a post every five pixels and `goods` behind it."""
    for side in sides:
        long, at = body.long(side), body.sides.index(side)
        n = round(long / 5)
        body.look.windows += [
            Windows({at: [long / 2]}, [body.foot + 1], long - 1, high,
                    body.plot.glass("glass", lit),
                    goods=tuple(map(body.colour, goods))),
            Windows({at: [long * i / n for i in range(1, n)]},
                    [body.foot + 1], 0.8, high, body.colour(paint))]


def grid(body: Body, *, wide, high, paint):
    """The joints of a curtain wall, `wide` and `high` apart."""
    paint, tall = body.colour(paint), body.top - body.foot
    n = round(tall / high)
    body.look.bands += [
        (z, z + 1, paint) for z in (body.foot + tall / n * i
                                    for i in range(1, n))]
    joints = {}
    for i, side in enumerate(body.sides):
        long = body.long(side)
        m = max(1, round(long / wide))
        joints[i] = [long * j / m for j in range(1, m)]
    body.look.windows.append(Windows(joints, [body.foot], 1, tall, paint))


def stripe(body: Body, *, low, high=99, floors=None, paint):
    """Paint round it, from `low` to `high` over each floor, or to the top."""
    body.look.bands += [(f + low, f + high, body.colour(paint))
                        for f in body.heights(floors)]


def courses(body: Body, *, apart=3, thick=1, low=0, high=999,
            floors="ground", paint):
    """Stone or brick in bands: level lines `thick`, so far `apart`, from
    `low` up to `high`."""
    for z in np.arange(low, min(high, body.top - body.foot), apart):
        stripe(body, low=z, high=z + thick, floors=floors, paint=paint)


def gable(body: Body, *, paint=None, outline=None, side=None, edge=None):
    """The wall above the eaves, maybe in a `paint` of its own; or a curved or
    stepped one on one `side`, or on all: its `outline` is half its width and
    how high it is over the eaves at each bend, its `edge` the paint of a
    moulding along it."""
    if paint:
        body.look.bands.append((body.top, 999, body.colour(paint)))
    if outline:
        body.look.gable = outline, side, edge and body.colour(edge)


def pilasters(body: Body, *, wide, paint, **sides):
    """`wide`, from the ground to the eaves."""
    body.look.windows.append(Windows(
        body.rows(sides), [body.foot], wide, body.top - body.foot,
        body.colour(paint)))


def bulbs(body: Body, *, paint, wide=1, low, high=None, apart=3, floors=None,
          **sides):
    """Small lamps `apart` over a field `wide`, from `low` to `high`: a string
    of them up an edge, or along the eaves if the field is wide.  Several
    paints take turns along it."""
    paints = paint if isinstance(paint, list) else [paint]
    places = np.arange(0, wide, apart) - (wide - 1) // apart * apart / 2
    lows = [f + z for f in body.heights(floors)
            for z in np.arange(low, high or low + 1, apart)]
    for k, one in enumerate(map(body.colour, paints)):
        body.look.windows.append(Windows(
            {side: [u + v for u in at for v in places[k::len(paints)]]
             for side, at in body.rows(sides).items()}, lows, 1, 1, one))


def corners(body: Body, *, wide, paint):
    """Of another paint, so `wide`."""
    body.look.corners = wide, body.colour(paint)


def ledge(body: Body, *, low=-1, high=2, out=1, floors=None, paint):
    """That stands `out`, `high`, at `low` over each floor, and does not cover
    the roof."""
    for f in body.heights(floors):
        z = min(f + low, body.top - high - 0.05)
        body.look.ledges.append((z, z + high, out, body.colour(paint)))


def timber(body: Body, *, apart, rows=8, brace=0, low=0, paint):
    """Half-timbered, from `low` up: posts `apart` and rails between the
    `rows`, a brace in each `brace`th field."""
    body.look.timber = body.colour(paint), low + body.foot, apart, rows, brace


def brick(body: Body, *, paint, share=0.05):
    """Two pixels long and high, the joints in a `paint` that covers a `share`
    of the wall, up to a quarter; and stained."""
    body.look.brick = body.colour(paint), share
    stain(body)


def stones(body: Body, *, paint, wide=5, high=4, soot=("black", 0)):
    """Of rough ones, no two of one shade, the joints in a `paint`; `soot` is
    another and the share of the stones that has it."""
    black, share = soot
    body.look.stones = body.colour(paint), (body.colour(black), share), \
        wide, high


def stain(body: Body, *, by=0.27):
    """Soot and damp in the walls, which darken them in blotches."""
    body.look.stain = by


def blotches(body: Body, *, paint, share):
    """Ivy, or bare stone, over a `share` of the walls."""
    body.look.blotches = body.colour(paint), share


def braces(body: Body, *, wide, high, paint, **sides):
    """Steel before the wall: in each field, `wide` and `high`, two that lean
    against each other under a beam."""
    body.look.windows.append(Windows(
        body.rows(sides), [body.foot + high * i for i in range(
            int((body.top - body.foot) / high))], wide, high,
        body.colour(paint), shape="braced"))


def balconies(body: Body, *, wide, low=0, high=4, out=4, floors=None, paint,
              floor="stone", apart=None, **sides):
    """`wide` and `out`, with a rail `high`, solid and on a `floor`, or of
    bars `apart` before the windows."""
    rows, lows = body.rows(sides), [f + low for f in body.heights(floors)]
    if apart:
        body.look.railings.append((rows, lows, wide, high, out, apart,
                                   body.colour(paint)))
    else:
        body.look.balconies.append((rows, lows, wide, high, out,
                                    body.colour(floor), body.colour(paint)))


def flower_boxes(body: Body, *, wide, low, high=2, out=2, floors=None,
                 **sides):
    """Flowers in boxes under the windows, or on the rail of a balcony: `wide`
    and `high`, their front so far `out`."""
    paint = body.colour("hedge")
    body.look.flowers.append((
        body.rows(sides), [f + low for f in body.heights(floors)], wide, high,
        out, paint, flowers(paint, *map(body.colour, BLOSSOM))))


def rail(body: Body, *, high=5, paint):
    """A balustrade round the top."""
    body.look.rail = high, body.colour(paint)


def parapet(body: Body, *, high=2, coping=RIM, paint):
    """The wall goes on over the roof, with a `coping` of this `paint`."""
    body.look.parapet = high, coping, body.colour(paint)


def on_roof(body: Body, *, high, wide=3, paint="soot", **k):
    """Blocks at `at` of the middle of the body, from the top of the walls up
    to `high`: chimneys, vents, a hut over the stairs."""
    blocks(body, body.top - 1, body.top + high, wide=wide, paint=paint, **k)


def bars(body: Body, *, low=0, high, floors=None, **k):
    """Blocks at `at` of the middle of the body from `low` to `high` over
    each of the `floors`: canopies, sills, beams, posts."""
    for z in body.heights(floors):
        blocks(body, z + low, z + high, **k)


def blocks(body: Body, z0, z1, *, at, wide, deep=None, paint):
    deep = deep or wide
    body.box(wide, deep, z0, z1, body.colour(paint),
             [[body.a + a - wide / 2, body.b + b - deep / 2]
              for a, b in body.plot.spots(at)])


def roof(body: Body, *, kind="gable", paint="roof", **k):
    """"flat", or up to `high` over the walls: a "gable" with its ridge
    `along` "wide" or "deep", a "hip", a "half-hip", a "mansard" with a flat
    top, a "dome", or a "shed" that falls to one `side`."""
    (flat if kind == "flat" else sloping)(
        body, kind, body.plot.paint(paint), **k)


def flat(body: Body, kind, paint, *, eaves=None, high=2, trim=None):
    """With `eaves` a slab, its edge the `trim`."""
    body.deck = paint
    if eaves is None:
        return
    a, b, top = body.wide / 2 + eaves, body.deep / 2 + eaves, body.top + high
    body.box(2 * a, 2 * b, body.top - 0.5, top,
             body.colour(trim) if trim else paint, [[body.a - a, body.b - b]])
    body.face([((body.a + s * a, body.b + t * b), top + 0.1)
               for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
              paint, ((body.a, body.b), 0), body.laid(body.fr, paint))


def sloping(body: Body, kind, paint, *, eaves=1.5, high=None, slope=None,
            along="wide", side=None, gables=None, clip=0.5, laid="slates",
            rafters=None, under=None, trim=None, slopes=None,
            dormers=None, windows=None):
    """It bends at each `[in, up]` of its `slope`, if one is given, and is
    flat over the last.  `gables` are the walls that go up to it, if not those
    one expects.  It is `laid` with one of the `ROOFS`, or bare `rafters` so far
    apart with a paint `under` them.  The `slopes` over some walls may have a
    paint of their own."""
    across = along == "wide"
    if kind == "shed":
        own = [q for q in body.sides if q != side]
        span = body.wide if side in ROWS["sides"] else body.deep
    else:
        own = [] if kind not in ("gable", "half-hip") else \
            ROWS["sides" if across else "faces"]
        span = (body.deep if across else body.wide) / 2 if own \
            else min(body.wide, body.deep) / 2
    gables = [body.sides.index(q) for q in (own if gables is None else gables)]
    line = slope or bent(kind, span + eaves, high)
    # It is over the walls, and lower at the eaves.
    (deep, up), pitched = line[0], kind not in ("mansard", "dome")
    drop = up * eaves / (deep - eaves) if pitched and deep > 2 * eaves else 0
    out = body.look.roof = Roof([[0, -drop], *line], eaves, gables, paint,
                                laid=laid)
    if kind == "half-hip":
        out.clips = [[i, clip * line[-1][1]] for i in gables]
    if rafters:
        out.rafters = rafters, under and body.plot.paint(under)
    if trim:
        setattr(out, "verge" if gables else "trim", body.colour(trim))
    if slopes:
        out.slopes = {i: body.plot.paint(p) for side, p in slopes.items()
                      for i in body.rows({side: 0})}
    if dormers:
        out.dormers = windowed(body, eaves, **dormers)
    if windows:
        out.windows = skylights(body, eaves, **windows)


def windowed(body: Body, eaves, *, wide, high, inset=2, paint="wall",
             glass="glass", rim=None, posts=None, arch=False, panes=0,
             roof=None, lit=None, **sides):
    """The dormers of a roof, their front of a `paint`: each with a window of
    `glass` in a `rim`, its panes between `posts`, or an `arch` under a round
    roof, or with a row of so many `panes` under one slope; the `roof` in a
    paint of its own, if one is given."""
    n = panes or 1
    rim, bar = (p and body.colour(p) for p in (rim, posts))
    window = Windows(
        {0: [wide * (i + 0.5) / n for i in range(n)]}, [],
        (0.35 if panes else 0.55) * wide / n, 0.75 * high,
        body.plot.glass(glass, lit), rim, bar, [2, 2],
        shape="arch" if arch else None)
    return Dormers({i: [u + eaves for u in at]
                    for i, at in body.rows(sides).items()},
                   wide, high, inset, body.colour(paint), window, panes > 0,
                   roof and body.plot.paint(roof))


def skylights(body: Body, eaves, *, wide=3, high=4, paint="glass", lit=None,
              **sides):
    """Windows in the slope over a wall, `[along it, up from the eaves]`."""
    return ({body.sides.index(side): [(u + eaves, up) for u, up in at]
             for side, at in sides.items()}, wide, high,
            body.plot.glass(paint, lit))


FITTINGS = {
    "windows": windows, "patch": painted, "door": door, "shop": shop,
    "grid": grid, "braces": braces, "stripe": stripe, "courses": courses,
    "ledge": ledge, "timber": timber, "brick": brick, "stones": stones,
    "stain": stain, "blotches": blotches, "balconies": balconies,
    "flowers": flower_boxes, "rail": rail, "parapet": parapet, "gable": gable,
    "corners": corners, "pilasters": pilasters, "bulbs": bulbs, "roof": roof,
    "chimney": on_roof, "vents": on_roof, "hut": on_roof, "bars": bars}


def each_body(plot, *, at=(0, 0), wide=None, deep=None, shape=None, **k):
    """One at each `at`."""
    if shape:
        wide, deep = (v or 2 * max(abs(p[i]) for p in shape)
                      for i, v in enumerate((wide, deep)))
    deep = deep or wide
    return [Body(plot, one, wide=wide, deep=deep, shape=shape, **k)
            for one in plot.spots(at, wide, deep)]


def bodies(plot, kind, **k):
    for body in each_body(plot, **k):
        body.open = body.hidden()
        plot.shrink += 0.004    # of two walls in one plane the first is seen
        body.wide, body.deep = (v - plot.shrink for v in (body.wide, body.deep))
        body.sides, body.plan = body.outline()
        for fit, how in body.fittings:
            fit(body, **how)
        body.draw()
