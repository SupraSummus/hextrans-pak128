"""City buildings described by their parts, in the words one would use of
them: `specs/*.toml`, a table a building.

    [RES_01_05]
    paints = {wall = [130, 155, 170], roof = [50, 45, 40], red = [155, 45, 45]}
    path = {at = [[-24, 21], [8, 22]], wide = 7, deep = 20}
    house = {at = [-17, -7], wide = 24, deep = 31, high = 21}
    house.windows = {front = [18], sides = 2, wide = 4, low = 8, high = 15}
    house.roof = {kind = "gable", along = "deep", high = 8}
    house_red = {like = "house", at = [17, -8], paint = "red"}

What a table is says its name up to a "_", if that is one of `KINDS`, or its
`kind`; any other is a body with walls and a roof.  Lengths are pixels of
pak128's drawing, 64 to the tile, and `at` is `[right, front]` of the middle
of the plot, a side or corner of it such as "back left", or a list of those;
`ground` is that of the whole plot, and an area lies over the one before;
`foot` is how high up it stands, or a list of such heights.
`side` is one of `SIDES`.

A body is `wide` along the front, `deep` and `high`, or it has `storeys`,
each `storey` high, over a `plinth`; it stands on the ground, or `on` another.
What is on it are its `FITTINGS`, a later one over an earlier.  Those in rows
say for each side how many there are, evenly spread, or a list of their
places from its left end; `low` and `high` are counted from each of the
`floors`: "ground", "upper", "top" or, if not said, all.

Paints are the names in `paints`, those of `PAINTS`, or `[r, g, b]`, as they
look in full sun.  `like` takes over all that is not said, table by
table; `false` drops a part.
"""
from __future__ import annotations

import inspect
import math
from itertools import product
from pathlib import Path

from tools.threed import city, city_things, named
from tools.threed.building_kit import AMBIENT, WHITEST
from tools.threed.city import TILE, lay
from tools.threed.city_bodies import UP, add_bodies
from tools.threed.render import Model
from tools.threed.snow import kept_clear, under_snow
from tools.threed.solids import Frame, add_block
from tools.threed.special_colours import (
    LAMP_YELLOW, SHOWN, WINDOW, WINDOW_BLUE, WINDOW_GREY,
    WINDOW_LILAC)

SPECS = Path(__file__).with_name("specs")
PX = TILE / 64
HALF = 32               # of the plot
SIDES = ("front", "right", "back", "left")
CORNERS = ("front left", "front right", "back right", "back left")
ROWS = {"faces": ("front", "back"), "sides": ("right", "left"),
        "all": SIDES}
PAINTS = {
    "wall": (215, 212, 205), "roof": (120, 100, 90),
    "glass": WINDOW, "lilac": WINDOW_LILAC, "grey": WINDOW_GREY,
    "blue_glass": WINDOW_BLUE,
    "lamp": LAMP_YELLOW, "white": (240, 240, 240), "black": (25, 25, 28),
    "iron": (45, 48, 52), "wood": (150, 100, 60), "soot": (60, 42, 38),
    "felt": (70, 70, 72), "stone": (175, 170, 165),
    "cobbles": (130, 132, 118), "asphalt": (90, 94, 94),
    "grass": (105, 125, 60), "earth": (95, 75, 60), "sand": (200, 168, 125),
    "water": (65, 145, 185), "slabs": (170, 170, 165),
    "rust": (150, 92, 70),
    # Of what grows.
    "leaves": (66, 98, 26), "needles": (55, 95, 36), "hedge": (50, 100, 40),
    "beech": (75, 149, 35), "lime": (104, 144, 46), "yew": (23, 112, 21),
    "oak": (114, 100, 33), "willow": (149, 157, 22), "birch": (133, 168, 102),
    "spruce": (65, 127, 72), "autumn": (180, 88, 30),
    "copper": (55, 42, 32), "plum": (90, 25, 60)}


def described(name) -> dict:
    spec = named.described(name, named.written(SPECS))
    return spec | {"views": range(spec.get("views", 1))}


class Plot:
    """The square a building stands on, in a model, and its `paints`."""

    def __init__(self, model, fr: Frame, spec: dict):
        self.model, self.fr, self.paints = model, fr, spec.get("paints", {})
        self.spec = spec
        self.walls = []         # of all bodies, as `Body.walls` gives them
        self.layer = self.shrink = 0

    def paint(self, name, wall=False):
        """What to paint for it, on a `wall` or on what lies flatter."""
        while isinstance(name, str):
            name = (PAINTS | self.paints)[name]
        name = tuple(name)
        if name in SHOWN:
            return name
        r, g, b = (int(v * WHITEST / 255) if wall else v for v in name)
        # The grain of a pure grey would hit that of a lit window.
        return r, g, max(0, b - 2) if r == g == b else b

    def spots(self, at, wide=0, deep=0):
        """`[right, front]` of each `at`, of something so `wide` and `deep`
        that keeps a little off the edges of the plot."""
        if isinstance(at, str):
            a, b = HALF - 2 - wide / 2, HALF - 2 - deep / 2
            words = at.split()
            return [[a * (("right" in words) - ("left" in words)),
                     b * (("front" in words) - ("back" in words))]]
        if isinstance(at[0], (int, float)):
            return [at]
        return [q for one in at for q in self.spots(one, wide, deep)]

    def foot(self, k):
        """How high up it stands."""
        under = each_body(self, self.spec[k["on"]])[0].top if k.get("on") else 0
        return under + k.get("foot", 0)

    def plan(self, a0, a1, b0, b1):
        """As `solids.add_block` takes it."""
        return b0 * PX, b1 * PX, a0 * PX, a1 * PX

    def block(self, a0, a1, b0, b1, z0, z1, paint, **how):
        add_block(self.model, self.fr, *self.plan(a0, a1, b0, b1), z0 * UP,
                  z1 * UP, self.paint(paint, wall=True), **how)


def stem(name: str, some) -> str:
    """The one of `some` that a part of that name is: "chimney_tall" is a
    "chimney"."""
    while name not in some and "_" in name:
        name = name.rpartition("_")[0]
    return name


# --- On the ground -----------------------------------------------------------

GROUND = {"cobbles": "cobbles", "yard": "asphalt", "asphalt": "asphalt",
          "path": "cobbles", "lawn": "grass", "grass": "grass",
          "field": "dirt", "earth": "dirt", "sand": "dirt", "bed": "dirt",
          "pool": "water", "slabs": "asphalt"}
ON_GROUND = {"path": "cobbles", "yard": "asphalt", "lawn": "grass",
             "field": "earth", "bed": "earth", "pool": "water"}


def area(plot: Plot, k, kind, closed=True):
    """Ground of its own `paint`, over what is under it; one that is `closed`
    ends there, and does not go on to the edges of the hex."""
    wide, deep = k.get("wide", 63), k.get("deep", 63)
    paint = plot.paint(k.get("paint", ON_GROUND.get(kind, kind)))
    for a, b in plot.spots(k.get("at", [0, 0]), wide, deep):
        plot.layer += 1
        lay(plot.model, plot.fr, plot.plan(
            a - wide / 2, a + wide / 2, b - deep / 2, b + deep / 2),
            0.01 + 4e-4 * plot.layer, paint, GROUND[kind],
            closed)


def fence(plot: Plot, k, kind):
    """Round each plot, or on some of its `sides`, `high`: a "hedge", a "wall"
    or pickets `apart`, with a `gate` in one side, `[side, place]`."""
    wide, deep = k.get("wide", 63), k.get("deep", 63)
    high, thick = k["high"] * UP, 3 if kind == "hedge" else 1
    paint = plot.paint(k.get("paint", kind if kind == "hedge" else "white"))
    gate, place = k.get("gate", (None, 0))
    for (a, b), side in product(plot.spots(k.get("at", [0, 0])),
                                k.get("sides", SIDES)):
        across = side in ("front", "back")
        out = (deep if across else wide) / 2 - thick / 2
        mid = (b if across else a) + out * (1 if side in ("front", "right")
                                            else -1)
        half, on = (wide / 2, a) if across else (deep / 2, b)
        runs = [(-half, half)] if side != gate else [
            (-half, place - 4), (place + 4, half)]
        for u0, u1 in runs:
            span = on + u0, on + u1, mid - thick / 2, mid + thick / 2
            strip = plot.plan(*(span if across else span[2:] + span[:2]))
            if kind == "hedge":
                city._hedge(plot.model, plot.fr, strip, high, paint)
            elif kind == "wall":
                add_block(plot.model, plot.fr, *strip, 0.0, high, paint)
            else:
                city._picket(plot.model, plot.fr, strip, high, paint,
                             k.get("apart", 3) * PX, None)


def palings(plot: Plot, k, kind):
    """A straight fence from each `at` to its place among the `ends`."""
    for at, end in zip(plot.spots(k["at"]), plot.spots(k["ends"])):
        thing(plot, {"paint": "wood"} | k | {"at": at, "ends": [end]},
              "fence")


# How wide for their height, and their leaves.
TREES = {"tree": (0.6, "leaves"), "bush": (0.8, "leaves"),
         "fir": (0.4, "needles"), "pine": (0.35, "needles"),
         "cypress": (0.3, "needles")}


def trees(plot: Plot, k, kind):
    share, leaves = TREES[kind]
    wide = k.get("wide", share * k["high"])
    for a, b in plot.spots(k["at"], wide, wide):
        city._tree(plot.model, plot.fr, {
            "kind": kind, "at": [b / 64, a / 64], "r": wide / 128,
            "h": k["high"] * UP / TILE, "z": plot.foot(k) * UP / TILE,
            "colour": plot.paint(k.get("paint", leaves))})


TURNS = {"front": 0, "right": 90, "back": 180, "left": 270}


def turn(facing) -> float:
    """Of what is `facing` a side, or so many degrees from the front."""
    return TURNS.get(facing, facing)


def cars(plot: Plot, k, kind):
    """One at each `at`, their bonnets to the side they are `facing`, in the
    `paints` by turns."""
    for i, (a, b) in enumerate(plot.spots(k["at"], 12, 12)):
        paints = k.get("paints") or [k["paint"]]
        kept_clear(city._car)(plot.model, plot.fr, {
            "at": [b / 64, a / 64], "turn": turn(k.get("facing", "front")),
            "kind": k.get("type", "saloon"), "z": k.get("foot", 0) * UP / TILE,
            "colour": plot.paint(paints[i % len(paints)])})


# --- Things ------------------------------------------------------------------

UPRIGHT = {"rise", "floor", "hook"}     # measures of a thing in height, and
ACROSS = {"w", "jib", "back"}               # along the ground
PAINTED = {"stain", "cap", "legs", "post", "water", "cab", "load", "hair",
           "rail", "top"}
USUAL = {"flue": {"cowl": False, "taper": 1, "wide": 4}}


def thing(plot: Plot, k, kind):
    """One of `city_things`, its measures in pixels, at each `at`; `ends` are
    the other places a pipe or a fence goes to, `[right, front, high]`."""
    k = USUAL.get(kind, {}) | k
    draw = getattr(city_things, kind)
    takes = inspect.signature(draw).parameters
    wide, foot = k.get("wide"), plot.foot(k)
    how = {q: v * UP if q in UPRIGHT else v * PX if q in ACROSS else
           plot.paint(v) if q in PAINTED else v for q, v in k.items()
           if q in takes and q != "at"}
    if wide and "r" in takes:
        how["r"] = wide / 2 * PX
    elif wide and "size" in takes:
        how["size"] = (k["deep"] * PX, wide * PX) if "deep" in k \
            else wide * PX
    if "apart" in k:
        how["pitch"] = k["apart"] * PX
    if "long" in k:
        how["length" if "length" in takes else "size"] = k["long"] * PX
    if "high" in k:
        how["h"] = k["high"] * UP
    if "facing" in k or "turn" in takes and \
            takes["turn"].default is inspect.Parameter.empty:
        how["turn"] = turn(k.get("facing", 0))
    if "paint" in k:
        how["colour"] = plot.paint(k["paint"])
    if "paints" in k:
        how["colours"] = [plot.paint(p) for p in k["paints"]]
    if "ends" in k:
        ends = [(b * PX, a * PX, *(z * UP for z in up))
                for a, b, *up in k["ends"]]
        how |= {"points": ends} if "points" in takes else {"to": ends[0]}
    if kind not in city.SNOWY:
        draw = kept_clear(draw)
    for a, b in plot.spots(k["at"]):
        draw(plot.model, plot.fr, (b * PX, a * PX), foot * UP, **how)


def turned(plot: Plot, k, kind):
    """Round, its `profile` `[wide, high]` from the foot up, in a paint or one
    for each stretch."""
    n = len(k["profile"]) - 1
    paints = k.get("paints") or [k["paint"]] * n
    for a, b in plot.spots(k["at"]):
        city_things.turned(
            plot.model, plot.fr, (b * PX, a * PX), plot.foot(k) * UP,
            profile=[(w / 2 * PX, h * UP) for w, h in k["profile"]],
            colours=[plot.paint(p) for p in paints])


def stones(plot: Plot, k, kind):
    for i, (a, b) in enumerate(plot.spots(k["at"])):
        size = k["wide"] * (1 - 0.15 * (i % 3))
        paint = plot.paint(k.get("paint", "stone"))
        city_things.boulder(
            plot.model, plot.fr, (b * PX, a * PX), 0,
            size=(size * PX, 0.9 * size * PX), h=0.7 * size * PX,
            colour=paint, top=paint, turn=50 * i)


def parasols(plot: Plot, k, kind):
    """Each over a table."""
    one, other = k["paints"]
    foot = plot.foot(k)
    for a, b in plot.spots(k["at"]):
        turned(plot, {"at": [a, b], "foot": foot,
                      "paints": ["iron", one, other, one],
                      "profile": [[1, 0], [1, 7], [12, 7], [6, 9], [1, 10]]},
               kind)
        city_things.table(plot.model, plot.fr, (b * PX, a * PX), foot * UP,
                          size=(8 * PX, 8 * PX), turn=0,
                          colour=plot.paint("wood"))


def lamps(plot: Plot, k, kind):
    """In the street, `high`."""
    high = k.get("high", 15)
    for a, b in plot.spots(k["at"]):
        for r, z0, z1, paint in ((0.5, 0, high, "iron"),
                                 (1, high, high + 2, "lamp"),
                                 (1.3, high + 2, high + 3, "iron")):
            plot.block(a - r, a + r, b - r, b + r, z0, z1, paint)


def block(plot: Plot, k, kind):
    """`wide` and `deep`, from `foot` up `high`: a post, a beam, a slab."""
    wide, foot = k["wide"], plot.foot(k)
    deep = k.get("deep", wide)
    for a, b in plot.spots(k["at"], wide, deep):
        plot.block(a - wide / 2, a + wide / 2, b - deep / 2, b + deep / 2,
                   foot, foot + k["high"], k.get("paint", "stone"))


def antenna(plot: Plot, k, kind):
    """For television, on a roof: a pole and two rods across."""
    foot, high, paint = plot.foot(k), k["high"], k.get("paint", "white")
    for a, b in plot.spots(k["at"]):
        for wide, deep, z0, z1 in ((0.8, 0.8, 0, high), (6, 0.7, -2.6, -1.8),
                                   (0.7, 10, -0.8, 0)):
            plot.block(a - wide / 2, a + wide / 2, b - deep / 2, b + deep / 2,
                       foot + z0 + high * (z0 < 0), foot + (z1 if z1 > 0
                                                            else high + z1),
                       paint)


def shrub(plot: Plot, k, kind):
    """Clipped to a block."""
    for a, b in plot.spots(k["at"], k["wide"], k["deep"]):
        city._hedge(plot.model, plot.fr, plot.plan(
            a - k["wide"] / 2, a + k["wide"] / 2, b - k["deep"] / 2,
            b + k["deep"] / 2), k["high"] * UP,
            plot.paint(k.get("paint", "hedge")))


def sign(plot: Plot, k, kind):
    """The `text`, on a wall that faces a `side` or on a `board`, its middle
    `at` and its foot `low`; written `down`, or on a `post`."""
    (a, b), side = k["at"], SIDES.index(k["side"])
    city._sign(plot.model, plot.fr, {
        "s": b / 64, "p": a / 64, "z": k["low"] * UP / TILE,
        "w": k["wide"] / 64, "h": k["high"] * UP / TILE,
        "side": "SENW"[side], "text": k["text"], "ink": plot.paint(k["paint"]),
        "down": k.get("down"), "post": k.get("post"),
        "board": plot.paint(k["board"]) if "board" in k else None})


# --- Bodies ------------------------------------------------------------------

def quarter(p, q, r, size, n):
    """The points where a corner `q` between `p` and `r` is cut off by so
    much, in `n` chords of a round one."""
    u, v = ([(b - a) / math.dist(p, q) for a, b in zip(p, q)],
            [(b - a) / math.dist(q, r) for a, b in zip(q, r)])
    return [[c - size * (1 - math.sin(t)) * d + size * (1 - math.cos(t)) * e
             for c, d, e in zip(q, u, v)]
            for t in (math.pi / 2 * i / n for i in range(n + 1))]


class Body:
    """What `city_bodies` is to draw of one, height by height."""

    def __init__(self, plot: Plot, k: dict, at):
        self.plot, self.k = plot, k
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
        self.paints = {}
        self.out = {
            "foot": self.foot, "top": self.top, "windows": [], "bands": [],
            "courses": [], "balconies": [], "boxes": [],
            "wall": self.paint(k.get("paint", "wall")),
            "deck": self.paint(k.get("deck", "felt"), False)}

    def paint(self, name, wall=True):
        """The name under which `city_bodies` finds a paint."""
        key = f"{name} {wall}"
        self.paints[key] = self.plot.paint(name, wall)
        return key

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

    def rows(self, k):
        """Wall -> places, of what stands in rows."""
        at = {}
        for name, some in k.items():
            for side in ROWS.get(name, (name,)):
                if side in self.sides:
                    at[str(self.sides.index(side))] = [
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


def windows(body: Body, k):
    """`wide`, from `low` to `high`, in a `rim`, of `panes`
    between `posts`; `deep` in the wall, with an `arch`, `shutters`, or a
    `hood` over them, or so many `abreast` at each place.  By night all are
    lit, or a share of them, `lit`."""
    wide, low, n = k.get("wide", 4), k.get("low", 4), k.get("abreast", 1)
    rows = {side: [u + (i - (n - 1) / 2) * (wide + 1)
                   for u in at for i in range(n)]
            for side, at in body.rows(k).items()}
    one = {"at": rows, "z": [f + low for f in body.heights(k)],
           "size": [wide, k.get("high", low + 7) - low],
           "glass": body.paint(k.get("paint", "glass"))}
    if "rim" in k:
        one["rim"] = body.paint(k["rim"])
    if "panes" in k:
        one |= {"bar": body.paint(k.get("posts", k.get("rim", "white"))),
                "leaves": k["panes"]}
    if "lit" in k:
        one["lit"] = k["lit"]
    if "deep" in k:
        one["depth"] = k["deep"]
    if "arch" in k:
        one["arch"] = True
    if "shutters" in k:
        one["shutters"] = [2, body.paint(k["shutters"])]
    if "hood" in k:
        one["hood"] = [2, body.paint(k["hood"])]
    body.out["windows"].append(one)


def door(body: Body, k):
    """`front = 1` puts it in the middle, `front = [9]` there; an "arch" is
    open."""
    windows(body, {"paint": "wood", "low": 0, "high": 11, "wide": 6,
                   "floors": "ground"} | k)


def shop(body: Body, k):
    """A front of glass on the ground floor, from end to end of the `sides`,
    `high`, with a post every five pixels."""
    high = k.get("high", 10)
    post = body.paint(k.get("paint", "white"))
    for side in k["sides"]:
        long = body.long(side)
        n = round(long / 5)
        at = str(body.sides.index(side))
        body.out["windows"] += [
            {"at": {at: [long / 2]}, "z": [body.foot + 1],
             "size": [long - 1, high], "glass": body.paint("glass")},
            {"at": {at: [long * i / n for i in range(1, n)]},
             "z": [body.foot + 1], "size": [0.8, high], "glass": post}]


def grid(body: Body, k):
    """The joints of a curtain wall, `wide` and `high` apart."""
    paint = body.paint(k["paint"])
    n = round((body.top - body.foot) / k["high"])
    step = (body.top - body.foot) / n
    body.out["bands"] += [[body.foot + step * i, 1, paint]
                          for i in range(1, n)]
    for i, side in enumerate(body.sides):
        long = body.long(side)
        m = max(1, round(long / k["wide"]))
        body.out["windows"].append({
            "at": {str(i): [long * j / m for j in range(1, m)]},
            "z": [body.foot], "size": [1, body.top - body.foot],
            "glass": paint})


def stripe(body: Body, k):
    """Paint round it, from `low` to `high` over each floor, or to the top."""
    body.out["bands"] += [[f + k["low"], k.get("high", 99) - k["low"],
                           body.paint(k["paint"])] for f in body.heights(k)]


def gable(body: Body, k):
    """The wall above the eaves."""
    body.out["bands"].append([body.top, 99, body.paint(k["paint"])])


def pilasters(body: Body, k):
    """`wide`, from the ground to the eaves."""
    body.out["windows"].append({
        "at": body.rows(k), "z": [body.foot],
        "size": [k["wide"], body.top - body.foot],
        "glass": body.paint(k["paint"])})


def corners(body: Body, k):
    """Of another paint, so `wide`."""
    body.out["posts"] = [k["wide"], body.paint(k["paint"])]


def ledge(body: Body, k):
    """That stands `out`, `high`, at `low` over each floor, and does not cover
    the roof."""
    for f in body.heights(k):
        high = k.get("high", 2)
        body.out["courses"].append([
            min(f + k.get("low", -1), body.top - high - 0.05), high,
            k.get("out", 1), body.paint(k["paint"])])


def timber(body: Body, k):
    """Half-timbered, `apart`."""
    body.out["timber"] = {
        "pitch": [k["apart"], k.get("rows", 8)], "w": 1.2,
        "low": k.get("low", 0) + body.foot, "colour": body.paint(k["paint"]),
        "brace": k.get("brace", 0)}


def brick(body: Body, k):
    body.out["brick"] = [body.paint(k["paint"]), k.get("share", 0.05)]


def balconies(body: Body, k):
    """`wide` and `out`, with a rail `high`, solid or of bars `apart`."""
    if "apart" in k:
        return railings(body, k)
    rail = body.paint(k["paint"])
    body.out["balconies"].append({
        "at": body.rows(k), "z": body.heights(k),
        "size": [k["wide"], k.get("high", 4)], "out": k.get("out", 4),
        "floor": body.paint(k.get("floor", "stone")), "rail": rail})


def railings(body: Body, k):
    """Before the windows, bars with a rail over them."""
    paint, wide, high = body.paint(k["paint"]), k["wide"], k.get("high", 4)
    n = max(1, round(wide / k["apart"]))
    for i, places in body.rows(k).items():
        p, q = (body.plan[(int(i) + j) % len(body.plan)] for j in (0, 1))
        u, v = ((b - a) / math.dist(p, q) for a, b in zip(p, q))
        for f in body.heights(k):
            low = f + k.get("low", 0)
            for size, z0, z1, some in (
                    (0.8, low, low + high, [j / n for j in range(n + 1)]),
                    (wide, low + high - 1, low + high, [0.5])):
                body.out["boxes"].append([
                    max(size * abs(u), 0.6), max(size * abs(v), 0.6), z0, z1,
                    paint, [[c + e * (t + wide * (s - 0.5)) + d * k["out"]
                             - max(size * abs(e), 0.6) / 2 for c, e, d in (
                                 (p[0], u, -v), (p[1], v, u))]
                            for t in places for s in some]])


def rail(body: Body, k):
    body.out["rail"] = [k.get("high", 5), body.paint(k["paint"])]


def parapet(body: Body, k):
    body.out["parapet"] = [k.get("high", 2), body.paint(k["paint"])]


def on_roof(body: Body, k):
    """Blocks at `at` of the middle of the body, from the top of the walls up
    to `high`: chimneys, vents, a hut over the stairs."""
    bars(body, {"wide": 3, "paint": "soot"} | k, [(-1, k["high"])], body.top)


def bars(body: Body, k, spans=None, foot=None):
    """Blocks at `at` of the middle of the body from `low` to `high` over
    each of the `floors`: canopies, sills, beams, posts."""
    wide = k["wide"]
    deep = k.get("deep", wide)
    for z in body.heights(k) if foot is None else [foot]:
        low, high = spans[0] if spans else (k.get("low", 0), k["high"])
        body.out["boxes"].append([
            wide, deep, z + low, z + high, body.paint(k["paint"]),
            [[body.a + a - wide / 2, body.b + b - deep / 2]
             for a, b in body.plot.spots(k["at"])]])


def bent(kind, deep, high):
    """How a roof climbs, `[in, up]`, over the `deep` of its slope."""
    if kind == "mansard":
        return [[2, 0.6 * high], [4, high]]
    if kind == "dome":
        return [[deep * (1 - math.cos(t)), high * math.sin(t)] for t in (
            math.pi / 12 * i for i in range(1, 7))]
    return [[deep, high]]


def roof(body: Body, k):
    """"flat", with `eaves` a slab, its edge the `trim`, or up to `high` over
    the walls: a "gable" with its ridge `along` "wide" or "deep", a "hip", a
    "half-hip", a "mansard" with a flat top, a "dome", or a "shed" that falls
    to one `side`; or it bends at each `[in, up]` of its `slope` and is flat
    over the last.  `gables` are the walls that go up to it, if not those one
    expects."""
    kind = k.get("kind", "gable")
    if kind == "flat":
        body.out["deck"] = paint = body.paint(k.get("paint", "roof"), False)
        if "eaves" in k:
            a, b = body.wide / 2 + k["eaves"], body.deep / 2 + k["eaves"]
            top = body.top + k.get("high", 2)
            body.out["boxes"] += [
                [2 * a, 2 * b, z0, z1, one, [[body.a - a, body.b - b]]]
                for z0, z1, one in (
                    (body.top - 0.5, top, body.paint(k["trim"])
                     if "trim" in k else paint), (top, top + 0.2, paint))]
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
    out = {"line": [[0, -drop], *line], "eaves": eaves, "gables": gables,
           "colour": body.paint(k.get("paint", "roof"), False)}
    if kind == "half-hip":
        out["clips"] = [[i, k.get("clip", 0.5) * line[-1][1]]
                        for i in gables]
    if "sheets" in k:
        out["sheets"] = True
    if "rafters" in k:
        under = k.get("under")
        out["rafters"] = [k["rafters"], 1.6,
                          under and body.paint(under, False)]
    if "trim" in k:
        out["verge" if gables else "trim"] = body.paint(k["trim"])
    if "dormers" in k:
        d = k["dormers"]
        out["dormers"] = [
            {"on": int(i), "at": [u + eaves for u in at], "w": d["wide"],
             "h": d["high"], "in": d.get("in", 2), "pitch": 0.6,
             "wall": body.paint(d.get("paint", "wall")),
             "glass": body.paint(d.get("glass", "glass")),
             **({"panes": d["panes"]} if "panes" in d else {})}
            for i, at in body.rows(d).items()]
    body.out["roof"] = out


FITTINGS = {
    "windows": windows, "door": door, "doors": door, "shop": shop,
    "grid": grid, "stripe": stripe, "ledge": ledge, "timber": timber,
    "brick": brick, "balconies": balconies, "rail": rail, "parapet": parapet,
    "gable": gable, "corners": corners, "pilasters": pilasters,
    "roof": roof, "chimney": on_roof, "vents": on_roof, "hut": on_roof,
    "bars": bars}


def each_body(plot: Plot, k):
    if "shape" in k:
        k = {q: 2 * max(abs(p[i]) for p in k["shape"])
             for i, q in enumerate(("wide", "deep"))} | k
    return [Body(plot, k, at) for at in plot.spots(
        k.get("at", [0, 0]), k["wide"], k.get("deep", k["wide"]))]


def bodies(plot: Plot, k, name):
    for body in each_body(plot, k):
        body.out["open"] = body.hidden()
        plot.shrink += 0.004    # of two walls in one plane the first is seen
        body.wide, body.deep = (v - plot.shrink for v in (body.wide, body.deep))
        body.sides, body.plan = body.outline()
        for key, how in k.items():
            if stem(key, FITTINGS) in FITTINGS:
                FITTINGS[stem(key, FITTINGS)](body, how)
        for one in plans(body, k):
            add_bodies(plot.model, plot.fr, {
                "paint": body.paints, "bodies": [body.out | one]})


def plans(body: Body, k):
    """Its outline; with a `bay`, `[wide, deep]`, the front right corner is
    hollow, a quarter of an ellipse, and it falls into convex parts."""
    if k.get("round"):
        return [{"round": [body.a, body.b, body.wide / 2]}]
    if "bay" not in k:
        return [{"outline": body.plan}]
    (r, s), n = k["bay"], 8
    (a0, b1), (a1, _), (_, b0), _ = body.plan
    ring = [(a0, b1), *((a1 - r * math.cos(t), b1 - s * math.sin(t))
                        for t in (math.pi / 2 * i / n for i in range(n + 1))),
            (a1, b0)]
    return [{"outline": [list(p), list(q), [a0, b0]]}
            for p, q in zip(ring, ring[1:])]


def porch(plot: Plot, k, name):
    """A roof `high` up on posts, two at the back and `posts` in front, over a
    floor at `low` with a rail round it."""
    wide, deep = k["wide"], k["deep"]
    at = plot.spots(k["at"], wide, deep)
    for one in at[1:]:
        porch(plot, k | {"at": one}, name)
    (a, b), low, n = at[0], k.get("low", 0), k.get("posts", 3)
    post = k.get("paint", "wood")
    a0, a1, b0, b1 = a - wide / 2, a + wide / 2, b - deep / 2, b + deep / 2
    front = [(a0 + 1 + (wide - 2) * i / (n - 1), b1 - 1) for i in range(n)]
    for p, q in [*front, (a0 + 1, b0 + 1), (a1 - 1, b0 + 1)]:
        plot.block(p - 0.8, p + 0.8, q - 0.8, q + 0.8, 0, k["high"], post)
    if low:
        plot.block(a0, a1, b0, b1, 0, low, k.get("floor", post))
        for span in ((a0, a1, b1 - 1.5, b1 - 0.5), (a0, a0 + 1, b0, b1),
                     (a1 - 1, a1, b0, b1)):
            plot.block(*span, low + 4, low + 5, post)
    bodies(plot, {"wide": wide, "deep": deep, "at": [a, b],
                  "foot": k["high"], "high": 1.5, "paint": post,
                  "deck": k.get("deck", post),
                  **({"roof": k["roof"]} if "roof" in k else {})}, name)


def steps(plot: Plot, k, name):
    """Up to `high`, towards the `side` behind them."""
    wide, deep = k["wide"], k["deep"]
    n = max(1, round(k["high"] / 1.7))
    side = k.get("side", "back")
    for a, b in plot.spots(k["at"], wide, deep):
        for i in range(n):
            box = [a - wide / 2, a + wide / 2, b - deep / 2, b + deep / 2]
            edge = {"back": 3, "front": 2, "left": 1, "right": 0}[side]
            long = (wide if edge < 2 else deep) * i / n
            box[edge] += long if edge % 2 == 0 else -long
            plot.block(*box, 0, k["high"] * (i + 1) / n,
                       k.get("paint", "slabs"))


def tractor(plot: Plot, k, kind):
    """Its bonnet to the right, `high` to the seat, and maybe a `cab`."""
    high = k["high"]
    for a, b in plot.spots(k["at"]):
        plot.block(a - 1, a + 6, b - 2, b + 2, 3, high, k["paint"])
        plot.block(a - 5, a, b - 2.5, b + 2.5, 3, high + 1, k["paint"])
        for q in (-3, 3):
            plot.block(a - 5, a, b + q - 1, b + q + 1, 0, high - 1, "black")
            plot.block(a + 3, a + 6, b + q - 1, b + q + 1, 0, 3.5, "black")
        if "cab" in k:
            plot.block(a - 4.5, a, b - 2.5, b + 2.5, high + 1, high + 5,
                       "white")
            plot.block(a - 5, a + 0.5, b - 3, b + 3, high + 5, high + 6,
                       k["cab"])


def water_tower(plot: Plot, k, kind):
    """A tank `wide` from `floor` to `high` on four splayed legs, a ladder up
    its front."""
    r, legs = k["wide"] / 2 * PX, plot.paint(k["legs"])
    for a, b in plot.spots(k["at"]):
        city_things.water_tower(
            plot.model, plot.fr, (b * PX, a * PX), 0, r=r,
            h=k["high"] * UP, floor=k["floor"] * UP, rise=0.45 * r,
            colour=plot.paint(k["paint"]), leg=2.4 * PX, foot=0.92 * r,
            deck=(0.88 * r, legs, True, False), legs=legs,
            shaft=(3 * PX, plot.paint("soot")))
        edge = b + k["wide"] / 2
        for q in (-1.5, 1.5):
            plot.block(a + q - 0.4, a + q + 0.4, edge, edge + 0.8, 0,
                       k["high"], k["legs"])
        for z in range(2, int(k["high"]), 3):
            plot.block(a - 1.5, a + 1.5, edge, edge + 0.6, z, z + 0.7,
                       k["legs"])


KINDS = {**dict.fromkeys(city_things.KINDS, thing),
         **dict.fromkeys(GROUND, area), **dict.fromkeys(TREES, trees),
         **dict.fromkeys(("block", "post", "beam", "slab", "panel", "step"),
                         block),
         "antenna": antenna, "shrub": shrub, "sign": sign, "palings": palings,
         "fence": fence, "hedge": fence, "wall": fence, "cars": cars,
         "car": cars, "stones": stones, "parasols": parasols,
         "lamps": lamps, "turned": turned, "porch": porch, "steps": steps,
         "tractor": tractor, "water_tower": water_tower}


def feet(k):
    """The part once for each `foot` it stands at."""
    foot = k.get("foot")
    return [k | {"foot": z} for z in foot] if isinstance(foot, list) else [k]


def measured(spec: dict, fr: Frame, snow: bool = False) -> Model:
    """The model of a building `described`."""
    model = Model()
    u = [fr.u, fr.v, (-fr.u[0], -fr.u[1]), (-fr.v[0], -fr.v[1])]
    plot = Plot(model, Frame(u[SIDES.index(spec.get("facing", "front"))]),
                spec)
    parts = [(k.get("kind", stem(name, KINDS)), name, one)
             for name, k in spec.items()
             if isinstance(k, dict) and name != "paints" for one in feet(k)]
    plot.walls = [wall for kind, _, k in parts if kind not in KINDS
                  and "round" not in k and "askew" not in k
                  for body in each_body(plot, k)
                  for wall in body.walls().values()]
    if "ground" in spec:
        area(plot, {}, spec["ground"], closed=False)
    for kind, _, k in parts:
        if kind in GROUND:
            area(plot, k, kind)
    for kind, name, k in parts:
        if kind not in GROUND and not (snow and kind == "crop"):
            KINDS.get(kind, bodies)(plot, k, kind if kind in KINDS else name)
    return under_snow(model) if snow else model


def family(scene: str, *folders: str) -> city.Family:
    """The buildings of some folders of `cityhouses`, as `specs` say."""
    return city.Family(scene, *folders, build=measured, ambient=AMBIENT,
                       specs={name: described(name)
                              for name in named.written(SPECS)})
