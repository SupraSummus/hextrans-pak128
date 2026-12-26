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
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from cityhouses.bodies import (
    PX, ROWS, SIDES, UP, bodies, each_body, stem)
from tools.threed import city, city_things, named
from tools.threed.building_kit import APRON, WHITEST
from tools.threed.plot import PLOT, wall_sign
from tools.threed.props import motorcar, text_width
from tools.threed.render import Model
from tools.threed.snow import SNOW, drift, kept_clear, under_snow
from tools.threed.solids import Frame, add_block
from tools.threed.special_colours import (
    LAMP_YELLOW, SHOWN, WINDOW, WINDOW_BLUE, WINDOW_GREY,
    WINDOW_LILAC)
from tools.threed.textures import clipped, cobbles, water, yard
from tools.threed.trees import BARK, BROAD, SKIRTS, SPINDLE, forked, tree

SPECS = Path(__file__).with_name("specs")
HALF = 32               # of the plot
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


# --- On the ground -----------------------------------------------------------

GROUND = {"cobbles": "cobbles", "yard": "asphalt", "asphalt": "asphalt",
          "path": "cobbles", "lawn": "grass", "grass": "grass",
          "field": "dirt", "earth": "dirt", "sand": "dirt", "bed": "dirt",
          "pool": "water", "slabs": "asphalt"}
ON_GROUND = {"path": "cobbles", "yard": "asphalt", "lawn": "grass",
             "field": "earth", "bed": "earth", "pool": "water"}


ICE = 176, 192, 200


def frozen(fr: Frame, colour):
    """Water, under ice in winter, on which the wind leaves some snow."""
    shader = water(fr, colour)

    def ice(wx, wy, sx, sy):
        rgb, keep = shader(wx, wy, sx, sy)
        rgb = 0.35 * rgb + 0.65 * np.array(ICE)
        rgb[drift(2 * wx, 2 * wy) > 0.1] = SNOW
        return rgb, keep
    shader.winter = ice
    return shader


LAID = {            # how it looks, and whether it is paving
    "cobbles": (partial(cobbles, pixel=PX), True),
    "asphalt": (yard, True),
    "dirt": (yard, False),
    "grass": (partial(yard, grain=0.35), False),
    "water": (frozen, False)}


def lay(plot, plan, z, colour, laid, closed):
    """Ground of `colour`, as one of the `LAID`.  Paving that fills the plot
    goes on to the edges of the hex, where the neighbours' goes on, unless it
    is `closed`; a garden or a field ends where the original's does."""
    look, paving = LAID[laid]
    plans = [(plan, "back")]
    if paving and not closed and \
            min(plan[1], -plan[0], plan[3], -plan[2]) > 0.93 * PLOT:
        plans = [((-e, e, -e, e), layer) for e, layer in (
            (PLOT, "back"), (1.0, APRON))]
    for plan, layer in plans:
        add_block(plot.model, plot.fr, *plan, 0.0, z, colour, layer,
                  top_shader=look(plot.fr, colour))


def area(plot: Plot, k, kind, closed=True):
    """Ground of its own `paint`, over what is under it; one that is `closed`
    ends there, and does not go on to the edges of the hex."""
    wide, deep = k.get("wide", 63), k.get("deep", 63)
    paint = plot.paint(k.get("paint", ON_GROUND.get(kind, kind)))
    for a, b in plot.spots(k.get("at", [0, 0]), wide, deep):
        plot.layer += 1
        lay(plot, plot.plan(
            a - wide / 2, a + wide / 2, b - deep / 2, b + deep / 2),
            0.01 + 4e-4 * plot.layer, paint, GROUND[kind], closed)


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
                clip(plot, strip, high, paint)
            elif kind == "wall":
                add_block(plot.model, plot.fr, *strip, 0.0, high, paint)
            else:
                pickets(plot, strip, high, paint, k.get("apart", 3) * PX)


def clip(plot: Plot, plan, high, colour):
    """A hedge."""
    leaves = clipped(colour, 0.05)
    add_block(plot.model, plot.fr, *plan, 0.0, high, colour,
              side_shader=leaves, top_shader=leaves)


def pickets(plot: Plot, plan, high, colour, apart):
    """Posts and two rails."""
    s0, s1, p0, p1 = plan
    # A square post, so that one sees through from any side.
    slim = max(0.0, min(s1 - s0, p1 - p0) - 0.3 * apart) / 2
    s0, s1, p0, p1 = plan = s0 + slim, s1 - slim, p0 + slim, p1 - slim
    for k in (0.45, 0.85):
        add_block(plot.model, plot.fr, *plan, k * high - 0.008,
                  k * high + 0.008, colour)
    n = max(1, round(max(s1 - s0, p1 - p0) / apart))
    w = min(s1 - s0, p1 - p0) / 2
    for i in range(n + 1):
        s, p = s0 + w + (s1 - s0 - 2 * w) * i / n, \
            p0 + w + (p1 - p0 - 2 * w) * i / n
        add_block(plot.model, plot.fr, s - w, s + w, p - w, p + w, 0.0, high,
                  colour)


def palings(plot: Plot, k, kind):
    """A straight fence from each `at` to its place among the `ends`."""
    for at, end in zip(plot.spots(k["at"]), plot.spots(k["ends"])):
        thing(plot, {"paint": "wood"} | k | {"at": at, "ends": [end]},
              "fence")


RED_BARK = 190, 92, 40     # of a pine
# How wide for their height, and their leaves.
TREES = {"tree": (0.6, "leaves"), "bush": (0.8, "leaves"),
         "fir": (0.4, "needles"), "pine": (0.35, "needles"),
         "cypress": (0.3, "needles")}


def trees(plot: Plot, k, kind):
    share, leaves = TREES[kind]
    wide, pine = k.get("wide", share * k["high"]), kind == "pine"
    high, foot = k["high"] * UP, plot.foot(k) * UP
    paint = plot.paint(k.get("paint", leaves))
    for a, b in plot.spots(k["at"], wide, wide):
        some = plot.model, plot.fr, b * PX, a * PX, high, wide / 2 * PX, paint
        if kind == "tree":      # it stands on its trunk, a bush does not
            forked(*some, z=foot)
            continue
        shape = {"fir": SKIRTS, "cypress": SPINDLE}.get(kind, BROAD)
        tree(*some, shape, z=foot, foot=0.45 if pine else 0.1,
             evergreen=True, airy=pine, bark=RED_BARK if pine else BARK)


TURNS = {"front": 0, "right": 90, "back": 180, "left": 270}


def turn(facing) -> float:
    """Of what is `facing` a side, or so many degrees from the front."""
    return TURNS.get(facing, facing)


def cars(plot: Plot, k, kind):
    """One at each `at`, their bonnets to the side they are `facing`, in the
    `paints` by turns."""
    for i, (a, b) in enumerate(plot.spots(k["at"], 12, 12)):
        paints = k.get("paints") or [k["paint"]]
        car = Model()
        motorcar(car, plot.fr, b * PX, a * PX,
                 plot.paint(paints[i % len(paints)]),
                 a=turn(k.get("facing", "front")),
                 kind=k.get("type", "saloon"))
        put(plot.model, car, k.get("foot", 0) * UP)


def put(model, part: Model, up):
    """`part` in the model, raised by `up`."""
    base = len(model.verts)
    model.verts.extend((x, y, z + up) for x, y, z in part.verts)
    model.quads.extend((*(base + i for i in q[:4]), *q[4:])
                       for q in part.quads)


# --- Things ------------------------------------------------------------------

SNOWY = {"tank", "table", "awning", "statue", "boulder", "bench", "bridge",
         "silo", "water_tower"}             # snow lies on them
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
    if kind not in SNOWY:
        draw = kept_clear(draw)
    for a, b in plot.spots(k["at"]):
        draw(plot.model, plot.fr, (b * PX, a * PX), foot * UP, **how)


def turned(plot: Plot, k, kind):
    """Round, its `profile` `[wide, high]` from the foot up, in a paint or one
    for each stretch, with so many `seams` of the paint `seam` up it."""
    n = len(k["profile"]) - 1
    paints = k.get("paints") or [k["paint"]] * n
    for a, b in plot.spots(k["at"]):
        city_things.turned(
            plot.model, plot.fr, (b * PX, a * PX), plot.foot(k) * UP,
            profile=[(w / 2 * PX, h * UP) for w, h in k["profile"]],
            colours=[plot.paint(p) for p in paints],
            ribs=(k["seams"], PX, plot.paint(k["seam"])) if "seams" in k
            else None)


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
        clip(plot, plot.plan(a - k["wide"] / 2, a + k["wide"] / 2,
                             b - k["deep"] / 2, b + k["deep"] / 2),
             k["high"] * UP, plot.paint(k.get("paint", "hedge")))


WALLS = {"front": "s", "back": "back s", "right": "back p", "left": "p"}


def sign(plot: Plot, k, kind):
    """The `text`, on a wall that faces a `side` or on a `board`, its middle
    `at` and its foot `low`; written `down`, or on a `post`."""
    (a, b), side, text = k["at"], k["side"], k["text"]
    s, p, low, high = b * PX, a * PX, k["low"] * UP, k["high"] * UP
    wall, at = (s, p) if side in ROWS["faces"] else (p, s)
    if k.get("post"):
        add_block(plot.model, plot.fr, s - 0.045, s - 0.015, p - 0.015,
                  p + 0.015, 0.0, low, (120, 120, 124))
    if k.get("down"):
        lines, high = list(text), high / len(text)
        dot = min(high / 8.5, k["wide"] * PX / 4)
    else:
        # Letters a third taller than drawn still read as the same word.
        lines = [text]
        dot = min(1.3 * high / 7.35, k["wide"] * PX / text_width(text, 1.0))
    for i, line in enumerate(reversed(lines)):
        wall_sign(plot.model, plot.fr, line, WALLS[side], wall, at,
                  low + high * i, dot=dot, ink=plot.paint(k["paint"]),
                  board=plot.paint(k["board"]) if "board" in k else None,
                  off=0.012, pad=1)


# --- Of bodies ---------------------------------------------------------------

def porch(plot: Plot, k, kind):
    """A roof `high` up on posts, two at the back and `posts` in front, over a
    floor at `low` with a rail round it."""
    wide, deep = k["wide"], k["deep"]
    at = plot.spots(k["at"], wide, deep)
    for one in at[1:]:
        porch(plot, k | {"at": one}, kind)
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
                  **({"roof": k["roof"]} if "roof" in k else {})})


def steps(plot: Plot, k, kind):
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
    parts = [(k.get("kind", stem(name, KINDS)), one)
             for name, k in spec.items()
             if isinstance(k, dict) and name != "paints" for one in feet(k)]
    plot.walls = [wall for kind, k in parts if kind not in KINDS
                  and "round" not in k and "askew" not in k
                  for body in each_body(plot, k)
                  for wall in body.walls().values()]
    if "ground" in spec:
        area(plot, {}, spec["ground"], closed=False)
    for kind, k in parts:
        if kind in GROUND:
            area(plot, k, kind)
    for kind, k in parts:
        if kind not in GROUND and not (snow and kind == "crop"):
            if kind in KINDS:
                KINDS[kind](plot, k, kind)
            else:
                bodies(plot, k)
    return under_snow(model) if snow else model


def family(scene: str, *folders: str) -> city.Family:
    """The buildings of some folders of `cityhouses`, as `specs` say."""
    return city.Family(scene, *folders, build=measured, specs={
        name: described(name) for name in named.written(SPECS)})
