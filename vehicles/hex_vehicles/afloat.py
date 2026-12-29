"""Ships, in the words of `named.py` and those of a shipwright beside them.

    [Fishing_Boat_1]
    hull = {high = 9, rake = [18, 16], sheer = [2, 4], ...}
    house = {from = -14, to = 30, wide = 11, tall = 6, round = 6}
    funnels = {on = "house", at = [0], high = 12}

The first word of a part's name says its kind, if `kind` does not.
A part stands `on` another, or on the deck of the `hull` if it does not say,
and counts its heights from the top of that one; `on = "water"` from the water.
What stands in rows follows the sheer of the deck, all else is level.
A ship with a load `sinks` by so much.  What `faces` the camera is a picture
and not a ship.
"""
from __future__ import annotations

import math
from functools import partial
from itertools import pairwise

import numpy as np

from tools.threed.sprite_kit import Body

from . import named
from .named import LAYER, places, spread
from .parts import box, hull, lamp, text

PLANK = 1.5             # high
WALL = 0.8              # thick, a bulwark
FULL = 1.6              # how full the ends of a hull are, 1 if straight
BRACED = 52             # degrees that yards are turned from square
# Where a hull is cut, in shares of its length: closest at its ends.
CUTS = (0, .02, .05, .1, .16, .23, .32, .5, .62, .7, .77, .83, .88, .92, .96,
        .985, 1)


# --- The hull ----------------------------------------------------------------

class Hull:
    """`high` amidships, from where its deck rises by the `sheer` to the
    stern and to the bow, and by a step to a `poop` and a `forecastle`,
    `[long, high]`.  Over its `stern` and its `bow`, `[long, share]`, it draws
    in to that share of its width; at the water its ends are by the `rake`
    further in.

    It is planked: a plank is level at the water and lies along the deck up
    there, and has its height amidships for a name."""

    def __init__(self, k):
        self.k, self.high = k, k["high"]
        self.ends = k["from"], k["to"]
        self.steps = [(end + way * long, way, high)
                      for end, way, (long, high) in (
                          (self.ends[0], 1, k.get("poop", (0, 0))),
                          (self.ends[1], -1, k.get("forecastle", (0, 0))))
                      if long]

    def deck(self, s):
        s0, s1 = self.ends
        way = float(np.clip((2 * s - s0 - s1) / (s1 - s0), -1, 1))
        return self.high + self.k.get("sheer", (0, 0))[int(way > 0)] \
            * abs(way) ** 2.5 + sum(
                high for at, side, high in self.steps if (at - s) * side > 0)

    def height(self, s, plank):
        """Where a plank is at `s`; above the deck they are all along it."""
        return plank + (self.deck(s) - self.high) * min(
            plank / self.high, 1) ** 3

    def reach(self, plank):
        """From where to where it is long."""
        aft, fore = self.k.get("rake", (0, 0))
        left = max(1 - plank / self.high, 0) ** 1.4
        return self.ends[0] + aft * left, self.ends[1] - fore * left

    def wide(self, s, plank):
        share = 1.0
        for (long, end), far in zip(
                (self.k.get("stern", (0, 1)), self.k.get("bow", (0, 1))),
                (s - self.reach(plank)[0], self.reach(plank)[1] - s)):
            if far < long:
                share = min(share, 1 - (1 - end) * (
                    1 - max(far, 0) / long) ** FULL)
        return share * self.k["wide"]

    def stretches(self, plank):
        s0, s1 = self.reach(plank)
        at = {s0 + (s1 - s0) * t for t in CUTS} | {
            s + d for s, *_ in self.steps for d in (-LAYER, LAYER)}
        if hold := self.k.get("hold"):
            at |= {hold["from"], hold["to"]}
        return [*pairwise(sorted(s for s in at if s0 <= s <= s1))]


def planked(k):
    """The hull with a `bulwark` so high along the edge of its deck, the top
    of it in the paint `rim`, a `bulkhead` of that paint at each step, and a
    `hold` open to a floor `low`, `wide` and in its own paint.  Its stripes
    go from plank to plank."""
    own, out = Hull(k), []
    top, rail, hold = own.high, own.high + k.get("bulwark", 0), k.get("hold")
    bands = [{"low": 0, "high": rail} | v for name, v in k.items()
             if name.startswith("stripe")]
    if "rim" in k:
        bands.append({"low": rail - 1, "high": rail, "paint": k["rim"]})
    levels = sorted({0, top, rail, *np.arange(0, rail, PLANK),
                     *(b[z] for b in bands for z in ("low", "high")),
                     *([hold["low"]] if hold else ())})

    def inside(a, b):
        return hold and hold["from"] <= a and b <= hold["to"]

    def lay(paint, a, b, low, high, wide, **more):
        out.append(hull(paint, *((s, w, own.height(s, low), own.height(
            s, high)) for s, w in zip((a, b), wide)), **more))

    for low, high in pairwise(levels):
        plank = (low + high) / 2
        paint = next((b["paint"] for b in reversed(bands)
                      if b["low"] <= plank < b["high"]), k["paint"])
        for a, b in own.stretches(plank):
            wide = [own.wide(s, plank) for s in (a, b)]
            floor = hold["low"] if inside(a, b) else top
            if plank < floor:
                lay(paint, a, b, low, high, wide)
                continue
            thick = [max((w - hold["wide"]) / 2, WALL) for w in wide] \
                if inside(a, b) and plank < top else [WALL] * 2
            lay(paint, a, b, low, high, thick,
                p=[max(w - t, 0) / 2 for w, t in zip(wide, thick)])
        if plank > top:
            for s, way in zip(own.reach(plank), (1, -1)):
                lay(paint, *sorted((s, s + way * WALL)), low, high,
                    [own.wide(s, plank)] * 2)
    for a, b in own.stretches(top):
        open_ = inside(a, b)
        z = hold["low"] if open_ else top
        out.append(hull(
            hold["paint"] if open_ else k.get("deck", "deck"),
            *((s, hold["wide"] if open_ else own.wide(s, top) - WALL,
               own.height(s, z) - 0.2, own.height(s, z) + LAYER)
              for s in (a, b))))
    if "bulkhead" in k:
        out += [box(k["bulkhead"], *sorted((s - way * LAYER, s + way)),
                    own.wide(s, top) - 2 * WALL, z, z + high)
                for s, way, high in own.steps
                for z in [own.deck(s + way)]]
    return out


# --- What stands on it -------------------------------------------------------

def house(k):
    """`storeys` one on another, `tall` each and each `back` further from
    either end, or `[aft, fore]`, than that below; `round` in front so far;
    each with a row of windows in the paint `glass` all round, `every` so
    far, and under a `band`.  If `open`, a storey is a deck on posts before
    a wall of that paint.  `rail` is the paint of one about its roof."""
    out, every, tall = [], k.get("every", 3), k.get("tall", 4)
    aft, fore = np.broadcast_to(k.get("back", 0), 2)
    nose, low = k.get("round", 0), k.get("low", 0)
    fitted = {n: v for n, v in k.items()
              if n.split("_")[0] in named.FITTINGS}
    for i in range(k.get("storeys", 1)):
        z = low + i * tall
        s0, s1 = float(k["from"] + i * aft), float(k["to"] - i * fore)
        walls = {"paint": k["paint"], "deck": k.get("deck", k["paint"]),
                 "from": s0, "to": s1, "wide": k["wide"], "low": z,
                 "high": z + tall}
        if nose:
            walls["nose"] = [[nose * far, share, 1] for far, share in (
                (1, 1), (.6, .92), (.25, .72), (0, .45))]
        if "open" in k:
            out += gallery(walls, k["open"], k.get("band", k["paint"]), every)
        else:
            glass = {"paint": k.get("glass", "glass"), "wide": every / 2,
                     "low": z + 0.4 * tall, "high": z + 0.8 * tall}
            walls["windows"] = glass | {
                "from": s0 + 0.8, "to": s1 - (0 if nose else 0.8),
                "n": max(round((s1 - s0 - 1.6) / every), 1)}
            if "band" in k:
                walls["stripe"] = {"low": z + 0.82 * tall, "paint": k["band"]}
            out += named.shell(walls | (fitted if i == 0 else {}))
            out += ports(glass, s0, -1, k["wide"], every)
            out += ports(glass, s1, 1, k["wide"] * (.45 if nose else 1),
                         every)
    if "rail" in k:
        out += rail(walls | {"paint": k["rail"], "low": z + tall})
    return out


def ports(glass, s, way, wide, every):
    """The windows across an end of a house."""
    n = max(round((wide - 1) / every), 1)
    return [box(glass["paint"], *sorted((s - way, s + way * 2 * LAYER)),
                glass["wide"], glass["low"], glass["high"], p=abs(p),
                only=1 if p >= 0 else -1)
            for p in spread((1 - n) * every / 2, (n - 1) * every / 2, n)]


def gallery(walls, inner, edge, every):
    """A deck under a roof on posts, before a wall."""
    s0, s1, wide, high = (walls[n] for n in ("from", "to", "wide", "high"))
    n = max(round((s1 - s0) / every), 1) + 1
    return [*named.shell(walls | {"paint": inner, "deck": inner,
                                  "from": s0 + 1.5, "to": s1 - 1.5,
                                  "wide": wide - 3}),
            *named.shell(walls | {"paint": edge, "low": high - 0.8}),
            *(box(walls["paint"], s - 0.4, s + 0.4, 0.8, walls["low"], high,
                  p=wide / 2 - 0.5)
              for s in spread(s0 + 0.5, s1 - 0.5, n))]


def rail(k):
    """The posts of a railing all round: its handrail is too thin to see."""
    s0, s1, p = k["from"] + 0.3, k["to"] - 0.3, k["wide"] / 2 - 0.3
    low, high = k.get("low", 0), k.get("rise", 1.5)
    along, across = (spread(a, b, max(round((b - a) / 3), 1) + 1)
                     for a, b in ((s0, s1), (0, p)))
    return [box(k["paint"], s - 0.4, s + 0.4, 0.8, low, low + high, p=q)
            for s, q in [*((s, p) for s in along),
                         *((s, q) for s in (s0, s1) for q in across[:-1])]]


# What stands about a deck, as long, broad and high as it is if the ship does
# not say, and round or not.
ROWS = {"hatches": (8, 9, 1.6, False), "winches": (2.6, 3, 2.4, False),
        "bitts": (1.4, 1.4, 1.6, False), "vents": (2, 2, 4.5, True),
        "boxes": (2.4, 2.4, 1.6, False), "people": (1.2, 1.2, 3.4, False),
        "masts": (1.2, 1.2, 14, True), "funnels": (7, 6, 9, True)}


def row(kind, k):
    """Things of a `kind` at their `places`, one amidships or a pair `apart`,
    in the paint, or paints by turns.  Each may have a `rim` about its top, or
    be black at its top, the `cap`, or open under a `lid` of two halves that
    stand so high on its ends; `bands` in the paint `band`, `[low, high]`
    each; `arms` across it, `[up, wide]` each, as `stout` and in the paint
    `arm`; and a letter, `text`, on its flanks."""
    long, broad, high, round_ = ROWS[kind]
    long, high = k.get("long", long), k.get("high", high)
    broad, low = k.get("broad", k.get("long", broad)
                       if round_ else broad), k.get("low", 0)
    pair = {"p": k["apart"] / 2} if "apart" in k else {}
    paints = k["paint"] if isinstance(k["paint"], list) else [k["paint"]]
    out = []

    def piece(paint, s, more, z0, z1):
        out.append(box(paint, s - long / 2 - more, s + long / 2 + more,
                       broad + 2 * more, low + z0, low + z1, **pair,
                       **({"vessel": "pipe"} if round_ else {})))
    for i, s in enumerate(places(k, long)):
        paint = paints[i % len(paints)]
        piece(k.get("rim", paint), s, 0, 0, high)
        if "rim" in k:
            piece(paint, s, -0.8, 0, high + LAYER)
        for z0, z1 in k.get("bands", ()):
            piece(k.get("band", "band"), s, 0.1, z0, z1)
        if "lid" in k:
            for way in (-1, 1):
                end = s + way * long / 2
                out.append(box(k.get("rim", paint), end - 0.5, end + 0.5,
                               broad, low + high, low + high + k["lid"],
                               **pair))
        if "cap" in k:
            piece("black", s, 0.1, high - k["cap"], high + 0.1)
        half = k.get("stout", 0.8) / 2
        out += [box(k.get("arm", paint), s - half, s + half, wide,
                    low + up, low + up + 2 * half, **pair)
                for up, wide in k.get("arms", ())]
        if "text" in k:
            out.append(text(k.get("band", "band"), k["text"], s,
                            low + (high - 5) / 2, broad / 2 + 0.1))
    return out


def lamps(k):
    """At their `places`, one amidships in its paint, or a pair `apart`, red
    to port and green to starboard."""
    if "apart" not in k:
        return [lamp(k["paint"], s, k.get("low", 0.5)) for s in places(k)]
    return [lamp(paint, s, k.get("low", 0.5), p=k["apart"] / 2, only=way)
            for s in places(k) for paint, way in (("red", 1), ("green", -1))]


def boats(k):
    """Lifeboats, pointed at both ends, `long`, under a `cover`."""
    long, low = k.get("long", 8), k.get("low", 0)
    return [[*part, more | {"p": k["apart"] / 2}]
            for s in places(k, long) for paint, z0, z1, share in (
                (k.get("keel", k["paint"]), 0, 1, .75),
                (k["paint"], 1, 2.2, 1), (k.get("cover", k["paint"]),
                                          2.2, 3, .85))
            for *part, more in named.shell({
                "paint": paint, "from": s - long / 2, "to": s + long / 2,
                "wide": k.get("broad", 3) * share, "low": low + z0,
                "high": low + z1, "ends": [long / 3, .25, 1]})]


def derricks(k):
    """At their `places` a post, or a gate of two `apart`, `high`, with booms
    over the deck to where each of `booms`, `[along, up]`, ends."""
    out, high, thick = [], k["high"], k.get("thick", 1.2)
    half, low = k.get("apart", 0) / 2, k.get("low", 0)
    for s in places(k, thick):
        out.append(box(k["paint"], s - thick / 2, s + thick / 2, thick, low,
                       low + high, p=half))
        if half:
            out.append(box(k["paint"], s - thick / 2, s + thick / 2,
                           2 * half, low + high - thick, low + high))
        for along, up in k.get("booms", ()):
            foot, tip = (s, low + 1, 0.8 * half), (s + along, low + up,
                                                   0.4 * half)
            out.append(strut(k["paint"], 0.7 * thick, foot, tip))
    return out


def strut(paint, thick, *ends):
    """From one `(s, z, p)` to the other, on both sides."""
    a, b = sorted(ends)
    return hull(paint, *((s, thick, z, z + thick) for s, z, _ in (a, b)),
                p=(a[2], b[2]))


def containers(k):
    """In rows from `from` to `to`, each `across` abreast and as many high as
    `tiers` says, `tall` each, their paints by turns."""
    paints, low, tall = k["paint"], k.get("low", 0), k.get("tall", 4)
    long, wide = (k["to"] - k["from"]) / len(k["tiers"]), \
        k["wide"] / k["across"]
    return [box(paints[(3 * i + 2 * j + 5 * z + (i * j + z) % 3)
                       % len(paints)],
                k["from"] + long * i + 0.15, k["from"] + long * (i + 1) - 0.15,
                wide - 0.2, low + z * tall, low + (z + 1) * tall - 0.05,
                p=abs(p), only=1 if p >= 0 else -1)
            for i, tiers in enumerate(k["tiers"])
            for j, p in enumerate(spread((wide - k["wide"]) / 2,
                                         (k["wide"] - wide) / 2, k["across"]))
            for z in range(tiers)]


def heap(k):
    """Of the goods it carries, over the rim of a hold up to `high`."""
    s0, s1, wide = k["from"], k["to"], k["wide"]
    slope, low, high = (s1 - s0) / 4, k.get("low", 0), k["high"]
    return [hull(f"load {k['goods']}", *(
        (s, w * wide, low, low + (high - low) * z) for s, w, z in ends),
        top=0.5) for ends in pairwise((
            (s0, .8, .3), (s0 + slope, 1, .9), (s1 - slope, 1, 1),
            (s1, .8, .3)))]


# --- The rig -----------------------------------------------------------------

def yards(k):
    """On each mast `at` those places `n` square sails between `low` and
    `high`, `wide` at the foot and at the head, that belly before their
    yards, those `braced` so far round."""
    out, step = [], (k["high"] - k["low"]) / k["n"]
    turn = k["tack"] * math.radians(k.get("braced", BRACED))
    along, across = math.cos(turn), math.sin(turn)

    def cloth(paint, s, half, belly, low, high, thick=0.9, n=6):
        ends = [(s + f * along - half * u * across,
                 half * u * along + f * across)
                for u in np.linspace(-1, 1, n)
                for f in [belly * (1 - u * u) + thick / 2]]
        for i, ends in enumerate(pairwise(ends)):
            (a, p), (b, q) = sorted(ends)
            out.append(hull(
                f"{paint} fold" if i % 2 and n > 2 else paint,
                (a, thick, low, high), (b, thick, low, high), p=(p, q),
                only=1))
    for s in k["at"]:
        for i in range(k["n"]):
            low = k["low"] + i * step
            foot, head = (np.interp(i + t, (0, k["n"]), k["wide"]) / 2
                          for t in (0, 1))
            cloth(k["paint"], s, foot, 2, low + 0.1 * step, low + 0.5 * step)
            cloth(k["paint"], s, (foot + head) / 2, 1, low + 0.5 * step,
                  low + step)
            cloth(k["yard"], s, 1.05 * head, 0, low + step - 0.5,
                  low + step + 0.5, 2.6, 2)
    return out


def sail(k, *edges):
    """Of upright cloths between its edges, `[s, foot, head]` each."""
    s0, s1 = edges[0][0], edges[-1][0]
    n = max(round((s1 - s0) / 3), 2)
    cuts = sorted({*np.linspace(s0, s1, n + 1), *(e[0] for e in edges)})
    foot, head = (np.interp(cuts, [e[0] for e in edges],
                            [e[z] for e in edges]) for z in (1, 2))
    return [hull(f"{k['paint']} fold" if i % 2 else k["paint"], *(
        (s, 0.6, low, max(high, low + 0.2)) for s, low, high in cloth))
        for i, cloth in enumerate(pairwise(zip(cuts, foot, head)))]


def sails(k):
    """Along the ship, of a gaff or a stay: each of `cut` by its edges from
    aft on, `[s, foot, head]` each."""
    return [part for edges in k["cut"] for part in sail(k, *edges)]


def staysails(k):
    """Between the masts `at` those places, `n` over one another from `low`
    to `high`: three-cornered, the peak at the mast behind."""
    step = (k["high"] - k["low"]) / (k["n"] + 0.6)
    return [part for a, b in pairwise(sorted(k["at"])) for i in range(k["n"])
            for low in [k["low"] + i * step]
            for part in sail(k, [a + 1.5, low + step / 4, low + 1.6 * step],
                             [b - 2, low, low + 0.3])]


def shrouds(k):
    """From the rail on either side to each mast `at` those places, `high`:
    a net, `long` at the foot, so fine that it is a half-tone."""
    out, high, knot = [], k["high"], 1.0
    for s in k["at"]:
        for i in range(round(high / knot)):
            up = i * knot / high
            half = k.get("long", 5) / 2 * (1 - up) + 1
            out += [box(k["paint"], a, a + knot, 0.4, k.get("low", 0)
                        + i * knot, k.get("low", 0) + (i + 1) * knot,
                        p=k["wide"] / 2 * (1 - up) + up)
                    for a in np.arange(s - half + i % 2 * knot, s + half,
                                       2 * knot)]
    return out


def lines(k):
    """A spar or a rope, `thick`, through `points`, `[s, z]` each; from each
    of `at` if said, and on both sides if `apart`."""
    return [strut(k["paint"], k.get("thick", 0.7), *(
        (at + s, z, k.get("apart", 0) / 2) for s, z in ends))
        for at in k.get("at", (0,)) for ends in pairwise(k["points"])]


class Tacking(Body):
    """A ship with its yards `braced` to one side or to the other: to that
    which shows more of the sails as it comes, and less as it goes."""

    def __init__(self, braced, tacks):
        super().__init__()
        self.turn, self.tacks = math.radians(braced), tacks

    def posed(self, angle, view, sun):
        x, y, _ = view.to_camera()
        port, starboard = (
            abs(math.cos(angle + way * self.turn - math.atan2(y, x)))
            for way in (1, -1))
        goes = math.cos(angle - math.atan2(y, x)) < -1e-6
        return self.tacks[(starboard > port + 1e-6) != goes].posed(
            angle, view, sun)


class Facing(Body):
    """What `faces` the camera whatever the heading: the mail that a liner
    takes on is no ship but a letter."""

    def posed(self, angle, view, sun):
        x, y, _ = view.to_camera()
        return super().posed(math.atan2(y, x), view, sun)


# --- The ship ----------------------------------------------------------------

STANDING = {name: partial(row, name) for name in ROWS} | {
    "rail": rail, "lamps": lamps, "boats": boats, "derricks": derricks}
KINDS = named.KINDS | STANDING | {
    "hull": planked, "house": house, "containers": containers, "heap": heap,
    "yards": yards, "sails": sails, "staysails": staysails,
    "shrouds": shrouds, "lines": lines}


def kind_of(name, k):
    return k.get("kind") or next(
        (word for word in name.split("_")[:2] if word in KINDS), "shell")


def foot(spec, k, s):
    """How high over the water the part `k` counts its heights from, at
    `s`."""
    name = k.get("on", "hull")
    return top(spec, name, s) if name in spec else 0


def top(spec, name, s):
    k = spec[name]
    if name == "hull":
        return Hull(spec | k).deck(s)
    return foot(spec, k, s) + (
        k.get("low", 0) + k.get("storeys", 1) * k.get("tall", 4)
        if kind_of(name, k) == "house" else k["high"])


def parts_of(spec, goods, tack) -> list:
    out, whole = [], {"goods": goods, "tack": tack} | {
        k: spec[k] for k in ("from", "to", "wide")}
    for name, k in named.present(spec, goods):
        kind = kind_of(name, k)
        found = KINDS[kind](whole | named.painted(name, k, spec))
        if kind != "hull":
            ends = [end[0] for _, *ends, _ in found for end in ends]
            middle = (min(ends) + max(ends)) / 2
            found = [[paint, *([s, wide, low + up, high + up]
                               for s, wide, low, high in ends), more]
                     for paint, *ends, more in found
                     for up in [foot(spec, k, (ends[0][0] + ends[1][0]) / 2
                                     if kind in STANDING else middle)]]
        out += found
    down = spec.get("sinks", 0) if goods is not None else 0
    return [[paint, *([s, wide, max(low - down, 0), max(high - down, LAYER)]
                      for s, wide, low, high in ends), more]
            for paint, *ends, more in out
            if max(high for *_, high in ends) > down]


def model(name, goods=None) -> Body:
    """The model of a ship, empty or with these `goods`."""
    spec = named.described(name)
    one, other = (named.painted_parts(spec, parts_of(spec, goods, tack))
                  for tack in (1, -1))
    if "yards" in spec:
        return Tacking(spec["yards"].get("braced", BRACED), (one, other))
    if spec.get("faces"):
        vars(letter := Facing()).update(vars(one))
        return letter
    return one
