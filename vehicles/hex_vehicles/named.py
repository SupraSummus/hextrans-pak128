"""Vehicles described by their parts, in the words one would use of them:
`specs/*.toml`, a table a vehicle.

    ["RVg_Daylight_dome"]
    like = "RVg_Daylight_waggon"
    dome = {from = -7, to = 8, wide = 6, low = 10, high = 13, ...}

A vehicle runs on `wheels` or `bogies` and is put together from shells: a
coach is one, a lorry a frame, a cab and a box, a ship a hull and its
houses.  Each has a name of the author's choice.  All are of one kind, from
`from` to `to` along the vehicle, `low` to `high` and `wide`, in pixels of
pak128's side view, as long and as wide as the vehicle if not said; `kind`
names another (`KINDS`).  What is on a shell is its fittings (`FITTINGS`).

Paints are the names in `paints`: `[r, g, b]`, a step of the owner's
colours, "blue 5", or one of `PAINTS`.  Of these, "glass" and the lamps, such
as "red", shine at night, and nothing else does: "glass_dark" is a window
with no light behind it.  A part or fitting that has none said is in the paint
whose name is in its own, as is a `stripe_gold`.  Shade comes from the light,
and dirt from `wear`, the share by which the grains of all paints differ,
or from `soot`, the same for the paint `roof` alone.
Goods in a bed have paints of their own (`loads.LOADS`) unless there is a
`heap` among those here.

`like` takes over all that is not said, table by table; `false` drops a
part, `turned` is the other way round, `shift` further forward by so much
and `lift` higher, as a car that hangs from a rail.  A part of the `load`
is there when the vehicle carries something, or the goods it is `of`, and one
that is `empty` when it carries nothing.
"""
from __future__ import annotations

import math
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from tools.threed import named
from tools.threed.special_colours import (
    LAMP_GREEN, LAMP_PURPLE, LAMP_RED, LAMP_WHITE, LAMP_YELLOW, LAMPS,
    PLAYER, WINDOW, WINDOW_BLUE, WINDOW_GREY, WINDOW_LILAC, dull, lit)

from . import parts
from .loads import CAN, LID, LOADS, churns
from .parts import axles, box, hull, lamp, text

SPECS = Path(__file__).with_name("specs")
LAYER = 0.01            # of paint, in pixels
TOP = 99                # over any roof
EAVES = 0.2             # of a roof over the walls
VAULT = 0.5             # brighter, a slope to the sun
REPOSE = 0.7            # how steep a heap lies
UNDER = 0.35            # darker, what faces the ground
# The wheels a monorail hangs from: under the middle of its beam, so that the
# near edge of it hides their tops.
RAIL = 32.3
BROW = 1                # of the wall over a pane
# of a paint between two logs, and of every other cloth of a sail
SHADES = {"gap": 0.7, "fold": 0.92}
LIGHTS = {"red": LAMP_RED, "white": LAMP_WHITE, "yellow": LAMP_YELLOW,
          "green": LAMP_GREEN, "purple": LAMP_PURPLE}
# what a paint is if the vehicle does not say, wood as pak128 loads it
PAINTS = {"black": (12, 12, 12), "tyre": (12, 12, 12), "hub": (120, 120, 120),
          "glass": WINDOW_GREY, "glass_blue": WINDOW,
          "glass_sky": WINDOW_BLUE, "glass_lilac": WINDOW_LILAC,
          "glass_dark": dull(WINDOW_GREY), "churn": CAN, "lid": LID,
          **LIGHTS,
          "hanger": (126, 82, 54), "tread": (118, 112, 14),
          "runner": (130, 4, 10),
          "log": (176, 134, 40), "log_end": (222, 176, 76),
          "plank": (204, 158, 70), "plank_edge": (166, 118, 82)}


def spread(low, high, n):
    """`n` places from `low` to `high`, as far from one another."""
    return [low + (high - low) * (i / (n - 1) if n > 1 else 0.5)
            for i in range(n)]


# --- Shells ------------------------------------------------------------------

class Shell:
    """A body that keeps its cross-section but at its ends, where `nose` and
    `tail`, or both `ends` alike, draw it in: `[along, wide, high]`, so far
    from the end it is still whole and at the end it has these shares of its
    width and height; or a list of such places, the end last.  Its roof is a
    vault, `arch` lower over the walls than in the middle; a `deck` is flat,
    as is what says neither."""

    def __init__(self, k):
        self.k, self.s0, self.s1 = k, k["from"], k["to"]
        self.low, self.arch = k["low"], k.get(
            "arch", 0.5 if "roof" in k else LAYER)
        whole = {self.s0: (1, 1), self.s1: (1, 1)}
        for end, way, places in ((self.s0, 1, k.get("tail", k.get("ends"))),
                                 (self.s1, -1, k.get("nose", k.get("ends")))):
            if places and not isinstance(places[0], list):
                places = [[places[0], 1, 1], [0, *places[1:]]]
            whole |= {end + way * d: (wide, high)
                      for d, wide, high in places or ()}
        self.stops = sorted(whole)
        self.shares = np.transpose([whole[s] for s in self.stops])

    def at(self, s):
        """Its width and height at `s`."""
        wide, high = (float(np.interp(s, self.stops, v)) for v in self.shares)
        return wide * self.k["wide"], self.low + high * (
            self.k["high"] - self.low)

    def crown(self, s, p=0.0):
        """How high its roof is at `s`, `p` from the middle."""
        wide, top = self.at(s)
        return top - self.arch * min(2 * p / wide, 1) ** 2

    def stretches(self, s0, s1):
        cuts = [s0, *(s for s in self.stops if s0 < s < s1), s1]
        return list(zip(cuts, cuts[1:]))

    def side(self, paint, s0, s1, low, high, out):
        """A coat of paint round it from `s0` to `s1`, `low` to `high`, ends
        and all; either may be a pair, that at `s0` and that at `s1`."""
        def section(s):
            wide, top = self.at(s)
            z0, z1 = (np.interp(s, (s0, s1), v) if isinstance(v, list) else v
                      for v in (low, high))
            return (s + out * ((s == self.s1) - (s == self.s0)),
                    wide + 2 * out, min(z0, top - self.arch),
                    min(z1, top - self.arch))
        return [hull(paint, section(a), section(b))
                for a, b in self.stretches(max(s0, self.s0), min(s1, self.s1))
                if a < b]

    def roof(self, paint, s0, s1, share=1.0, out=0.0):
        """The same on its top, over a `share` of its width."""
        def section(s):
            wide, top = self.at(s)
            return (s + out * ((s == self.s1) - (s == self.s0)),
                    wide + 2 * EAVES, top - self.arch + out, top + out)
        return [hull(paint, section(a), section(b), arch=share)
                for a, b in self.stretches(s0, s1)]


class Tank(Shell):
    """One that lies, `round` up to 1, its ends drawn in towards its middle.
    What is painted on it follows its curve."""

    def __init__(self, k):
        end = [1.5, 0.8, 0.8]
        super().__init__({"ends": end} | k)
        # a side of it from its belly up: its widths at its heights
        self.widths, self.heights = parts.outline(k.get("round", 1), 4)[:8].T
        self.half = (k["high"] - self.low) / 2
        self.middle = self.low + self.half

    def at(self, s):
        wide, high = (float(np.interp(s, self.stops, v)) for v in self.shares)
        return wide * self.k["wide"], self.axis(s) + high * self.half

    def axis(self, s):
        """How high its middle is at `s`."""
        return self.middle

    def height(self, share):
        """Where it is still so wide above its middle, 1 at its crown."""
        return float(np.interp(share, self.widths[:3:-1],
                               self.heights[:3:-1]))

    def crown(self, s, p=0.0):
        wide, top = self.at(s)
        middle = self.axis(s)
        return middle + self.height(2 * p / wide) * (top - middle)

    def coat(self, paint, s0, s1, low, high, out):
        """Round it from `s0` to `s1` between two heights, -1 to 1."""
        def section(s, a, b):
            (wide, top), middle = self.at(s), self.axis(s)
            return (s + out * ((s == self.s1) - (s == self.s0)),
                    float(np.interp(a, self.heights, self.widths))
                    * (wide + 2 * out),
                    *(middle + z * (top - middle + out)
                      for z in (a, b)))
        low, high = (float(np.clip(z, *self.heights[[0, -1]]))
                     for z in (low, high))
        levels = [low, *(z for z in self.heights if low < z < high), high]
        return [hull(paint, section(a, *band), section(b, *band),
                     top=float(np.divide(*np.interp(
                         band[::-1], self.heights, self.widths))))
                for a, b in self.stretches(max(s0, self.s0), min(s1, self.s1))
                if a < b for band in zip(levels, levels[1:])]

    def side(self, paint, s0, s1, low, high, out):
        return self.coat(paint, s0, s1, *(
            (np.mean(z) - self.middle) / self.half for z in (low, high)), out)

    def roof(self, paint, s0, s1, share=1.0, out=0.0):
        return self.coat(paint, s0, s1, self.height(share), 1, out)


def places(k, wide=0):
    """The middle of each: `at` those, or `n` of them `apart` alike between
    `from` and `to`, each so `wide`."""
    return k["at"] if "at" in k else spread(
        k["from"] + wide / 2, k["to"] - wide / 2, k["n"])


def curve(v, share):
    """A height at a `share` of the way: a number, or some of them that it
    goes through, at even steps."""
    return float(np.interp(share, np.linspace(0, 1, len(v)), v)) \
        if isinstance(v, list) else v


def flank(side, paint, back, front, more):
    """Of a coat of paint what is on the `side`, "left" or "right"."""
    p = max(back[1], front[1]) / 4
    return hull(paint, *((s, wide - 2 * p, *z) for s, wide, *z
                         in (back, front)), **more, p=p,
                only=1 if side == "left" else -1)


def stripe(shell, k, out):
    """Paint round it, or on one `side`, from `from` to `to` and `low` to
    `high`; either height may be a list of those along the way."""
    s0, s1 = k.get("from", shell.s0), k.get("to", shell.s1)
    low, high = k.get("low", shell.low), k.get("high", TOP)
    steps = max((len(v) - 1 for v in (low, high) if isinstance(v, list)),
                default=1)
    coat = [part for i in range(steps) for part in shell.side(
        k["paint"], *(s0 + (s1 - s0) * (i + j) / steps for j in (0, 1)),
        *([curve(v, (i + j) / steps) for j in (0, 1)] for v in (low, high)),
        out)]
    return [flank(k["side"], *part) for part in coat] if "side" in k else coat


def panes(shell, k, out):
    """Windows, doors or ribs, `wide` each, a pixel if not said, at their
    `places`, all along it if not said.  With less than a pixel between them
    they show as one."""
    k = {"from": shell.s0, "to": shell.s1, "wide": 1, "paint": "glass"} | k
    half = k["wide"] / 2
    return [part for s in places(k, k["wide"]) for part in stripe(
        shell, k | {"from": s - half, "to": s + half}, out)]


def doors(shell, k, out):
    """The same, with two leaves of a `pane` each in a frame, if said."""
    found = panes(shell, k, out)
    if "pane" in k:
        leaf = (k["wide"] - 3) / 2
        found += panes(shell, k | {
            "paint": k["pane"], "wide": leaf, "low": k["low"] + 1,
            "high": k["high"] - 1, "at": [
                s + way * (leaf + 1) / 2 for s in places(k, k["wide"])
                for way in (-1, 1)]}, out + LAYER / 2)
    return found


def hood(shell, k, out):
    """The same on the roof, over a `share` of its width: one stretch or,
    `wide` each, some at their `places`."""
    own = {"from": shell.s0, "to": shell.s1, "n": 1} | k
    wide = own.get("wide", own["to"] - own["from"])
    return [part for s in places(own, wide) for part in shell.roof(
        k["paint"], max(s - wide / 2, shell.s0), min(s + wide / 2, shell.s1),
        k.get("share", 1.0), out)]


def noses(shell, k):
    """The nose and the tail, or the one that `ends` names: where it is and
    which way out."""
    return [(s, way) for s, way, end in (
        (shell.s1, 1, "nose"), (shell.s0, -1, "tail"))
        if k.get("ends", "both") in (end, "both")]


def rise(shell, s, way):
    """The heights of its roof from the end at `s` inwards, and where."""
    near = [s, *(q for q in shell.stops[::-way]
                 if 0 < (s - q) * way < shell.s1 - shell.s0)]
    return [(shell.at(q)[1], q) for q in near]


def laid(shell, end, paint, wide, low, high, out, **more):
    """A pane on the `end`, and where that is not so high, on the slope over
    it."""
    s, way = end
    rises, found = rise(shell, s, way), []
    top = min(high, rises[0][0])
    if top > low:
        found.append(box(paint, *sorted((s + way * out, s - way)), wide,
                         low, top, **more))
    for (z0, a), (z1, b) in zip(rises, rises[1:]):
        foot, top = max(low, z0), min(high, z1)
        if top > foot:
            cuts = [(a + (b - a) * (z - z0) / (z1 - z0) + way * out, wide,
                     z - 1, z + 3 * out) for z in (foot, top)]
            found.append(hull(paint, *cuts[::-way], **more))
    return found


def screen(shell, k, out):
    """A pane or a door `wide` across the nose, the tail or both `ends`,
    `low` to `high`, from the foot of the shell if not said, laid on the slope
    there, which is of the paint of the wall, or of the `brow`, as far as the
    pane goes and a little over it: there ends the roof.  A `post` of that
    paint parts it in two."""
    found = []
    for s, way in noses(shell, k):
        rises = rise(shell, s, way)
        slope = rises[:1 + np.argmax([z for z, _ in rises])]
        brow = float(np.interp(k["high"] + BROW, *zip(*slope)))
        if brow != s:
            found += shell.roof(k.get("brow", shell.k["paint"]),
                                *sorted((s, brow)), out=LAYER / 2)
        found += laid(shell, (s, way), k.get("paint", "glass"), k["wide"],
                      k.get("low", shell.low), k["high"], out)
    if k.get("post"):
        found += screen(shell, k | {
            "paint": k["post"], "post": None, "wide": 1}, out + LAYER / 2)
    return found


def gangway(shell, k, out):
    """To the next car, a frame with a `door` in it, or a coupling: it sticks
    out, a pixel if not said how `long`, at the nose, the tail or both
    `ends`.  Bellows are of so many `folds`, one inside another, by turns in
    the shade."""
    low, high, wide, long = k["low"], k["high"], k["wide"], k.get("long", 1)
    paint, folds = k.get("paint", "black"), k.get("folds", 1)
    faces = [(f"{paint} gap" if (folds - i) % 2 == 0 else paint,
              long + i * LAYER / folds, wide - 2 * i, low, high - i)
             for i in range(folds)]
    if k.get("door"):
        faces.append((k["door"], long + LAYER, wide / 2, low + 1, high - 2))
    return [box(coat, *sorted((s, s + way * deep)), w, a, b)
            for s, way in noses(shell, k)
            for coat, deep, w, a, b in faces]


def plough(shell, k, out):
    """Under the end, before the wheels: from the wall at `high` it leans
    out to its foot at `low`, a pixel before it."""
    low, high, wide = k["low"], k["high"], k["wide"]
    return [hull(k["paint"], *[
        (s, wide, low, high),
        (s + way, 0.8 * wide, low, low + 1)][::way])
        for s, way in noses(shell, k)]


def chevron(shell, k, out):
    """A stripe `thick` across the end, from its corners at `high` down to
    `low` in the middle, column by column."""
    found, low, high = [], k["low"], k["high"]
    for s, way in noses(shell, k):
        half = shell.at(s)[0] / 2
        n = round(half)
        for i in range(n):
            z = low + (high - low) * i / (n - 1)
            found.append(box(k["paint"], *sorted((s, s + way * out)),
                             half / n, z, z + k.get("thick", 1),
                             p=half * (i + 0.5) / n))
    return found


def lamps(shell, k, _):
    """Two `apart`, their foot at `low`, or as far as the shell reaches, in
    the paint of the `front` and of the `back`: a red one is a light, whatever
    else on the vehicle is red."""
    out = []
    for (s, way), name in zip(noses(shell, {}), ("front", "back")):
        if name in k:
            heights, places = zip(*rise(shell, s, way))
            z = min(k["low"], max(heights) - 1) + 0.5
            s = np.interp(z, np.maximum.accumulate(heights), places)
            out.append(lamp(k[name], s - way / 2, z, way,
                            p=min(k["apart"], shell.at(places[0])[0] - 1) / 2))
    return out


def vents(shell, k, out):
    """Boxes on the roof, `long` and `wide`, at their `places`: `apart` if
    in two rows."""
    row = {"p": k["apart"] / 2} if "apart" in k else {}
    return [box(k["paint"], s - k["long"] / 2, s + k["long"] / 2, k["wide"],
                top - 1, top + k["high"], r=k.get("round", 0), **row)
            for s in places(k, k["long"])
            for top in [shell.crown(s, k.get("apart", 0) / 2)]]


def upright(kind, shell, k, out):
    """Round and `wide`, so `high` over the roof at their `places`: a
    chimney or, round on top as well, a dome."""
    return [parts.vessel(k["paint"], s, k["wide"], k["wide"], top - 1,
                         top + k["high"], kind)
            for s in places(k, k["wide"]) for top in [shell.crown(s)]]


def pantograph(shell, k, out):
    """On the roof at each of `at`, `long` and up to `top`, in the paint "arm"
    if not said: a diamond, or `arm` 1 or -1, one with its knee before or
    behind it; the `bar` across may have a paint of its own."""
    found, paint, half = [], k.get("paint", "arm"), k["long"] / 2
    for s in k["at"]:
        foot = shell.at(s)[1]
        knee, arm = foot + 0.5 * (k["top"] - foot), k.get("arm")
        ways = [[(s - arm * half, foot), (s + arm * half, knee),
                 (s - arm * half / 2, k["top"])]] if arm else [
            [(s + way * half / 3, foot), (s + way * half, knee),
             (s, k["top"])] for way in (1, -1)]
        for way in ways:
            for (a, z0), (b, z1) in map(sorted, zip(way, way[1:])):
                found.append(hull(paint, (a, 1, z0, z0 + 1),
                                  (b, 1, z1, z1 + 1), p=0.1 if arm else 2))
        found.append(box(k.get("bar", paint), way[2][0] - 0.5,
                         way[2][0] + 0.5, 8,
                         k["top"], k["top"] + 1))
    return found


def pole(shell, k, out):
    """Of a trolley, from the roof at `at` to the wire, `top` high at `to`,
    or two of them `apart`, all but the first third in the paint of the
    `tip`."""
    (a, low), (b, top) = foot, end = (
        (k["at"], shell.at(k["at"])[1]), (k["to"], k["top"]))
    knee = a + (b - a) / 3, low + (top - low) / 3
    return [hull(paint, *sorted((s, 1, z, z + 0.8) for s, z in ends),
                 p=k.get("apart", 0) / 2)
            for paint, *ends in ((k["paint"], foot, knee),
                                 (k.get("tip", k["paint"]), knee, end))]


def word(shell, k, out):
    """The `text` on both flanks, its middle at `at`, its foot at `low`, in
    letters five pixels high in every view."""
    return [text(k["paint"], k["text"], k["at"], k["low"],
                 shell.at(k["at"])[0] / 2 + out)]


FITTINGS = {"stripe": stripe, "ribs": panes, "windows": panes,
            "doors": doors, "hood": hood, "screen": screen,
            "gangway": gangway, "coupling": gangway,
            "plough": plough, "chevron": chevron, "lamps": lamps,
            "vents": vents, "chimney": partial(upright, "pipe"),
            "domes": partial(upright, "can"), "pantograph": pantograph,
            "pole": pole, "word": word}
ENDS = {"screen", "gangway", "coupling", "plough", "chevron", "lamps",
        "word"}


def fittings(own):
    """The parts of all that is on a shell, each over what is written before
    it, and what is on an end, or a word, over what goes round it, lamps over
    all: "stripe" and "stripe_low" are both stripes."""
    on = [(name.split("_")[0], k) for name, k in own.k.items()]
    on = sorted(((kind, k) for kind, k in on if kind in FITTINGS),
                key=lambda one: (one[0] in ENDS) + (one[0] == "lamps"))
    return [part for i, (kind, k) in enumerate(on, 2)
            for part in FITTINGS[kind](own, k, LAYER * i)]


def shell(k, of=Shell):
    own = of(k)
    roof = k.get("roof", k.get("deck", k["paint"]))
    eaves = k.get("eaves", TOP)
    return [*own.side(k["paint"], own.s0, own.s1, own.low, TOP, 0),
            *own.side(roof, own.s0, own.s1, eaves, TOP, LAYER),
            *own.roof(roof, own.s0, own.s1), *fittings(own)]


# --- What is no shell --------------------------------------------------------

def heap(paint, s0, s1, wide, low, high, full):
    """Of what is poured between boards `high`: level if `full` is a height,
    and if it is "heaped" it slopes up from all of them."""
    if full != "heaped":
        return [box(paint, s0, s1, wide, low, full)]
    half = wide / 2
    cuts = [(s, wide, high - 1, high + rise) for s, rise in (
        (s0, 0), (s0 + half, REPOSE * half), (s1 - half, REPOSE * half),
        (s1, 0))]
    return [hull(paint, *pair, arch=1.0) for pair in zip(cuts, cuts[1:])]


def bed(k):
    """Open on top: four boards `rim` thick round a `floor`, their `inside`
    in its paint if not said, and `full` so high, or "heaped", of the goods
    it carries, or with milk of churns.  Boards of one paint on both sides
    have their ribs on both."""
    own, rim = Shell(k), k.get("rim", 1)
    s0, s1, low, high = own.s0, own.s1, own.low, k["high"]
    inner = k["wide"] - 2 * rim
    inside = k.get("inside", k.get("floor", k["paint"]))
    out = [box(k["paint"], s0, s1, rim, low, high,
               p=(k["wide"] - rim) / 2),
           *(box(k["paint"], a, a + rim, inner, low, high)
             for a in (s0, s1 - rim)),
           box(k.get("floor", k["paint"]), s0, s1, inner, low, low + 1),
           # one sees the inside of the far boards in their shade
           *(box(inside, a, b, wide, low, high - 0.4, p=p)
             for a, b, wide, p in (
               (s0 + rim, s1 - rim, 0.1, inner / 2 - 0.05),
               (s0 + rim, s0 + rim + 0.1, inner, 0),
               (s1 - rim - 0.1, s1 - rim, inner, 0)))]
    if "full" in k and k["goods"] in LOADS:
        out += heap(f"load {k['goods']}", s0 + rim, s1 - rim, inner,
                    low + 1, high, k["full"])
    if "full" in k and k["goods"] == "milk":
        out += milk_churns(k | {"from": s0 + rim, "to": s1 - rim,
                                "wide": inner, "low": low + 1})
    # on its flanks only, as a coat round it would close it
    for part in fittings(own):
        paint, (a, w, *za), (b, _, *zb), more = part
        if "p" in more:         # it has a place of its own, as a lamp
            out.append(part)
            continue
        out.append([paint, [a, 1, *za], [b, 1, *zb], {"p": w / 2 - 0.5}])
        if inside == k["paint"] and w >= k["wide"]:
            out.append([paint, [max(a, s0 + rim), 0.2, *za],
                        [min(b, s1 - rim), 0.2, *zb],
                        {"p": (inner - w + k["wide"]) / 2 - 0.1}])
    return out


def globes(k):
    """Round from everywhere at their `places`, `long` each: balls, or if
    they stand on a `foot`, barrels and upright tanks."""
    row = {"p": k["apart"] / 2} if "apart" in k else {}
    return [parts.vessel(k["paint"], s, k["long"], k["wide"], k["low"],
                         k["high"], "can" if k.get("foot") else "ball", **row)
            for s in places(k, k["long"])]


def cars(k):
    """On a deck `low`, at each of `at`, `long`, their paints by turns: a body
    on wheels, and a cabin of glass that slopes before and behind its roof."""
    low, half, wide = k["low"], k["long"] / 2, 0.7 * k["wide"]
    out = []
    for i, s in enumerate(k["at"]):
        paint, cabin = k["paint"][i % len(k["paint"])], {
            "from": s - 0.8 * half, "to": s + 0.5 * half, "wide": wide - 1}
        nose, tail = 0.35 * half, 0.25 * half
        out += [
            *(box("tyre", s + way * 0.6 * half - 1.2,
                  s + way * 0.6 * half + 1.2, wide + 0.1, low, low + 2)
              for way in (-1, 1)),
            *shell({"from": s - half, "to": s + half, "wide": wide,
                    "low": low + 0.8, "high": low + 2.8, "paint": paint}),
            *shell(cabin | {"low": low + 2.8, "high": low + 4.6,
                            "nose": [nose, 1, 0], "tail": [tail, 1, 0],
                            "paint": k.get("glass", "glass_dark")}),
            box(paint, cabin["from"] + tail, cabin["to"] - nose, wide - 1,
                low + 4.6, low + 4.6 + LAYER)]
    return out


def ways(k):
    """Half of how far `apart` the two are at the back and at the front."""
    ends = np.broadcast_to(k["apart"], 2) / 2
    return [*map(float, ends if k["from"] < k["to"] else ends[::-1])]


def boards(k):
    """Two that stand along the vehicle, `apart`, `thick` each."""
    return [box(k["paint"], k["from"], k["to"], k.get("thick", 1), k["low"],
                k["high"], p=k["apart"] / 2)]


def beam(k):
    """Slanting on both sides, its foot at `from`, its head at `to`, and
    `apart`, or a fork: so far at its foot, so far at its head."""
    thick = k.get("thick", 1)
    return [hull(k["paint"], *sorted(
        [(k["from"], thick, k["low"], k["low"] + thick),
         (k["to"], thick, k["high"] - thick, k["high"])]), p=ways(k))]


def posts(k):
    """Upright at their `places`, on both sides or in the middle: a stake, a
    mast, a funnel."""
    half = k.get("thick", 1) / 2
    return [box(k["paint"], s - half, s + half, 2 * half, k["low"],
                k["high"], r=k.get("round", 0),
                **({"p": k["apart"] / 2} if "apart" in k else {}))
            for s in places(k, 2 * half)]


def logs(k):
    """`rows` of them, one on another, `across` in each, dark between."""
    paint, end = k.get("paint", "log"), k.get("cut", k.get("paint", "log_end"))
    room = k["wide"] / k["across"]
    thick, half = 0.84 * room, room / 2
    return [box(f"{paint} gap", k["from"] + 0.5, k["to"] - 0.5,
                k["wide"] - half, k["low"],
                k["low"] + room * (k["rows"] - 0.12)),
            *(box(of, k["from"] + more, k["to"] - more, wide, z - wide / 2,
                  z + wide / 2, r=0.7, p=abs(p), only=1 if p >= 0 else -1)
            for z in spread(k["low"] + half,
                            k["low"] + room * k["rows"] - half, k["rows"])
            for p in spread(half - k["wide"] / 2, k["wide"] / 2 - half,
                            k["across"])
            for of, more, wide in ((paint, 0, thick),
                                   (end, -0.1, thick - 0.8)))]


def coils(k):
    """Lying across the vehicle at each of `at`, `thick` high, or a pair of
    them `apart`."""
    half, row = k["thick"] / 2, {"p": k["apart"] / 2} if "apart" in k else {}
    return [box(paint, s - half + less, s + half - less, k["wide"] + less / 9,
                k["low"] + less, k["low"] + 2 * half - less, wheel=True,
                corner=4, **row)
            for s in k["at"] for paint, less in (
                (k["paint"], 0), (k.get("core", k["paint"]), half / 2))]


def stack(k):
    """Of boards, `thick` high each, in two paints by turns."""
    thick = k.get("thick", 1)
    many = round((k["high"] - k["low"]) / thick)
    paints = k.get("paint", "plank"), k.get("other", "plank_edge")
    return [box(paints[i % 2], k["from"], k["to"],
                k["wide"], k["low"] + i * thick, k["low"] + (i + 1) * thick)
            for i in range(many)]


def milk_churns(k):
    """Churns on a floor at `low` behind boards up to `high`."""
    return churns(k["from"], k["to"], k["wide"], k["low"], k["high"],
                  ("churn", "lid"))


def animals(k):
    """Two draught animals abreast, `apart`, their chest at `to`: the back
    `high`, the top of the head at `poll`; the higher it is, the steeper the
    neck, which is always as long.  Head, belly and thighs are darker."""
    s0, s1, wide, back, poll = (
        k[n] for n in ("from", "to", "wide", "high", "poll"))
    coat, mane, half = k["paint"], k["mane"], k["apart"] / 2
    long, belly = s1 - s0, 0.62 * back
    girth, rise = back - belly, poll - back
    brow = s1 + math.sqrt((0.4 * long) ** 2 - rise ** 2)
    hip, neck, chin = s0 + 0.35 * long, s1 - 0.18 * long, poll - 0.8 * girth
    middle = [
        hull(coat, (s0, 0.7 * wide, belly, back), (s1, wide, belly, back),
             r=1, corner=4),
        box(f"{coat} gap", s0 + 0.5, s1 - 0.5, 0.95 * wide, belly - 0.1,
            belly + 0.35 * girth),
        *(box("black", s, s + 1, wide + 0.4, belly - 0.1, back + 0.2, r=1,
              corner=4) for s in (hip, neck)),
        box("black", hip, neck, wide + 0.4, belly + 0.35 * girth,
            belly + 0.55 * girth),
        hull(coat, (neck, 0.8 * wide, belly + 0.2 * girth, back),
             (brow, 0.6 * wide, chin, poll), r=0.7),
        hull(mane, (neck, 0.3 * wide, back - 1, back + 0.6),
             (brow, 0.3 * wide, poll - 1, poll + 0.6)),
        hull(f"{coat} gap", (brow - 0.5, 0.6 * wide, chin, poll),
             (brow + 0.17 * long, 0.45 * wide, chin - 0.8 * girth,
              poll - 0.6 * girth), r=0.7),
        box(mane, s0 - 0.06 * long, s0 + 0.02 * long, 0.3 * wide,
            0.35 * back, 0.9 * back)]
    paired = [
        hull(paint, (s - 0.04 * long, 0.3 * wide, low, high),
             (s + 0.04 * long, 0.3 * wide, low, high), p=way * 0.3 * wide)
        for at, way in product((s0 + 0.09 * long, s1 - 0.13 * long), (-1, 1))
        for paint, step, low, high in (
            (f"{coat} gap", 0, 0.25 * back, belly + 1),
            (k.get("shank", coat), 1, 1, 0.3 * back), ("black", 1, 0, 1))
        for s in [at + step * 0.06 * long * way]]
    if "horns" in k:
        paired += [box(k["horns"], brow, brow + 0.18 * long, 0.8, poll - 1,
                       poll, p=way * 0.45 * wide) for way in (-1, 1)]
    return [[*part, more | {"p": half + more.get("p", 0)}]
            for *part, more in middle + paired]


# --- What it runs on ---------------------------------------------------------

def flush(k):
    """How far from the middle a wheel is: its face in the plane of the
    side, so that it shows where the side ends and a skirt hides it."""
    return k["wide"] / 2 - 0.5 - LAYER


def proud(k):
    """The same of one that shows on the side, over all that is painted
    there."""
    return k["wide"] / 2 - 0.5 + 12 * LAYER


def wheels(k):
    """`high` each, at each of `at`, their hubs whole or cut into `spokes`.
    From the first to the last a `rod` of a steam engine, or the running
    board of an old car between the mudguards, of the paint `guard`."""
    high, p = k.get("high", 4), proud(k)
    cut = {"spokes": True, "corner": 3} if k.get("spokes") else {}
    found = [part for s in k["at"] for part in axles(
        s, high, p, paints=(k.get("tyre", "tyre"), k.get("hub", "hub")),
        tread=k.get("tread", 1), **cut)]
    if "rod" in k:
        found.append(box(k["rod"], min(k["at"]), max(k["at"]), 1,
                         0.35 * high, 0.35 * high + 0.8, p=p + 0.1 + LAYER))
    if "guard" in k:
        found += [box(k["guard"], min(k["at"]), max(k["at"]), 1.6,
                      0.4 * high, 0.4 * high + 0.8, p=p - 0.4),
                  *(hull(k["guard"], (s + a, 1.8, low, low + 1),
                         (s + b, 1.8, z, z + 1), p=p - 0.4)
                    for s in k["at"] for a, low, b, z in (
                        (-0.6 * high, 0.6 * high, -0.2 * high, high - 0.4),
                        (-0.2 * high, high - 0.4, 0.2 * high, high - 0.4),
                        (0.2 * high, high - 0.4, 0.7 * high, 0.4 * high)))]
    return found


def bogies(k):
    """A frame `long` about each of `at`, a wheel with a box on its axle at
    either end of it.  Between the outer ones hang the tanks and boxes under
    the floor, in their shade, unless it is `open` there."""
    half, high, paint = k["long"] / 2, k.get("high", 3), k.get("paint", "black")
    places, wide = k["at"], 2 * flush(k)
    return [*(() if k.get("open") else [box(
        f"{paint} gap", min(places), max(places), wide, 1, high)]),
            *(part for s in places for part in (
                box(paint, s - half, s + half, wide + 0.9, 0.5, high),
                *(axle for way in (-1, 1) for axle in axles(
                    s + way * (half - 1.5), 3, flush(k),
                    paints=("tyre", k.get("hub", "tyre"))))))]


def hangers(k):
    """What a car hangs by from its rail: at each of `at` a rod from its roof,
    `low`, to a bogie of two wheels, red with a brass tread."""
    rail = RAIL - k.get("lift", 0)
    return [part for s in k["at"] for part in (
        box("hanger", s - 1, s + 1, 1, k["low"], rail),
        box("hanger", s - 6, s + 6, 1.2, rail - 1.1, rail),
        *(box(paint, c - half, c + half, 1.4, rail - 0.5 - high,
              rail - 0.5 + high)
          for c in (s - 5, s + 5) for paint, half, high in (
              ("tread", 1, 2), ("runner", 2, 1))))]


KINDS = {"shell": shell, "tank": partial(shell, of=Tank), "bed": bed,
         "posts": posts, "beam": beam, "boards": boards, "logs": logs,
         "coils": coils, "stack": stack, "churns": milk_churns,
         "globes": globes, "cars": cars, "animals": animals,
         "wheels": wheels, "bogies": bogies, "hangers": hangers}


# --- The vehicle -------------------------------------------------------------

def written() -> dict[str, dict]:
    return named.written(SPECS)


def described(name) -> dict:
    """The whole description of a vehicle, what it is `like` included."""
    return named.described(name, written(), own_only=("turned",))


def present(spec, goods):
    """The parts it has when it carries these goods, or nothing."""
    hidden = "load" if goods is None else "empty"
    return [(name, k) for name, k in spec.items() if isinstance(k, dict)
            and name.split("_")[0] not in ("paints", hidden)
            and k.get("of", goods) == goods]


def kind_of(name, k, kinds) -> str:
    """The first word of a part's name if that is a kind, after "load" or
    "empty" the next, else a shell, unless it says its `kind`."""
    first, *rest = name.split("_")
    if first in ("load", "empty") and rest:
        first = rest[0]
    return k.get("kind", first if first in kinds else "shell")


def parts_of(spec, goods) -> list:
    turn = spec.get("turned", False)
    out, whole = [], {"goods": goods} | {
        k: spec[k] for k in ("from", "to", "wide", "lift") if k in spec}
    for name, k in present(spec, goods):
        out += KINDS[kind_of(name, k, KINDS)](
            whole | painted(name, behind(k) if turn else k, spec))
    far, up = spec.get("shift", 0), spec.get("lift", 0)
    out = [[paint, *([s + far, wide, low + up, high + up]
                     for s, wide, low, high in ends), more]
           for paint, *ends, more in out]
    return turned(out) if turn else out


def painted(name, k, spec):
    """The part `k` in the paint of its `name` if it says no other, and so
    what is on it: a "stripe_gold" is gold, a "cab" as the paint "cab"."""
    paint = {"paint": word for word in name.split("_")
             if word in spec["paints"] or word in PAINTS}
    return paint | {n: painted(n, own, spec) if isinstance(own, dict)
                    else own for n, own in k.items()}


def behind(k):
    """The shell `k` with the lamps of its front at its back."""
    ways = {"front": "back", "back": "front"}
    return {name: {ways.get(n, n): v for n, v in own.items()}
            if name.startswith("lamps") else own
            for name, own in k.items()}


def turned(found):
    """The same car the other way round, in the same place."""
    ends = [s for _, (a, *_), (b, *_), *_ in found for s in (a, b)]
    ends = min(ends) + max(ends)
    return [[paint, [ends - b, *front], [ends - a, *back],
             more | {"light": -more["light"]} if "light" in more else more]
            for paint, (a, *back), (b, *front), more in found]


def colour(paint):
    if not isinstance(paint, str):
        return dull(paint)
    if paint in PAINTS:
        return PAINTS[paint]
    ramp, step = paint.split()
    return PLAYER[ramp == "gold"][int(step)]


def worn(paint, wear):
    if not wear or paint in LAMPS:
        return paint
    return tuple(lit(paint, 1 + way * wear) for way in (-1, 0, 0, 1))


def sunlight(paint, own, normal, sun):
    """That of `parts.py`, but a belly is dark, and a vault is bright
    on the side of the sun and dark on the other: pak128 shades it so, from
    1.2 to 0.8 over a coach."""
    x, y, z = normal
    towards = -(x * sun[0] + y * sun[1]) / math.hypot(*sun[:2])
    paint = lit(paint, 1 + (UNDER * z if z < 0 else VAULT * towards * z ** 4))
    return parts.sunlight(paint, own, normal, sun)


def model(name, goods=None):
    """The model of a vehicle, empty or with these `goods`."""
    spec = described(name)
    return painted_parts(spec, parts_of(spec, goods))


def painted_parts(spec, found, shown=sunlight) -> parts.Body:
    own = PAINTS | {n: colour(p) for n, p in spec["paints"].items()}
    own |= {f"{n} {way}": lit(paint, share) for n, paint in own.items()
            for way, share in SHADES.items()}
    own |= {f"{n} lamp": LIGHTS.get(n, paint) for n, paint in own.items()}
    wear = spec.get("wear", 0)
    paints = {n: worn(p, spec.get("soot", wear) if n == "roof" else wear)
              for n, p in own.items()}
    paints |= {f"load {of}": shades if "heap" not in own else tuple(
        lit(own["heap"], 1 + 0.1 * way) for way in range(-3, 3))
        for of, shades in LOADS.items()}
    m = parts.Body()
    m.shown = shown
    # letters and what has a shade for every way it faces are not grained
    parts.put(m, [[(paints if {"word", "vessel", "light"}.isdisjoint(part[-1])
                    else own)[paint], *part] for paint, *part in found])
    return m
