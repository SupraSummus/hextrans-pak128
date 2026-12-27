"""Aircraft, in the words of `named.py` and those of an aircraft builder.

    ["SAC-Airbus_A320-200_128_set"]
    like = "passengers"
    long = 98
    body = {thick = 11}
    wing = {at = 70, up = -2.2, span = 97, rise = 2.5, chord = [21, 11, 4]}
    engines = {on = "wing", apart = [32], at = 7, up = -4, long = 11, ...}

The places of its parts are counted from its tail and their heights from the
middle of its `body`, but for what is `on` a wing or a fin from the leading
edge there.  A wing, a tailplane, a fin and a winglet are one kind of thing: it
goes `span` across and `rise` up from its root, and its tip lies back by the
`sweep`.  What is painted on the body or on a wing has its place in shares of
it, so that one livery fits them all.  An aircraft on the runway stands on
its wheels, which pak128 draws of a few only.
"""
from __future__ import annotations

import math
from functools import partial
from itertools import pairwise

import numpy as np

from tools.threed.sprite_kit import LETTERS
from tools.threed.special_colours import LAMP_GREEN, LAMP_RED

from . import named
from .named import LAYER
from .parts import PIXEL, box, hull, sunlight, text

FOOT = 3                # the belly over the runway
ROUND = PIXEL[0] / PIXEL[2]     # what is as high as it is wide, in pixels
KNEE = 0.4              # of the span: there a wing of three chords bends
WING = 1.8              # thick at its root, half of it at its tip
# of its span: so far a wing is in the shade of the body it is beside
SHADED = (" gap", .16), (" fold", .26), ("", 1)
COAT = 0.1              # more, what is painted on it
# How bright a body is up to that height, 1 its back: pak128 lights it from
# above, whichever way it flies.
ROUNDED = {"keel": (-.3, .7), "flank": (.4, .82), "side": (.75, .98),
           "shoulder": (.95, 1.06), "crown": (1, 1.18)}
CURVE = (0, .06, .15, .3, .5, .75, 1)   # where a nose and a tail are cut


# --- The body ----------------------------------------------------------------

class Fuselage(named.Tank):
    """`thick`, and `tall` times as high as it is wide.  Its `nose` and its
    `tail` are so long, and go so far down or up, 1 if its belly or its back
    goes on straight."""

    def __init__(self, k):
        thick, long = k["thick"], k["long"]
        s0, s1 = k.get("from", 0), k.get("to", long)
        self.tail, self.lift = k.get("tail", (2.9 * thick, 0.6))
        self.nose, self.droop = k.get("nose", (1.2 * thick, 0.3))
        ends = {name: [[length * t, *[max(share(t), 0.12)] * 2]
                       for t in reversed(CURVE)]
                for name, length, share in (
                    ("tail", self.tail, lambda t: 1 - (1 - t) ** 1.6),
                    ("nose", self.nose,
                     lambda t: math.sqrt(1 - (1 - t) ** 2)))}
        high = thick * ROUND * k.get("tall", 1)
        super().__init__(k | ends | {
            "from": s0 - long / 2, "to": s1 - long / 2, "wide": thick,
            "low": 0, "high": high})
        self.middle = k["middle"] + k.get("up", 0)

    def axis(self, s):
        whole = float(np.interp(s, self.stops, self.shares[1]))
        way = self.lift if s < (self.s0 + self.s1) / 2 else -self.droop
        return self.middle + way * (1 - whole) * self.half

    def side(self, paint, s0, s1, low, high, out):
        return self.coat(paint, s0, s1, *(
            2 * float(np.mean(z)) - 1 for z in (low, high)), out)

    def coat(self, paint, s0, s1, low, high, out):
        found, foot = [], -1
        for shade, (head, _) in ROUNDED.items():
            a, b = max(low, foot), min(high, head)
            if a < b:
                found += super().coat(f"{paint} {shade}", s0, s1, a, b, out)
            foot = head
        return found

    def along(self, share):
        return self.s0 + share * (self.s1 - self.s0)


def body(spec, k, cockpit=False):
    """A fuselage with what is on it; windows are `every` so far, and of
    a `cockpit` there are some round its nose."""
    own = Fuselage(k)
    out, layer = own.side(k["paint"], own.s0, own.s1, 0, 1, 0), LAYER
    if cockpit:
        out += own.side("glass", own.s1 - 0.5 * own.nose,
                        own.s1 - 0.25 * own.nose, .74, .92, 9 * LAYER)
    for name, on in k.items():
        kind = name.split("_")[0]
        if kind not in ("stripe", "windows", "doors", "word"):
            continue
        on = {"wide": 1} | on | {
            n: [*map(own.along, on[n])] if n == "at" and kind != "word"
            else own.along(on[n]) for n in ("from", "to", "at") if n in on}
        if kind == "word":
            z = own.middle + (2 * on["low"] - 1) * own.half
            out.append(text(on["paint"], on["text"], on["at"], z,
                            k["thick"] / 2 + layer))
        elif kind == "stripe":
            out += named.stripe(own, {"low": 0, "high": 1} | on, layer)
        else:
            if "from" in on:
                on["n"] = round((on["to"] - on["from"]) / on.get("every", 2))
            out += named.panes(own, on, layer)
        layer += LAYER
    return out


# --- What bears it -----------------------------------------------------------

class Wing:
    """From its root to its tip by a `chord` and a `sweep` each, a number or
    two or three of them, the second at the `knee`.  One `on` another stands
    at its tips.  There is one on either side, unless it is in the middle and
    only goes up."""

    def __init__(self, spec, k):
        self.p = spec[k["on"]].get("span", 0) / 2 if "on" in k else 0
        self.s, self.z = anchor(spec, k, self.p)
        self.out = k["span"] / 2 if "span" in k else 0
        self.rise = k.get("rise", 0)
        self.chords, self.sweeps = (
            v if isinstance(v, list) else [v] if n == "chord" else [0, v]
            for n in ("chord", "sweep") for v in [k.get(n, 0)])
        self.knee = k.get("knee", KNEE)

    def at(self, share, fore=0.0, aft=1.0):
        """Its leading edge, chord, place and height there, or those of a
        strip of it."""
        s, chord = (float(np.interp(share, {
            1: (0,), 2: (0, 1), 3: (0, self.knee, 1)}[len(v)], v))
            for v in (self.sweeps, self.chords))
        return [self.s - s - fore * chord, (aft - fore) * chord,
                self.p + share * self.out, self.z + share * self.rise]

    def reach(self, p):
        """The share of its span that is `p` from the middle; its tip if it
        goes only up."""
        return p / self.out if self.out else 1.0

    def coat(self, paint, a, b, fore=0.0, aft=1.0, more=0.0):
        """A plate of it from `a` to `b`, and with it that of the other
        side."""
        cuts = [a, *(c for c in (self.knee,) if a < c < b), b]
        return [hull(paint, *([s, chord, way * p, z] for s, chord, p, z in (
            self.at(c, fore, aft) for c in ends)),
            plate=[WING * (1 - c / 2) + more for c in ends])
            for ends in pairwise(cuts)
            for way in ((1, -1) if self.p or self.out else (1,))]


def anchor(spec, k, p):
    """From where what the part `k` says is counted, `p` from the middle:
    its place and its height."""
    s, up = k.get("at", 0), k.get("up", 0)
    if on := k.get("on"):
        lead, _, _, z = (wing := Wing(spec, spec[on])).at(wing.reach(p))
        return lead + s, z + up
    return s - spec["long"] / 2, middle(spec) + up


def middle(spec):
    k = spec["body"]
    return FOOT + k["thick"] * ROUND * k.get("tall", 1) / 2


def wing(spec, k, lamps=False):
    """Its stripes go across it `from` some share of its span `to` another,
    and from a share of its chord, `fore`, to another, `aft`; its `word` has
    one `text` for either side, read from behind."""
    own = Wing(spec, k)
    paint = k.get("paint", "wing")
    beside = own.out and "on" not in k \
        and k.get("up", 0) < 0.75 * (middle(spec) - FOOT)
    out, layer, near = [], 0, 0
    for shade, far in SHADED if beside else SHADED[-1:]:
        out += own.coat(paint + shade, near, far)
        near = far
    for name, on in k.items():
        kind = name.split("_")[0]
        layer += COAT
        if kind == "stripe":
            out += own.coat(on["paint"], on.get("from", 0), on.get("to", 1),
                            on.get("fore", 0), on.get("aft", 1), layer)
        elif kind == "word":
            out += letters(own, on, layer)
    if lamps:
        s, _, p, z = own.at(1)
        out += [box(lamp, s - 1.5, s, 1, z - .5, z + .5, p=p, only=way)
                for lamp, way in (("port", 1), ("starboard", -1))]
    return out


def letters(own, k, more):
    """A word on the left wing and one on the right, `from` one share of the
    span `to` another, their feet towards its trailing edge."""
    out = []
    for word, way in zip(k["text"], (0, 1)):
        rows = [" ".join(LETTERS[c][row] for c in word) for row in range(5)]
        step = (k["to"] - k["from"]) / len(rows[0])
        for row, dots in enumerate(rows):
            fore, aft = (.2 + .6 * (row + d) / 5 for d in (0, 1))
            for i, dot in enumerate(dots[::1 - 2 * way]):
                if dot == "#":
                    a = k["to"] - step * (i + 1)
                    out += own.coat(k["paint"], a, a + step, fore, aft,
                                    more)[way::2]
    return out


# --- What drives it ----------------------------------------------------------

def pods(spec, k, runs=True):
    """`long` and `thick`, their front `at` that place, in pairs `apart` or
    in the middle, 0, each on a strut to what bears it.  An engine has a
    dark intake and a hot end, or a `propeller` as large as that."""
    out, long, thick = [], k["long"], k["thick"]
    for apart in k["apart"]:
        p = apart / 2
        s, z = anchor(spec, k, p)
        side = {"p": p} if p else {}

        def ring(paint, *ends):
            ends = [(s - back * long, share * thick, z - share * half,
                     z + share * half) for back, share in ends]
            out.append(hull(paint, *ends, r=1, corner=3, **side))
        half = thick * ROUND / 2
        paint = k["paint"]
        ring(paint, (.8, .75), (.45, 1))
        ring(paint, (.45, 1), (0.05, 1))
        if runs:
            ring("exhaust", (1.1, .4), (.8, .55))
            ring("rim", (.05, 1), (0, .92))
            ring("exhaust", (0, .84), (-.01, .84))
        else:
            ring(paint, (1.2, .3), (.8, .75))
            ring(paint, (.05, 1), (-.15, .3))
        if "propeller" in k:
            wide = k["propeller"]
            out += [box("propeller", s + .8, s + 1.1, wide,
                        z - wide * ROUND / 2, z + wide * ROUND / 2, r=1,
                        corner=4, **side),
                    box("exhaust", s, s + 1.8, 1.4, z - .7, z + .7, **side)]
        foot = s - .25 * long, .5 * long
        root = (0, middle(spec)) if "on" not in k else (p, z - k.get("up", 0))
        if math.hypot(p - root[0], z - root[1]) > half:
            out += [hull(f"{paint} fold", [*foot, way * p, z],
                         [*foot, way * root[0], root[1]], plate=1)
                    for way in ((1, -1) if p else (1,))]
    return out


def struts(spec, k):
    """Between two wings, one over the other, at each of `apart`, and wires
    across from each to the next."""
    foot, head = (Wing(spec, spec[k[end]]) for end in ("foot", "head"))

    def bar(thick, *ends, back):
        return [hull(k["paint"], *([s - back * chord, thick, way * p, z]
                                   for s, chord, p, z in ends), plate=thick)
                for way in (1, -1)]
    pairs = [[w.at(w.reach(apart / 2)) for w in (foot, head)]
             for apart in k["apart"]]
    return [part for back in (.1, .8) for part in (
        *(one for ends in pairs for one in bar(1, *ends, back=back)),
        *(one for (a, b), (c, d) in pairwise(pairs)
          for ends in ((a, d), (b, c)) for one in bar(.5, *ends, back=back)))]


def wheels(spec, k):
    """`high`, at each of `at`, as far `apart`."""
    return named.wheels(k | {"at": [s - spec["long"] / 2 for s in k["at"]],
                             "wide": k["apart"] + 1})


KINDS = {"body": partial(body, cockpit=True), "hump": body,
         "wing": partial(wing, lamps=True), "tailplane": wing, "fin": wing,
         "winglets": wing, "engines": pods,
         "floats": partial(pods, runs=False),
         "tanks": partial(pods, runs=False), "struts": struts,
         "wheels": wheels}
PAINTS = {"exhaust": (52, 54, 58), "rim": (206, 206, 206),
          "glass": (77, 77, 77), "windows": (108, 108, 108),
          "port": LAMP_RED, "starboard": LAMP_GREEN}


def model(name, goods=None):
    spec = named.described(name)
    spec["paints"] = PAINTS | spec["paints"]
    whole = {"long": spec["long"], "middle": middle(spec)}
    return named.painted_parts(spec, [
        part for name, k in spec.items()
        if name != "paints" and isinstance(k, dict)
        for part in KINDS[k.get("kind", name.split("_")[0])](
            spec, whole | {"paint": "body"} | named.painted(name, k, spec))],
        {shade: share for shade, (_, share) in ROUNDED.items()},
        sunlight)
