"""Grows trees from what one would say of them, `trees.toml`.

    [tree082]
    heights = [25, 58, 78, 98, 98]      # of its ages, in pixels
    bark = "birch_bark"
    stem = {thick = 0.07, to = 0.4, many = 2, marks = 0.1}
    crown.left = [-0.08, 0.8, 0.3, 0.36]
    crown.right = [0.1, 0.77, 0.32, 0.38]
    crown.low = [0.0, 0.54, 0.56, 0.58]
    boughs = {many = 9, from = 0.24, rise = 1.0}
    leaves = {tufts = 150, wide = 0.05}
    seasons = ["birch", "gold", "bare", "young_birch", "bare snow"]
    old = {seasons = "gold"}

All lengths are shares of the height.

`stem`    how `thick` it is, how far up it goes `to`, how `many` there are
          side by side, how far it `leans` to the right, and how much of
          its bark is dark `marks`
`crown`   its lobes by name: the middle of each, right of the stem and up,
          how wide and how high it is.  A `cone` is as wide as that at its
          foot, the lowest bough, and goes to the top
`boughs`  so `many` leave the stem, none below `from`, and climb by `rise`
          for every step outwards; in as many `whorls`, if it says so.
          Each runs to the farthest of its tufts, and branches leave it
          forwards for the others.  They run straight, or bend upwards on
          the way: they hang by `sag` of their length below the straight
`leaves`  in so many `tufts`, each so `wide`, strewn over the crown.  They
          `lay` themselves "along" the bough as needles do, or "hang", or
          lie anyhow; more or less speckled, by `grain`
`fronds`  of a palm, instead of a crown and boughs: the way each leaves the
          stem, in degrees from the right, how long it is, how far its end
          hangs
`seasons` in the order of the images, or one word for all: the name of a
          `paint`, dark, middle and light, or "bare", and "snow" on it
`green`   the lobes that are in leaf when the tree is bare, and the paint of
          each
`fallen`  how far up the stem is broken, and the tree lies beside it

An age, named as in `AGES`, says in what it differs from the tree, and so
does `bare`, a tree without its leaves.
What varies is drawn from a hash of the name, so that a tree in leaf, bare
and old is one tree.

pak128 has one picture of a tree, so a point of it is where the eye sees
it, in pixels: right of the foot, nearer than it, and up.  The trees by
buildings (`tools/threed/trees.py`) are shells with a leaf shader, seen
from every side, and share nothing with these.
"""
from __future__ import annotations

import math
import tomllib
from bisect import bisect
from functools import lru_cache
from pathlib import Path

import numpy as np

from tools.threed.hex_synth import HEX_ELEV
from tools.threed.named import described, merged, whole
from tools.threed.render import (
    ELEV, HEX_SUN_DIR, PIXELS_PER_UNIT, SpriteCamera)
from tools.threed.sprite_kit import Body

AGES = "seedling", "young", "grown", "tall", "old"
SUN = (-0.45, 0.35, 0.82)       # from where light falls: right, near, up
TWIG = 0.2      # how thick, in pixels
PART = math.tan(math.radians(30))    # how wide a branch leaves
GOLDEN = math.pi * (3 - math.sqrt(5))
DEEP = 0.5                      # of a crown, to its width
SEEN = 1.4                      # pixels between two leaves one tells apart
SNOW = (120, 126, 136), (164, 170, 180), (214, 220, 226)
# Length and width of a leaf in pixels, how high a tuft is to its width,
# how many leaves are in it and on how much of a bough they sit.
LEAVES = {"anyhow": (1.7, 1.3, 0.8, 1.0, 0.5),
          "along": (2.2, 1.2, 0.7, 1.4, 0.95),
          "hang": (3.0, 1.1, 2.0, 1.0, 0.6)}

UP = PIXELS_PER_UNIT * math.cos(ELEV)       # px a unit of height
SINK = math.sin(ELEV)           # of what is nearer to the eye, in the picture
SHADE = 78          # alpha of a shadow on the ground

# The frame of a model seen by the eye, `draw("se")`: right, towards it
# on the ground, up the picture and out of it.
RIGHT = (math.cos(math.pi / 6), 0.5, 0.0)
TOWARDS = (0.5, -math.cos(math.pi / 6), 0.0)
UPWARDS = tuple(-math.sin(ELEV) * t + math.cos(ELEV) * z
                for t, z in zip(TOWARDS, (0, 0, 1)))
OUTWARDS = tuple(math.cos(ELEV) * t + math.sin(ELEV) * z
                 for t, z in zip(TOWARDS, (0, 0, 1)))
RISE = math.tan(ELEV)


class Chance:
    """Numbers in [0, 1) that are the same on any machine."""

    def __init__(self, name: str):
        self.state = 5381
        for c in name:
            self.state = (self.state * 33 + ord(c)) % 2 ** 31

    def __call__(self, lo=0.0, hi=1.0) -> float:
        self.state = (self.state * 1103515245 + 12345) % 2 ** 31
        return lo + (hi - lo) * ((self.state >> 8) % 65536) / 65536


def at(x: float, v: float, d: float = 0.0) -> tuple[float, float, float]:
    """The point seen at `x`, `v`, `d` nearer to the eye than the stem."""
    return (x * RIGHT[0] + d * TOWARDS[0], x * RIGHT[1] + d * TOWARDS[1],
            v + d * RISE)


def moved(p, *steps) -> tuple[float, float, float]:
    """`p` and each `(length, direction)` of `steps`."""
    return tuple(p[i] + sum(n * way[i] for n, way in steps)
                 for i in range(3))


def scaled(v, n: float):
    return tuple(n * c for c in v)


def plus(a, b, n=1.0):
    return tuple(p + n * q for p, q in zip(a, b))


def between(a, b, t):
    return tuple(p + t * (q - p) for p, q in zip(a, b))


def mean(points):
    return tuple(sum(c) / len(points) for c in zip(*points))


def share(n):
    return min(max(n, 0.0), 1.0)


class Lobe:
    def __init__(self, x, z, wide, tall, cone=False):
        self.x, self.z, self.cone = x, z, cone
        self.half, self.up = wide / 2, tall / 2
        if not cone:        # one looks down on it, and sees it higher
            self.up = math.sqrt(max(self.up ** 2 - (
                SINK * DEEP * self.half) ** 2, (0.4 * self.up) ** 2))

    def reach(self, t):
        """How far it goes to the side at `t`, -1 its foot and 1 its top;
        the lowest boughs of a cone are a little shorter."""
        return self.half * (((1 - t) / 2) ** 0.65 * min(1.55 + 0.75 * t, 1.1)
                            if self.cone
                            else math.sqrt(max(1 - t * t, 0.01)))

    def within(self, p):
        """Where `p` is in it: right, near and up, 1 at its rim.  A cone is
        alike from its foot to its top."""
        t = (p[2] - self.z) / self.up
        r = max(self.reach(min(max(t, -1), 1)), 1.0)
        return ((p[0] - self.x) / r, p[1] / r / DEEP, 0 if self.cone else t)

    def spots(self, n, edge, whorls, rise, chance):
        """`n` places for tufts `edge` within it, evenly round it: near its
        rim, some of them standing out, or in tiers of boughs that climb by
        `rise`, closer to each other towards the top."""
        for i in range(n):
            even = (i + chance()) / n
            t = 1 - 2 * math.sqrt(even) if self.cone else 2 * even - 1
            if whorls:
                low = 1 - ((1 - t) / 2) ** (1 / 1.5)
                low = (math.floor(low * whorls) + 0.5) / whorls
                t = 1 - 2 * (1 - low) ** 1.5
                out = math.sqrt(chance(0.1, 1.2))
            else:
                out = chance(0.65, 0.95) + 0.2 * (chance() < 0.2)
            rim, turn = max(self.reach(t) - edge, 0.5), i * GOLDEN
            yield (self.x + out * rim * math.cos(turn),
                   DEEP * out * rim * math.sin(turn),
                   self.z + (self.up - edge) * t * (
                       1 if whorls else min(out + 0.1, 1.1))
                   - (rise * rim * (1 - out) if whorls else 0))


class Part:
    """A piece of a bough, from its `foot` on another, the `stem`, to a
    tuft."""

    def __init__(self, foot, tip, lobe, stem, sag):
        self.foot, self.tip, self.lobe, self.stem = foot, tip, lobe, stem
        self.sag = 4 * sag * math.dist(foot, tip)
        # how far from the stem of the tree it begins
        self.way = stem.way + math.dist(stem.foot, foot) if stem else 0.0
        self.carries = 0
        while self is not None:
            self.carries += 1
            self = self.stem

    def at(self, t):
        x, y, z = between(self.foot, self.tip, t)
        return x, y, z - self.sag * t * (1 - t)


class Tree:
    def __init__(self, name: str, spec: dict, high: float, full: float,
                 look: str):
        self.m, self.chance = Body(), Chance(name)
        self.m.shown = lambda paint, *_: paint
        self.k, self.high = spec, high
        # a young tree has fewer tufts, and larger ones for its height
        self.size = high / full
        paint = written()["paint"]
        self.bark = paint[spec["bark"]]
        self.snow = look.endswith("snow")
        self.paints = paint.get(look.removesuffix(" snow"))
        self.grain = spec["leaves"].get("grain", 0.25)
        self.leaves: list[tuple] = []   # how light, its paints, and a dab
        stem = spec["stem"]
        self.thick = max(stem["thick"] * high, 1.0)
        self.many = stem.get("many", 1)
        self.top = stem["to"] * high
        # the lowest bough
        self.base = spec.get("boughs", {}).get("from", 1) * high
        self.lean = stem.get("leans", 0) * high
        for i in range(self.many):
            self.trunk((i + 0.5) / self.many - 0.5)
        if "fronds" in spec:
            for way in spec["fronds"].values():
                self.frond(*way)
        else:
            self.crown()
        self.shine()

    def crown(self):
        k, high = self.k, self.high
        base = self.base
        lobes = [Lobe(0, (high + base) / 2, v * high, high - base, cone=True)
                 if name == "cone" else Lobe(*(high * n for n in v))
                 for name, v in k["crown"].items()]
        green, paint = k.get("green", {}), written()["paint"]
        for name, lobe in zip(k["crown"], lobes):
            lobe.paints = paint[green[name]] if name in green else self.paints
        many = k["leaves"]["tufts"] * self.size
        self.wide = k["leaves"]["wide"] * high / self.size ** 0.5
        size = [lobe.half * lobe.up for lobe in lobes]
        tufts = [
            (p, lobe) for lobe, s in zip(lobes, size) for p in lobe.spots(
                max(round(many * s / sum(size)), 3), 0.7 * self.wide,
                k["boughs"].get("whorls", 0), k["boughs"]["rise"],
                self.chance)
            # none in the dark within another lobe
            if all(math.hypot(*other.within(p)) > 0.6
                   for other in lobes if other is not lobe)]
        self.every = len(tufts)
        self.rim = max(self.off(p) for p, _ in tufts)
        for foot, own in self.shared(tufts, base):
            self.bough(foot, own)

    def off(self, p):
        """How far `p` is from the stem, as one sees it."""
        return math.hypot(p[0], max(p[2] - self.top, 0))

    def shared(self, tufts, base):
        """The boughs that leave the stem: the foot of each, and its tufts,
        those that lie the same way from it."""
        k = self.k["boughs"]
        ways = []
        for p, _ in tufts:
            r = math.hypot(p[0], p[1] / DEEP)
            z = min(max(p[2] - k["rise"] * r, base), self.top)
            way = p[0], 0.5 * p[1], p[2] - z
            ways.append((*(n / math.hypot(*way) for n in way),
                         8 * z / self.high))
        heads = [0]
        near = [math.dist(w, ways[0]) for w in ways]
        while len(heads) < min(k["many"], len(ways)):
            heads.append(max(range(len(ways)), key=near.__getitem__))
            near = [min(n, math.dist(w, ways[heads[-1]]))
                    for n, w in zip(near, ways)]
        own = {h: [] for h in heads}
        for w, tuft in zip(ways, tufts):
            own[min(heads, key=lambda h: math.dist(w, ways[h]))].append(tuft)
        for h, group in own.items():
            z = ways[h][3] * self.high / 8
            x = mean([p for p, _ in group])[0]
            stem = round((share(x / self.rim + 0.5)) * (self.many - 1))
            yield self.on_stem(z, (stem + 0.5) / self.many - 0.5), group

    # --- Paint ---

    def dab(self, at, long, wide, turn, paint):
        """`long` by `wide` pixels at `at`, towards the eye."""
        a, b = (n / 2 / PIXELS_PER_UNIT for n in (long, wide))
        c, s = math.cos(turn), math.sin(turn)
        # plain sums, as there are ten thousand of them on a tree
        middle, u, v = zip(*[(
            (at[0] * r + at[1] * t) / PIXELS_PER_UNIT + at[2] / UP * z,
            a * (c * r + s * w), b * (c * w - s * r))
            for r, t, z, w in zip(RIGHT, TOWARDS, (0, 0, 1), UPWARDS)])
        self.m.face([[m + p * n + q * o for m, n, o in zip(middle, u, v)]
                     for p, q in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
                    paint, plus(middle, OUTWARDS, -1))

    def shine(self):
        """Its leaves take their paints by how light they are among those
        that one sees; few are of the lightest."""
        seen: dict[tuple, tuple] = {}
        for light, _, (p, *_) in self.leaves:
            cell = p[0] // SEEN, (p[2] - SINK * p[1]) // SEEN
            near = p[1] * math.cos(ELEV) + p[2] * SINK
            seen[cell] = max(seen.get(cell, (-1e9,)), (near, light))
        ranks = sorted(light for _, light in seen.values())
        for light, paints, dab in self.leaves:
            self.dab(*dab, self.of(paints, (
                bisect(ranks, light) / len(ranks)) ** 1.6, self.grain))

    def of(self, paints, light, grain=0.12):
        light = min(share(light + self.chance(-grain, grain)), 0.999)
        i, t = divmod(light * (len(paints) - 1), 1)
        return tuple(int(c + 0.5) for c in between(
            paints[int(i)], paints[int(i) + 1], t))

    def wood(self, a, b, thick, end, marks=0.0, snow=False, dim=0.0):
        """From `a` to `b`, lighter towards the sun, and in the shade of
        leaves by `dim` darker; of what is thinner than a pixel one sees
        some."""
        x, z = b[0] - a[0], b[2] - a[2] - SINK * (b[1] - a[1])
        size = math.hypot(x, z)
        if size < 0.3:
            return
        turn = math.atan2(z, x)
        steps = max(round(size / (2.5 if thick > 1 else 1.3)), 1)
        flip = 1 if math.cos(turn) > -0.3 else -1
        for i in range(steps):
            t = (i + 0.5) / steps
            w = max(thick + (end - thick) * t, 1.0)
            if self.chance() > thick + (end - thick) * t + 0.3:
                continue
            columns = max(round(w / 1.3), 1)
            for j in range(columns):
                side = (j + 0.5) / columns - 0.5
                at = plus(between(a, b, t), (-math.sin(turn) * side * w, 0,
                                             math.cos(turn) * side * w))
                lit = 0.6 + 0.8 * side * flip \
                    - dim \
                    + min(at[1] / (0.3 * self.high), 0)
                if self.chance() < marks:
                    lit = 0
                white = snow and side * flip >= 0 and self.chance() < 0.7
                self.dab(at, size / steps + 0.7, w / columns + 0.1, turn,
                         self.of(SNOW if white else self.bark, lit,
                                 0.12 if w > 2 else 0.3))

    # --- Stem and boughs ---

    def trunk(self, place):
        """One stem, at `place` of -1/2 to 1/2 among them all: it tapers
        steadily, from a foot that flares."""
        steps = max(round(self.top / 4), 2)

        def thick(t):
            return self.thick / self.many * (
                1 - 0.9 * t * self.top / self.high
                + 0.5 * math.exp(-t * self.top / self.thick))
        for i in range(steps):
            t = i / steps, (i + 1) / steps
            self.wood(*(self.on_stem(n * self.top, place) for n in t),
                      *map(thick, t), self.k["stem"].get("marks", 0),
                      dim=0.5 if self.paints and t[0] * self.top > self.base
                      else 0)

    def on_stem(self, z, place=0.0):
        """A quarter of a pixel off the grid, or it would lose two pixels of
        its width at once."""
        t = z / self.top
        return (0.25 + self.lean * t * t
                + place * self.thick * (1.5 + t), 0.0, z)

    def bough(self, foot, tufts):
        """From `foot` to the farthest of its `tufts`.  To each of
        the others, the far ones first, goes a branch from the wood that is
        nearest to it, and leaves that forwards, at the angle of `PART`."""
        parts: list[Part] = []
        for tip, lobe in sorted(tufts, key=lambda t: -math.dist(foot, t[0])):
            ways = []
            for part in parts:
                run = math.dist(part.foot, part.tip)
                s = sum((p - a) * (b - a) for p, a, b in zip(
                    tip, part.foot, part.tip)) / run
                off = math.sqrt(max(
                    math.dist(tip, part.foot) ** 2 - s * s, 0))
                s -= off / PART
                if part.stem is None:
                    s = max(s, 0)    # from the foot itself
                if s >= 0:
                    at = part.at(min(s / run, 1))
                    ways.append((math.dist(at, tip), len(ways), at, part))
            _, _, at, stem = min(ways, default=(0, 0, foot, None))
            parts.append(Part(at, tip, lobe, stem,
                              self.k["boughs"].get("sag", 0)))
        for part in parts:
            self.branch(part)

    def branch(self, part):
        # its wood is as much as that of all it carries
        thick = max(0.6 * self.thick / self.many * (
            part.carries * self.many / self.every) ** 0.5, TWIG)
        if not part.lobe.paints or part.carries > 2:
            ways = [i / 4 for i in range(5)] if part.sag else (0, 1)
            for t, u in zip(ways, ways[1:]):
                self.wood(part.at(t), part.at(u),
                          *(thick + (TWIG - thick) * n for n in (t, u)),
                          snow=self.snow)
        if part.lobe.paints:
            self.in_leaf(part)
        else:
            a, b = part.at(0.8), part.tip
            turn = math.atan2(b[2] - a[2], b[0] - a[0])
            for side in (-1, 1):
                way = turn + side * self.chance(0.2, 0.5)
                long = self.wide * self.chance(0.7, 1.4)
                self.wood(b, plus(b, (long * math.cos(way), 0,
                                      long * math.sin(way))), TWIG, TWIG,
                          snow=self.snow)

    # --- Leaves ---

    def in_leaf(self, part):
        """The tufts about a part of a bough."""
        k = self.k["leaves"]
        *leaf, tall, dense, along = LEAVES[k.get("lay", "anyhow")]
        size = math.dist(part.foot, part.tip)
        steps = max(round(size / max(0.5 * self.wide, 1.5)), 1)
        own = self.chance(-0.2, 0.2)
        for i in range(steps):
            t = (i + 1) / steps
            out = (part.way + t * size) / (part.way + size)
            if out >= 1 - along:
                a, at = part.at(i / steps), part.at(t)
                turn = math.atan2(at[2] - a[2] - SINK * (at[1] - a[1]),
                                  at[0] - a[0])
                r = self.wide * (0.6 + 0.4 * out)
                self.tuft(at, r, r * tall, dense, leaf, part.lobe, turn, own)
                if self.snow:   # a row of it on the upper side
                    self.dab(plus(at, (0, r + 1, 0.6 * r)),
                             size / steps + 1.0, max(0.6 * r, 1.4), turn,
                             self.of(SNOW, 0.75 * out, 0.3))

    def tuft(self, at, r, up, dense, leaf, lobe, turn, own):
        lay = self.k["leaves"].get("lay", "anyhow")
        for _ in range(int(dense * r * up) + 1):
            z, a = self.chance(-1, 1), self.chance(0, math.tau)
            f = math.sqrt(1 - z * z)
            off = f * math.cos(a), f * math.sin(a), z
            p = plus(at, (off[0] * r, off[1] * r, off[2] * up))
            q = lobe.within(p)
            # how far from the heart, the dark within and low by the stem
            heart = abs(q[0]) if lobe.cone else \
                self.off(p) / self.rim
            light = own + 0.6 * min(heart, 1.1) + 0.2 * p[2] / self.high \
                + 0.12 * sum(s * c for s, c in zip(SUN, q)) \
                + 0.3 * sum(s * c for s, c in zip(SUN, off))
            self.leaves.append((light, lobe.paints, (p, *leaf, {
                "anyhow": self.chance(-1.5, 1.5),
                "along": turn + self.chance(-0.3, 0.3),
                "hang": math.pi / 2 + self.chance(-0.2, 0.2)}[lay])))

    def frond(self, turn, long, hang):
        """A blade folded along its rib, light above it and dark below."""
        a, long = math.radians(turn), long * self.high
        blade = self.k["leaves"]["wide"] * self.high
        steps = max(round(long / 1.4), 4)
        top = self.on_stem(self.top)

        def at(t):
            return plus(top, (math.cos(a) * long * t, 0,
                              (math.sin(a) * t - hang * t * t) * long))
        for i in range(steps):
            t = (i + 0.5) / steps
            p, q = at(i / steps), at((i + 1) / steps)
            slope = math.atan2(q[2] - p[2], q[0] - p[0])
            size = math.dist(p, q)
            w = blade * min(1, 0.15 + 3 * t * t, 3.5 * (1.12 - t))
            rows = max(round(w / 1.3), 1)
            torn = self.chance(-0.5, 0.1)
            flip = 1 if math.cos(slope) > 0 else -1
            for j in range(rows):
                side = (j + 0.5) / rows - 0.5
                if rows > 2 and side < torn:    # at the edge that hangs
                    continue
                self.dab(plus(between(p, q, 0.5), (
                    -math.sin(slope) * side * w * flip, side,
                    math.cos(slope) * side * w * flip)), size + 0.5,
                    w / rows + 0.4, slope, self.of(
                        self.paints, (0.75 if side >= 0 else 0.2)
                        * min(1, 0.4 + 2 * t), 0.25))


def laid(body: Body, at: float, high: float, thick: float) -> None:
    """Breaks it `at` pixels up: what was above lies to the right, sloping
    to the ground as far as its crown lets it, half the way, and the crown
    is pressed flat to half its width, but not the `thick` stem."""
    foot, down = at / UP, at / (high - at) / 2
    edge = thick / 2 / PIXELS_PER_UNIT
    wide = UP / PIXELS_PER_UNIT     # what is as long to the side as up
    for k, (points, *rest) in enumerate(body.faces):
        x = points[:, 0] * RIGHT[0] + points[:, 1] * RIGHT[1]
        z = points[:, 2]
        if z.mean() > foot:
            stem = np.clip(x, -edge, edge)
            along, across = z - foot, 0.5 * (x + stem) / wide
            right = (along - down * across) * wide - x
            body.faces[k] = (points + np.stack((
                right * RIGHT[0], right * RIGHT[1],
                foot - down * along - across - z), axis=1), *rest)


@lru_cache(None)
def written() -> dict[str, dict]:
    return tomllib.loads(Path(__file__).with_name("trees.toml").read_text())


def names() -> list[str]:
    return [name for name in written() if name[-3:].isdigit()]


def spec_of(name: str, age: int, *more: str) -> dict:
    """What is said of the tree `name` at that `age`, and in `more` of its
    states, "bare"."""
    tree = whole(name, written())
    for state in (AGES[age], *more):
        tree = merged(tree, tree.get(state) or {})
    return described(name, {name: tree})


def looks(name: str) -> list[list[str]]:
    """The look of each season, for each age."""
    many = len(described(name, written())["seasons"])
    return [[own] * many if isinstance(own, str) else own
            for own in (spec_of(name, age)["seasons"]
                        for age in range(len(AGES)))]


def height(name: str, age: int) -> float:
    """In world units."""
    return spec_of(name, age)["heights"][age] / UP


def grow(name: str, age: int, look: str) -> Body:
    spec = spec_of(name, age, *["bare"] * look.startswith("bare"))
    heights = spec["heights"]
    body = Tree(name, spec, heights[age], max(heights), look).m
    if "fallen" in spec:
        laid(body, spec["fallen"] * heights[age], heights[age],
             spec["stem"]["thick"] * heights[age])
    return body


def shadow(rgba: np.ndarray, m: Body, camera: SpriteCamera) -> np.ndarray:
    """`rgba` with the shadow `m` throws on level ground under it: every
    corner of a face slid down the sunlight, in pixels."""
    size, cx, cy = camera.size, camera.cx, camera.cy
    sx, sy, sz = HEX_SUN_DIR
    squash = math.sin(HEX_ELEV)
    dark = np.zeros((size, size), bool)
    a = math.radians(-30)       # `draw("se")`
    alike: dict[tuple[int, int], list] = {}
    for pts, _, _ in m.faces:
        ends = [[float(v) for v in p] for p in pts]
        # often enough to leave no gap between the pixels
        grid = tuple(int(round(80 * max(math.dist(ends[e], ends[f]),
                                        math.dist(ends[g], ends[h])), 6)) + 2
                     for e, f, g, h in ((0, 1, 3, 2), (0, 3, 1, 2)))
        alike.setdefault(grid, []).append(ends)
    for (along, across_), faces in alike.items():
        corners = np.array(faces)
        for i in range(along + 1):
            for j in range(across_ + 1):
                u, v = i / along, j / across_
                s, p, z = ((corners[:, 0] * ((1 - u) * (1 - v))
                            + corners[:, 1] * (u * (1 - v))
                            + corners[:, 2] * (u * v)
                            + corners[:, 3] * ((1 - u) * v)).T)
                x = s * math.cos(a) - p * math.sin(a) - z * (sx / sz)
                y = s * math.sin(a) + p * math.cos(a) - z * (sy / sz)
                # whatever the last bit of a sine is
                col = np.floor(np.round(cx + 64 * x, 6)).astype(int)
                row = np.floor(np.round(cy - 64 * squash * y, 6)).astype(int)
                seen = (0 <= row) & (row < size) & (0 <= col) & (col < size)
                dark[row[seen], col[seen]] = True
    out = rgba.copy()
    empty = dark & (rgba[..., 3] == 0)
    out[empty] = (0, 0, 0, SHADE)
    return out


def draw(m: Body, camera: SpriteCamera = SpriteCamera()) -> np.ndarray:
    return shadow(m.draw("se", camera), m, camera)
