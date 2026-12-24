"""Trees grown from their measurements (`measure.py`).

pak128 has one picture of a tree, so the place of every part is known as
the eye sees it, `x` to the right and `v` up; how far it stands towards
the eye follows from the crown being as deep as it is wide (`at`).

A crown is clumps of leaves, each a ball lit from the left; a conifer is
boughs round a stem, which rise or droop as `BOUGHS` says; a bare tree
and a palm have their boughs or fronds one by one.  Leaves take the
colours pak128 used in the shares it used them.  What varies is
drawn from a hash of the tree's name, so that one tree keeps its shape
as it ages.
"""
from __future__ import annotations

import math

import numpy as np

from tools.threed.hex_synth import HEX_ELEV
from tools.threed.render import (
    ELEV, HEX_SUN_DIR, PIXELS_PER_UNIT, SpriteCamera)
from tools.threed.sprite_kit import Body

# How far the lightness goes together in the tones of the clumps at three
# pixels apart, in a patch of leaves and from leaf to leaf at one.
FAR, NEAR_PATCH, NEAR_LEAF = 0.6, 0.8, 0.35
PATCH = 0.05        # a patch of leaves, five pixels of pak128's or four
THIN = 0.88         # one sees through a crown less full than this
LEAF = 0.013        # half a leaf, two pixels of pak128's or one and a half
PALMS = ("palm010", "palm011")
FALLEN = ("tree060", "tree061")
OPEN = ("tree081",)      # its boughs show between the leaves, as in winter
SEVERAL = ("tree025",)               # stems
BUNDLE = {"tree082": 3}              # stems close together
# How much the boughs rise over their length, how many tiers they stand
# in (0: none to be seen) and how wide one is, in heights of the tree;
# then how many there are one over the other, if one can tell them apart.
BOUGHS = {
    "tree050": (0.7, 0, 0.09), "tree083": (-0.35, 0, 0.022),
    "tree091": (0.10, 0, 0.026), "tree120": (-0.15, 0, 0.022),
    "tree121": (1.3, 0, 0.042, 20), "tree130": (1.3, 0, 0.042, 20),
    "tree131": (-0.15, 6, 0.028), "tree133": (-0.15, 6, 0.028),
    "tree140": (1.3, 0, 0.042, 20),
}
# How far up the crown the stem shows through the leaves.
SHOWN = {"tree021": 0.70, "tree025": 0.45, "tree061": 0.55,
         "tree080": 0.80, "tree083": 0.5}
# Leaves that hang in strands, and flames of leaves: height over width.
STREAKS = {"tree020": 2.0, "tree021": 3.0, "tree051": 2.6, "tree052": 2.6,
           "tree122": 2.2, "tree132": 2.2}
# Fronds in heights of the tree from the foot of the crown: the highest
# point `(x, v)` and the tip.
FRONDS = {
    "palm010": (((-0.20, 0.11), (-0.38, 0.02)),
                ((-0.12, -0.02), (-0.20, -0.24)),
                ((0.07, 0.21), (0.20, 0.25)), ((-0.03, 0.15), (-0.05, 0.22)),
                ((0.15, 0.10), (0.30, 0.05)), ((0.19, 0.0), (0.34, -0.18))),
    "palm011": (((-0.06, 0.23), (-0.14, 0.31)),
                ((0.08, 0.21), (0.20, 0.26)), ((-0.17, 0.13), (-0.31, 0.09)),
                ((0.20, 0.06), (0.36, -0.02)),
                ((-0.09, -0.02), (-0.15, -0.15))),
}
CAMERA = SpriteCamera()
UP = PIXELS_PER_UNIT * math.cos(ELEV)       # px a unit of height
SHADE = 78          # alpha of a shadow on the ground
SIX = [math.tau * k / 6 for k in range(6)]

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


class Patches:
    """Light and dark patches of leaves, about `size` across, as a number in
    [0, 1) for each place in the picture."""

    def __init__(self, chance: Chance, size: float):
        self.chance, self.size = chance, size
        self.knots: dict[tuple[int, int], float] = {}

    def __call__(self, x: float, v: float) -> float:
        # rounded, so that the last bit of a sine moves nothing
        x, v = round(x / self.size, 6), round(v / self.size, 6)
        i, j = math.floor(x), math.floor(v)
        a, b = ((f * f * (3 - 2 * f)) for f in (x - i, v - j))
        p, q, r, s = (self.knots.setdefault(k, self.chance())
                      if k not in self.knots else self.knots[k] for k in
                      ((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)))
        return (p * (1 - a) + q * a) * (1 - b) + (r * (1 - a) + s * a) * b


class Leaves:
    """Leaves with a tone each; `paint` gives them the colours of `spec`
    in equal shares, from the darkest to the lightest."""

    def __init__(self):
        self.all: list[tuple[float, list]] = []

    def mix(self, grain, chance: Chance) -> None:
        """Add to the tones patches and specks, as much as makes the lightness
        go together from pixel to pixel as `grain` measured it: over three
        pixels only the tones do, over one the patches too, and a leaf is
        wider than a pixel."""
        if not self.all:
            return
        near, far = grain
        tones = [tone for tone, _ in self.all]
        mean = sum(tones) / len(tones)
        width = math.sqrt(sum((t - mean) ** 2 for t in tones)
                          / len(tones)) or 1.0
        shade = min(max(far, 0.0) / FAR, 1.0)
        patch = min(max((near - shade - NEAR_LEAF * (1 - shade))
                        / (NEAR_PATCH - NEAR_LEAF), 0.0), 1.0 - shade)
        speck = 1.0 - shade - patch
        patches = Patches(chance, PATCH)
        self.all = [(math.sqrt(shade) * (tone - mean) / width
                     + math.sqrt(patch) * patches(
                         math.sumprod(corners[0], RIGHT),
                         math.sumprod(corners[0], UPWARDS)) / 0.19
                     + math.sqrt(speck) * chance() / 0.29, corners)
                    for tone, corners in self.all]

    def add(self, tone: float, corners) -> None:
        self.all.append((tone, corners))

    def tuft(self, tone, p, a, b, turn) -> None:
        """At `p`, `a` and `b` its half axes, askew by `turn`."""
        self.add(tone, [moved(p, (u, a), (v, b)) for u, v in
                        ((-1, -turn), (turn, -1), (1, turn), (-turn, 1))])

    def paint(self, m: Body, colours) -> None:
        for k, (_, corners) in enumerate(sorted(self.all,
                                                key=lambda leaf: leaf[0])):
            # seen from behind too, where the sun looks
            m.face(corners, colours[k * len(colours) // len(self.all)],
                   moved(corners[0], (-1.0, OUTWARDS)))


def scaled(v, n: float):
    return tuple(n * c for c in v)


def across(along) -> tuple[float, float, float]:
    """The direction in the picture square to `along`, the lit side."""
    a, b = math.sumprod(along, RIGHT), math.sumprod(along, UPWARDS)
    size = math.hypot(a, b) or 1.0
    if a < -1e-9:       # what runs straight up has its left side lit
        a, b = -a, -b
    return moved(scaled(RIGHT, -b / size), (a / size, UPWARDS))


def lit_from_left(a: float, b: float, out: float) -> float:
    """The sunlight, 1 at most, on what faces `a` to the right, `b` up the
    picture and `out` of it."""
    return -0.35 * a + 0.75 * b + 0.45 * out


# --- Stems ----------------------------------------------------------------------

def stem(m: Body, points, widths, spec, chance: Chance) -> None:
    """A round stem through `points`, flecked with its darker colour, the
    more the nearer to the shade of the crown."""
    dark, light = spec["bark"]
    rings = [[(p[0] + w / 2 * math.cos(a), p[1] + w / 2 * math.sin(a), p[2])
              for a in SIX] for p, w in zip(points, widths)]
    for lower, upper in zip(rings, rings[1:]):
        m.solid(lower, upper, light)
    for p, q, w in zip(points, points[1:], widths):
        for _ in range(int(math.dist(p, q) * w * 1300)):
            f = math.sqrt(chance())
            x = chance(-0.1, 0.5) * w
            c = moved(tuple(a + (b - a) * f for a, b in zip(p, q)),
                      (x, RIGHT), (0.9 * w, TOWARDS))
            m.face([moved(c, (u * 0.010, RIGHT), (v * 0.007, UPWARDS))
                    for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))], dark,
                   moved(c, (-1.0, OUTWARDS)))


def stems(m: Body, spec, chance: Chance, up_to=None, d: float = 0.0,
          lean: float = 0.7):
    """The stems of `spec`, drawn on to `up_to` in the crown, where they
    come `d` nearer to the eye."""
    for points, widths in spec["stems"]:
        widths = [max(w, 0.022) for w in widths]
        line = [at(x, z) for x, z in points]
        w = widths[-1]
        if up_to and up_to[1] > points[-1][1]:
            (x, low), (x1, top) = points[-1], up_to
            line += [at(x + lean / 2 * (x1 - x), (low + top) / 2, 0.7 * d),
                     at(x + lean * (x1 - x), top, d)]
            widths += [0.7 * w, 0.45 * w]
        stem(m, line, widths, spec, chance)


# --- Crowns ---------------------------------------------------------------------

class Crown:
    """The outline of a crown of clumps, and how deep it is."""

    def __init__(self, clumps):
        self.clumps = clumps
        self.low = min(z - r for _, z, r, _ in clumps)
        self.top = max(z + r for _, z, r, _ in clumps)

    def ends(self, v: float) -> tuple[float, float]:
        near = [(x, r) for x, z, r, _ in self.clumps if abs(z - v) <= r]
        if not near:
            x, _, r, _ = min(self.clumps, key=lambda c: abs(c[1] - v))
            near = [(x, r)]
        return min(x - r for x, r in near), max(x + r for x, r in near)

    def depth(self, x: float, v: float, r: float = 0.0) -> float:
        """How far before the stem the crown reaches at `x`, `v`."""
        a, b = self.ends(v)
        half = max((b - a) / 2 - r, 0.0)
        return 0.8 * math.sqrt(max(half * half - (x - (a + b) / 2) ** 2, 0.0))

    def tone(self, x: float, v: float) -> float:
        """How light the leaves are at `x`, `v`, from clump to clump."""
        near = [(1.0 / (((x - a) ** 2 + (v - b) ** 2) / (r * r) + 0.15) ** 2,
                 t) for a, b, r, t in self.clumps]
        return 0.1 * sum(w * t for w, t in near) / sum(w for w, _ in near)


def leafy(m: Body, name: str, spec, chance: Chance) -> None:
    crown = Crown(spec["clumps"])
    h = spec["h"]
    long = STREAKS.get(name, 1.0)
    shown = crown.low + SHOWN.get(name, 0.0) * (crown.top - crown.low)
    a, b = crown.ends(shown)
    middle = (a + b) / 2, max(shown, crown.low + 0.3 * (crown.top - crown.low))
    if "boughs" in spec:        # as the same tree shows them in winter
        bare(m, spec, chance)
    else:
        stems(m, spec, chance, middle,
              *((crown.depth(*middle), 0.0) if name in SHOWN else ()))
    bared = [(points[-1][0], w[-1]) for points, w in spec["stems"]]
    # the boughs one sees through the leaves
    if spec["full"] <= THIN and "boughs" not in spec:
        for x, v, r, _ in crown.clumps[:8]:
            points, (*_, w) = min(spec["stems"],
                                  key=lambda s: abs(s[0][-1][0] - x))
            fork = at(*points[-1])
            end = at(x, v, crown.depth(x, v, r))
            knee = moved(fork, (0.5, tuple(b - a for a, b in zip(fork, end))),
                         (-0.10 * math.dist(fork, end), (0, 0, 1)))
            m.bar(fork, knee, max(0.55 * w, 0.014), spec["bark"][1])
            m.bar(knee, end, max(0.35 * w, 0.012), spec["bark"][0])
    leaves = Leaves()
    size = min(LEAF, 0.05 * h)
    dense = spec["full"] * (1.6 if spec["full"] > THIN else 2.3)
    broad = max(1 / long, 0.7)      # of a strand, or it would break up
    for x, v, r, tone in crown.clumps:
        d = crown.depth(x, v, r)
        c = at(x, v, d)
        if spec["full"] > THIN:
            # the dark within, seen between the leaves
            colour = spec["leaves"][max(tone * len(spec["leaves"]) // 10 - 2,
                                        0)]
            back = moved(c, (-0.3 * r, OUTWARDS))
            rim = [moved(back, (r * math.cos(t), RIGHT),
                         (r * math.sin(t), UPWARDS)) for t in SIX]
            for quad in (rim[:4], rim[3:] + rim[:1]):
                m.face(quad, colour, moved(c, (-1.0, OUTWARDS)))
        for _ in range(int(dense * r * r / (size * size)) + 1):
            t, far = chance(0.0, math.tau), math.sqrt(chance())
            u, w = far * math.cos(t), far * math.sin(t)
            out = math.sqrt(max(1.0 - far * far, 0.0))
            px, pv = x + 1.06 * r * u, v + 1.06 * r * w
            if pv < shown and chance() < 0.7 and any(
                    abs(px - s) < 0.6 * wide + 0.01 for s, wide in bared):
                continue        # the stem shows here
            p = moved(c, (1.06 * r * u, RIGHT), (1.06 * r * w, UPWARDS),
                      (r * out, OUTWARDS))
            s = size * chance(0.75, 1.25)
            leaves.tuft(crown.tone(px, pv) + 0.18 * lit_from_left(u, w, out),
                        p, scaled(RIGHT, s * broad),
                        scaled(UPWARDS, s * long), chance(0.1, 0.5))
    leaves.mix(spec["grain"], chance)
    leaves.paint(m, spec["leaves"])


def outline(spec, v: float) -> tuple[float, float]:
    """How far a conifer reaches to the left and right at the height `v`."""
    left, right = spec["left"], spec["right"]
    t = (v - spec["low"]) / max(spec["h"] - spec["low"], 1e-6) * len(left)
    k = min(max(int(t), 0), len(left) - 1)
    return left[k], right[k]


def boughs(m: Body, name: str, spec, chance: Chance) -> None:
    """A conifer: at every height a bough to the left and one to the
    right as long as pak128's, and others between them towards the eye."""
    slope, tiers, wide, *rows = BOUGHS[name]
    h, low = spec["h"], spec["low"]
    wide = max(wide * h, 0.018)
    foot = spec["stems"][0][0][-1][0]
    stems(m, spec, chance,
          (0.3 * foot, low + SHOWN.get(name, 0.15) * (h - low)))
    leaves = Leaves()
    n = rows[0] if rows else len(spec["left"])
    for k in range(n):
        v = low + (h - low) * (k + 0.5) / n
        left, right = outline(spec, v)
        # the dark within
        above = outline(spec, v + (h - low) / n)
        m.face([at(-0.6 * left, v), at(0.6 * right, v),
                at(0.6 * above[1], v + (h - low) / n),
                at(-0.6 * above[0], v + (h - low) / n)],
               spec["leaves"][1], at(0.0, v, -1.0))
        row = spec["tones"][min(5 * k // n, 4)]
        sides = [-1.0, 1.0] + [chance(-0.9, 0.9)
                               for _ in range(2 if rows else 5)]
        for side in sides:
            x = side * (left if side < 0 else right)
            reach = max(left if side < 0 else right, 0.01)
            d = 0.8 * reach * math.sqrt(1 - side * side)
            tip = at(x, v + chance(-0.02, 0.02) * h * (abs(side) < 1), d)
            root = at(0.0, tip[2] - (slope + chance(-0.2, 0.2))
                      * math.hypot(x, d))
            root = (root[0], root[1], max(root[2], low if rows else 0.0))
            tone = 0.12 * row[int(1.5 * (side + 1) - 1e-6)] + chance(0, 0.25)
            bough(leaves, root, tip, wide * min(1.0, 0.5 + 4 * reach), tone,
                  tiers and (v - low) / (h - low) * tiers,
                  0.75 if abs(side) == 1 else 0.45, chance)
    leaves.paint(m, spec["leaves"])


def bough(leaves: Leaves, root, tip, wide, tone, tier, share,
          chance) -> None:
    """Needles along the outer `share` of a bough, lighter above and
    towards its tip."""
    along = tuple(b - a for a, b in zip(root, tip))
    length = math.hypot(*along)
    side = across(along)
    # as long as the eye sees it, not less than a third
    seen = max(math.hypot(math.sumprod(along, RIGHT),
                          math.sumprod(along, UPWARDS)), length / 3, 0.022)
    n = max(int(share * length / 0.018), 1)
    for k in range(n):
        f = 1 - share * (k + chance()) / n
        p = moved(root, (f, along))
        w = 0.5 * wide * (1.15 - 0.6 * f)
        lift = scaled(side, w)
        reach = scaled(along, 0.022 / seen)
        shade = 0.55 * f
        if tier:        # light where a tier ends, dark in the gap below it
            shade += 0.9 * math.cos(math.tau * tier) * (1.25 - f)
        for up, more in ((0.7, 0.35), (-0.7, -0.15)):
            leaves.tuft(tone + shade + more + chance(0.0, 0.2),
                        moved(p, (up, lift)), reach, lift, chance(0.1, 0.6))


# --- Bare trees, palms ----------------------------------------------------------

def bare(m: Body, spec, chance: Chance) -> None:
    """The stem and the boughs that pak128 drew, each on its way from an
    earlier one towards the eye or away from it, and as thick as what hangs
    on it asks."""
    tree, joints = [], []       # points of a bough; which it grows from, where
    for _, *flat in spec["boughs"]:
        line = [(x / PIXELS_PER_UNIT, z / UP)
                for x, z in zip(flat[::2], flat[1::2])]
        d = lean = 0.0
        if tree:
            _, host, at_ = min((round(math.dist(p[:2], line[0]), 9), k, i)
                               for k, points in enumerate(tree)
                               for i, p in enumerate(points))
            joints.append((host, at_))
            d, lean = tree[host][at_][2], chance(-0.7, 0.7)
        points = [(*line[0], d)]
        for p, q in zip(line, line[1:]):
            n = max(int(round(math.dist(p, q) / 0.05, 6)), 1)
            for k in range(1, n + 1):
                d += lean * math.dist(p, q) / n
                points.append((*(a + (b - a) * k / n for a, b in zip(p, q)),
                               d))
        tree.append(points)
    load = [[len(points) - i for i in range(len(points))] for points in tree]
    for k in range(len(tree) - 1, 0, -1):
        host, at_ = joints[k - 1]
        for i in range(at_ + 1):
            load[host][i] += load[k][0]
    colours, w = spec.get("twigs", spec["leaves"]), min(spec["stems"][0][1])
    top = max(z for _, z in spec["stems"][0][0])
    for k, points in enumerate(tree):
        wide = [max(max(w, 0.022) * math.sqrt(n / load[0][0]), 0.012)
                for n in load[k]]
        # below the crown it is bark
        under = 0 if k else sum(v < top for _, v, _ in points)
        if under:
            stem(m, [at(*p) for p in points[:under + 1]], wide[:under + 1],
                 spec, chance)
        for p, q, thick in list(zip(points, points[1:], wide))[under:]:
            shade = (0.1 * spec["boughs"][k][0] + chance(-0.2, 0.2)) \
                * len(colours)
            m.bar(at(*p), at(*q), thick,
                  colours[min(max(int(shade), 0), len(colours) - 1)])


def palm(m: Body, name: str, spec, chance: Chance, dead: bool) -> None:
    h = spec["h"]
    points, (*_, w) = spec["stems"][0]
    head = 0.74 * h if name == "palm010" else 0.68 * h
    stems(m, spec, chance)
    x0, low = points[-1]
    w = max(w, 0.026)
    stem(m, [at(x0, low), at(x0, head)], [0.9 * w, 0.8 * w], spec, chance)
    leaves = Leaves()
    # the fronds of the slender one shrivel
    long = 0.75 * h if dead and name == "palm010" else h
    for k, frond in enumerate(FRONDS[name]):
        (x1, v1), (x2, v2) = (scaled(p, long) for p in frond)
        reach = 0.36 * long
        # a frond that hangs low in the picture comes towards the eye
        d = math.sqrt(max(reach ** 2 - x2 * x2, 0.0)) * (
            0.8 if v2 < 0 else -0.8)
        a, b, c = (at(x0, head), at(x0 + x1, head + v1, 0.45 * d),
                   at(x0 + x2, head + v2, d))
        n = 9
        # a curve through the three, a blade on either side of it
        spine = [tuple(2 * (f - 0.5) * (f - 1) * i + 4 * f * (1 - f) * j
                       + 2 * f * (f - 0.5) * k_ for i, j, k_ in zip(a, b, c))
                 for f in (i / n for i in range(n + 1))]
        shade = 0.25 * (k % 3) - (0.5 if x2 > 0 and k % 2 == 0 else 0.0)
        for i, (p, q) in enumerate(zip(spine, spine[1:])):
            side = across(tuple(v - u for u, v in zip(p, q)))
            w0, w1 = (0.040 * h * math.sin(math.pi * (0.06 + 0.86 * j / n))
                      ** 0.5 for j in (i, i + 1))
            for way, more in ((1, 0.35), (-1, 0.0)):
                leaves.add(shade + more + chance(0.0, 0.4), [
                    p, q, moved(q, (way * w1 * chance(0.6, 1.1), side)),
                    moved(p, (way * w0, side))])
    leaves.paint(m, spec["leaves"])


def is_bare(name: str, spec, key: str) -> bool:
    """Whether the image `key`, an age and a season, shows a tree without
    leaves: in the winter, or when it is dead, and one sees through it."""
    if name in PALMS:
        return False
    age, _, season = key.partition(",")
    if age == "4" and name in FALLEN:
        return True
    if name in BOUGHS:
        return spec["full"] < 0.80
    return spec["full"] < (0.73 if age == "4" or season in ("2", "4")
                           else 0.60)


def grow(name: str, spec, key: str) -> Body:
    """The tree that the image `key` shows."""
    m, chance = Body(), Chance(name)
    if name in PALMS:
        palm(m, name, spec, chance, dead=key[0] == "4")
    elif is_bare(name, spec, key):
        bare(m, spec, chance)
    elif name in BOUGHS:
        boughs(m, name, spec, chance)
    else:
        leafy(m, name, spec, chance)
    return m


def shadow(rgba: np.ndarray, m: Body, thin: float = 1.0) -> np.ndarray:
    """`rgba` with the shadow `m` throws on level ground under it: every
    corner of a face slid down the sunlight, in pixels;
    `thin` is how much of the light a crown stops."""
    size, cx, cy = CAMERA.size, CAMERA.cx, CAMERA.cy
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
                # whatever the last bit of a sine is (`solids.steady`)
                col = np.floor(np.round(cx + 64 * x, 6)).astype(int)
                row = np.floor(np.round(cy - 64 * squash * y, 6)).astype(int)
                seen = (0 <= row) & (row < size) & (0 <= col) & (col < size)
                dark[row[seen], col[seen]] = True
    out = rgba.copy()
    empty = dark & (rgba[..., 3] == 0)
    out[empty] = (0, 0, 0, int(round(SHADE * thin)))
    return out


def draw(m: Body) -> np.ndarray:
    return shadow(m.draw("se", CAMERA), m)
