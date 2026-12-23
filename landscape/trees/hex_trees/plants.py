"""Trees grown from their measurements (`measure.py`).

A crown is leaves on a surface of revolution with the outline measured,
over a dark core; a bare one, which pak128 lets one see through, is a
trunk that forks into boughs and twigs till they fill the outline.  Palms have fronds instead, and
two oaks end as a trunk fallen over.  What varies is drawn from a hash of
the tree's name, so that one tree keeps its shape as it ages.
"""
from __future__ import annotations

import math

import numpy as np

from tools.threed.hex_synth import HEX_ELEV
from tools.threed.render import HEX_SUN_DIR, SpriteCamera
from tools.threed.sprite_kit import Body

BARE = 0.60         # a crown less full than this has lost its leaves
FALLEN = ("tree060", "tree061")
CONIFERS = ("tree083", "tree091", "tree110", "tree120", "tree121", "tree122",
            "tree130", "tree131", "tree132", "tree133", "tree140")
CAMERA = SpriteCamera()
LEAVES = 9000       # an area of one unit
LEAF = 0.018        # half a tuft
REACH = (0.86, 1.10)    # of the leaves to the outline
TWIGS = 1200        # an area of one unit
SHADE = 78          # alpha of a shadow on the ground


class Chance:
    """Numbers in [0, 1) that are the same on any machine."""

    def __init__(self, name: str):
        self.state = 5381
        for c in name:
            self.state = (self.state * 33 + ord(c)) % 2 ** 31

    def __call__(self, lo=0.0, hi=1.0) -> float:
        self.state = (self.state * 1103515245 + 12345) % 2 ** 31
        return lo + (hi - lo) * ((self.state >> 8) % 65536) / 65536


def half_width(spec, z: float) -> float:
    """Half width of the crown at the height `z`; that of a conifer drawn
    in under every tier of its boughs."""
    out, low = spec["outline"], spec["trunk"]
    t = (z - low) / max(spec["h"] - low, 1e-6) * len(out) - 0.5
    i = min(max(int(math.floor(t)), 0), len(out) - 1)
    j = min(i + 1, len(out) - 1)
    f = min(max(t - i, 0.0), 1.0)
    r = out[i] + (out[j] - out[i]) * f
    if t > len(out) - 1:        # the last step closes to the top
        r *= 1 - 1.4 * (t - len(out) + 1)
    if tiers := spec.get("tiers"):
        t = (z - low) / max(spec["h"] - low, 1e-6) * tiers
        r *= 1.12 - 0.50 * (t - math.floor(t))
    return r


def trunk(m: Body, spec, top: float) -> None:
    r = min(max(0.022 * spec["h"], 0.010), 0.028)
    m.solid([(r * math.cos(a), r * math.sin(a), 0.0) for a in SIX],
            [(0.6 * r * math.cos(a), 0.6 * r * math.sin(a), top) for a in SIX],
            spec["bark"])


SIX = [math.tau * k / 6 for k in range(6)]


def leaf(m: Body, at, out, size, colour) -> None:
    """A tuft at `at` turned to face `out`."""
    x, y, z = out
    flat = math.hypot(x, y) or 1.0
    a = (-y / flat, x / flat, 0.0)
    b = (-x / flat * z, -y / flat * z, flat)
    corners = [tuple(at[i] + size * (u * a[i] + v * b[i]) for i in range(3))
               for u, v in ((-1, -0.35), (0.35, -1), (1, 0.35), (-0.35, 1))]
    m.face(corners, colour, tuple(at[i] - out[i] for i in range(3)))


def leafy(m: Body, spec, chance: Chance) -> None:
    h, low = spec["h"], spec["trunk"]
    dark, mid, light = (tuple(c) for c in spec["leaves"])
    trunk(m, spec, low + 0.4 * (h - low))
    if spec["full"] > 0.8:
        n = 9
        zs = [low + (h - low) * (0.03 + 0.90 * k / n) for k in range(n + 1)]
        if tiers := spec.get("tiers"):
            zs = [low + (h - low) * (k + f) / tiers for k in range(tiers)
                  for f in (0.0, 0.94)]
        rings = [[(0.80 * half_width(spec, z) * math.cos(a),
                   0.80 * half_width(spec, z) * math.sin(a), z)
                  for a in (math.tau * k / 8 for k in range(8))] for z in zs]
        for k, (lower, upper) in enumerate(zip(rings, rings[1:])):
            m.solid(lower, upper, tuple((a + b) // 2 for a, b in zip(dark, mid))
                    if 2 * k > len(rings) else dark)
    else:
        for k in range(12):     # the boughs one sees through the leaves
            z = low + (h - low) * (k + 0.6) / 12
            angle, r = 2.399963 * k, 0.85 * half_width(spec, z)
            m.bar((0.0, 0.0, max(z - 0.6 * r, 0.7 * low)),
                  (r * math.cos(angle), r * math.sin(angle), z), 0.012,
                  spec["bark"])
    area = sum(spec["outline"]) / len(spec["outline"]) * (h - low)
    count = int(min(max(area * LEAVES, 60), 2400) * min(spec["full"] + 0.1, 1))
    size = min(max(0.07 * max(spec["outline"]), 0.010), LEAF)
    for k in range(count):
        # evenly over the height, turning by the golden angle
        z = low + (h - low) * (k + chance()) / count
        angle = 2.399963 * k + chance(0.0, 0.5)
        r = half_width(spec, z)
        up = (half_width(spec, z - 0.05) - half_width(spec, z + 0.05)) / 0.1
        rr = r * chance(*REACH)
        out = (math.cos(angle), math.sin(angle), min(max(up, -0.6), 2.0))
        size_ = math.hypot(*out)
        out = tuple(v / size_ for v in out)
        sun = -sum(a * b for a, b in zip(out, HEX_SUN_DIR))
        # the camera looks north, the sun stands behind it to the left
        tone = 0.4 * sun + 0.60 * chance() + 0.20 * (z - low) / (h - low)
        colour = dark if tone < 0.32 else mid if tone < 0.60 else light
        leaf(m, (rr * math.cos(angle), rr * math.sin(angle), z), out,
             size * chance(0.8, 1.25), colour)


def bare(m: Body, spec, chance: Chance) -> None:
    """Boughs that fork till their twigs fill the outline: every tip, from
    the trunk outwards, grows from the place on the tree that gives it the
    shortest way to the ground, and rather up than down."""
    h, low = spec["h"], spec["trunk"]
    dark, mid, light = (tuple(c) for c in spec["leaves"])
    widest = max(spec["outline"])
    conifer = spec["outline"].index(widest) < 0.45 * len(spec["outline"])
    top = 0.95 * h if conifer else low + 0.25 * (h - low)
    stem = 12
    nodes = [(0.0, 0.0, top * k / stem) for k in range(stem + 1)]
    way = [0.3 * z for _, _, z in nodes]    # to the ground
    before = [k - 1 for k in range(stem + 1)]
    for k in range(stem + 1):
        if nodes[k][2] < 0.8 * low:
            way[k] = 9.0                    # no boughs so low
    area = sum(spec["outline"]) / len(spec["outline"]) * (h - low)
    count = int(min(max(area * TWIGS * (0.4 + spec["full"]), 50), 320))
    tips = []
    for k in range(count):
        z = low + (h - low) * (k + chance()) / count
        angle = 2.399963 * k + chance(0.0, 0.5)
        r = half_width(spec, z) * chance(0.45, 1.05)
        x, y = r * math.cos(angle), r * math.sin(angle)
        tips.append((x * x + y * y + (z - low) ** 2, (x, y, z)))
    for _, tip in sorted(tips):
        def cost(n):
            a = nodes[n]
            up = tip[2] - a[2]
            return (math.sqrt(sum((p - q) ** 2 for p, q in zip(tip, a)))
                    + 0.45 * way[n]
                    + (0.5 if conifer else 1.5) * max(0.0, 0.01 - up))
        n = min(range(len(nodes)), key=cost)
        a = nodes[n]
        length = math.sqrt(sum((p - q) ** 2 for p, q in zip(tip, a)))
        for f in (0.5, 1.0):        # bent a little upwards on the way
            bend = 0.12 * length if f < 1 else 0.0
            nodes.append(tuple(p + (q - p) * f for p, q in zip(a, tip))[:2]
                         + (a[2] + (tip[2] - a[2]) * f - bend,))
            before.append(n)
            way.append(way[n] + 0.5 * length)
            n = len(nodes) - 1
    load = [1] * len(nodes)
    for n in range(len(nodes) - 1, 0, -1):
        load[before[n]] += load[n]
    thick = min(max(0.044 * h, 0.018), 0.05)
    for n in range(1, len(nodes)):
        w = max(thick * math.sqrt(load[n] / load[0]), 0.011)
        m.bar(nodes[before[n]], nodes[n], w,
              spec["bark"] if w > 0.6 * thick
              else (mid, dark, light)[n // 2 % 3])


def palm(m: Body, spec, chance: Chance) -> None:
    h = spec["h"]
    dark, mid, light = (tuple(c) for c in spec["leaves"])
    reach = max(max(spec["outline"]) * 1.25, 0.12)
    head = h - 0.30 * reach
    trunk(m, spec, head)
    n = 9
    for k in range(n):
        angle = math.tau * k / n + chance(-0.2, 0.2)
        c, s = math.cos(angle), math.sin(angle)
        lift = chance(0.18, 0.34)
        spine = [(reach * t * c, reach * t * s,
                  head + reach * (lift * 4 * t * (1 - t) - 0.42 * t * t))
                 for t in (0.0, 0.35, 0.7, 1.0)]
        wide = [w * reach for w in (0.05, 0.13, 0.12, 0.02)]
        for i in range(3):
            for way, colour in ((1, light if k % 2 else mid), (-1, dark
                                if k % 3 else mid)):
                a, b = spine[i], spine[i + 1]
                e, f = way * wide[i], way * wide[i + 1]
                quad = [a, b, (b[0] - s * f, b[1] + c * f, b[2] - 0.4 * abs(f)),
                        (a[0] - s * e, a[1] + c * e, a[2] - 0.4 * abs(e))]
                m.face(quad, colour)
                m.face(quad[::-1], colour)


def fallen(m: Body, spec, chance: Chance) -> None:
    dark, mid, light = (tuple(c) for c in spec["leaves"])
    bark = spec["bark"]
    m.box(-0.03, 0.03, -0.03, 0.03, 0.0, 0.16, bark, light)
    m.bar((0.0, 0.0, 0.15), (0.40, 0.10, 0.05), 0.05, bark)
    for k in range(16):
        t = chance(0.35, 1.0)
        a = (0.40 * t, 0.10 * t, 0.15 - 0.10 * t)
        angle = chance(-1.9, 1.9)
        r = chance(0.08, 0.20)
        m.bar(a, (a[0] + r * math.cos(angle), a[1] + r * math.sin(angle),
                  a[2] + chance(0.0, 0.16)), 0.012, (dark, mid, light)[k % 3])


def grow(name: str, spec, *, last=False) -> Body:
    m, chance = Body(), Chance(name)
    if name in CONIFERS:
        spec = {**spec, "tiers": 3 + int(4 * spec["h"])}
    if name.startswith("palm"):
        palm(m, spec, chance)
    elif last and name in FALLEN:
        fallen(m, spec, chance)
    elif spec["full"] < BARE:
        bare(m, spec, chance)
    else:
        leafy(m, spec, chance)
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
    for pts, _, _ in m.faces:
        ends = [[float(v) for v in p] for p in pts]
        # often enough to leave no gap between the pixels
        along, across = (
            int(80 * max(math.dist(ends[e], ends[f]),
                         math.dist(ends[g], ends[h]))) + 2
            for e, f, g, h in ((0, 1, 3, 2), (0, 3, 1, 2)))
        for i in range(along + 1):
            for j in range(across + 1):
                u, v = i / along, j / across
                s, p, z = (ends[0][k] * (1 - u) * (1 - v)
                           + ends[1][k] * u * (1 - v) + ends[2][k] * u * v
                           + ends[3][k] * (1 - u) * v for k in range(3))
                x = s * math.cos(a) - p * math.sin(a) - z * sx / sz
                y = s * math.sin(a) + p * math.cos(a) - z * sy / sz
                # whatever the last bit of a sine is (`solids.steady`)
                col = math.floor(round(cx + 64 * x, 6))
                row = math.floor(round(cy - 64 * squash * y, 6))
                if 0 <= row < size and 0 <= col < size:
                    dark[row, col] = True
    out = rgba.copy()
    empty = dark & (rgba[..., 3] == 0)
    out[empty] = (0, 0, 0, int(round(SHADE * thin)))
    return out


def draw(m: Body) -> np.ndarray:
    return shadow(m.draw("se", CAMERA), m)
