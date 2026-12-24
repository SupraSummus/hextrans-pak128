"""The model of a ship from its measured `body` (`measure.py`).

The sections give the side; the plan is a ship's: full amidships, drawn
in to a stern and to a pointed bow.  Up to the deck it is the hull, what
a section has over the deck is a house or a stack of cargo, narrower
than the hull.  Sailing ships have their own table: a sail hides what
stands behind it, so nothing over their deck was measured."""
from __future__ import annotations

import math

from tools.threed.special_colours import lit
from tools.threed.sprite_kit import Body, Shades

from .body import bed_ends, main_colour, pieces, trough

# Fraction of the length from the stern -> of the beam.
STERNS = {
    "round": ((0.0, 0.62), (0.05, 0.84), (0.12, 1.0)),
    "pointed": ((0.0, 0.10), (0.04, 0.45), (0.10, 0.80), (0.18, 1.0)),
    "square": ((0.0, 0.92), (0.04, 1.0)),
    "sharp": ((0.0, 0.05), (0.10, 0.40), (0.20, 0.75), (0.32, 1.0)),
}
BOWS = {
    "slim": ((0.74, 1.0), (0.84, 0.84), (0.92, 0.52), (0.97, 0.24),
             (1.0, 0.06)),
    "full": ((0.84, 1.0), (0.91, 0.82), (0.96, 0.52), (1.0, 0.10)),
    "square": ((0.92, 1.0), (1.0, 0.86)),
    "sharp": ((0.62, 1.0), (0.76, 0.75), (0.88, 0.40), (1.0, 0.03)),
}
PLAN = STERNS["round"] + BOWS["slim"]
STACK = 0.13            # a house shorter than this is no house
# Moving a wall in from the ship's side raises it on the screen as much as
# this height would (`render.ELEV`).
INSET = math.tan(math.radians(29.5))

# Of the square sails of a rig: how many one over the other, how far the
# yards are turned to the wind, and how far the sails belly before them, in
# shares of half their width: so they show from everywhere.
SQUARE = {"square": (3, math.radians(62), 0.5),
          "topsail": (2, math.radians(62), 0.5),
          "ship": (5, math.radians(40), 0.8)}
# Paddle boxes, `(from, to, top, out, box, trim, round)`: where in shares of
# the length from the stern, how high and how far over the side.
PADDLES = {
    "Freya": (0.345, 0.50, 0.095, 0.045, (190, 190, 190), (122, 122, 122),
              False),
    "RVg-Steam_Goods_Ship_0": (0.38, 0.60, 0.085, 0.035, (76, 76, 68),
                               (176, 158, 122), True),
    "RVg-Steam_Passanger_Ship_0": (0.38, 0.62, 0.085, 0.035, (84, 72, 56),
                                   (176, 158, 122), True),
}
# Funnels that run into the mast or the house by them in every view, `(place,
# half its width, top, paint, soot)`, the place in shares of the length.
FUNNELS = {
    "RVg-Steam_Goods_Ship_0": (
        (0.445, 0.030, 0.25, (91, 103, 82), (42, 48, 34)),
        (0.605, 0.030, 0.25, (91, 103, 82), (42, 48, 34))),
    "RVg-Steam_Passanger_Ship_0": (
        (0.440, 0.032, 0.27, (112, 33, 31), (72, 22, 20)),),
}
# Tanks that lie on the deck, `(from, to, radius, height of the middle, paint,
# deck, rail)`: the reader takes them for a hull as high.
TANKS = {
    "MHz-OT5_Oil_Barge": (0.345, 0.855, 0.066, 0.115, (112, 112, 122),
                          (118, 116, 130), (22, 98, 60)),
    "MHz-MT7_Milk_Barge": (0.345, 0.855, 0.066, 0.115, (222, 222, 222),
                           (232, 232, 240), (22, 98, 60)),
}
# A wheel behind the stern: how far it reaches forwards, its height.
STERN_WHEEL = {"Willamette_Chief": (0.10, 0.105)}
TAN, BROWN, BLUE = (142, 116, 102), (50, 36, 19), (36, 75, 103)
GREY, GLASS = (92, 92, 92), (28, 26, 26)
# Decks whose windows the reader blurs, `(from, to, width, z, z, wall, glass,
# pitch, size, edge)`: where in shares of the length from the stern, how wide
# (0: the ship's side itself), how far apart and how long the windows are, and
# the edge of the deck above.
DECKS = {
    "Freya": ((0.06, 0.78, 0.0, 0.045, 0.098, BROWN, GREY, 0.11, 0.033, BLUE),
              (0.22, 0.62, 0.11, 0.110, 0.160, BROWN, GREY, 0.075, 0.030,
               BLUE),
              (0.28, 0.48, 0.07, 0.160, 0.180, (206, 206, 206), (110, 60, 20),
               0.05, 0.012, (170, 170, 170))),
    "Willamette_Chief": (
        (0.10, 0.86, 0.12, 0.060, 0.120, (104, 98, 94), (70, 66, 64), 0.055,
         0.040, BLUE),
        (0.10, 0.86, 0.12, 0.120, 0.180, TAN, GLASS, 0.022, 0.011, BLUE),
        (0.13, 0.80, 0.06, 0.180, 0.202, TAN, (96, 52, 12), 0.052, 0.018,
         BLUE)),
}
# The hull and the house they stand on, for the fit would hide them, and
# masts a funnel stands before.
UNDER = {
    "Freya": {"deck": 0.11, "plan": ["pointed", "slim"], "house": 0.7},
    "Willamette_Chief": {"deck": 0.06, "house": 0.5},
    "RVg-Steam_Goods_Ship_0": {"posts": [
        [s - 0.08, s + 0.08, 0.10, top, 0, 0.0, [246, 246, 220]]
        for s, top in ((-0.40, 0.471), (-0.11, 0.56), (0.34, 0.471))]},
}
RED_BLADE, BLADE = (122, 74, 26), (58, 36, 18)

PAPER, INK = (206, 206, 212), (58, 58, 66)
THIN = 0.008            # half the thickness of a mast
ROOT = 0.05             # how far a funnel goes down into its house
YARD = 0.17             # length of an arm

WOOD, CANVAS = (112, 92, 58), (206, 202, 186)

# Masts as (fraction of the length, height, rig), and the jibs' reach over
# the bow; the colours of the hull and up to what share of its height each
# goes, of the deck, the sails.
SAILS = {
    "brigantin": (((0.62, 0.62, "square"), (0.30, 0.56, "gaff")), 0.16,
                  (((44, 40, 38), 0.72), ((196, 190, 176), 1.0)),
                  (172, 148, 104), CANVAS),
    "brick_goelette": (((0.62, 0.62, "topsail"), (0.30, 0.56, "gaff")), 0.16,
                       (((44, 40, 38), 0.72), ((196, 190, 176), 1.0)),
                       (172, 148, 104), CANVAS),
    "RVg-Sail_Goods_Ship_0": (((0.68, 0.52, "gaff"), (0.32, 0.44, "gaff")),
                              0.14, (((104, 112, 92), 0.72),
                                     ((132, 136, 112), 1.0)),
                              (150, 136, 100), (186, 180, 158)),
    "RVg-Sail_Passanger_Ship_0": (((0.62, 0.44, "stay"), (0.30, 0.60, "gaff")),
                                  0.14, (((70, 66, 60), 0.72),
                                         ((92, 86, 78), 1.0)),
                                  (104, 96, 84), (176, 170, 158)),
    "Sail_Post_Ship_0": (((0.80, 0.68, "ship"), (0.56, 0.70, "ship"),
                          (0.32, 0.68, "ship"), (0.12, 0.56, "gaff")), 0.12,
                         (((116, 24, 34), 0.18), ((236, 236, 236), 0.42),
                          ((26, 26, 32), 0.92), ((220, 220, 216), 1.0)),
                         (134, 106, 62), (238, 238, 234)),
}


def across(plan, t: float) -> float:
    for (a, wa), (b, wb) in zip(plan, plan[1:]):
        if t <= b:
            return wa + (wb - wa) * (t - a) / (b - a)
    return plan[-1][1]


def cut(runs, colour, sec, stops):
    """The pieces of a band, cut also at the `stops` along the ship."""
    s0, s1 = sec["s"]
    for a, b, c in pieces(runs, colour):
        a, b = s0 + (s1 - s0) * a, s0 + (s1 - s0) * b
        at = [a, *(q for q in stops if a < q < b), b]
        for q0, q1 in zip(at, at[1:]):
            yield q0, q1, c


def drum(m: Body, a, b, z0, z1, colour) -> None:
    """A funnel or another round thing amidships, from `a` to `b`."""
    r = (b - a) / 2 / math.cos(math.pi / 8)
    ring = [((a + b) / 2 + r * math.cos(math.tau * (k + 0.5) / 8),
             r * math.sin(math.tau * (k + 0.5) / 8)) for k in range(8)]
    m.solid([(*q, z0) for q in ring], [(*q, z1) for q in ring], colour)


def alone(spec, a, b, z) -> bool:
    """Whether a piece of the rigging from `a` to `b` lies on a house, and
    nothing stands on it at `z`."""
    mid = (a + b) / 2
    return any(sec["s"][0] <= mid <= sec["s"][1]
               and sec["h"][0] > spec["deck"] + 0.03
               for sec in spec["sections"]) \
        and not any(c < b and a < d and z - 0.004 < low < z + 0.02
                    for c, d, low, *_ in spec["rig"])


def tall(rig, a, b) -> float:
    """How high the pieces of the rigging over the middle of `a` to `b`
    stand on one another."""
    over = [z for c, d, low, high, *_ in rig if c < (a + b) / 2 < d
            for z in (low, high)]
    return max(over) - min(over)


def piece(m: Body, a, b, z0, z1, colour, stack, room) -> None:
    """One of the pieces of `measure.rigging`: of a funnel, or a chest or a
    house up to `room` to either side where the `stack` it is of is low,
    or a length of a mast or a boom."""
    if b - a > 0.05 and z1 - z0 > 0.4 * (b - a):
        if stack > 1.2 * (b - a):
            drum(m, a, b, z0, z1, colour)
        else:
            # more than half of what one sees of a chest is its lid
            half = min(room, 0.3 * (z1 - z0) / INSET)
            m.box(a, b, -half, half, z0 + half * INSET, z1 - half * INSET,
                  colour)
        return
    s, half = (a + b) / 2, max((b - a) / 2, THIN)
    m.box(s - half, s + half, -min(half, 0.014), min(half, 0.014), z0,
          max(z1, z0 + 2 * THIN), colour)


def rigged(m: Body, s, deck, z0, z1, canvas) -> None:
    """A steamer's mast: a gaff, and two yards with their sails furled.
    From the side the yards are seen end on, a pale stripe from `z0` to
    `z1`, the lower one's nearer arm to the upper one's farther arm."""
    m.bar((s - 0.03, 0.0, deck), (s - 0.03, 0.0, z1), 0.014, WOOD)
    low, high = z0 + YARD * INSET, z1 - YARD * INSET
    for z in (low, high):
        m.bar((s, -YARD, z), (s, YARD, z), 0.026, canvas)
    m.bar((s - 0.03, 0.0, low), (s - 0.13, 0.0, (low + high) / 2), 0.014,
          WOOD)


def on_deck(spec, a, b, floor, rail) -> dict:
    """The `spec` of a ship with nothing but a deck and its rail between
    `a` and `b` and before it."""
    deck = spec["deck"]
    secs = []
    for sec in spec["sections"]:
        s0, s1 = sec["s"]
        if s1 <= a:
            secs.append(sec)
            continue
        side = [[z0, min(z1, deck - 0.012), *rest] for z0, z1, *rest in
                sec["side"] if z0 < deck - 0.012]
        side.append([deck - 0.012, deck, rail, []])
        flat = {"s": [max(s0, a), s1], "h": [deck, deck], "side": side,
                "roof": [[0.0, 1.0, floor, []]]}
        if s0 < a:
            secs.append({**sec, "s": [s0, a]})
        secs.append(flat)
    return {**spec, "sections": secs,
            "rig": [piece for piece in spec["rig"] if piece[1] < a]}


def tank(m: Body, a, b, r, z, colour) -> None:
    """A lying tank from `a` to `b` with round ends."""
    shades = Shades(lit(colour, f) for f in (0.62, 0.78, 0.92, 1.0, 1.08))
    ends = [(r * (1 - math.cos(v)), r * math.sin(v))
            for v in (0.2, 0.7, 1.2, math.pi / 2)]
    m.tube([(a + d, 0.0, z, q, q) for d, q in ends]
           + [(b - d, 0.0, z, q, q) for d, q in ends[::-1]],
           lambda i, angle: shades)


def beam(spec):
    """Half the ship's width as a function of the place along it, and the
    places between which it is straight."""
    s0, s1 = spec["sections"][0]["s"][0], spec["sections"][-1]["s"][1]
    stern, bow = spec["plan"]
    plan = STERNS[stern] + BOWS[bow]
    return (lambda s: spec["w"] / 2 * across(plan, (s - s0) / (s1 - s0)),
            [s0 + (s1 - s0) * t for t, _ in plan])


def build(spec) -> Body:
    m = Body()
    secs, w = spec["sections"], spec["w"]
    s0, s1 = secs[0]["s"][0], secs[-1]["s"][1]
    bow = spec["plan"][1]
    half, stops = beam(spec)
    deck = spec["deck"]

    def sheer(s):
        """The hull rises towards the bow."""
        t = (s - s0) / (s1 - s0)
        if bow == "square":
            return deck
        return deck + 0.035 * max(t - 0.72, 0.0) / 0.28

    middle = max(secs, key=lambda x: x["s"][1] - x["s"][0])
    for i, sec in enumerate(secs):
        # The hull is one, so its colours are those of the longest section.
        hull = [b for b in middle["side"] if b[0] < deck and b[2] is not None]
        full = {**sec, "s": sec["s"]}
        for k, (z0, z1, colour, runs) in enumerate(hull):
            top = k == len(hull) - 1
            low = 0.0 if k == 0 else z0
            for a, b, _ in cut([], colour, full, stops):
                ta, tb = ((sheer(a), sheer(b)) if top
                          else (min(z1, deck),) * 2)
                for side in (1, -1):
                    m.face([(a, side * half(a), low), (b, side * half(b), low),
                            (b, side * half(b), tb), (a, side * half(a), ta)],
                           colour, ((a + b) / 2, 0.0, 0.0))
        house = max(sec["h"]) > deck + 0.03 and "bed" not in sec
        floor = sec["roof"] if not house else \
            [[0, 1, main_colour(middle["side"]), []]]
        depth = floor[-1][1] or w
        if "bed" in sec:
            a, b = sec["s"]
            trough(m, sec, half, sheer,
                   [a, *(q for q in stops if a < q < b), b],
                   bed_ends(secs, i))
            continue
        for q0, q1, colour, runs in floor:
            u, v = 1 - 2 * q0 / depth, 1 - 2 * q1 / depth
            for a, b, c in cut(runs, colour, full, stops):
                m.face([(a, half(a) * u, sheer(a)), (b, half(b) * u, sheer(b)),
                        (b, half(b) * v, sheer(b)),
                        (a, half(a) * v, sheer(a))],
                       c, ((a + b) / 2, 0.0, -1.0))
        if house:
            around = max([deck] + [x["h"][0] for x in secs[max(i - 1, 0):i + 2]
                                   if x is not sec])
            a, b = sec["s"]
            top = sec["h"][0]
            r = 0.4 * (b - a)
            if b - a < STACK and top + (w / 2 - r) * INSET - around \
                    > 1.5 * (b - a):
                # A funnel stands in the middle.
                top += (w / 2 - r) * INSET
                paint = [x for x in [*sec["side"], *sec["roof"]]
                         if x in sec["roof"] or x[1] > around + 0.005]
                for k, (_, _, colour, _) in enumerate(paint):
                    z0, z1 = (around + (top - around) * f / len(paint)
                              for f in (k, k + 1))
                    drum(m, a, b, z0, z1, colour or WOOD)
                sec = {**sec, "h": [around, around],
                       "side": [x for x in sec["side"] if x[0] < around]}
            if around > deck + 0.01 or sec["h"][0] > around:
                build_house(m, sec, w, sec.get("wide", spec["house"]), deck,
                            half)
    for s, way in ((s0, -1), (s1, 1)):
        z = 0.0
        for z0, z1, colour, _ in hull:
            m.face([(s, -half(s), z), (s, half(s), z), (s, half(s), z1),
                    (s, -half(s), z1)], colour, (s - way, 0.0, 0.0))
            z = z1
    sails = any(z1 - z0 > 0.2 and colour and min(colour) > 170
                for *_, z0, z1, _, _, colour in spec["posts"])
    rig = [] if sails else spec["rig"]
    if rig:
        for a, b, z0, z1, colour, base in rig:
            if base and z1 - z0 < b - a and alone(spec, a, b, z1):
                # Too low for a funnel: a lifeboat, on the far side of the
                # roof, and so another on the near one.
                p = 0.8 * spec["house"] * w / 2
                down = p * INSET
                for q in (-p, p):
                    m.box(a, b, q - 0.016, q + 0.016, z0 - down - 0.01,
                          z1 - down, colour)
                continue
            piece(m, a, b, max(z0 - ROOT, deck) if base else z0, z1, colour,
                  tall(rig, a, b), spec["house"] * w / 2)
    for a, b, z0, z1, *_, colour in spec["posts"] if not rig else ():
        if colour is None or z1 < deck + 0.02:
            continue
        mid, wide, measured = (a + b) / 2, b - a, (z0, z1)
        z0 = min(z0, max(sec["h"][0] for sec in secs
                         if sec["s"][0] <= mid) if mid > s0 else z0)
        if z1 - measured[0] > 0.2 and min(colour) > 170:
            rigged(m, mid, deck, *measured, colour)
        elif 0.03 < wide < 0.13 and z1 - z0 < 0.2:
            r = min(wide / 2, 0.035)
            drum(m, mid - r, mid + r, deck, z1, colour)
        else:
            m.bar((mid, 0.0, deck), (mid, 0.0, z1), 0.02, colour)
    return m


def paddle_box(m: Body, a, b, top, inner, out, box, trim, round_) -> None:
    """A box over either wheel, from `a` to `b` along the ship and `out`
    beyond its side at `inner`: arched over a wheel that shows below, or
    square with portholes."""
    mid, r = (a + b) / 2, (b - a) / 2
    n = 8 if round_ else 1
    arch = [(mid - r * math.cos(math.pi * k / n),
             0.02 + (top - 0.02) * math.sin(math.pi * k / n))
            for k in range(n + 1)] if round_ else [(a, top), (b, top)]
    for way in (1, -1):
        p, q = way * inner, way * (inner + out)
        inside = (mid, 0.0, 0.0)
        if round_:
            for k in range(n):
                (s, z), (t, y) = arch[k], arch[k + 1]
                m.face([(s, q, z), (t, q, y), (mid, q, 0.02)], box, inside)
                m.face([(s, 0.0, z), (t, 0.0, y), (t, q, y), (s, q, z)],
                       box, (mid, 0.0, 0.0))
            for k in range(3, n - 2):   # the paddles below
                s = a + (b - a) * k / n
                m.box(s - 0.008, s + 0.008, *sorted((p, q)), 0.0, 0.02, trim)
        else:
            m.box(a, b, *sorted((way * 0.85 * inner, q)), 0.0, top, box)
            for share in (0.25, 0.5, 0.75):
                s = a + (b - a) * share
                m.box(s - 0.007, s + 0.007, *sorted((p, q + way * 0.001)),
                      0.62 * top, 0.62 * top + 0.014, trim)


def storey(m: Body, spec, a, b, wide, z0, z1, wall, glass, pitch, size,
           edge) -> None:
    """One of the `DECKS`."""
    half, stops = beam(spec)
    if wide:
        half, stops = (lambda s: wide / 2), ()
        m.box(a, b, -wide / 2, wide / 2, z0, z1, wall)
        m.box(a - 0.006, b + 0.006, -wide / 2 - 0.006, wide / 2 + 0.006,
              z1 - 0.010, z1, edge, wall)

    def strip(c, d, low, high, colour, out):
        ends = [c, *(s for s in stops if c < s < d), d]
        for s, t in zip(ends, ends[1:]):
            for way in (1, -1):
                p, q = way * (half(s) + out), way * (half(t) + out)
                m.face([(s, p, low), (t, q, low), (t, q, high), (s, p, high)],
                       colour, (s, 0.0, low))
    if not wide:
        strip(a, b, z0, z1, wall, 0.001)
        strip(a, b, z1, z1 + 0.010, edge, 0.001)
    n = int((b - a) / pitch)
    for k in range(n):
        s = a + (b - a) * (k + 0.5) / n
        strip(s - size / 2, s + size / 2, z0 + 0.25 * (z1 - z0),
              z0 + 0.62 * (z1 - z0), glass, 0.002)


def stern_wheel(m: Body, s0, reach, top, half) -> None:
    """A wheel across the stern, its blades light and dark by turns."""
    r = top / 2
    at = [(s0 + reach / 2 + reach / 2 * math.cos(math.tau * k / 10),
           r + r * math.sin(math.tau * k / 10)) for k in range(10)]
    middle = (s0 + reach / 2, 0.0, r)
    for k in range(10):
        (s, z), (t, y) = at[k], at[(k + 1) % 10]
        m.face([(s, -half, z), (s, half, z), (t, half, y), (t, -half, y)],
               RED_BLADE if k % 2 else BLADE, middle)
        for p in (-half, half):
            m.face([(s, p, z), (t, p, y), (middle[0], p, r)],
                   BLADE if k % 2 else RED_BLADE, middle)


def build_house(m: Body, sec, w, share, deck, half) -> None:
    a, b = sec["s"]
    wide = min(share * w, 2 * half(a), 2 * half(b))
    if wide < 0.04:
        return
    up = (w - wide) / 2 * INSET
    ha, hb = (max(h + up, deck + 0.01) for h in sec["h"])
    side = [x for x in sec["side"] if x[1] > deck + 0.005]
    p = wide / 2
    top = side[-1][1] if side else deck

    def z(t, s):
        """Height of the measured `t` at `s`, the bands filling the wall."""
        h = ha + (hb - ha) * (s - a) / (b - a)
        return deck + (h - deck) * min(max((t - deck)
                                       / max(top - deck, 1e-6), 0), 1)

    for z0, z1, colour, runs in side:
        for q0, q1, c in cut(runs, colour, sec, ()):
            for way in (1, -1):
                m.face([(q0, way * p, z(z0, q0)), (q1, way * p, z(z0, q1)),
                        (q1, way * p, z(z1, q1)), (q0, way * p, z(z1, q0))],
                       c or colour, ((q0 + q1) / 2, 0.0, deck))
        for s, way in ((a, -1), (b, 1)):
            m.face([(s, -p, z(z0, s)), (s, p, z(z0, s)), (s, p, z(z1, s)),
                    (s, -p, z(z1, s))],
                   colour or (runs[0][2] if runs else None),
                   (s - way, 0.0, deck))
    depth = sec["roof"][-1][1] or w
    for q0, q1, colour, runs in sec["roof"]:
        u, v = p - wide * q0 / depth, p - wide * q1 / depth
        for s, t, c in cut(runs, colour, sec, ()):
            m.face([(s, u, z(top, s)), (t, u, z(top, t)), (t, v, z(top, t)),
                    (s, v, z(top, s))], c, ((s + t) / 2, 0.0, 0.0))


def sheet(m: Body, pts, colour) -> None:
    """A sail, seen from both sides; the light shines through it."""
    shades = Shades(lit(colour, f) for f in (0.84, 0.90, 0.96, 1.0, 1.0))
    m.face(pts, shades)
    m.face(pts[::-1], shades)


def sailing_ship(spec, masts, reach, hull, deck, canvas) -> Body:
    """A hull `reach` shorter than what was measured, which is the
    bowsprit and its jibs."""
    m = Body()
    s0, s1 = spec["sections"][0]["s"][0], spec["sections"][-1]["s"][1] - reach
    w = max(min(spec["w"], 0.16), 0.12)
    n = 14
    at = [s0 + (s1 - s0) * i / n for i in range(n + 1)]

    def half(s):
        return w / 2 * across(PLAN, (s - s0) / (s1 - s0))

    def top(s):
        t = (s - s0) / (s1 - s0)
        return 0.075 + 0.10 * (t - 0.45) ** 2
    for a, b in zip(at, at[1:]):
        inside = ((a + b) / 2, 0.0, 0.0)
        for (colour, hi), lo in zip(hull, (0.0, *(h for _, h in hull))):
            for side in (1, -1):
                m.face([(a, side * half(a), lo * top(a)),
                        (b, side * half(b), lo * top(b)),
                        (b, side * half(b), hi * top(b)),
                        (a, side * half(a), hi * top(a))], colour, inside)
        m.face([(a, half(a), top(a)), (b, half(b), top(b)),
                (b, -half(b), top(b)), (a, -half(a), top(a))], deck, inside)
    m.box(s0 - 0.001, s0, -half(s0), half(s0), 0.0, top(s0),
          max(hull, key=lambda h: -sum(h[0]))[0])
    mid = (s0 + s1) / 2
    m.box(mid - 0.05, mid + 0.05, -0.03, 0.03, top(mid), top(mid) + 0.025,
          WOOD)
    tip = (s1 + reach, 0.0, 0.15)
    m.bar((s1 - 0.04, 0.0, top(s1)), tip, 0.018, WOOD)
    places = [(s0 + (s1 - s0) * t, h, rig) for t, h, rig in masts]
    for k, (s, h, rig) in enumerate(places):
        m.bar((s, 0.0, 0.05), (s, 0.0, h), 0.02, WOOD)
        rows, turn, belly = SQUARE.get(rig, (0, 0.0, 0.0))
        low = 0.16 if rig != "topsail" else 0.36
        z = [low + (h - 0.02 - low) * i / max(rows, 1)
             for i in range(rows + 1)]
        for i in range(rows):
            # braced round to the wind, bellying forwards
            wa, wb = ((0.17 - 0.09 * (v - 0.16) / 0.5) for v in z[i:i + 2])

            def on(u, w):
                """Where a sail `w` to either side is at the share `u`."""
                out, fore = w * u, 0.02 + belly * w * (1 - u * u)
                return (s + fore * math.cos(turn) - out * math.sin(turn),
                        out * math.cos(turn) + fore * math.sin(turn))
            edges = [u / 2 for u in range(-2, 3)]
            for u, v in zip(edges, edges[1:]):
                sheet(m, [(*on(u, wa), z[i] + 0.008),
                          (*on(v, wa), z[i] + 0.008),
                          (*on(v, wb), z[i + 1]), (*on(u, wb), z[i + 1])],
                      canvas)
                m.bar((*on(u, wb), z[i + 1]), (*on(v, wb), z[i + 1]), 0.012,
                      WOOD)
        behind = places[k + 1][0] if k + 1 < len(places) else s0 - 0.04
        if rig in ("gaff", "topsail"):
            foot = s + 0.88 * (behind - s)
            peak = 0.74 * h if rig == "topsail" else 0.98 * h
            if rig == "topsail":
                peak = 0.42
            sheet(m, [(s - 0.01, 0.0, 0.12), (foot, 0.02, 0.13),
                      (s + 0.55 * (foot - s), 0.02, peak),
                      (s - 0.01, 0.0, 0.8 * peak)], canvas)
            m.bar((s, 0.0, 0.8 * peak), (s + 0.55 * (foot - s), 0.02, peak),
                  0.012, WOOD)
            m.bar((s, 0.0, 0.12), (foot, 0.02, 0.13), 0.012, WOOD)
        ahead = places[k - 1] if k else None
        if ahead and rig != "ship":     # a staysail between the masts
            sheet(m, [(s + 0.01, 0.01, 0.8 * h), (ahead[0] - 0.03, 0.01, 0.20),
                      (s + 0.02, 0.01, 0.24)], canvas)
    s, h, _ = places[0]
    for k, back in enumerate((0.0, 0.3, 0.6)):
        front = [a + (b - a) * back for a, b in zip(tip, (s, 0.0, 0.14))]
        sheet(m, [front, (s + 0.03, 0.012 * k, (0.92 - 0.1 * k) * h),
                  (s + 0.04 + 0.03 * k, 0.012 * k, 0.17)], canvas)
    return m


class Envelope(Body):
    """The mail a liner takes on is no ship: a letter as wide as measured,
    its face to the camera whatever the heading."""

    def __init__(self, w: float):
        super().__init__()
        h = 0.72 * w
        self.box(-0.01, 0.0, -w / 2, w / 2, 0.0, h, INK)
        edge = 0.08 * w
        self.box(0.0, 0.002, edge - w / 2, w / 2 - edge, edge, h - edge,
                 PAPER)
        for side in (1, -1):
            self.bar((0.004, side * (w / 2 - edge), h - edge),
                     (0.004, 0.0, 0.4 * h), 0.05 * w, INK)

    def posed(self, angle, view, sun):
        x, y, _ = view.to_camera()
        return super().posed(math.atan2(y, x), view, sun)


def model(name: str, spec) -> Body:
    if name in SAILS:
        return sailing_ship(spec, *SAILS[name])
    if "Mail_Extension" in name:
        return Envelope(spec["w"])
    decked = next((start for start in DECKS if name.startswith(start)), None)
    spec = {**spec, **UNDER.get(decked or name, {})}
    s0 = spec["sections"][0]["s"][0]
    long = spec["sections"][-1]["s"][1] - s0
    if name in TANKS:
        a, b, r, z, paint, *deck = TANKS[name]
        a, b = s0 + a * long, s0 + b * long
        m = build(on_deck(spec, a, b, *deck))
        tank(m, a, b, r, z, paint)
        return m
    m = build(spec)
    if name in PADDLES:
        a, b, top, out, *paint = PADDLES[name]
        paddle_box(m, s0 + a * long, s0 + b * long, top,
                   0.5 * spec["w"] - 0.5 * out, out, *paint)
    for at, half, top, paint, soot in FUNNELS.get(name, ()):
        s = s0 + at * long
        drum(m, s - half, s + half, spec["deck"], top - 0.03, paint)
        drum(m, s - half, s + half, top - 0.03, top, soot)
    for a, b, *rest in DECKS.get(decked, ()):
        storey(m, spec, s0 + a * long, s0 + b * long, *rest)
    for start, (reach, top) in STERN_WHEEL.items():
        if name.startswith(start):
            stern_wheel(m, s0 - 0.01, reach * long, top, 0.4 * spec["w"])
    return m
