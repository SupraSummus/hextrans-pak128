"""The model of a ship from its measured `body` (`measure.py`).

The sections give the side; the plan is a ship's: full amidships, drawn
in to a stern and to a pointed bow.  Up to the deck it is the hull, what
a section has over the deck is a house or a stack of cargo, narrower
than the hull.  Sailing ships have their own table: a sail hides what
stands behind it, so nothing over their deck was measured."""
from __future__ import annotations

import math

from tools.threed.special_colours import lit
from tools.threed.sprite_kit import Body

from .body import main_colour, pieces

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

# How far the yards are turned to the wind.
BRACE = math.radians(75)
PAPER, INK = (206, 206, 212), (58, 58, 66)
YARD = 0.17             # length of an arm

WOOD, CANVAS = (112, 92, 58), (206, 202, 186)

# Masts as (fraction of the length, height, rig), and the jibs' reach over
# the bow; colours of the hull, its waterline, the deck, the sails.
SAILS = {
    "brigantin": (((0.62, 0.62, "square"), (0.30, 0.56, "gaff")), 0.16,
                  (44, 40, 38), (196, 190, 176), (172, 148, 104), CANVAS),
    "brick_goelette": (((0.62, 0.62, "topsail"), (0.30, 0.56, "gaff")), 0.16,
                       (44, 40, 38), (196, 190, 176), (172, 148, 104), CANVAS),
    "RVg-Sail_Goods_Ship_0": (((0.68, 0.52, "gaff"), (0.32, 0.44, "gaff")),
                              0.14, (104, 112, 92), (132, 136, 112),
                              (150, 136, 100), (186, 180, 158)),
    "RVg-Sail_Passanger_Ship_0": (((0.62, 0.44, "stay"), (0.30, 0.60, "gaff")),
                                  0.14, (70, 66, 60), (92, 86, 78),
                                  (104, 96, 84), (176, 170, 158)),
    "Sail_Post_Ship_0": (((0.80, 0.68, "ship"), (0.56, 0.70, "ship"),
                          (0.32, 0.68, "ship"), (0.12, 0.56, "gaff")), 0.12,
                         (30, 30, 36), (236, 236, 236), (150, 120, 70),
                         (238, 238, 234)),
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


def build(spec) -> Body:
    m = Body()
    secs, w = spec["sections"], spec["w"]
    s0, s1 = secs[0]["s"][0], secs[-1]["s"][1]
    stern, bow = spec["plan"]
    plan = STERNS[stern] + BOWS[bow]
    stops = [s0 + (s1 - s0) * t for t, _ in plan]
    deck = spec["deck"]

    def half(s):
        return w / 2 * across(plan, (s - s0) / (s1 - s0))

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
        house = max(sec["h"]) > deck + 0.03
        floor = sec["roof"] if not house else \
            [[0, 1, main_colour(middle["side"]), []]]
        depth = floor[-1][1] or w
        for q0, q1, colour, runs in floor:
            u, v = 1 - 2 * q0 / depth, 1 - 2 * q1 / depth
            for a, b, c in cut(runs, colour, full, stops):
                m.face([(a, half(a) * u, sheer(a)), (b, half(b) * u, sheer(b)),
                        (b, half(b) * v, sheer(b)), (a, half(a) * v, sheer(a))],
                       c, ((a + b) / 2, 0.0, -1.0))
        if house:
            around = max([deck] + [x["h"][0] for x in secs[max(i - 1, 0):i + 2]
                                   if x is not sec])
            a, b = sec["s"]
            top = sec["h"][0]
            if b - a < STACK and top > around + 0.05:
                # A funnel or a mast house stands in the middle.
                r = 0.4 * (b - a)
                top += (w / 2 - r) * INSET
                paint = [x for x in [*sec["side"], *sec["roof"]]
                         if x in sec["roof"] or x[1] > around + 0.005]
                for k, (_, _, colour, _) in enumerate(paint):
                    z0, z1 = (around + (top - around) * f / len(paint)
                              for f in (k, k + 1))
                    m.box(a, b, -r, r, z0, z1, colour or WOOD)
                sec = {**sec, "h": [around, around],
                       "side": [x for x in sec["side"] if x[0] < around]}
            if around > deck + 0.01 or sec["h"][0] > around:
                build_house(m, sec, w, spec["house"], deck, half)
    for s, way in ((s0, -1), (s1, 1)):
        z = 0.0
        for z0, z1, colour, _ in hull:
            m.face([(s, -half(s), z), (s, half(s), z), (s, half(s), z1),
                    (s, -half(s), z1)], colour, (s - way, 0.0, 0.0))
            z = z1
    for a, b, z0, z1, *_, colour in spec["posts"]:
        if colour is None or z1 < deck + 0.02:
            continue
        mid, wide, measured = (a + b) / 2, b - a, (z0, z1)
        z0 = min(z0, max(sec["h"][0] for sec in secs
                         if sec["s"][0] <= mid) if mid > s0 else z0)
        if z1 - measured[0] > 0.2 and min(colour) > 170:
            rigged(m, mid, deck, *measured, colour)
        elif 0.03 < wide < 0.13 and z1 - z0 < 0.2:
            r = min(wide / 2, 0.035)
            m.box(mid - r, mid + r, -0.7 * r, 0.7 * r, deck, z1, colour)
        else:
            m.bar((mid, 0.0, deck), (mid, 0.0, z1), 0.02, colour)
    return m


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
    """A sail, seen from both sides, the lee side darker."""
    m.face(pts, colour)
    m.face(pts[::-1], lit(colour, 0.86))


def sailing_ship(spec, masts, reach, hull, line, deck, canvas) -> Body:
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
        for lo, hi, colour in ((0.0, 0.72, hull), (0.72, 1.0, line)):
            for side in (1, -1):
                m.face([(a, side * half(a), lo * top(a)),
                        (b, side * half(b), lo * top(b)),
                        (b, side * half(b), hi * top(b)),
                        (a, side * half(a), hi * top(a))], colour, inside)
        m.face([(a, half(a), top(a)), (b, half(b), top(b)),
                (b, -half(b), top(b)), (a, -half(a), top(a))], deck, inside)
    m.box(s0 - 0.001, s0, -half(s0), half(s0), 0.0, top(s0), hull)
    mid = (s0 + s1) / 2
    m.box(mid - 0.05, mid + 0.05, -0.03, 0.03, top(mid), top(mid) + 0.025,
          WOOD)
    tip = (s1 + reach, 0.0, 0.15)
    m.bar((s1 - 0.04, 0.0, top(s1)), tip, 0.018, WOOD)
    places = [(s0 + (s1 - s0) * t, h, rig) for t, h, rig in masts]
    for k, (s, h, rig) in enumerate(places):
        m.bar((s, 0.0, 0.05), (s, 0.0, h), 0.02, WOOD)
        rows = {"square": 3, "topsail": 2, "ship": 5}.get(rig, 0)
        low = 0.16 if rig != "topsail" else 0.36
        z = [low + (h - 0.02 - low) * i / max(rows, 1)
             for i in range(rows + 1)]
        for i in range(rows):
            # braced round to the wind, bellying forwards
            wa, wb = ((0.17 - 0.09 * (v - 0.16) / 0.5) for v in z[i:i + 2])
            for side in (-1, 1):
                (sa, pa), (sb, pb) = (
                    (s + 0.02 - side * w * math.sin(BRACE),
                     side * w * math.cos(BRACE)) for w in (wa, wb))
                sheet(m, [(s + 0.02, 0.0, z[i] + 0.008),
                          (sa, pa, z[i] + 0.008), (sb, pb, z[i + 1]),
                          (s + 0.03, 0.0, z[i + 1])], canvas)
                m.bar((s + 0.02, 0.0, z[i + 1]), (sb, pb, z[i + 1]), 0.012,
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
    return build(spec)
