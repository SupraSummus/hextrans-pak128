"""The model of a ship from its measured `body` (`measure.py`).

The sections give the side; the plan is a ship's: full amidships, drawn
in to a stern and to a pointed bow.  Up to the deck it is the hull, what
a section has over the deck is a house or a stack of cargo, narrower
than the hull.  Sailing ships have a model of their own (`sail.py`)."""
from __future__ import annotations

import math
from functools import partial

from tools.threed.special_colours import lit
from tools.threed.sprite_kit import Body, Shades

from .body import bed_ends, main_colour, pieces, sunlight, trough

# Fraction of the length from the stern -> of the beam.
STERNS = {
    "round": ((0.0, 0.62), (0.05, 0.84), (0.12, 1.0)),
    "pointed": ((0.0, 0.10), (0.04, 0.45), (0.10, 0.80), (0.18, 1.0)),
    "square": ((0.0, 0.92), (0.04, 1.0)),
    "sharp": ((0.0, 0.05), (0.10, 0.40), (0.20, 0.75), (0.32, 1.0)),
    "blunt": ((0.0, 0.36), (0.02, 0.66), (0.05, 0.88), (0.10, 1.0)),
}
BOWS = {
    "slim": ((0.74, 1.0), (0.84, 0.84), (0.92, 0.52), (0.97, 0.24),
             (1.0, 0.06)),
    "full": ((0.84, 1.0), (0.91, 0.82), (0.96, 0.52), (1.0, 0.10)),
    "square": ((0.92, 1.0), (1.0, 0.86)),
    "sharp": ((0.62, 1.0), (0.76, 0.75), (0.88, 0.40), (1.0, 0.03)),
    "blunt": ((0.88, 1.0), (0.95, 0.84), (0.98, 0.60), (1.0, 0.30)),
}
STACK = 0.13            # a house shorter than this is no house
# Moving a wall in from the ship's side raises it on the screen as much as
# this height would (`render.ELEV`).
INSET = math.tan(math.radians(29.5))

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
        (0.388, 0.030, 0.25, (91, 103, 82), (42, 48, 34)),
        (0.550, 0.030, 0.25, (91, 103, 82), (42, 48, 34))),
    "RVg-Steam_Passanger_Ship_0": (
        (0.44, 0.032, 0.27, (112, 33, 31), (72, 22, 20)),),
    "MHz-C11C_Wood_Barge": ((0.106, 0.018, 0.30, (206, 196, 0), (34, 20, 8)),),
    "MHz-C11C_Bulk_Barge": (
        (0.106, 0.018, 0.30, (134, 22, 22), (50, 30, 26)),),
    "MV_Balmoral": ((0.49, 0.040, 0.24, (206, 208, 208), (10, 10, 10)),),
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
        (0.10, 0.86, 0.15, 0.060, 0.112, (76, 72, 70), (120, 118, 116),
         0.055, 0.040, BROWN),
        (0.10, 0.86, 0.15, 0.112, 0.152, (104, 86, 76), GLASS, 0.022,
         0.011, TAN)),
}
# The hull and the house they stand on, for the fit would hide them, and
# masts a funnel stands before.
UNDER = {
    "Freya": {"deck": 0.11, "plan": ["pointed", "slim"], "house": 0.7},
    "Willamette_Chief": {"deck": 0.06, "house": 0.5, "rig": [],
                         "posts": []},
    "RVg-Steam_Goods_Ship_0": {"posts": [
        [s - 0.08, s + 0.08, 0.10, top, 0, 0.0, [246, 246, 220]]
        for s, top in ((-0.40, 0.471), (-0.15, 0.61), (0.34, 0.471))]},
    "RVg-Steam_Passanger_Ship_0": {"posts": [
        [s - 0.08, s + 0.08, 0.13, 0.471, 0, 0.0, [246, 246, 220]]
        for s in (-0.37, -0.114, 0.375)]},
}
# An open deck, `(from, to, width, height)`, and what stands on it in rows
# from the stern: the paint of its rails, then of crates, casks or benches,
# and of the hatches and beams that reach across.
CRATE, CASK = (138, 140, 128), (62, 32, 6)
HATCH, BEAM = (57, 94, 124), (128, 104, 92)
GOLD, POLE = (170, 134, 6), (55, 51, 53)
OPEN_DECK = (0.10, 0.80, 0.15, 0.152)
CARGO = {
    "Willamette_Chief": (HATCH, *(CASK, CASK, BEAM) * 2, HATCH,
                         *(CASK, CASK, BEAM) * 2, HATCH, CASK, CASK),
    "Willamette_Chief_(goods)": (BEAM, CASK, CASK, BEAM, HATCH,
                                 *(BEAM, CASK, CASK) * 2, BEAM, HATCH, BEAM,
                                 CASK, CASK, BEAM, HATCH),
    "Willamette_Chief_(farm_goods)": (
        GOLD, BEAM, CRATE, CRATE, BEAM, HATCH, BEAM, CASK, CASK, BEAM, CASK,
        CASK, BEAM, HATCH, BEAM, CRATE, CRATE, BEAM, HATCH)}
RED_BLADE, BLADE = (92, 54, 16), (42, 26, 12)

PAPER, INK = (206, 206, 212), (58, 58, 66)
THIN = 0.008            # half the thickness of a mast
ROOT = 0.05             # how far a funnel goes down into its house
YARD = 0.17             # length of an arm

WOOD = (112, 92, 58)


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


def housed(spec, a, b) -> bool:
    """Whether a piece of the rigging from `a` to `b` lies on a house: the
    lowest section is none, but the deck itself."""
    low = min(sec["h"][0] for sec in spec["sections"])
    return any(sec["s"][0] <= (a + b) / 2 <= sec["s"][1]
               and sec["h"][0] > max(spec["deck"], low) + 0.03
               for sec in spec["sections"])


def bare(spec, a, b, z) -> bool:
    """Whether nothing stands on such a piece at `z`."""
    return not any(c < b and a < d and z - 0.004 < low < z + 0.02
                   for c, d, low, *_ in spec["rig"])


def stands_out(spec, a, b, colour) -> bool:
    """Whether such a piece is of another hue than the edge of the roof: of
    the same one, lighter or darker, a row of pixels is but that edge."""
    def hue(c):
        return [x / max(sum(c), 1) for x in c]
    return all(sum(abs(x - y) for x, y in zip(hue(colour), hue(c))) > 0.3
               for sec in spec["sections"]
               if sec["s"][0] <= (a + b) / 2 <= sec["s"][1]
               for _, _, own, runs in sec["roof"][-1:]
               for c in (own, *(run[2] for run in runs)) if c)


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


def gantry(m: Body, a, b, deck, top, p, solid, colour) -> None:
    """What reaches across the ship, `p` to either side, and hides in the
    side view behind its own end: a `solid` wall, or a beam on two legs."""
    top -= p * INSET
    if solid:
        m.box(a, b, -p, p, min(deck, top - 2 * THIN), top, colour)
        return
    for q in (-p, p):
        m.box(a, b, q - THIN, q + THIN, deck, top, colour)
    m.box(a, b, -p, p, top - 4 * THIN, top, colour)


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


def end_of(spec, s) -> tuple[float, float]:
    """How near the stern and the bow a place is, amidships neither."""
    s0, s1 = spec["sections"][0]["s"][0], spec["sections"][-1]["s"][1]
    t = (s - s0) / (s1 - s0)
    return max(0.28 - t, 0.0) / 0.28, max(t - 0.72, 0.0) / 0.28


def sheer_of(spec, s) -> float:
    """How high the deck is: the hull rises towards its ends."""
    aft, ahead = end_of(spec, s)
    (_, up_aft), (_, up_ahead) = spec["lines"]
    return spec["deck"] + up_aft * aft + up_ahead * ahead


def is_house(spec, sec) -> bool:
    return max(sec["h"]) > spec["deck"] + 0.03 and "bed" not in sec


def roof_of(spec, sec) -> float:
    """How high the house on a section is: a wall that stands further in is
    seen higher."""
    share = sec.get("wide", spec["house"])
    return max(sec["h"][0] + (1 - share) * spec["w"] / 2 * INSET,
               spec["deck"] + 0.01)


def build(spec) -> Body:
    m = Body()
    if "light" in spec:
        m.shown = sunlight(spec["light"])
    secs, w = spec["sections"], spec["w"]
    s0, s1 = secs[0]["s"][0], secs[-1]["s"][1]
    half, stops = beam(spec)
    deck = spec["deck"]

    (over, _), (rake, _) = spec["lines"]
    sheer = partial(sheer_of, spec)

    def on_hull(s, way, share):
        """The point of the hull this share of the way up at `s` of the
        deck, for the ends lean out over the water."""
        aft, ahead = end_of(spec, s)
        lean = over * aft - rake * ahead
        return (s + (1 - share) * lean, way * half(s), share * sheer(s))

    middle = max(secs, key=lambda x: x["s"][1] - x["s"][0])
    # The hull is one, so its colours are those of the longest section.
    tops = [(z1, colour) for z0, z1, colour, _ in middle["side"]
            if z0 < deck and colour is not None]
    hull = [(low / deck, 1.0 if k == len(tops) - 1 else min(high / deck, 1.0),
             colour) for k, (low, (high, colour)) in
            enumerate(zip([0.0, *(z for z, _ in tops)], tops))]
    inside = (s0 + s1) / 2, 0.0, deck / 2
    for i, sec in enumerate(secs):
        for low, high, colour in hull:
            for a, b, _ in cut([], colour, sec, stops):
                for way in (1, -1):
                    m.face([on_hull(a, way, low), on_hull(b, way, low),
                            on_hull(b, way, high), on_hull(a, way, high)],
                           colour, inside)
        house = is_house(spec, sec)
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
            for a, b, c in cut(runs, colour, sec, stops):
                m.face([(a, half(a) * u, sheer(a)), (b, half(b) * u, sheer(b)),
                        (b, half(b) * v, sheer(b)),
                        (a, half(a) * v, sheer(a))],
                       c or main_colour(floor), ((a + b) / 2, 0.0, -1.0))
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
                            half, stops)
    for s in (s0, s1):
        for low, high, colour in hull:
            m.face([on_hull(s, *at) for at in
                    ((-1, low), (1, low), (1, high), (-1, high))], colour,
                   inside)
    sails = any(z1 - z0 > 0.2 and colour and min(colour) > 170
                for *_, z0, z1, _, _, colour in spec["posts"])
    rig = [] if sails else spec["rig"]
    if rig:
        for a, b, z0, z1, colour, base, *across in rig:
            if base and z1 - z0 < b - a and bare(spec, a, b, z1):
                # Too low for a funnel: a lifeboat or a mark on the far edge
                # of the roof or of the deck, and so another on the near one.
                if z1 - z0 < 0.02 and not stands_out(spec, a, b, colour):
                    continue
                p = 0.8 * spec["house"] * w / 2 if housed(spec, a, b) \
                    else half((a + b) / 2) - 0.016
                down, thick = p * INSET, max(z1 - z0, THIN)
                for q in (-p, p):
                    m.box(a, b, q - thick / 2, q + thick / 2,
                          z0 - down - 0.01, z1 - down, colour)
                continue
            if across and across[0]:
                p = across[0] * half((a + b) / 2)
                gantry(m, a, b, deck if bare(spec, a, b, z1) and base
                       and not housed(spec, a, b)
                       else max(deck, z0 - p * INSET), z1, p, across[1],
                       colour)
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


def open_deck(m: Body, a, b, wide, z, rail, *cargo) -> None:
    """The top deck of a river steamer: its rows of `CARGO` between two
    rails, and two poles that hold a chain."""
    p = wide / 2
    m.box(a, b, -p, p, z - 0.004, z, TAN)
    m.box(b, b + 0.05, 0.02 - p, p - 0.02, z, z + 0.022, TAN)
    m.box(a + 0.02, b - 0.02, 0.016 - p, p - 0.016, z, z + 0.001, BLADE)
    step = (b - a - 0.05) / len(cargo)
    for k, paint in enumerate(cargo):
        s = a + 0.025 + k * step
        if paint in (HATCH, BEAM):
            m.box(s, s + step, 0.016 - p, p - 0.016, z, z + 0.004, paint)
            continue
        for q in (-0.036, 0.0, 0.036):
            m.box(s + 0.008, s + step - 0.008, q - 0.009, q + 0.009, z,
                  z + 0.014, paint)
    for q in (0.012 - p, p - 0.012):
        m.bar((a, q, z + 0.026), (b, q, z + 0.026), 0.008, rail)
        for k in range(7):
            s = a + (b - a) * k / 6
            m.bar((s, q, z), (s, q, z + 0.026), 0.008, rail)
    chain = [(a + (b - a) * (0.25 + 0.1 * k), 0.0,
              z + 0.07 + 0.04 * math.sin(math.pi * k / 5)) for k in range(6)]
    for s, _, top in (chain[0], chain[-1]):
        m.bar((s, 0.0, z), (s, 0.0, top + 0.01), 0.012, POLE)
    for c, d in zip(chain, chain[1:]):
        m.bar(c, d, 0.009, (106, 108, 108))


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


def build_house(m: Body, sec, w, share, deck, half, stops) -> None:
    """What stands over the deck between two walls `share` of the beam
    apart, or the ship's own where it narrows: a house, or a raised bow."""
    a, b = sec["s"]
    if min(share * w, 2 * max(half(a), half(b))) < 0.04:
        return

    def wide(s):
        return min(share * w / 2, half(s))
    up = (1 - share) * w / 2 * INSET
    ha, hb = (max(h + up, deck + 0.01) for h in sec["h"])
    side = [x for x in sec["side"] if x[1] > deck + 0.005]
    top = side[-1][1] if side else deck

    def z(t, s):
        """Height of the measured `t` at `s`, the bands filling the wall."""
        h = ha + (hb - ha) * (s - a) / (b - a)
        return deck + (h - deck) * min(max((t - deck)
                                       / max(top - deck, 1e-6), 0), 1)

    for z0, z1, colour, runs in side:
        for q0, q1, c in cut(runs, colour, sec, stops):
            for way in (1, -1):
                m.face([(q0, way * wide(q0), z(z0, q0)),
                        (q1, way * wide(q1), z(z0, q1)),
                        (q1, way * wide(q1), z(z1, q1)),
                        (q0, way * wide(q0), z(z1, q0))],
                       c or colour, ((q0 + q1) / 2, 0.0, deck))
        for s, way, end in ((a, -1, "back"), (b, 1, "front")):
            if end not in sec:
                p = wide(s)
                m.face([(s, -p, z(z0, s)), (s, p, z(z0, s)), (s, p, z(z1, s)),
                        (s, -p, z(z1, s))],
                       colour or (runs[0][2] if runs else None),
                       (s - way, 0.0, deck))
    for s, way, end in ((a, -1, "back"), (b, 1, "front")):
        # from the top down, from the left to the right of who sees it
        p, high = -way * wide(s), ha if way < 0 else hb
        for z0, z1, colour, runs in sec.get(end, ()):
            for u, v, c in pieces(runs, colour):
                m.face([(s, p * (1 - 2 * q), max(high - y, deck)) for q, y in
                        ((u, z0), (v, z0), (v, z1), (u, z1))],
                       c, (s - way, 0.0, deck))
    depth = sec["roof"][-1][1] or w
    for q0, q1, colour, runs in sec["roof"]:
        u, v = 1 - 2 * q0 / depth, 1 - 2 * q1 / depth
        for s, t, c in cut(runs, colour, sec, stops):
            m.face([(s, u * wide(s), z(top, s)), (t, u * wide(t), z(top, t)),
                    (t, v * wide(t), z(top, t)), (s, v * wide(s), z(top, s))],
                   c or main_colour(sec["roof"]), ((s + t) / 2, 0.0, 0.0))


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
    if "Mail_Extension" in name:
        return Envelope(spec["w"])
    decked = next((start for start in DECKS if name.startswith(start)), None)
    under = UNDER.get(decked or name, {})
    spec = {**spec, **under}
    if "house" in under:
        spec["sections"] = [{k: v for k, v in sec.items() if k != "wide"}
                            for sec in spec["sections"]]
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
    if name in CARGO:
        a, b, *rest = OPEN_DECK
        open_deck(m, s0 + a * long, s0 + b * long, *rest, *CARGO[name])
    for start, (reach, top) in STERN_WHEEL.items():
        if name.startswith(start):
            stern_wheel(m, s0 - 0.01, reach * long, top, 0.4 * spec["w"])
    return m
