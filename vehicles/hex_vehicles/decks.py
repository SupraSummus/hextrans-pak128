"""Car transporters, two open decks on posts, and the cars on them, as
`lorries.py` and `wagons.py` put them together."""
from __future__ import annotations

from tools.threed.special_colours import PLAYER

from .parts import box, hull

BLUE, _ = PLAYER                # from the darkest
PAINTS = {
    "rail": BLUE[5], "post": BLUE[4], "deck": BLUE[6], "brace": BLUE[3],
    "load_tyre": (26, 26, 26), "load_glass": (40, 52, 50),
    "load_red": (142, 10, 24), "load_yellow": (224, 212, 104),
    "load_cream": (240, 216, 176), "load_blue": (56, 100, 180),
    "load_navy": (0, 86, 150), "load_beige": (216, 186, 144),
    "load_violet": (128, 96, 208), "load_green": (44, 190, 142),
    "load_purple": (136, 30, 100), "load_orange": (250, 68, 0),
    "load_plum": (130, 80, 140), "load_maroon": (96, 20, 32),
    "load_olive": (160, 152, 70), "load_leaf": (40, 160, 50)}


def decks(s0, s1, low, high, *posts, braces=(), stubs=()):
    """One `low`, the other `high` and with rails round it, or where
    `stubs` stand on it, for the wheels only.  Each of the `braces` rises
    from the lower to the upper one."""
    def parts(wide):
        edge, upper = {"p": wide / 2 - 0.5}, high - 1
        return [
            box("floor", s0, s1, wide, low - 0.8, low),
            box("rail", s0, s1, wide + 0.1, low - 2, low - 0.8),
            box("track", s0, s1, 2, upper, high - 0.3, p=wide / 2 - 2)
            if stubs else box("deck", s0, s1, wide - 1, upper, high),
            box("rail", s0, s1, 1, upper, high, **edge),
            *(box("rail", s, s + 1, wide, upper, high) for s in (s0, s1 - 1)),
            *(box("post", s, s + 0.8, 0.7, low, high + 1, **edge)
              for s in posts),
            *(box("post", s, s + 1, 1, high, high + 2, **edge)
              for s in stubs),
            *(hull("brace", *sorted([(a, 0.8, low, low + 1),
                                     (b, 0.8, upper - 1, upper)]), **edge)
              for a, b in braces)]
    return parts


def cars(z, long, *places):
    """On the deck `z` high, a paint and a middle for each."""
    a, b, h = z + 3.2, z + 5, long / 2

    def parts(wide):
        w = 0.7 * wide
        return [[
            box("load_tyre", s - 0.6 * h - 1.2, s - 0.6 * h + 1.2, w + 0.1, z,
                z + 2.2, row=(2, 1.2 * h)),
            box(paint, s - h, s + h, w, z + 1, a),
            *(hull("load_glass", (s + p * h, w - 1, a, q),
                   (s + r * h, w - 1, a, t))
              for p, q, r, t in ((-0.8, a + 0.1, -0.5, b), (-0.5, b, 0.1, b),
                                 (0.1, b, 0.5, a + 0.1))),
            box(paint, s - 0.5 * h, s + 0.1 * h, w - 1, b, b + 0.4)]
            for paint, s in places]
    return parts
