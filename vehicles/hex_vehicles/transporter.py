"""Car transporters: two open decks on posts, with the cars on them.

The reader takes a vehicle for solid sections, and these are mostly air,
so the frame is built by hand over the measured length and width; its
wheels and the lamps of its front are the measured ones."""
from __future__ import annotations

from typing import NamedTuple

from tools.threed.sprite_kit import Body

from . import body

# The first player's colour, light to dark: the frame is painted in it.
PALE, LIGHT, RAIL, DARK = ((156, 190, 233), (136, 171, 211), (116, 151, 189),
                           (76, 113, 145))
BROWN, GREY, BLACK = (134, 124, 116), (160, 158, 156), (26, 26, 26)
GLASS = (40, 52, 50)

YELLOW, RED, CREAM = (224, 212, 104), (142, 10, 24), (240, 216, 176)
BLUE, BEIGE = (56, 100, 180), (216, 186, 144)
PURPLE, GREEN, VIOLET, ORANGE = ((136, 30, 100), (44, 190, 142),
                                 (128, 96, 208), (250, 68, 0))
PLUM, MAROON, OLIVE, LEAF = ((130, 80, 140), (96, 20, 32), (160, 152, 70),
                             (40, 160, 50))


class Frame(NamedTuple):
    """Heights are from the way up, places shares of the length from the
    back."""
    low: float              # the lower deck
    high: float             # the upper one
    floor: tuple            # their colours
    upper: tuple
    chassis: tuple          # what is under the lower deck, and how low
    bottom: float
    posts: tuple
    below: tuple            # the cars, (middle, colour)
    above: tuple
    tracks: bool = False    # the upper deck is one for the wheels only
    cab: float = 0.0        # its share of the length
    wheels: tuple = ()      # where they were not measured


FRAMES = {
    "Car_Transporter_0": Frame(
        low=0.045, high=0.135, floor=BROWN, upper=GREY, tracks=True,
        chassis=DARK, bottom=0.018, posts=(0.23, 0.29, 0.67, 0.73), cab=0.25,
        below=((0.32, CREAM),), above=((0.24, RED), (0.74, YELLOW))),
    "Car_Tramsport_Trailer_0": Frame(
        low=0.050, high=0.130, floor=BROWN, upper=GREY, tracks=True,
        chassis=DARK, bottom=0.018, posts=(0.20, 0.26, 0.74, 0.80),
        below=((0.25, (0, 86, 150)), (0.74, (156, 26, 38))),
        above=((0.25, BEIGE), (0.75, BLUE))),
    "Autotransportwagen": Frame(
        low=0.040, high=0.127, floor=LIGHT, upper=PALE, chassis=BLACK,
        bottom=0.012, posts=(0.03, 0.43, 0.57, 0.97),
        wheels=(0.12, 0.20, 0.80, 0.88),
        below=((0.13, LEAF), (0.38, OLIVE), (0.62, MAROON), (0.87, PLUM)),
        above=((0.13, ORANGE), (0.38, VIOLET), (0.62, GREEN),
               (0.87, PURPLE))),
}
FRAMES["PMNV_Canonball_Car_Trailer"] = FRAMES["Autotransportwagen"]._replace(
    chassis=(206, 206, 206), bottom=0.034, low=0.062, high=0.127,
    wheels=(0.17, 0.26))


def car(m: Body, s, z, colour, long=0.215, wide=0.092) -> None:
    """A saloon as pak128's private cars are, its middle at `s`."""
    half, p, up = long / 2, wide / 2, long / 0.215
    for at in (-0.62, 0.62):
        for side in (-p, p):
            m.box(s + at * half - 0.014, s + at * half + 0.014,
                  side - 0.004, side + 0.004, z, z + 0.026 * up,
                  BLACK)
    m.solid([(s + a * half, b * p, z + 0.012 * up)
             for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
            [(s + a * half, b * 0.94 * p, z + 0.044 * up)
             for a, b in ((-0.98, -1), (0.94, -1), (0.94, 1), (-0.98, 1))],
            colour)
    foot = [(s + a * half, b * 0.90 * p, z + 0.044 * up)
            for a, b in ((-0.76, -1), (0.44, -1), (0.44, 1), (-0.76, 1))]
    head = [(s + a * half, b * 0.80 * p, z + 0.066 * up)
            for a, b in ((-0.56, -1), (0.18, -1), (0.18, 1), (-0.56, 1))]
    m.solid(foot, head, GLASS, colour)


def build(name: str, spec, empty) -> Body:
    """The state `spec` of a transporter, its size that of the `empty`
    one."""
    f, loaded = FRAMES[name], spec is not empty
    m, plan = Body(), body.Plan(empty)
    if "light" in empty:
        m.shown = body.sunlight(empty["light"])
    s0, s1 = empty["sections"][0]["s"][0], empty["sections"][-1]["s"][1]
    long, p = s1 - s0, empty["w"] / 2
    q = p - 0.005               # the middle of a post
    behind = s1 - f.cab * long
    m.box(s0, s1, -p, p, f.bottom, f.low - 0.012, f.chassis)
    m.box(s0, behind, -p, p, f.low - 0.012, f.low, RAIL, f.floor)
    if f.cab:
        top = f.high - 0.03
        m.box(behind, s1, -p, p, f.low - 0.012, top, LIGHT, PALE)
        a, b = f.low + 0.022, top - 0.008
        m.box(s1 - 0.05, s1 + 0.001, -p - 0.001, p + 0.001, a, b,
              (84, 84, 84))
        m.box(s1, s1 + 0.002, -0.6 * p, 0.6 * p, 0.026, 0.044, BLACK)
    for side in (-1, 1):
        m.box(s0, s1, side * q - 0.005, side * q + 0.005, f.high - 0.014,
              f.high, RAIL, LIGHT)
        for share in f.posts:
            s = s0 + share * long
            m.box(s - 0.006, s + 0.006, side * q - 0.005, side * q + 0.005,
                  f.low, f.high + (0.0 if f.tracks else 0.012), LIGHT)
        if not (f.tracks or loaded):    # braces, higher towards the middle
            back, a, b, front = (s0 + share * long for share in f.posts)
            for low, high in ((back, a), (front, b)):
                m.bar((low, side * q, f.low + 0.01),
                      (high, side * q, f.high - 0.018), 0.010, DARK)
        if f.tracks and not loaded:
            for share in (0.10, 0.20, 0.33, 0.62, 0.75, 0.90):
                s = s0 + share * long
                m.bar((s, side * q, f.high), (s, side * q, f.high + 0.024),
                      0.010, RAIL)
        if f.tracks:
            inner, outer = sorted((side * 0.35 * p, side * 0.95 * p))
            m.box(s0, s1, inner, outer, f.high - 0.010, f.high - 0.004,
                  f.upper)
    for s in (s0, s1):
        m.box(s - 0.005, s + 0.005, -p, p, f.high - 0.012, f.high, RAIL,
              LIGHT)
    if not f.tracks:
        m.box(s0, s1, -p, p, f.high - 0.012, f.high, RAIL, f.upper)
    if loaded:
        for z, cars in ((f.low, f.below), (f.high, f.above)):
            size = min(0.235, 0.98 * long / max(len(f.above), 1))
            for share, colour in cars:
                car(m, s0 + share * long, z, colour, size, 1.5 * p)
    for item in empty["wheels"]:
        body.wheel(m, *item, plan)
    for share in f.wheels:
        body.wheel(m, s0 + share * long, 0.024, BLACK, (120, 120, 120), plan)
    for item in empty["lamps"]:
        body.lamp(m, item, plan)
    for a, b, *_, colour in empty["posts"]:     # the drawbar
        for side in (-1, 1):
            m.bar((a, side * 0.6 * p, 0.03), (b, 0.0, 0.03), 0.012, colour)
    return m
