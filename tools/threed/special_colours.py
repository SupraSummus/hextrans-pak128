"""The colours the engine treats apart, `image_t::rgbtab` in its
`descriptor/image.cc`: it swaps the player ramps for the owner's colours
and keeps or lights the others at night, each by its exact RGB."""
from __future__ import annotations

from functools import lru_cache

import numpy as np


def _rgb(*codes: int):
    return tuple((c >> 16, c >> 8 & 255, c & 255) for c in codes)


# The two colours of the owner, eight steps each from dark to light.
PLAYER = OWNER, SECOND = (
    _rgb(0x244B67, 0x395E7C, 0x4C7191, 0x6084A7,
         0x7497BD, 0x88ABD3, 0x9CBEE9, 0xB0D2FF),
    _rgb(0x7B5803, 0x8E6F04, 0xA18605, 0xB49D07,
         0xC6B408, 0xD9CB0A, 0xECE20B, 0xFFF90D),
)
# Greys that do not darken at night, and windows and lamps that are lit.
GREYS = _rgb(0x6B6B6B, 0x9B9B9B, 0xB3B3B3, 0xC9C9C9, 0xDFDFDF)
WINDOW, WINDOW_BLUE, WINDOW_LILAC, WINDOW_GREY = _rgb(
    0x57656F, 0x7F9BF1, 0xC1B1D1, 0x4D4D4D)
LAMP_YELLOW, LAMP_RED, LAMP_GREEN, LAMP_WHITE, LAMP_PURPLE, LAMP_BLUE = _rgb(
    0xFFFF53, 0xFF211D, 0x01DD01, 0xE3E3FF, 0xFF017F, 0x0101FF)
LAMPS = (WINDOW, WINDOW_BLUE, LAMP_YELLOW, LAMP_RED, LAMP_GREEN, *GREYS,
         LAMP_WHITE, WINDOW_LILAC, WINDOW_GREY, LAMP_PURPLE, LAMP_BLUE)
WINDOWS = WINDOW, WINDOW_BLUE, WINDOW_LILAC, WINDOW_GREY
SPECIAL = frozenset(LAMPS + OWNER + SECOND)
TRANSPARENT = (231, 255, 255)


def _number(rgb) -> np.ndarray:
    """Colours `(..., 3)` as whole numbers, quick to compare."""
    return np.asarray(rgb) @ (1 << 16, 1 << 8, 1)


def among(rgb, colours) -> np.ndarray:
    """Which rows of `rgb` are one of the `colours`."""
    return np.isin(_number(rgb), [_number(c) for c in colours])


def grained(rgb, k):
    """One colour, or a row for each `k`, times it, unless `SPECIAL`."""
    rgb = np.asarray(rgb, float)
    return np.where(among(rgb, SPECIAL)[..., None], rgb, rgb * k[:, None])


def lit(colour, factor: float):
    """`colour` in light of `factor`: a player colour takes the step of
    its ramp nearest to it, a lamp or window stays as it is, and no other
    colour turns into a special one."""
    return _lit(tuple(colour), factor)


def shade(colour, k):
    """`colour` times `k`; one of the owner's stays the owner's."""
    if tuple(colour) in OWNER + SECOND:
        return lit(colour, k)
    return tuple(int(c * k) for c in colour)


def put_back(rgb: np.ndarray, paint: np.ndarray) -> np.ndarray:
    """The pixels `rgb` of what is painted `paint`: where that is one of
    the `SPECIAL`, `lit` as bright as they are.  Nothing else comes out in
    one, nor does a grain that only rounds to it."""
    whole = (paint == paint.clip(0, 255).astype(np.uint8)).all(-1)
    bare = np.where(whole, _number(paint), -1)
    bright = rgb.sum(-1, dtype=int)
    out = rgb.copy()
    out[among(rgb, SPECIAL), 2] -= 1
    for colour in SPECIAL:
        at = bare == _number(colour)
        for light in np.unique(bright[at]):
            out[at & (bright == light)] = lit(
                colour, int(light) / sum(colour))
    return out


def dull(colour) -> tuple:
    """`colour` as mere paint: a hair off if it is a special one."""
    r, g, b = colour
    return (r, g, b - 1 if b else 1) \
        if (r, g, b) in SPECIAL or (r, g, b) == TRANSPARENT else (r, g, b)


@lru_cache(1 << 16)
def _lit(colour: tuple, factor: float):
    colour = tuple(int(c) for c in colour)
    for ramp in PLAYER:
        if colour in ramp:
            want = sum(colour) * factor
            return min(ramp, key=lambda c: abs(sum(c) - want))
    if colour in LAMPS:
        return colour
    return dull(min(255, max(0, int(c * factor + 0.5))) for c in colour)
