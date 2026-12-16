"""Lightmap encoding shared across hex pakset bakers.

A pakset *lightmap* is an RGBA cell whose RGB carries a uniform grey
Lambert ramp (`(g, g, g)`) and whose alpha is the covered-pixel mask.
The engine reads it via `descriptor/ground_desc.cc::create_textured_tile`,
which walks the RLE and per-pixel multiplies each 5-bit grey channel
into the matching climate-texture 5-bit channel divided by 16:

    rc = (red5(grey) * red5(texture)) / 16

So `grey5 == 16` is the identity multiplier (~1.0×), `grey5 == 0`
black-outs the pixel, `grey5 == 31` is the brightest peak.

This module owns the grey encoding.  The shading (face → brightness)
lives in `hex_synth.face_brightness`; bakers pass what it returns
through `brightness_to_grey` here, so the rounding, the dither and the
reserved-palette dodge stay in lockstep.
"""
from __future__ import annotations

import numpy as np


# Engine reserved palette (engine `descriptor/image.cc::rgbtab`).  Any
# opaque pixel whose RGB888 matches one of these is encoded by makeobj
# (`descriptor/writer/image_writer.cc::pixrgb_to_pixval`) as a
# special-color PIXVAL `0x8000+i` instead of a normal RGB555.  The
# runtime `create_textured_tile` then mis-reads the `0x80…` bits as
# RGB555 channels, producing a bogus tint that scales with the climate
# texture.  The lightmap's uniform-grey Lambert ramp lands exactly on
# `0x6B6B6B` (= 107) at one brightness level, hence the dodge below.
RGBTAB_RESERVED = frozenset({
    0x244B67, 0x395E7C, 0x4C7191, 0x6084A7,
    0x7497BD, 0x88ABD3, 0x9CBEE9, 0xB0D2FF,
    0x7B5803, 0x8E6F04, 0xA18605, 0xB49D07,
    0xC6B408, 0xD9CB0A, 0xECE20B, 0xFFF90D,
    0x57656F, 0x7F9BF1, 0xFFFF53, 0xFF211D,
    0x01DD01, 0x6B6B6B, 0x9B9B9B, 0xB3B3B3,
    0xC9C9C9, 0xDFDFDF, 0xE3E3FF, 0xC1B1D1,
    0x4D4D4D, 0xFF017F, 0x0101FF,
})


# Ordered dither, offsets within (-0.5, 0.5): the 4x4 pattern runs on
# across tiles, whose cells sit on multiples of 4 px on screen,
# and a brightness of exactly 1.0 stays the identity grey everywhere.
BAYER4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6],
                    [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16.0 - 0.5
_RESERVED = np.array(sorted(RGBTAB_RESERVED), dtype=np.int64)


def brightness_to_grey(brightness, x, y) -> np.ndarray:
    """Encode brightness (1.0 = identity, see
    `hex_synth.face_brightness`) at cell pixels `(x, y)` as `(..., 3)`
    uint8 grey under `create_textured_tile`'s multiplier convention:
    `gray5 = 16 * brightness`, dithered and clamped to 0..31, expanded
    to RGB8 with `(gray5*255 + 15) / 31` rounding.  A grey that is one
    of the reserved palette entries has its blue lowered by 1: makeobj
    would encode the pixel as a special colour, which
    `create_textured_tile` misreads as a bogus tint; the lower blue
    stays in the same RGB555 bucket.
    """
    dither = BAYER4[np.asarray(y) % 4, np.asarray(x) % 4]
    gray5 = np.clip(np.floor(16.0 * np.asarray(brightness) + dither + 0.5),
                    0, 31).astype(np.int64)
    gray8 = (gray5 * 255 + 15) // 31
    rgb = np.stack([gray8, gray8, gray8], axis=-1)
    rgb[..., 2] -= np.isin(gray8 * 0x010101, _RESERVED)
    return rgb.astype(np.uint8)
