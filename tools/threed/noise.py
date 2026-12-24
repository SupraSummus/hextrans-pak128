"""Noise in whole numbers, so that every CPU makes the same of it.

A texture starts as `white` noise on a grid that repeats, is smeared into
streaks or blotches with `box`, and brought to a known contrast with
`to_one`.
"""

from __future__ import annotations

import math

import numpy as np

# The rms of a field after `to_one`.
ONE = 256


def white(xs: np.ndarray, ys: np.ndarray, key: int) -> np.ndarray:
    """A random number in [-128, 128) for each point, different by `key`."""
    h = (xs.astype(np.uint32) * np.uint32(0x9E3779B1)
         ^ ys.astype(np.uint32) * np.uint32(0x85EBCA6B)
         ^ np.uint32(key * 0xC2B2AE35 & 0xFFFFFFFF))
    for mul in (0x27D4EB2D, 0x165667B1):
        h ^= h >> np.uint32(15)
        h *= np.uint32(mul)
    h ^= h >> np.uint32(13)
    return (h & np.uint32(0xFF)).astype(np.int64) - 128


def box(field: np.ndarray, width: int, height: int) -> np.ndarray:
    """Sum of the `width` by `height` points round each, across the
    borders."""
    for axis, size in ((1, width), (0, height)):
        field = sum(np.roll(field, k - size // 2, axis) for k in range(size))
    return field


def to_one(field: np.ndarray) -> np.ndarray:
    """`field` with mean 0 and rms `ONE`."""
    field = field * field.size - field.sum()
    rms = math.isqrt(sum(int(v) ** 2 for v in field.flat) // field.size)
    return field * ONE // rms
