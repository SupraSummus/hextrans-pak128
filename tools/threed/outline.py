"""Places on the ground: those of the original, and how far a point lies
from a line."""
from __future__ import annotations

import numpy as np


def from_original(x, y):
    """`(s, p)` of what stands `x` px right of the middle of the original's
    square and `y` px above it."""
    d, t = x / 51.6, -y / 25.4
    return (t - d) / 2, (t + d) / 2


def distance(line, s, p):
    """Distance from the nearest point of `line`."""
    near = np.full(len(s), np.inf)
    for (s0, p0), (s1, p1) in zip(line, line[1:]):
        ds, dp = s1 - s0, p1 - p0
        t = np.clip(((s - s0) * ds + (p - p0) * dp) / (ds * ds + dp * dp), 0, 1)
        near = np.minimum(near, np.hypot(s - s0 - t * ds, p - p0 - t * dp))
    return near


def depth(outline, s, p):
    """Distance from the closed `outline`, negative outside of it."""
    line = [*outline, outline[0]]
    inside = np.zeros(len(s), bool)
    for (s0, p0), (s1, p1) in zip(line, line[1:]):
        if p1 != p0:
            inside ^= ((p0 > p) != (p1 > p)) & (
                s < s0 + (p - p0) * (s1 - s0) / (p1 - p0))
    return np.where(inside, 1, -1) * distance(line, s, p)
