"""What the walls of a pak128 building are painted with, for `measure`: the
colour of a surface and the windows in it.
"""
from __future__ import annotations

import numpy as np

SIDES = "SWNE"          # of a building, `S` its front
BIN = 1 / 64            # of a wall: about a pixel


def main_colour(rgb) -> np.ndarray:
    """What most of a surface is painted, a little brighter than its
    median: what breaks it up is shadows and windows."""
    order = np.argsort(rgb.sum(1), kind="stable")
    n = len(rgb)
    c = rgb[order[n // 2:n * 3 // 4 + 1]].mean(0)
    for _ in range(3):
        near = np.abs(rgb - c).sum(1) < 75
        if near.any():
            c = rgb[near].mean(0)
    return c


def rgb_of(colours) -> list[int]:
    """The paint that has the `(rgb, light, weight)` best."""
    up = sum(w * k * np.asarray(c) for c, k, w in colours)
    c = up / sum(w * k * k for _, k, w in colours)
    return [int(round(v)) for v in c * min(1, 255 / max(c.max(), 1))]


def runs(v) -> list[tuple[int, int]]:
    """Where `v` is true, as `(from, to)`."""
    edges = np.flatnonzero(np.diff(np.r_[False, v, False]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def bands(v) -> np.ndarray:
    """Which bins of a profile stand out, a pane's bars closed."""
    high = v > 0.4 * v.max()
    high[1:-1] |= high[:-2] & high[2:]
    return high


def windows(u, z, rgb, wall, light: float) -> dict | None:
    """The windows of a wall, `rgb` its pixels at `(u, z)`: columns and
    rows that cross where it has another colour.  Each is what differs
    from the rest of the other, which leaves out plinths, eaves and
    corners."""
    i, j = (z / BIN).astype(int), (u / BIN).astype(int)
    if len(u) < 60 or i.max() < 7 or j.max() < 5:
        return None
    odd = np.clip(np.abs(rgb - wall).sum(1) - 45, 0, 150)
    n, grid = np.zeros((2, i.max() + 1, j.max() + 1))
    np.add.at(n, (i, j), 1)
    np.add.at(grid, (i, j), odd)
    seen = n > 0
    grid /= np.maximum(n, 1)

    def differs(there, m, seen):
        """What the rows `there` have more than the others, by column."""
        many = np.stack([seen[k].sum(0) for k in (there, ~there)])
        mean = [m[k].sum(0) for k in (there, ~there)] / np.maximum(many, 1)
        return np.where(many[0] > 0.2 * there.sum(), mean[0] - mean[1], 0)

    def grown(row):
        """`(strength, rows, columns)` of the grid that one row leads to."""
        for _ in range(4):
            col = bands(differs(row, grid, seen))
            row = bands(differs(col, grid.T, seen.T))
        if not row.any() or not col.any():
            return 0.0, row, col
        clear = min(differs(row, grid, seen)[col].mean(),
                    differs(col, grid.T, seen.T)[row].mean())
        return (clear > 25) * clear * seen[np.ix_(row, col)].sum(), row, col
    strength, row, col = max(
        (grown(k == np.arange(len(grid))) for k in range(0, len(grid), 3)),
        key=lambda g: g[0])
    if not strength:
        return None
    rs, cs = runs(row), runs(col)

    def paint(c0, c1):
        """Of the windows from `c0` to `c1` of their width."""
        m = np.zeros(len(u), bool)
        for a, b in rs:
            for c, d in cs:
                at = (j + 0.5 - c) / (d - c)
                m |= (i >= a) & (i < b) & (at >= c0) & (at <= c1)
        m &= odd > 0
        return rgb_of([(np.average(rgb[m], 0, odd[m]), light, 1)]) \
            if m.any() else None
    out = {"cols": [[round(BIN * a, 3), round(BIN * b, 3)] for a, b in cs],
           "rows": [[round(BIN * a, 3), round(BIN * b, 3)] for a, b in rs]}
    glass, shutters = paint(0.25, 0.75), paint(0, 0.2)
    out["glass"] = glass or shutters
    if glass and shutters and np.abs(np.subtract(glass, shutters)).sum() > 90:
        out["shutters"] = shutters
    return out


def unseen(walls: dict[str, dict | None], lengths: dict[str, float]) -> dict:
    """The windows of each side, those of a side no view shows after the
    one opposite, or else a neighbour: as many to its length."""
    out = {k: w for k, w in walls.items() if w}
    for k, side in enumerate(SIDES):
        if side in walls:
            continue
        for turn in (2, 1, 3):
            like = SIDES[(k + turn) % 4]
            if walls.get(like):
                was, new = lengths[like], lengths[side]
                cols = walls[like]["cols"]
                n = max(1, round(len(cols) * new / was))
                half = sum(b - a for a, b in cols) / len(cols) / 2
                out[side] = walls[like] | {"cols": [
                    [round((c + 0.5) * new / n + q, 3) for q in (-half, half)]
                    for c in range(n)]}
                break
    return out
