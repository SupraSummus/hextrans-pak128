"""What the walls of a pak128 building are painted with, for `measure`: the
colour of a surface, the windows in it, and what else stands out, such as
a door, a sign or a shop front.
"""
from __future__ import annotations

import numpy as np

SIDES = "SWNE"          # of a building, `S` its front
BIN = 1 / 64            # of a wall: about a pixel
PANEL = 2500            # what a panel must explain: 25 pixels of 100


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


class Wall:
    """A wall's pixels, `rgb` at `(u, z)`, in bins."""

    def __init__(self, u, z, rgb, colour, light: float):
        self.i, self.j = (z / BIN).astype(int), (u / BIN).astype(int)
        self.rgb, self.colour, self.light = rgb, colour, light
        self.shape = self.i.max(initial=0) + 1, self.j.max(initial=0) + 1
        self.count = np.zeros(self.shape)
        np.add.at(self.count, (self.i, self.j), 1)
        self.odd = self.off(rgb, colour)

    def off(self, rgb, colour):
        """How much of another colour than the wall's."""
        return np.clip(np.abs(rgb - colour).sum(-1) - 45, 0, 150)

    def mean(self, v) -> np.ndarray:
        """Of the pixels in each bin."""
        out = np.zeros(self.shape + v.shape[1:])
        np.add.at(out, (self.i, self.j), v)
        n = np.maximum(self.count, 1)
        return out / (n[..., None] if v.ndim > 1 else n)

    def paint(self, m) -> list[int] | None:
        """What is not wall in the pixels `m`."""
        m = m & (self.odd > 0)
        return rgb_of([(np.average(self.rgb[m], 0, self.odd[m]),
                        self.light, 1)]) if m.any() else None


def windows(wall: Wall) -> dict | None:
    """The windows of a wall: columns and rows that cross where it has
    another colour.  Each is what differs from the rest of the other,
    which leaves out plinths, eaves and corners."""
    if len(wall.rgb) < 60 or wall.shape[0] < 8 or wall.shape[1] < 6:
        return None
    seen, grid = wall.count > 0, wall.mean(wall.odd)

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

    def inside(v, spans):
        """How many bins from the nearer edge of its span, or -1; and
        where in its width."""
        deep, at = np.full(len(v), -1), np.zeros(len(v))
        for a, b in spans:
            m = (v >= a) & (v < b)
            deep[m] = np.minimum(v[m] - a, b - 1 - v[m])
            at[m] = np.abs((v[m] + 0.5 - a) / (b - a) - 0.5)
        return deep, at
    (up, _), (along, at) = inside(wall.i, rs), inside(wall.j, cs)
    deep = np.minimum(up, along)
    out = {"cols": [[round(BIN * a, 3), round(BIN * b, 3)] for a, b in cs],
           "rows": [[round(BIN * a, 3), round(BIN * b, 3)] for a, b in rs]}
    frame, glass, shutters = (wall.paint(m) for m in (
        deep == 0, (deep > 0) & (at <= 0.25), (deep >= 0) & (at >= 0.3)))
    out["glass"] = glass or frame
    if differ(glass, frame, 45):
        out["frame"] = frame
    if differ(glass, shutters, 90) and not differ(frame, shutters, 60):
        out["shutters"] = shutters
    return out


def differ(a, b, much: float) -> bool:
    return a is not None and b is not None \
        and np.abs(np.subtract(a, b)).sum() > much


def panels(wall: Wall, grid: dict | None) -> list:
    """What else stands out of a wall, beside its windows: up to four
    rectangles of a colour, `[from, to, low, high, colour]`, the plainest
    first."""
    if len(wall.rgb) < 60 or min(wall.shape) < 3:
        return []
    rgb, seen, left = wall.mean(wall.rgb), wall.count > 0, wall.mean(wall.odd)
    free = np.ones(wall.shape, bool)
    if grid:
        rows, cols = (np.zeros(n, bool) for n in wall.shape)
        for m, spans in ((rows, grid["rows"]), (cols, grid["cols"])):
            for a, b in spans:
                m[round(a / BIN):round(b / BIN)] = True
        free[np.ix_(rows, cols)] = False
    out = []
    while len(out) < 4:
        best, tried = (PANEL, None, None), []
        left *= free & seen
        for k in np.argsort(-left.ravel(), kind="stable")[::7][:60]:
            colour = rgb.reshape(-1, 3)[k]
            if left.ravel()[k] < 60 or any(
                    np.abs(colour - c).sum() < 40 for c in tried):
                continue
            tried.append(colour)
            alike = free & seen & (np.abs(rgb - colour).sum(-1) < 75)
            gain, box = largest(np.where(alike, left, -100 * seen))
            if gain > best[0]:
                a, b, c, d = box
                best = gain, box, rgb[a:b, c:d][alike[a:b, c:d]].mean(0)
        _, box, colour = best
        if box is None:
            break
        a, b, c, d = box
        free[a:b, c:d] = False
        out.append([*(round(BIN * v, 3) for v in (c, d, a, b)),
                    rgb_of([(colour, wall.light, 1)])])
    return out


def largest(m) -> tuple[float, tuple[int, int, int, int] | None]:
    """The rectangle `(row, row, column, column)` of the largest sum, two
    bins wide or more."""
    total = np.zeros((len(m) + 1, m.shape[1] + 1))
    total[1:, 1:] = m.cumsum(0).cumsum(1)
    best = 0.0, None
    for a in range(len(m) - 1):
        # Sums of the rows from `a`, up to each later one and column.
        up = total[a + 2:] - total[a]
        low = np.minimum.accumulate(up[:, :-2], 1)
        gain = up[:, 2:] - low
        k = int(gain.argmax())
        if gain.flat[k] > best[0]:
            b, d = divmod(k, gain.shape[1])
            c = int(up[b, :d + 1].argmin())
            best = float(gain.flat[k]), (a, a + b + 2, c, d + 2)
    return best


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
