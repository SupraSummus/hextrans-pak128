"""What the walls of a pak128 building are painted with, for `measure`: the
colour of a surface, the windows in it, and what else stands out, such as
a door, a sign or a shop front.
"""
from __future__ import annotations

import copy
import warnings
from typing import NamedTuple

import numpy as np

SIDES = "SWNE"          # of a building, `S` its front
BIN = 1 / 64            # of a wall: about a pixel
WHITE = 340             # shows as 255 on a wall, which gets 3/4 of the light
                        # at most, in pak128's view and on the hex
PANEL = 2500            # what a panel must explain: 25 pixels of 100
GRID = 1500             # and a grid of windows,
RUN = 300               # besides this for each of its rows and columns
UNSEEN = -2             # what a window gains where the wall is hidden
ODD = 25                # how far from the wall's a colour is a window's
SLIGHT, STARK = 45, 160  # what sets the least off from a wall, and glass
TALL = 13               # bins, a window at most: no column of glass
STOREYS = 8, 20          # bins, how high one may be, and
ALIKE = 0.88            # how much liker they are than other rows
REGULAR = 1.12          # how much worse windows on every storey may fit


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


def common_colour(rgb) -> np.ndarray:
    """The one that most of `rgb` are near to: not a mixture of the light
    and the dark side of a frame."""
    some = rgb[::max(1, len(rgb) // 40)]
    near = np.abs(rgb[:, None] - some).sum(-1) < 75
    return rgb[near[:, near.sum(0).argmax()]].mean(0)


def common_colours(grid, m) -> np.ndarray:
    """The commonest colour of each column of `grid` in the bins `m`."""
    out = np.zeros(grid.shape[1:])
    for j in np.flatnonzero(m.any(0)):
        out[j] = common_colour(grid[m[:, j], j])
    return out


def rgb_of(colours) -> list[int]:
    """The paint that has the `(rgb, light, weight)` best."""
    up = sum(w * k * np.asarray(c) for c, k, w in colours)
    c = up / sum(w * k * k for _, k, w in colours)
    return [int(round(v)) for v in c * min(1, WHITE / max(c.max(), 1))]


class Wall:
    """A wall's pixels, `rgb` at `(u, z)`, in bins."""

    def __init__(self, u, z, rgb, colour, light: float):
        self.i, self.j = (z / BIN).astype(int), (u / BIN).astype(int)
        self.rgb, self.colour = rgb, colour
        self.light, self.times, self.slight = light, 1, SLIGHT
        self.shape = self.i.max(initial=0) + 1, self.j.max(initial=0) + 1
        self.count = np.zeros(self.shape)
        np.add.at(self.count, (self.i, self.j), 1)
        self.odd = self.off(rgb, colour)
        self.grid = self.mean(rgb)      # by row and column

    def storey(self) -> "tuple[Wall, float, int] | None":
        """One storey of the wall, as most of them are, if they are alike;
        how many bins high it is, and where the lowest begins, between
        two rows of windows."""
        n, rows = self.shape[0], np.arange(self.shape[0])
        seen = self.count > 0

        def unlike(k: int) -> float:
            both = seen[k:] & seen[:-k]
            far = np.abs(self.grid[k:] - self.grid[:-k]).sum(-1)
            return np.minimum(far, 200)[both].mean() if both.any() else 200
        highs = np.arange(STOREYS[0], min(STOREYS[1], n / 2.7), 0.1)
        if not len(highs):
            return None
        far = np.array([np.mean([unlike(round(k * h)) for k in range(
            1, min(4, int((n - 4) / h)) + 1)]) for h in highs])
        if far.min() > ALIKE * np.median(far):
            return None
        high = highs[np.argmax(far < far.min() + 0.15 * np.ptp(far))]
        near = np.abs(highs - high) < 0.6
        high = highs[near][far[near].argmin()]
        step = (rows % high).astype(int)
        dark = np.array([np.clip(self.colour.sum() - self.grid[step == k]
                                 .sum(-1), 0, None)[seen[step == k]].mean()
                         for k in range(int(high))])
        # The middle of the brightest rows, between those of the windows.
        first = int(np.argmin(dark + np.roll(dark, 1) + np.roll(dark, -1)))
        starts = first + high * np.arange(-1, n / high)
        at = np.round(starts).astype(int)[:, None] + np.arange(int(high))
        ok = (at >= 0) & (at < n)
        grid = np.where((ok[..., None] & seen[at.clip(0, n - 1)])[..., None],
                        self.grid[at.clip(0, n - 1)], np.nan)
        one = copy.copy(self)
        one.count = (~np.isnan(grid[..., 0])).sum(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            one.grid = np.nan_to_num(np.nanmedian(grid, 0))
        one.shape, one.times = one.count.shape, len(at)
        return one, high, first

    def off(self, rgb, colour):
        """How much of another colour than the wall's."""
        return np.clip(np.abs(rgb - colour).sum(-1) - self.slight, 0, 150)

    def mean(self, v) -> np.ndarray:
        """Of the pixels in each bin."""
        out = np.zeros(self.shape + v.shape[1:])
        np.add.at(out, (self.i, self.j), v)
        n = np.maximum(self.count, 1)
        return out / (n[..., None] if v.ndim > 1 else n)

    def paint(self, m) -> list[int] | None:
        """What is not wall in the pixels `m`."""
        m = m & (self.odd > 0)
        return rgb_of([(common_colour(self.rgb[m]), self.light, 1)]) \
            if m.any() else None


class Grid(NamedTuple):
    """The windows of a wall, where `rows` and `cols`, runs of bins, cross;
    or, all over them, the bars of a glass front.  `kind` is "frame" for
    windows with a rim of one colour, "panes" for those with a colour for
    each of their columns, and "bars".  `gain` is how much nearer to the
    original they bring the wall, less a price for each run."""
    gain: float
    rows: list
    cols: list
    kind: str

    def masks(self, shape):
        """The bins of each colour: the rims of the windows and their
        glass, or the bars alone."""
        deep = [inside(np.arange(n), spans)[0]
                for n, spans in zip(shape, (self.rows, self.cols))]
        if self.kind == "bars":
            return ((deep[0][:, None] >= 0) | (deep[1] >= 0)),
        deep = np.minimum(deep[0][:, None], deep[1])
        return deep == 0, deep > 0


def inside(v, spans):
    """How many bins from the nearer edge of its span, or -1; and where in
    its width."""
    deep, at = np.full(len(v), -1), np.zeros(len(v))
    for a, b in spans:
        m = (v >= a) & (v < b)
        deep[m] = np.minimum(v[m] - a, b - 1 - v[m])
        at[m] = np.abs((v[m] + 0.5 - a) / (b - a) - 0.5)
    return deep, at


def best_runs(edge, middle, least: int, most: int
              ) -> list[tuple[int, int]]:
    """The runs of `least` to `most` bins, one apart at least, that gain the
    most: the bins at the two ends of a run gain `edge`, those between
    `middle`."""
    n = len(edge)
    total = np.r_[0.0, np.cumsum(middle)]
    best, runs = np.zeros(n + 2), [[]] * (n + 2)    # up to a bin, and a gap
    for b in range(1, n + 1):
        best[b + 1], runs[b + 1] = best[b], runs[b]
        a = np.arange(max(0, b - most), b - least + 1)
        if not len(a):
            continue
        ends = np.where(b - a > 1, edge[a] + edge[b - 1]
                        + total[b - 1] - total[np.minimum(a + 1, b - 1)],
                        edge[a])
        gain = best[a] + ends - RUN
        k = int(gain.argmax())
        if gain[k] > best[b + 1]:
            best[b + 1], runs[b + 1] = gain[k], runs[a[k]] + [(int(a[k]), b)]
    return runs[n + 1]


def panes(wall: Wall, g: Grid) -> list[list]:
    """`[from, to, colour]` in bins, the stripes of like colour in the columns
    of a grid."""
    rows = inside(np.arange(wall.shape[0]), g.rows)[0] >= 0
    out = []
    for a, b in g.cols:
        for j in range(a, b):
            seen = rows & (wall.count[:, j] > 0)
            if not seen.any():
                continue
            colour = common_colour(wall.grid[seen, j])
            if out and out[-1][1] == j and np.abs(
                    out[-1][2] - colour).sum() < 90:
                c, _, was = out[-1]
                out[-1] = [c, j + 1, (was * (j - c) + colour) / (j + 1 - c)]
            else:
                out.append([j, j + 1, colour])
    return out


def grid_of(wall: Wall, free, kind: str) -> Grid:
    """The best grid that any row of the wall leads to: in turns the best
    columns for the rows, the rows for them, and the colours of both."""
    bars = kind == "bars"
    was = np.where(free, wall.off(wall.grid, wall.colour), 0)
    shape, sizes = was.shape, (1, 3) if bars else (2, 99)
    tall = sizes if bars else (
        2, min(TALL, shape[0] - 2 * (wall.times > 1)))

    def gains(colour):
        return wall.times * np.where(
            free, was - wall.off(wall.grid, colour), UNSEEN)

    def colours(g: Grid):
        """What each bin gains in the colour of a rim and of a glass."""
        if kind == "panes":
            rows = (inside(np.arange(shape[0]), g.rows)[0] >= 0)[:, None]
            of = common_colours(wall.grid, rows & (wall.count > 0))
            return (gains(of),) * 2
        out = []
        for m in g.masks(shape):
            m = m & (was > 0)
            out.append(gains(common_colour(wall.grid[m])) if m.any()
                       else np.zeros(shape))
        rim, glass = out[0], out[-1]
        on = g.masks(shape)[0]
        return (rim if rim[on].sum() > glass[on].sum() else glass), glass

    def across(spans, rim, glass, n, sizes):
        """The best runs of the other axis for the `spans` of this one."""
        deep = inside(np.arange(n), spans)[0]
        if bars:
            rest = rim[deep < 0].sum(0)
            return best_runs(rest, rest, *sizes)
        return best_runs(rim[deep >= 0].sum(0),
                         rim[deep == 0].sum(0) + glass[deep > 0].sum(0),
                         *sizes)
    best, tried = Grid(0.0, [], [], kind), set()
    for k in range(1) if bars else range(0, shape[0] - 3, 3):
        rim = glass = wall.times * np.where(free, was - ODD, UNSEEN)
        rows = [] if bars else [(k, k + 4)]
        for step in range(6):
            cols = across(rows, rim, glass, shape[0], sizes)
            rows = across(cols, rim.T, glass.T, shape[1], tall)
            g = Grid(0.0, rows, cols, kind)
            if step == 0 and (key := (*rows, None, *cols)) in tried \
                    or not (rows or bars) or not (cols or bars) \
                    or not (rows or cols):
                break
            if step == 0:
                tried.add(key)
            rim, glass = colours(g)
            gain = sum(v[m].sum() for v, m in zip((rim, glass),
                                                  g.masks(shape))) \
                - RUN * (len(rows) + (len(cols) if kind != "panes"
                                      else len(panes(wall, g))))
            if gain > best.gain:
                best = g._replace(gain=gain)
    return best


def windows(wall: Wall) -> list[dict]:
    """What `found` finds, but for what no view shows the colour of."""
    return [g for g in found(wall)
            if any(g.get(k) for k in ("glass", "panes", "bars"))]


def found(wall: Wall) -> list[dict]:
    """The windows of a wall, as grids of columns and rows: those that
    every storey has and what else there is, unless some that do not look
    for storeys come much closer."""
    if len(wall.rgb) < 60 or wall.shape[0] < 8 or wall.shape[1] < 6:
        return []
    kinds, free = ("frame", "panes", "bars"), wall.count > 0
    out = [described(wall, g) for g in grids(wall, free, kinds, 3)]
    if (one := wall.storey()) is None or out and "bars" in out[0]:
        return out
    same = []
    for g in repeated(wall, *one):
        same.append(described(wall, g))
        free = free & ~np.any(g.masks(wall.shape), 0)
    same += [described(wall, g) for g in grids(wall, free, kinds,
                                               4 - len(same))]
    return same if amiss(wall, same) < REGULAR * amiss(wall, out) else out


def repeated(wall: Wall, one: Wall, high: float, first: int) -> list[Grid]:
    """The windows of the storey `one` on all of them: the glass and what
    else is stark first, so that it does not merge with the ornaments."""
    stark, free, some = copy.copy(one), one.count > 0, []
    stark.slight = STARK
    for look, most in ((stark, 2), (one, 4)):
        for g in grids(look, free, ("frame", "panes"), most - len(some)):
            free = free & ~np.any(g.masks(one.shape), 0)
            some.append(g)
    out = []
    for g in some:
        rows = sorted((a + at, b + at) for at in (
            round(first + k * high) for k in range(-1, one.times))
            for a, b in g.rows if a + at >= 0 and b + at <= wall.shape[0])
        if rows:
            out.append(g._replace(rows=rows))
    return out


def amiss(wall: Wall, some: list[dict]) -> float:
    """How far from the wall's its colours are with these windows."""
    shown = np.tile(wall.colour, (*wall.shape, 1))
    for g in some:
        (up, _), (along, at) = (
            inside(np.arange(n), [(round(v[0] / BIN), round(v[1] / BIN))
                                  for v in g[k]])
            for n, k in zip(wall.shape, ("rows", "cols")))
        up = up[:, None]
        if "bars" in g:
            if g["bars"]:
                shown[(up >= 0) | (along >= 0)] = np.multiply(
                    g["bars"], wall.light)
            continue
        deep = np.minimum(up, along)
        for a, b, colour in g.get("panes", ()):
            j = np.arange(wall.shape[1])
            shown[(deep >= 0) & (j >= round(a / BIN))
                  & (j < round(b / BIN))] = np.multiply(colour, wall.light)
        for k, m in (("glass", deep >= 0), ("shutters", (deep >= 0)
                                            & (at > 0.3)),
                     ("frame", deep == 0)):
            if g.get(k):
                shown[m] = np.multiply(g[k], wall.light)
    off = np.minimum(np.abs(wall.grid - shown).sum(-1), 200)
    return float(off[wall.count > 0].sum())


def grids(wall: Wall, free, kinds, most: int) -> list[Grid]:
    out = []
    while len(out) < most:
        g = max((grid_of(wall, free, k) for k in kinds),
                key=lambda g: g.gain)
        if g.gain < GRID:
            break
        out.append(g)
        free = free & ~np.any(g.masks(wall.shape), 0)
    return out


def described(wall: Wall, g: Grid) -> dict:
    out = {k: [[round(BIN * a, 3), round(BIN * b, 3)] for a, b in v]
           for k, v in (("cols", g.cols), ("rows", g.rows))}
    (up, _), (along, at) = inside(wall.i, g.rows), inside(wall.j, g.cols)
    if g.kind == "panes":
        return out | {"panes": [
            [round(BIN * a, 3), round(BIN * b, 3),
             rgb_of([(c, wall.light, 1)])] for a, b, c in panes(wall, g)]}
    if g.kind == "bars":
        return out | {"bars": wall.paint((up >= 0) | (along >= 0))}
    deep = np.minimum(up, along)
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


def panels(wall: Wall, grids: list[dict]) -> list:
    """What else stands out of a wall, beside its windows: up to four
    rectangles of a colour, `[from, to, low, high, colour]`, the plainest
    first."""
    if len(wall.rgb) < 60 or min(wall.shape) < 3:
        return []
    rgb, seen, left = wall.grid, wall.count > 0, wall.mean(wall.odd)
    free = np.ones(wall.shape, bool)
    for grid in grids:
        rows, cols = (np.zeros(n, bool) for n in wall.shape)
        for m, spans in ((rows, grid["rows"]), (cols, grid["cols"])):
            for a, b in spans:
                m[round(a / BIN):round(b / BIN)] = True
        if "bars" in grid:
            free[rows] = free[:, cols] = False
        else:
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


def unseen(walls: dict[str, list], lengths: dict[str, float]) -> dict:
    """The windows of each side, those of a side no view shows after the
    one opposite, or else a neighbour: as many to its length."""
    out = {k: w for k, w in walls.items() if w}
    for k, side in enumerate(SIDES):
        if side in walls:
            continue
        for turn in (2, 1, 3):
            like = SIDES[(k + turn) % 4]
            if walls.get(like):
                out[side] = [stretched(g, lengths[like], lengths[side])
                             for g in walls[like]]
                break
    return out


def stretched(grid: dict, was: float, new: float) -> dict:
    """A grid of a wall `was` long for one that is `new`: windows as wide,
    evenly spread, in the same part of the wall."""
    if "panes" in grid:
        # Wider or narrower, so that the panes stay side by side.
        k = new / was
        return grid | {
            "cols": [[round(a * k, 3), round(b * k, 3)]
                     for a, b in grid["cols"]],
            "panes": [[round(a * k, 3), round(b * k, 3), c]
                      for a, b, c in grid["panes"]]}
    cols = grid["cols"]
    if abs(was - new) < BIN or not cols:
        return grid
    a, b = cols[0][0] * new / was, cols[-1][1] * new / was
    n = max(1, round(len(cols) * new / was))
    half = min(sum(d - c for c, d in cols) / len(cols), (b - a) / n) / 2
    a, b = a + half, b - half
    return grid | {"cols": [
        [round((a + b) / 2 + (b - a) * ((i + 0.5) / n - 0.5)
               * (n / max(n - 1, 1)) + q, 3) for q in (-half, half)]
        for i in range(n)]}
