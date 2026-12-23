"""What the walls of a pak128 building are painted with, for `measure`: the
colour of a surface, the windows in it, and what else stands out, such as
a door, a sign or a shop front.
"""
from __future__ import annotations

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
STOREY = 0.1904         # of pak128, and
STEPS = 12              # the rows it is folded into
OPEN = 40               # how much more another colour than beside it an
                        # opening is, seen in all buildings at once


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
        self.light = light
        self.shape = self.i.max(initial=0) + 1, self.j.max(initial=0) + 1
        self.count = np.zeros(self.shape)
        np.add.at(self.count, (self.i, self.j), 1)
        self.odd = self.off(rgb, colour)
        self.grid = self.mean(rgb)      # by row and column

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

    def gains(colour):
        return np.where(free, was - wall.off(wall.grid, colour), UNSEEN)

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

    def across(spans, rim, glass, n):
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
        rim = glass = np.where(free, was - ODD, UNSEEN)
        rows = [] if bars else [(k, k + 4)]
        for step in range(6):
            cols = across(rows, rim, glass, shape[0])
            rows = across(cols, rim.T, glass.T, shape[1])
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
    """The windows of a wall: up to three grids of columns and rows,
    the one that explains the most first."""
    out = []
    if len(wall.rgb) < 60 or wall.shape[0] < 8 or wall.shape[1] < 6:
        return out
    free = wall.count > 0
    while len(out) < 3:
        g = max((grid_of(wall, free, k) for k in ("frame", "panes", "bars")),
                key=lambda g: g.gain)
        if g.gain < GRID:
            break
        out.append(described(wall, g))
        free = free & ~np.any(g.masks(wall.shape), 0)
    return out


# --- Buildings that are alike -------------------------------------------------

class Opening(NamedTuple):
    """The bins `a` to `b` of a wall, from `low` to `high` in storeys over the
    floor of each; or of a staircase all the way up."""
    a: int
    b: int
    low: float
    high: float
    stairs: bool


def folded(walls: list[Wall]) -> tuple[np.ndarray, np.ndarray]:
    """How far from the wall's the colours are, a storey of them on average,
    by its step and the column, and how often each was seen.  Not of the
    ground floor and the top one."""
    n = max(w.shape[1] for w in walls)
    total, seen = np.zeros((STEPS, n)), np.zeros((STEPS, n))
    for w in walls:
        z = (np.arange(w.shape[0]) + 0.5) * BIN / STOREY
        m = (z >= 1) & (z < int(w.shape[0] * BIN / STOREY + 0.1))
        step = (z % 1 * STEPS).astype(int)[m]
        k = w.shape[1]
        off = np.minimum(unlike(w), 200)
        np.add.at(total[:, :k], step, (off * (w.count > 0))[m])
        np.add.at(seen[:, :k], step, (w.count > 0)[m])
    return total / np.maximum(seen, 1), seen


def unlike(wall: Wall) -> np.ndarray:
    """How far each bin is from the colour that the wall has at that step of
    a storey, in the shade of a balcony another one than above it."""
    step = ((np.arange(wall.shape[0]) + 0.5) * BIN / STOREY % 1
            * STEPS).astype(int)
    out = np.zeros(wall.shape)
    for k in range(STEPS):
        rgb, m = wall.grid[step == k], wall.count[step == k] > 0
        if m.any():
            far = np.abs(rgb - wall.colour).sum(-1)
            near = rgb[m][far[m] <= np.quantile(far[m], 0.4)]
            out[step == k] = np.abs(rgb - common_colour(near)).sum(-1)
    return out


def openings(walls: list[Wall]) -> list[Opening]:
    """The windows and doors that the same wall of many buildings has on each
    storey.  A window is open at breast height, which is round the end of
    pak128's storey, a balcony door also lower."""
    odd, seen = folded(walls)

    def band(*steps):
        steps = np.array(steps)
        n = seen[steps].sum(0)
        return np.where(n, (odd * seen)[steps].sum(0) / np.maximum(n, 1), -1)
    window, door, sill = band(10, 11, 0, 1), band(7, 8), band(4, 5)

    def runs(v):
        if not (v >= 0).any():
            return []
        high = v > np.percentile(v[v >= 0], 20) + OPEN
        edge = np.flatnonzero(np.diff(np.r_[0, high, 0]))
        return [(a, b) for a, b in edge.reshape(-1, 2) if 5 <= b - a <= 14]

    def tall(a, b, *steps):
        """How far up and down from `steps` the columns stand out."""
        v = np.where(seen[:, a:b].sum(1), odd[:, a:b].mean(1), 0)
        rest = np.delete(odd, np.s_[a:b], 1).mean(1)
        low, high = steps
        while low > high - STEPS + 1 and v[(low - 1) % STEPS] \
                > rest[(low - 1) % STEPS] + OPEN / 2 and low > 5:
            low -= 1
        while high < 17 and v[high % STEPS] > rest[high % STEPS] + OPEN / 2:
            high += 1
        return low / STEPS, high / STEPS
    out = []
    for a, b in runs(door):
        same = (door - sill)[a:b][sill[a:b] >= 0]
        stairs = len(same) > 7 and np.abs(same).max() < 24
        out.append(Opening(a, b, *tall(a, b, 7, 9), stairs))
    for a, b in runs(window):
        if all(b <= o.a or a >= o.b for o in out):
            out.append(Opening(a, b, *tall(a, b, 11, 13), False))
    return out


def repeated(wall: Wall, some: list[Opening]) -> list[dict]:
    """The grids of a wall that has the openings `some`, each in the colours
    and on the storeys where this wall shows them."""
    off = unlike(wall)
    seen, height = wall.count > 0, wall.shape[0] * BIN
    out = []
    for o in some:
        if o.b > wall.shape[1]:
            continue
        cols = np.s_[o.a:o.b]
        if o.stairs:
            at = np.flatnonzero((off * seen)[:, cols].sum(1)
                                > 60 * np.maximum(seen[:, cols].sum(1), 3))
            rows = [(at[0], at[-1] + 1)] if len(at) else []
        else:
            rows = []
            for k in range(int(height / STOREY) + 1):
                a, b = (round((k + v) * STOREY / BIN) for v in o[2:4])
                a = max(a, 0)
                if b > wall.shape[0] or b - a < 4:
                    continue
                m = seen[a:b, cols]
                if not m.any() or off[a:b, cols][m].mean() > 45:
                    rows.append((a, b))
        if not rows:
            continue
        g = Grid(0.0, rows, [(o.a, o.b)], "panes")
        if stripes := described(wall, g):
            out.append(stripes)
    # Those of the same rows are one grid.
    grids = {}
    for g in out:
        one = grids.setdefault(str(g["rows"]), g)
        if one is not g:
            one["cols"] += g["cols"]
            one["panes"] += g["panes"]
    return list(grids.values())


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
