"""Measures the trees pak128 drew, for `scene.py` to grow their like.

    python3 -m landscape.trees.hex_trees.measure [--rev COMMIT]

Writes `trees.json`: for each tree and each age and season, in world
units as the eye sees them, `x` to the right of the foot and `z` up:

`h`       height
`stems`   each a line of three points from the ground into the crown,
          and its widths there
`bark`    colours of the stems, dark and light
`leaves`  colours of the crown in equal shares, from dark to light
`clumps`  the crown as discs `(x, z, radius, tone)`: how light the clump
          is among the others, 0 to 9
`grain`   how alike in lightness two pixels of the crown are that lie one
          and three pixels apart: high for soft shades, low for specks
`full`    the share of the clumps that is leaf or twig, not sky

A bare tree (`plants.is_bare`) has instead of the clumps

`boughs`  its boughs and twigs in pixels of the image, the longest first:
          the tone of one, then `x, z` along it, from an earlier one out

A tree that grows by boughs in leaf (`plants.BOUGHS`) has

`left`, `right`  the outline from the foot of the crown to its top
`low`            where the crown begins
`tones`          the tone of its left, middle and right at five heights

The old sheets are read from the commit `REV`, the last one that has
them; the bake reads only the JSON.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import re
from pathlib import Path

import numpy as np

from tools.threed.old_sheets import REV, git, sheet, without_shadow
from tools.threed.render import ELEV, PIXELS_PER_UNIT
from tools.threed.special_colours import TRANSPARENT

from .plants import BOUGHS, BUNDLE, FALLEN, PALMS, SEVERAL, is_bare

HERE = Path(__file__).resolve().parent
CELL = 128
UP = float(PIXELS_PER_UNIT * np.cos(ELEV))      # px a unit of height
ACROSS = float(PIXELS_PER_UNIT)
SHARES = 8          # colours of a crown
MOST = 34           # clumps of a crown
TWIGS = 200         # at most, and pixels of the shortest
SHORTEST = 3
GAP = 3             # pixels between two parts of a twig
SIZES = (0.17, 0.12, 0.08, 0.05)     # radii of them, of its width
# Their shadow is not black: the rows of it, and how far it is from the foot.
COLOURED_SHADOW = {("tree021", "1"): (16, 5), ("tree022", "0"): (8, 4)}
GROUND = 96         # the row of a cell that the engine puts on the ground


def runs(line: np.ndarray, gap: int = 1) -> list[tuple[int, int]]:
    """First and last of each run of set pixels, over gaps up to `gap`."""
    x = np.nonzero(line)[0]
    if not len(x):
        return []
    cut = np.nonzero(np.diff(x) > gap)[0]
    return list(zip([int(v) for v in x[np.r_[0, cut + 1]]],
                    [int(v) for v in x[np.r_[cut, len(x) - 1]]]))


def ends(line: np.ndarray) -> tuple[int, int] | None:
    x = np.nonzero(line)[0]
    return (int(x[0]), int(x[-1])) if len(x) else None


def disc(r: float) -> np.ndarray:
    n = int(r)
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    return x * x + y * y <= r * r + 0.5


def spread(mask: np.ndarray, shape: np.ndarray) -> np.ndarray:
    """How many pixels of `mask` lie under `shape` put on each pixel."""
    n = len(shape) // 2
    big = np.pad(mask.astype(int), n)
    h, w = mask.shape
    return sum(big[y:y + h, x:x + w] for y, x in zip(*np.nonzero(shape)))


def closed(mask: np.ndarray, r: float) -> np.ndarray:
    """`mask` with the gaps narrower than `2 r` filled."""
    d, big = disc(r), np.pad(mask, 8)
    return (spread(spread(big, d) > 0, d) == d.sum())[8:-8, 8:-8]


def cut_out(rgb: np.ndarray, foot: int, bush: bool, lying: bool,
            ) -> tuple[np.ndarray, int]:
    """`(what is tree, column of its foot)`.  A shadow is a chequer of
    black, or solid and dark to the right of the trunk and of all that is
    coloured; there it may not reach further than the tree does to the
    left."""
    any_ = (rgb != TRANSPARENT).any(-1)
    drawn = without_shadow(rgb, any_)
    drawn[foot:] = False
    if lying:           # the stump is its left end
        return drawn, min(e[0] for line in drawn[foot - 14:foot]
                          if (e := ends(line))) + 4
    # the four narrowest of the lowest rows, above the roots
    low = sorted((r[0] for line in drawn[foot - 14:foot]
                  if (r := runs(line))),
                 key=lambda e: e[1] - e[0])[:4]
    if low and not bush and max(b - a for a, b in low) < 14:
        axis = float(np.median([(a + b) / 2 for a, b in low]))
        base = runs(drawn[np.nonzero(drawn[:foot].any(1))[0][-1]])
        if min(abs(axis - x) for run in base for x in run) > 8:
            axis = sum(base[0]) / 2     # that was a twig which hangs low
    else:               # a bush or conifer: the middle of its upper quarter
        tall = [e for line in drawn[:foot] if (e := ends(line))]
        axis = float(np.median([(a + b) / 2
                                for a, b in tall[:max(len(tall) // 4, 1)]]))
    black = rgb.sum(-1) < 110
    a = int(round(axis))
    for y in range(foot):
        e = ends(drawn[y])
        if not e:
            continue
        coloured = np.nonzero(drawn[y] & ~black[y])[0]
        after = max([a + max(a - e[0], 2)]
                    + ([int(coloured[-1])] if len(coloured) else []))
        # the shadow lies lower than two to one from the foot
        x = np.arange(CELL)
        drawn[y] &= ~(black[y] & (x > after) & (x - a > 0.55 * (foot - y)))
    return drawn, a


def quantiles(rgb: np.ndarray, n: int) -> list[list[int]]:
    """The mean colours of `n` equal shares, from dark to light."""
    rgb = rgb[np.argsort(rgb.sum(-1), kind="stable")]
    return [[int(round(v)) for v in part.mean(0)]
            for part in np.array_split(rgb, n) if len(part)]


def stems_of(drawn: np.ndarray, top: int, foot: int, axis: int,
             dark: np.ndarray, bush: bool, several: bool, gap: int,
             ) -> tuple[list, int]:
    """The stems in pixels, `(points, widths)`, and the row where the
    crown begins.  Where they are `several`, `dark` parts them; a `gap`
    as narrow as that does not."""
    wide = max(b - a for y in range(top, foot) if (e := ends(drawn[y]))
               for a, b in [e])
    low = foot
    first = ends(drawn[foot - 3]) or (axis, axis)
    thick = first[1] - first[0] + 1
    while low > top + 2:
        # a single pixel beside the stem is what is left of the shadow
        solid = [r for r in runs(drawn[low - 1]) if r[1] > r[0]]
        e = solid and (solid[0][0], solid[-1][1])
        if e and e[1] - e[0] > max(0.36 * wide, thick + 2, 4):
            break
        low -= 1
    if bush or low > foot - 3:
        return [([(axis, foot), (axis, (foot + top) // 2)], [2, 2])], foot
    under = [y for y in range(low, foot) if drawn[y].any()]
    middle = under[len(under) // 2]
    if several:         # the row that tells most stems apart
        drawn = drawn & ~dark
        middle = max(under[1:-1] or under, key=lambda y: (
            len(r := [b - a for a, b in runs(drawn[y]) if b > a]),
            -max(r, default=0)))
    found = []
    for a, b in runs(drawn[middle], gap):
        width = b - a + 1
        mid = (a + b) / 2
        top_x = min(((r[0] + r[1]) / 2 for r in runs(drawn[low], gap)
                     if r[1] - r[0] < 1.3 * width + 1),
                    default=mid, key=lambda x: abs(x - mid))
        if not 3 <= abs(top_x - mid) < 7:
            top_x = mid

        def wide_at(rows, x):
            """The width there, no more than a flare of the roots."""
            near = [r[1] - r[0] + 1 for y in rows
                    for r in runs(drawn[y], gap) if r[0] - 1 <= x <= r[1] + 1]
            return float(np.clip(np.median(near or [width]), 0.7 * width,
                                 1.6 * width))
        points = [(mid, foot), (mid, middle), (top_x, low)]
        found.append((points, [wide_at(under[-2:], mid), width,
                               wide_at(under[:2], top_x)]))
    if not found:
        return [([(axis, foot), (axis, low)], [2, 2])], low
    if not several:     # what else is there are leaves that hang low
        return [min(found, key=lambda f: abs(f[0][0][0] - axis))], low
    widest = max(w[1] for _, w in found)
    return [f for f in found if f[1][1] >= 0.4 * widest][:3], low


def parted(points, widths, n: int) -> list:
    """`n` stems side by side for the one through `points`."""
    return [([(x + w * ((k + 0.5) / n - 0.5), y)
              for (x, y), w in zip(points, widths)],
             [w / n for w in widths]) for k in range(n)]


def without_crumbs(mask: np.ndarray) -> np.ndarray:
    """`mask` less the pieces apart from it that are small, which the
    shadow leaves behind."""
    left, out = mask.copy(), np.zeros_like(mask)
    while left.any():
        piece = np.zeros_like(mask)
        piece[tuple(np.argwhere(left)[0])] = True
        size = 0
        while piece.sum() > size:
            size = int(piece.sum())
            piece = (spread(piece, disc(1.5)) > 0) & left
        if size > 0.03 * mask.sum():
            out |= piece
        left &= ~piece
    return out


def clumps_of(shape: np.ndarray, light: np.ndarray, drawn: np.ndarray,
              ) -> list[tuple[int, int, float, float]]:
    """Discs that cover `shape`, the ones that cover most first, with the
    mean of `light` under each."""
    across = max(b - a + 1 for line in shape if (e := ends(line))
                 for a, b in [e])
    sizes = [max(across * share, 1.5) for share in SIZES]
    todo, out = shape.copy(), []
    fits = {r: spread(shape, disc(r)) >= share * disc(r).sum()
            for r, share in zip(sizes, (0.90, 0.90, 0.90, 0.5))}
    yy, xx = np.mgrid[:shape.shape[0], :shape.shape[1]]
    while todo.sum() > 0.03 * shape.sum() and len(out) < MOST:
        best = None
        for r in sizes:
            # what is new counts, less a little for the overlap
            gain = np.where(fits[r], spread(todo, disc(r)), -1)
            y, x = np.unravel_index(int(gain.argmax()), gain.shape)
            worth = gain[y, x] - 0.25 * (disc(r).sum() - gain[y, x])
            if gain[y, x] > 0 and (best is None or worth > best[0]):
                best = worth, r, int(x), int(y)
        if best is None:
            break
        _, r, x, y = best
        under = (xx - x) ** 2 + (yy - y) ** 2 <= r * r + 0.5
        todo &= ~under
        own = under & drawn
        out.append((x, y, r, float(light[own].mean()) if own.any() else 0.5))
    if not out:         # a sapling narrower than the smallest
        y, x = np.argwhere(shape).mean(0)
        out.append((int(x), int(y), max(0.4 * across, 1.0), 0.5))
    return out


def alike(light: np.ndarray, drawn: np.ndarray, far: int) -> float:
    """How far `light` goes together at two pixels `far` apart in a row or a
    column, as a correlation."""
    here = light - light[drawn].mean()
    both = [(here[far:] * here[:-far])[drawn[far:] & drawn[:-far]],
            (here[:, far:] * here[:, :-far])[drawn[:, far:]
                                             & drawn[:, :-far]]]
    both = np.concatenate(both)
    spread_ = float((here[drawn] ** 2).mean())
    return round(float(both.mean()) / spread_, 2) if len(both) and spread_ \
        else 0.0


def ways_to(foot: tuple[int, int], drawn: np.ndarray):
    """`(way, before)`: of each pixel of `drawn` the way from `foot`, over
    gaps no wider than `GAP`, and the pixel before it on that way.  It keeps
    to where the bough is thick."""
    thick = spread(drawn, disc(1.5))
    steps = [(dy, dx) for dy in range(-GAP, GAP + 1)
             for dx in range(-GAP, GAP + 1) if (dy, dx) != (0, 0)
             and dy * dy + dx * dx <= GAP * GAP]
    way, before = {foot: 0.0}, {}
    todo = [(0.0, foot)]
    while todo:
        far, at = heapq.heappop(todo)
        if far > way[at]:
            continue
        for dy, dx in steps:
            y, x = to = at[0] + dy, at[1] + dx
            if not (0 <= y < CELL and 0 <= x < CELL and drawn[to]):
                continue
            size = math.sqrt(dy * dy + dx * dx)
            # a gap is dear, and so is the edge of a thick bough
            cost = far + size * size * (1.0 + 2.0 / int(thick[to]))
            if cost < way.get(to, math.inf):
                way[to], before[to] = cost, at
                heapq.heappush(todo, (cost, to))
    return way, before


def straightened(path: list, off: float) -> list:
    """The corners of `path`, the points between them less than `off` from
    the line."""
    (y0, x0), (y1, x1) = path[0], path[-1]
    size = math.sqrt((y1 - y0) ** 2 + (x1 - x0) ** 2) or 1.0
    away = [abs((y1 - y0) * (x - x0) - (x1 - x0) * (y - y0)) / size
            for y, x in path]
    k = max(range(len(path)), key=away.__getitem__)
    if away[k] < off:
        return [path[0], path[-1]]
    return straightened(path[:k + 1], off)[:-1] + straightened(path[k:], off)


def boughs_of(drawn: np.ndarray, light: np.ndarray, foot: tuple[int, int],
              thick: float) -> list[list[int]]:
    """The boughs and twigs that cover `drawn`: again and again the one to
    the pixel farthest from `foot` that none reaches yet, from where it
    leaves the others.  The stem is `thick`, the rest a pixel or two."""
    way, before = ways_to(foot, drawn)
    left = set(way)
    kept, out = {foot}, []
    for tip in sorted(way, key=lambda at: (-way[at], at)):
        if tip not in left or len(out) == TWIGS:
            continue
        path = [tip]
        while path[-1] not in kept:
            path.append(before[path[-1]])
        kept.update(path)
        for k, (y, x) in enumerate(path):
            n = 1 if out else max(int(thick / 2), 1)
            left -= {(y + dy, x + dx) for dy in range(-n, n + 1)
                     for dx in range(-n, n + 1)}
        if out and len(path) < SHORTEST:
            continue
        tone = np.mean([light[at] for at in path])
        out.append([min(int(10 * tone), 9)] + [
            v for y, x in straightened(path[::-1], 0.8)
            for v in (x - foot[1], foot[0] + 1 - y)])
    return out


def measure(name: str, age: str, season: str, rev: str, ref: str) -> dict:
    cell, *offset = ref.split(",")
    stem, row, col = cell.rsplit(".", 2)
    foot = GROUND - int(offset[1]) if offset else GROUND
    r, c = int(row) * CELL, int(col) * CELL
    rgb = sheet(rev, f"landscape/trees/{stem}.png")[r:r + CELL, c:c + CELL]
    drawn, axis = cut_out(rgb, foot, name in BOUGHS,
                          lying := age == "4" and name in FALLEN)
    if (name, age) in COLOURED_SHADOW:
        high, far = COLOURED_SHADOW[name, age]
        drawn[foot - high:, axis + far:] = False
    rows = np.nonzero(drawn.any(1))[0]
    top, foot = int(rows[0]), int(rows[-1]) + 1
    below = ends(drawn[foot - 3]) or (axis, axis)
    stems, low = stems_of(drawn, top, foot, axis, rgb.sum(-1) < 90,
                          below[1] - below[0] > 0.45 * max(
                              len(runs_) for runs_ in [np.nonzero(
                                  drawn.any(0))[0]]), name in SEVERAL,
                          3 if name in BUNDLE else 1)

    if lying:
        stems, low = [([(axis, foot), (axis, (foot + top) // 2)], [6, 6])], foot
    if name in BUNDLE:
        stems = parted(*stems[0], BUNDLE[name])

    def x(px): return round((px - axis) / ACROSS, 3)
    def z(py): return round((foot - py) / UP, 3)

    # the lower part of the stems, where no leaf hangs before them
    bark = [rgb[y, x_] for points, w in stems
            for y in range(foot - 2 * (foot - low) // 3, foot)
            for x_ in range(CELL) if drawn[y, x_]
            and abs(x_ - points[0][0]) <= w[-2] / 2]
    crown = drawn.copy()
    crown[low:] = False
    if not bark:
        bark = rgb[crown]
    bark = np.array(bark)       # less the black shadow on a pale one
    pale = bark.sum(-1)
    bark = bark[pale >= 0.3 * np.median(pale)]
    out = {"h": z(top),
           "stems": [[[[x(a), z(b)] for a, b in points],
                      [round(w / ACROSS, 3) for w in widths]]
                     for points, widths in stems],
           "bark": (quantiles(bark, 5) * 4)[:4:3]}
    if name in PALMS:
        return out | {"leaves": quantiles(rgb[crown], SHARES)}
    whole = closed(crown, 2.0)
    full = float(crown.sum() / whole.sum())
    if full < 0.73:     # the twigs of a bare tree stand further apart
        whole = closed(crown, 4.0)
    whole = without_crumbs(whole)
    # Under the twigs of a bare tree nothing is told apart from the sky.
    order = np.argsort(np.argsort(rgb[crown].sum(-1), kind="stable"),
                       kind="stable")
    light = np.zeros(crown.shape)
    light[crown] = order / max(len(order), 1)
    out |= {"full": round(full, 2),
            "leaves": quantiles(rgb[crown], SHARES)}
    if is_bare(name, out, f"{age},{season}"):
        whole = without_crumbs(closed(drawn, 4.0)) & drawn
        base = np.nonzero(whole.any(1))[0][-1]
        a, b = max((runs(line)[0] for line in whole[base - 2:base + 1]
                    if line.any()), key=lambda e: e[0] - e[1])
        at = int(base), min(np.nonzero(whole[base])[0],
                            key=lambda x: abs(int(x) - (a + b) // 2))
        black = rgb.sum(-1) < 16
        if black[:, :at[1]].sum() < 0.05 * whole[:, :at[1]].sum():
            # twigs that are not black themselves: what is, is shadow
            whole[:, at[1] + 3:] &= ~black[:, at[1] + 3:]
        light = np.where(crown, light, 0.5)
        return out | {"boughs": boughs_of(
            whole, light, (at[0], int(at[1])), max(stems[0][1]))}
    if name in BOUGHS:
        lines = [(e[0], e[1]) if (e := ends(drawn[y])) else (axis, axis)
                 for y in range(low - 1, top - 1, -1)]
        steps = np.array_split(np.array(lines), max(min(len(lines) // 2, 40),
                                                    1))
        out |= {"low": z(low),
                "left": [round(max(axis - float(s[:, 0].min()), 0)
                               / ACROSS, 3) for s in steps],
                "right": [round(max(float(s[:, 1].max()) - axis, 0)
                                / ACROSS, 3) for s in steps]}
        tones = []
        for part in np.array_split(np.arange(low - 1, top - 1, -1), 5):
            line = []
            for side in (-1, 0, 1):
                got = []
                for y in part:
                    a, b = lines[low - 1 - y]
                    edge = [a, a + (b - a) / 3, b - (b - a) / 3, b + 1]
                    for x_ in range(int(edge[side + 1]), int(edge[side + 2])):
                        if crown[y, x_]:
                            got.append(light[y, x_])
                line.append(min(int(10 * np.mean(got)), 9) if got else 5)
            tones.append(line)
        return out | {"tones": tones}
    return out | {"grain": [alike(light, crown, d) for d in (1, 3)],
                  "clumps": [[x(a), z(b), round(r / ACROSS, 3),
                              min(int(10 * t), 9)]
                             for a, b, r, t in clumps_of(whole, light, crown)]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rev", default=REV)
    rev = ap.parse_args().rev
    out = {}
    for name in sorted(git("ls-tree", "--name-only", rev,
                           "landscape/trees/").decode().split()):
        if not name.endswith(".dat"):
            continue
        tree = Path(name).stem
        text = git("show", f"{rev}:{name}").decode("latin-1")
        refs = re.findall(r"(?mi)^image\[(\d)\](?:\[(\d)\])?\s*=\s*(\S+)",
                          text)
        out[tree] = {f"{age},{season}" if season else age:
                     measure(tree, age, season, rev, ref)
                     for age, season, ref in refs}
    (HERE / "trees.json").write_text("{\n" + ",\n".join(
        f'"{k}":' + "{\n" + ",\n".join(
            f'"{a}":' + json.dumps(s, separators=(",", ":"))
            for a, s in v.items()) + "}" for k, v in out.items()) + "\n}\n")
    print(f"{len(out)} trees")


if __name__ == "__main__":
    main()
