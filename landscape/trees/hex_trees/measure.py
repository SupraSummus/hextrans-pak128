"""Measures the trees pak128 drew, for `scene.py` to grow their like.

    python3 -m landscape.trees.hex_trees.measure [TREE ...]

Writes `trees.json`: for each tree and each age and season its height `h`
in world units and its `layers`, the leaves and over them the wood that
shows; or the key of an earlier image that is the same.  A layer has

`strokes`  `x, z, length, width, turn, tone` of each, in pixels, from the
           foot `x` to the right and `z` up: `turn` in steps of
           `plants.TURN`, `tone` the share of the layer that is darker, in
           hundredths
`colours`  of equal shares of it from dark to light, two hues of each
`grain`    how far a pixel strays from the tone of its stroke

With names it measures only those trees again.
The old sheets are read from the commit `REV`, the last one that has
them; the bake reads only the JSON.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tools.threed.old_sheets import REV, Directory, git
from tools.threed.render import ELEV, PIXELS_PER_UNIT

from .plants import TURN

HERE = Path(__file__).resolve().parent
CELL = 128
FOOT = 96, 64       # row and column of a cell that the engine puts on the
#                     tile; an offset in the `.dat` moves the image there
UP = float(PIXELS_PER_UNIT * np.cos(ELEV))      # px a unit of height
SHARES = 8          # colours of a layer
# Half the length and width of the strokes, of the width of the tree.
SIZES = ((0.10, 0.05), (0.06, 0.03), (0.20, 0.025), (0.13, 0.02),
         (0.07, 0.015), (0.12, 0), (0.06, 0), (0.03, 0))
MISSED = 0.8        # error of a pixel without its stroke, or under another's
SPILT = 1.6         # and of the sky under a stroke
LEAST = 0.007       # error that is worth a stroke, of the width of the tree
BARK = 0.07         # how far its hue is from the leaves', if one tells them


def shadow(rgb: np.ndarray, drawn: np.ndarray, x: np.ndarray, z: np.ndarray,
           ) -> np.ndarray:
    """What is shadow of `drawn`: it falls to the right and up, lower than
    the tree."""
    top, light = z[drawn].max(), rgb.sum(-1)
    left, right, black = drawn & (x < 0), drawn & (x > 2), light < 30
    high = x[drawn & (z > top / 2)]
    if high.max() > -5 * high.min():
        return np.zeros_like(drawn)     # a fallen tree lies on its own
    reach = np.where(left, -x, 0)
    # what is dark and further to the right than the tree reaches left
    out = (z < 0.6 * x) & (light < 110) & (x > reach.max(1, keepdims=True))
    # what is black, of a tree that is not black itself
    if black[left].sum() * right.sum() < 0.5 * black[right].sum() * left.sum():
        out |= black & (z < 1.2 * x)
    # all beside a bare stem
    if reach[(3 <= z) & (z < 9)].max() < 0.2 * reach.max():
        out |= (z < 0.8 * x) & (z < top / 3)
    return out & right


def hue(rgb: np.ndarray) -> np.ndarray:
    """The parts of the colours; those of a dark one say little."""
    return rgb / (rgb.sum(-1, keepdims=True) + 30.0)


def wood(rgb: np.ndarray, drawn: np.ndarray, x: np.ndarray, z: np.ndarray,
         ) -> np.ndarray:
    """The part of `drawn` whose hue is that of the foot rather than that
    of the upper half, if the two are not alike."""
    high = z[drawn].max()
    foot = drawn & (z < 0.1 * high) & (np.abs(x) < 0.05 * high + 1)
    if not foot.any():
        return foot
    leaf = np.median(hue(rgb[drawn & (z > high / 2)]), 0)
    way = np.median(hue(rgb[foot]), 0) - leaf
    if (way ** 2).sum() < BARK ** 2:
        return np.zeros_like(drawn)
    # with the pixels beside it, since a single one says little
    near = np.argwhere(np.ones((3, 3))) - 1
    return drawn & (summed(((hue(rgb) - leaf) * way).sum(-1) * drawn, near)
                    > 0.5 * (way ** 2).sum() * summed(drawn, near))


def bar(long: int, wide: int, turn: int) -> np.ndarray:
    """The offsets `(y, x)` of the pixels of a `plants.Stroke`."""
    n = (long + wide) // 2
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    c, s = math.cos(turn * TURN), math.sin(turn * TURN)
    return np.argwhere((np.abs(x * c - y * s) <= long / 2)
                       & (np.abs(y * c + x * s) <= wide / 2)) - n


def within(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    return (0 <= y) & (y < CELL) & (0 <= x) & (x < CELL)


def summed(values: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """The sum of `values` under `offsets` put on each pixel."""
    n = int(np.abs(offsets).max())
    big = np.pad(values.astype(float), n)
    return sum(big[n + y:n + y + CELL, n + x:n + x + CELL]
               for y, x in offsets)


def strokes_of(light: np.ndarray, own: np.ndarray, drawn: np.ndarray,
               ) -> list:
    """Strokes that together look like `own`, `(y, x, (length, width,
    turn), tone, its pixels)`: again and again the one that takes
    most from the error, over the earlier ones.  The error of a pixel is
    that of its lightness, squared; or `MISSED` where `own` is without a
    stroke, or a stroke lies on another part of what is `drawn`; or `SPILT`
    where one lies on the sky."""
    # of each pixel, what it costs now, and what it will under a stroke
    now = np.where(own, MISSED, 0.0)
    then = np.where(own, 0.0, np.where(drawn, MISSED, SPILT))
    across = int(drawn.any(0).sum())
    kinds = []
    for size in SIZES:
        long, wide = (2 * int(v * across) + 1 for v in size)
        for turn in range(12):
            part = bar(long, wide, turn)
            many = summed(own, part)
            mean = summed(light * own, part) / np.maximum(many, 1)
            kinds.append(((long, wide, turn), part, mean, summed(
                now - then - light ** 2 * own, part) + mean ** 2 * many))
    out = []
    while True:
        kind, part, mean, worth = max(kinds, key=lambda k: k[3].max())
        at = np.unravel_index(int(worth.argmax()), worth.shape)
        if worth[at] < LEAST * across:
            return out
        covered = at + part
        pixels = tuple(covered[within(*covered.T)].T)
        tone = float(mean[at])
        cost = then[pixels] + own[pixels] * (light[pixels] - tone) ** 2
        change = cost - now[pixels]
        now[pixels] = cost
        for _, part, _, worth in kinds:
            # the places from which a stroke covers a pixel that changed
            y, x = (np.stack(pixels, 1)[:, None] - part).reshape(-1, 2).T
            seen = within(y, x)
            np.add.at(worth, (y[seen], x[seen]),
                      change.repeat(len(part))[seen])
        out.append((*map(int, at), kind, tone, pixels))


def colours(rgb: np.ndarray) -> list[list[list[int]]]:
    """The colours of equal shares from dark to light, two of each: of the
    half that is redder for its light, and of the greener."""
    rgb = rgb[np.argsort(rgb.sum(-1), kind="stable")]
    out = []
    for part in np.array_split(rgb, SHARES):
        if len(part):
            part = part[np.argsort(part[:, 0] - part[:, 1], kind="stable")]
            out.append([[int(round(v)) for v in half.mean(0)]
                        for half in np.array_split(part, 2) if len(half)])
    return out


def layer(rgb: np.ndarray, drawn: np.ndarray, own: np.ndarray,
          x: np.ndarray, z: np.ndarray) -> dict:
    """The strokes of the pixels `own` of a tree, which may run over the
    others of the tree too."""
    light = np.zeros(own.shape)
    light[own] = np.argsort(np.argsort(rgb[own].sum(-1), kind="stable"),
                            kind="stable") / own.sum()
    strokes = strokes_of(light, own, drawn)
    last, tones = np.full(own.shape, -1), np.zeros(own.shape)
    for k, (*_, tone, pixels) in enumerate(strokes):
        last[pixels], tones[pixels] = k, tone
    seen = own & (last >= 0)
    return {
        "colours": colours(rgb[own]),
        "grain": round(float((light - tones)[seen].std()), 2),
        "strokes": [v for k, (*at, kind, tone, _) in enumerate(strokes)
                    if (last == k).any() for v in (
                        int(x[*at]), int(z[*at]), *kind,
                        min(int(100 * tone), 99))]}


def from_foot(ref: str) -> tuple[np.ndarray, np.ndarray]:
    """`(x, z)` of the pixels of the cell `ref`."""
    dx, dy = (int(v) for v in ref.split(",")[1:] or (0, 0))
    y, x = np.mgrid[:CELL, :CELL]
    return x - (FOOT[1] - dx), FOOT[0] - dy - y


def view(old: Directory, ref: str) -> tuple[np.ndarray, np.ndarray]:
    """`(rgb, drawn)` of the tree `ref` names, without its shadow."""
    rgb, drawn = old.plant(ref)
    return rgb, drawn & ~shadow(rgb, drawn, *from_foot(ref))


def measure(ref: str) -> dict:
    rgb, drawn = view(Directory("landscape/trees"), ref)
    x, z = from_foot(ref)
    trunk = wood(rgb, drawn, x, z)
    return {"h": round(int(z[drawn].max()) / UP, 3), "layers": [
        layer(rgb, drawn, own, x, z)
        for own in (drawn & ~trunk, trunk) if own.any()]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("trees", nargs="*", metavar="TREE")
    asked = ap.parse_args().trees
    path = HERE / "trees.json"
    jobs, out = {}, json.loads(path.read_text()) if asked else {}
    for name in sorted(git("ls-tree", "--name-only", REV,
                           "landscape/trees/").decode().split()):
        tree = Path(name).stem
        if not name.endswith(".dat") or asked and tree not in asked:
            continue
        out[tree] = {}
        text = git("show", f"{REV}:{name}").decode("latin-1")
        refs = re.findall(r"(?mi)^image\[(\d)\](?:\[(\d)\])?\s*=\s*(\S+)",
                          text)
        same: dict[str, str] = {}       # an image and the first that is it
        for age, season, ref in refs:
            key = f"{age},{season}" if season else age
            first = same.setdefault(ref, key)
            if first == key:
                jobs[tree, key] = ref
            else:
                out[tree][key] = first
    with ProcessPoolExecutor() as pool:
        for (tree, key), spec in zip(jobs, pool.map(
                measure, jobs.values(), chunksize=8)):
            out[tree][key] = spec
    out = {tree: {key: out[tree][key] for key in sorted(out[tree])}
           for tree in sorted(out)}
    path.write_text("{\n" + ",\n".join(
        f'"{k}":' + "{\n" + ",\n".join(
            f'"{a}":' + json.dumps(s, separators=(",", ":"))
            for a, s in v.items()) + "}" for k, v in out.items()) + "\n}\n")
    print(f"{len(out)} trees")


if __name__ == "__main__":
    main()
