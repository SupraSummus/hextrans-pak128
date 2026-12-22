"""Measures the trees pak128 drew, for `scene.py` to grow their like.

    python3 -m landscape.trees.hex_trees.measure [--rev COMMIT]

Writes `trees.json`: for each tree and each age and season, its height
and trunk in world units, the outline of the crown as half widths at
even steps of its height, how full it is, and the colours of trunk and
leaves, from dark to light.  The old sheets are read from the commit
`REV`, the last one that has them; the bake reads only the JSON.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from tools.threed.old_sheets import REV, git, sheet
from tools.threed.render import ELEV, PIXELS_PER_UNIT
from tools.threed.special_colours import TRANSPARENT

HERE = Path(__file__).resolve().parent
CELL = 128
UP = float(PIXELS_PER_UNIT * np.cos(ELEV))      # px a unit of height
ACROSS = float(PIXELS_PER_UNIT)
LEVELS = 10


def measure(rev: str, ref: str) -> dict:
    """One image; its shadow, a chequer of black, falls to the right of
    the trunk, so the outline is that of the left side."""
    cell, *offset = ref.split(",")
    stem, row, col = cell.rsplit(".", 2)
    dx, dy = map(int, offset or (0, 0))
    r, c = int(row) * CELL, int(col) * CELL
    rgb = sheet(rev, f"landscape/trees/{stem}.png")[r:r + CELL, c:c + CELL]
    drawn = (rgb != TRANSPARENT).any(-1)
    black = drawn & (rgb.sum(-1) < 16)
    padded = np.pad(drawn, 1)
    alone = ~(padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2]
              | padded[1:-1, 2:])
    drawn &= ~(black & alone)
    # The engine puts (64, 96) of the cell, less the offset, on the ground.
    foot = 96 - dy
    # The trunk's axis: the middle of what stands on the ground, or, under
    # a bush, of the upper half, which no shadow reaches.
    ends = []
    for line in drawn[foot - 4:foot]:
        if len(x := np.nonzero(line)[0]):
            gap = np.nonzero(np.diff(x) > 3)[0]
            ends.append((x[0], x[gap[0]] if len(gap) else x[-1]))
    if ends and max(b - a for a, b in ends) < 9:
        axis = float(np.median([(a + b) / 2 for a, b in ends]))
    else:
        tall = [np.nonzero(line)[0] for line in drawn[:foot] if line.any()]
        axis = float(np.median([(x[0] + x[-1]) / 2
                                for x in tall[:max(len(tall) // 2, 1)]]))
    left = [int(round(axis)) - x[0] if len(x := np.nonzero(
        line[:int(round(axis)) + 1])[0]) else 0 for line in drawn[:foot]]
    rows = np.nonzero(left)[0]
    top = rows[0]
    height = foot - top
    half = np.array(left[top:foot][::-1], float)    # from the ground up
    # The trunk ends where the outline spreads.
    wide = max(half.max(), 1.0)
    trunk = next((i for i, v in enumerate(half) if v > max(0.35 * wide, 3.0)),
                 0)
    crown = half[trunk:]
    steps = np.array_split(crown, min(LEVELS, len(crown)))
    outline = [float(np.percentile(s, 80)) / ACROSS for s in steps]
    y0, y1 = top, foot - trunk
    x0 = max(int(axis - wide), 0)
    part = drawn[y0:y1, x0:int(axis) + 1]
    inside = np.array([[axis - x <= half[foot - 1 - y] for x in
                        range(x0, int(axis) + 1)] for y in range(y0, y1)])
    full = float(part[inside].mean()) if inside.any() else 1.0
    leaves = rgb[y0:y1, x0:int(axis) + 3][drawn[y0:y1, x0:int(axis) + 3]]
    leaves = leaves[np.argsort(leaves.sum(-1), kind="stable")]
    n = len(leaves)
    tones = [[int(round(v)) for v in leaves[int(a * n):max(int(b * n),
              int(a * n) + 1)].mean(0)]
             for a, b in ((0.15, 0.4), (0.45, 0.7), (0.78, 0.97))]
    a = int(axis)
    bark = rgb[foot - max(trunk, 3):foot, a - 1:a + 2]
    bark = bark[(bark != TRANSPARENT).any(-1)]
    return {"h": round(height / UP, 3), "trunk": round(trunk / UP, 3),
            "outline": [round(v, 3) for v in outline], "full": round(full, 2),
            "bark": [int(v) for v in (np.median(bark, 0) if len(bark)
                                      else tones[0])],
            "leaves": tones}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rev", default=REV)
    rev = ap.parse_args().rev
    out = {}
    for name in sorted(git("ls-tree", "--name-only", rev,
                           "landscape/trees/").decode().split()):
        if not name.endswith(".dat"):
            continue
        text = git("show", f"{rev}:{name}").decode("latin-1")
        refs = re.findall(r"(?mi)^image\[(\d)\](?:\[(\d)\])?\s*=\s*(\S+)",
                          text)
        out[Path(name).stem] = {f"{age},{season}" if season else age:
                                measure(rev, ref)
                                for age, season, ref in refs}
    (HERE / "trees.json").write_text("{\n" + ",\n".join(
        f'"{k}":' + json.dumps(v, separators=(",", ":"))
        for k, v in out.items()) + "\n}\n")
    print(f"{len(out)} trees")


if __name__ == "__main__":
    main()
