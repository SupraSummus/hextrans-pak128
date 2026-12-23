#!/usr/bin/env python3
"""A pak128 building as the square engine drew it, stitched from its
tiles: the reference to judge a hex port against.

    python3 -m tools.threed.square_stitch \\
        special_buildings/city/church_04.dat/CHURCH_04 -o ref.png

The object goes by its `.dat` and name, as `tools.reviews` lists it.
Both the `.dat` and its sheets come from the history, as upstream has
them: a hex bake rewrites the one, and the others are deleted.  A
shallow clone needs `git fetch --depth=1000 origin main` first.

Image keys are `BackImage[layout][y][x][height][phase][season]`: tile
`(x, y)` sits at screen `((x - y)·64, (x + y)·32)` and each height
128 px higher.  Draws one layout (0 by default), phase 0, season 0,
front images included.
"""
from __future__ import annotations

import argparse
import posixpath
import re
from pathlib import Path

import numpy as np
from PIL import Image

from tools.threed.old_sheets import git, sheet

UPSTREAM = "3e0530b2"       # pak128 2.10.3, the last release merged
KEY = (231, 255, 255)
IMAGE = re.compile(r"^(Back|Front)Image((?:\[\d+\])+)=([^\s,]+)", re.I)


def _block(dat: str, name: str) -> list[str]:
    for block in re.split(r"^-{3,}.*$", dat, flags=re.M):
        if re.search(rf"^Name={re.escape(name)}\s*$", block, re.M | re.I):
            return block.splitlines()
    raise SystemExit(f"Name={name} not in .dat")


def canvas(path: str, layout: int = 0) -> tuple[Image.Image, int]:
    """The building, and the row of the canvas the middle of tile (0, 0)
    lies on."""
    dat, name = path.rsplit("/", 1)
    text = git("show", f"{UPSTREAM}:{dat}").decode(errors="replace")
    layers = []
    for line in _block(text, name):
        m = IMAGE.match(line.strip())
        if not m or m.group(3) == "-":
            continue
        idx = [int(i) for i in re.findall(r"\d+", m.group(2))] + [0, 0]
        lo, y, x, h, phase, season = idx[:6]
        if lo != layout or phase or season:
            continue
        front = m.group(1).lower() == "front"
        layers.append(((x + y, h, front), (x, y, h), m.group(3)))
    n = 1 + max(max(t[1][0], t[1][1]) for t in layers)
    top = 128 * (1 + max(t[1][2] for t in layers))
    out = Image.new("RGBA", (128 * (2 * n), top + 64 * n), (0, 0, 0, 0))
    for _, (x, y, h), ref in sorted(layers):
        png, row, col = ref.rsplit(".", 2)
        png = posixpath.normpath(f"{posixpath.dirname(dat)}/{png}.png")
        r, c = int(row) * 128, int(col) * 128
        rgb = sheet(UPSTREAM, png)[r:r + 128, c:c + 128].astype(np.uint8)
        cell = np.dstack((rgb, np.where((rgb == KEY).all(-1), 0, 255)
                          .astype(np.uint8)))
        out.alpha_composite(Image.fromarray(cell),
                            (64 * (n - 1) + (x - y) * 64,
                             top - 128 + (x + y) * 32 - 128 * h))
    return out, top - 32


def stitch(path: str, layout: int = 0) -> Image.Image:
    im, _ = canvas(path, layout)
    return im.crop(im.getbbox())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("object")
    ap.add_argument("--layout", type=int, default=0)
    ap.add_argument("-o", "--out", type=Path, required=True)
    a = ap.parse_args()
    stitch(a.object, a.layout).save(a.out)


if __name__ == "__main__":
    main()
