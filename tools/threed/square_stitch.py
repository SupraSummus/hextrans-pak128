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


def canvas(path: str, layout: int = 0
           ) -> tuple[Image.Image, tuple[int, int]]:
    """The building, and the pixel of the canvas the middle of its
    footprint lies on."""
    dat, name = path.rsplit("/", 1)
    text = git("show", f"{UPSTREAM}:{dat}").decode(errors="replace")
    layers = []
    w = d = 1
    for line in _block(text, name):
        m = IMAGE.match(line.strip())
        if not m:
            continue
        idx = [int(i) for i in re.findall(r"\d+", m.group(2))] + [0, 0]
        lo, y, x, h, phase, season = idx[:6]
        if lo != layout or phase or season:
            continue
        w, d = max(w, x + 1), max(d, y + 1)
        if m.group(3) == "-":
            continue
        front = m.group(1).lower() == "front"
        layers.append(((x + y, h, front), (x, y, h), m.group(3)))
    top = 128 * (1 + max(t[1][2] for t in layers))
    out = Image.new("RGBA", (64 * (w + d), top + 32 * (w + d - 2)),
                    (0, 0, 0, 0))
    for _, (x, y, h), ref in sorted(layers):
        png, row, col = ref.rsplit(".", 2)
        png = posixpath.normpath(f"{posixpath.dirname(dat)}/{png}.png")
        r, c = int(row) * 128, int(col) * 128
        rgb = sheet(UPSTREAM, png)[r:r + 128, c:c + 128].astype(np.uint8)
        cell = np.dstack((rgb, np.where((rgb == KEY).all(-1), 0, 255)
                          .astype(np.uint8)))
        out.alpha_composite(Image.fromarray(cell),
                            (64 * (d - 1 + x - y),
                             top - 128 + (x + y) * 32 - 128 * h))
    return out, (32 * (w + d), top - 32 + 16 * (w + d - 2))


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
