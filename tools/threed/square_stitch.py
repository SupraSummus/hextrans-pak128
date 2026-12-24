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
import functools
import itertools
import posixpath
import re
from pathlib import Path

import numpy as np
from PIL import Image

from tools.threed.old_sheets import git, sheet

UPSTREAM = "3e0530b2"       # pak128 2.10.3, the last release merged
KEY = (231, 255, 255)
SHIFT = 80      # px of room for the offsets of `keyed`
POWER = "infrastructure/powerlines/"        # has cells of 176 px
# `Image[k]` is the k-th of a field.
IMAGE = re.compile(r"^(Back|Front|)Image((?:\[\d+\])+)=([^\s,]+)", re.I)


@functools.cache
def _upstream_dats() -> list[str]:
    return git("ls-tree", "-r", "--name-only", UPSTREAM).decode().split("\n")


def _upstream(dat: str) -> str:
    """Where upstream has `dat`, which may have moved since."""
    if dat in _upstream_dats():
        return dat
    name = "/" + posixpath.basename(dat)
    found = [p for p in _upstream_dats() if p.endswith(name)]
    return found[0] if len(found) == 1 else dat


def _block(dat: str, name: str) -> list[str]:
    for block in re.split(r"^-.*$", dat, flags=re.M):
        if re.search(rf"^Name={re.escape(name)}\s*$", block, re.M | re.I):
            return block.splitlines()
    raise SystemExit(f"Name={name} not in .dat")


def _cell(dat: str, ref: str) -> Image.Image:
    """The cell `ref`, `<sheet>.<row>.<column>`, of an object in `dat`."""
    n = 176 if dat.startswith(POWER) else 128
    png, row, col = ref.rsplit(".", 2)
    png = posixpath.normpath(f"{posixpath.dirname(dat)}/{png}.png")
    r, c = int(row) * n, int(col) * n
    rgb = sheet(UPSTREAM, png)[r:r + n, c:c + n].astype(np.uint8)
    return Image.fromarray(np.dstack(
        (rgb, np.where((rgb == KEY).all(-1), 0, 255).astype(np.uint8))))


def canvas(path: str, layout: int = 0
           ) -> tuple[Image.Image, tuple[int, int]]:
    """The building, and the pixel of the canvas the middle of its
    footprint lies on."""
    dat, name = path.rsplit("/", 1)
    dat = _upstream(dat)
    text = git("show", f"{UPSTREAM}:{dat}").decode(errors="replace")
    layers = []
    w = d = 1
    for line in _block(text, name):
        m = IMAGE.match(line.strip())
        if not m:
            continue
        idx = [int(i) for i in re.findall(r"\d+", m.group(2))] + [0] * 5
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
        out.alpha_composite(_cell(dat, ref),
                            (64 * (d - 1 + x - y),
                             top - 128 + (x + y) * 32 - 128 * h))
    return out, (32 * (w + d), top - 32 + 16 * (w + d - 2))


def _expand(key: str, value: str):
    """The lines `key=value` stands for: a parameter `[N,S]` or `[0-3]`
    counts through its values, and `<..>` holds a sum over them, `$0`
    the first; both `/` and `%` are of whole numbers (engine `tabfile_t`)."""
    params = re.findall(r"\[([^]]*)\]", key)
    values = []
    for p in params:
        span = re.fullmatch(r"(\d+)-(\d+)", p)
        values.append([str(i) for i in range(int(span[1]), int(span[2]) + 1)]
                      if span else p.split(","))
    counted = [i for i, v in enumerate(values) if len(v) > 1]
    for at in itertools.product(*(range(len(v)) for v in values)):
        def number(m):
            i = counted[int(m[1])]
            v = values[i][at[i]]
            return v if v.isdigit() else str(at[i])

        def total(m):
            return str(eval(re.sub(r"\$(\d)", number, m[1])
                            .replace("/", "//"), {}))
        yield (key.split("[")[0] + "".join(
            f"[{v[i]}]" for v, i in zip(values, at)),
            re.sub(r"<([^>]*)>", total, value))


def _keyed(path: str, key: str) -> dict[bool, str]:
    """The cells a `.dat` has under `key`, by whether it is the front."""
    dat, name = path.rsplit("/", 1)
    text = git("show", f"{UPSTREAM}:{dat}").decode(errors="replace")
    cells = {}
    for line in _block(text, name):
        m = re.match(r"^(\w+(?:\[[^]]*\])+)=(?:>)?([^,]+\..+)",
                     line.replace(" ", ""))
        for k, ref in _expand(*m.groups()) if m else ():
            layer, k = re.match(r"(back|front_?|)(.*)", k.lower()).groups()
            if k in (key, f"{key}[0]"):
                cells[layer[:5] == "front"] = ref
    return cells


def has_key(path: str, key: str) -> bool:
    return bool(_keyed(path, key))


def keyed(path: str, key: str) -> tuple[Image.Image, tuple[int, int]]:
    """The summer image that the `.dat` of a way, a bridge or a sign has
    under `key`, `image[ns]`, its back and its front together and each where
    its offset puts it, and the pixel the middle of the tile lies on.
    `image[ns][1]` is that under snow."""
    cells = _keyed(path, key)
    if not cells:
        raise SystemExit(f"{key} not in {path}")
    dat = path.rsplit("/", 1)[0]
    out = Image.new("RGBA", (128 + 2 * SHIFT, 128 + 3 * SHIFT))
    for _, ref in sorted(cells.items()):
        ref, dx, dy = (*ref.split(","), 0, 0)[:3]
        cell = Image.new("RGBA", out.size)
        cell.paste(_cell(dat, ref), (SHIFT + int(dx), SHIFT + int(dy)))
        out.alpha_composite(cell)
    return out, (SHIFT + 64, SHIFT + 96)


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
