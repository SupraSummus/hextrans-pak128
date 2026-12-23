#!/usr/bin/env python3
"""Rank the rail bridges by how far they are from pak128's:
`tools/threed/square_diff.py` for what is not a building.

    python3 -m infrastructure.rail_bridges.bridge_diff [NAME...] [-o sheet.png]

Every tile of `CELLS` is drawn on pak128's grid, through its camera, and
laid over the cell upstream's `.dat` keys, Back and Front each on its
own; pak128's Back repeats what its Front covers, which is left out.
The list starts with the worst bridge; its `shape` and `colour`, as
`square_diff.py` counts them, are over all its cells, and those of each
cell follow.  `-o` draws the original, the model and the difference.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from infrastructure.rail_bridges.rail_bridge_params import TIERS
from tools.threed import bridge as br
from tools.threed.building_kit import AMBIENT
from tools.threed.old_sheets import git, sheet
from tools.threed.render import Model, SquareCamera, render
from tools.threed.square_diff import GRASS, NEAR, difference
from tools.threed.square_stitch import KEY, UPSTREAM

DIR = "infrastructure/rail_bridges"

# (`.dat` key less Back or Front, `bridge.TILES` kind, turn)
CELLS = [("Image[NS]", "span", 0.0), ("Image[EW]", "span", -90.0),
         ("Start[N]", "start", 0.0), ("Start[S]", "start", 180.0),
         ("Start2[N]", "start2", 0.0),
         ("Ramp[N]", "ramp", 0.0), ("Ramp[S]", "ramp", 180.0),
         ("Pillar[S]", "pillar", 0.0)]
SIZE, TOP = 192, 16     # of the canvas, and rows of it over the cell
GROUND = 96 + TOP       # the row of z=0 on the tile's centre


def original(name: str) -> dict[str, np.ndarray]:
    """The summer cells of the bridge `name` as upstream has them, by
    their `.dat` key in lower case, each where its offset puts it."""
    out = {}
    for key, png, row, col, dx, dy in re.findall(
            r"^((?:Back|Front)\w+\[\w+\])\[0\]=(\w+)\.(\d+)\.(\d+)"
            r"(?:,(-?\d+),(-?\d+))?",
            git("show", f"{UPSTREAM}:{DIR}/{name}.dat").decode(errors="replace"),
            re.M | re.I):
        r, c = int(row) * 128, int(col) * 128
        rgb = sheet(UPSTREAM, f"{DIR}/{png}.png")[r:r + 128, c:c + 128]
        cell = np.dstack((rgb, 255 * (rgb != KEY).any(-1))).astype(np.uint8)
        im = Image.new("RGBA", (SIZE, SIZE))
        im.paste(Image.fromarray(cell), (int(dx or 0), int(dy or 0) + TOP))
        out[key.lower()] = np.asarray(im)[:, :128]
    return out


def pairs(params: br.BridgeParams):
    """`(key, original, model)` for every cell either of them draws."""
    ref = original(params.name)
    nothing = np.zeros((SIZE, 128, 4), np.uint8)
    camera = SquareCamera(screen_center_y=GROUND, ambient=AMBIENT,
                          img_size=SIZE)
    for key, kind, turn in CELLS:
        model = Model()
        br.build_tile(model, params, turn, kind, br.GRIDS["square"])
        front = ref.get(("Front" + key).lower(), nothing)
        shown = {"Back": front[..., 3:] == 0, "Front": True}
        for layer in shown:
            a = ref.get((layer + key).lower(), nothing) * shown[layer]
            b = render(model, camera,
                       layer_filter=layer.lower())[:, :128] * shown[layer]
            if a[..., 3].any() or b[..., 3].any():
                yield layer + key, a, b


def score(cells) -> tuple[float, float]:
    """`shape` and `colour` over all of `cells`."""
    either = both = near = 0
    for _, ref, got in cells:
        a, b = ref[..., 3] > 0, got[..., 3] > 0
        off = np.abs(ref[..., :3].astype(int) - got[..., :3]).max(-1)
        either += (a | b).sum()
        both += (a & b).sum()
        near += (a & b & (off <= NEAR)).sum()
    return both / either, near / either


def panels(rows, out: Path) -> None:
    """A line per bridge and tile: Back, then Front."""
    lines = []
    for name, cells in rows:
        for key, ref, got in cells:
            im = Image.new("RGBA", (3 * 128, SIZE), GRASS)
            for i, part in enumerate((ref, got, difference(ref, got))):
                im.alpha_composite(Image.fromarray(part), (128 * i, 0))
            im = im.resize((2 * im.width, 2 * im.height), Image.NEAREST)
            ImageDraw.Draw(im).text((4, 2), f"{name} {key}", fill="white")
            if key.startswith("Back") or not lines:
                lines.append([None, None])
            lines[-1][key.startswith("Front")] = im
    w, h = 6 * 128 + 8, 2 * SIZE + 8
    im = Image.new("RGBA", (2 * w, h * len(lines)), (30, 30, 30, 255))
    for i, line in enumerate(lines):
        for j, p in enumerate(line):
            if p:
                im.paste(p, (w * j, h * i))
    im.save(out)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("names", nargs="*", help="bridges, by default all")
    ap.add_argument("-o", "--out", type=Path, help="write the panels here")
    a = ap.parse_args()
    rows = sorted(((t.name, list(pairs(t)))
                   for t in TIERS
                   if not a.names or t.name in a.names),
                  key=lambda r: sum(score(r[1])))
    for name, cells in rows:
        print("shape {:.2f}  colour {:.2f}".format(*score(cells)), "", name)
        for cell in cells:
            print("      {:.2f}         {:.2f}".format(*score([cell])),
                  "    ", cell[0])
    if a.out:
        panels(rows, a.out)


if __name__ == "__main__":
    main()
