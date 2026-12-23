#!/usr/bin/env python3
"""Rank the hex remakes of a scene by how far they are from the pak128
buildings they remake: which ones to work on, and where they differ.

    python3 -m tools.threed.square_diff \\
        special_buildings.hex_landmarks.scene [NAME...] [-o sheet.png]

The scene has `square_views()`, a `View` for each building.  Its model is
drawn through pak128's square camera at the size of the original and laid
over it, as `square_stitch.py` has it from the history.  The list starts
with the worst; the columns are

- `shape`: the share of the pixels either image draws that both draw;
- `colour`: the share of them within 32 of 255 in every channel;
- `height`, `width`: of the model in shares of the original.

`-o` draws the original, the model and the difference side by side: red
is missing from the model, blue is extra, grey is how far a colour is off.
Red on one side of a part and blue on the other: it is out of place.
One of them all round: it is too small or too large.

It tells what to look at, not what is right: a plot paved to the edges
of the hex counts as extra, and the texture of a wall always differs.
"""
from __future__ import annotations

import argparse
import importlib
import math
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
from PIL import Image, ImageDraw

from .building_kit import AMBIENT
from .render import Model, SquareCamera, render
from .square_stitch import canvas

GRASS = (90, 130, 60, 255)
RED, BLUE = (255, 0, 0, 255), (0, 90, 255, 255)
NEAR = 32       # of 255, a colour that counts as the same


class View(NamedTuple):
    path: str           # `<dat>/<name>`, as `tools.reviews` lists it
    build: Callable[[], Model]
    turn: float         # degrees that bring it on the square grid
    tile: float         # world units that a side of the square tile became
    layout: int = 0     # of the original that it is laid over


def scaled(model: Model, k: float) -> Model:
    """`model` at `k` of its size; shaders see it unscaled."""
    def unscaled(shader):
        def at(wx, wy, sx, sy, *wz):
            return shader(wx / k, wy / k, sx, sy, *(z / k for z in wz))
        at.wants_z = getattr(shader, "wants_z", False)
        return at

    out = Model()
    out.verts = [tuple(k * v for v in p) for p in model.verts]
    out.quads = [q[:7] + (q[7] and unscaled(q[7]),) + q[8:]
                 for q in model.quads]
    return out


def pair(view: View) -> tuple[np.ndarray, np.ndarray]:
    """The original and the model on one canvas."""
    im, ground = canvas(view.path, view.layout)
    ref = np.asarray(im)[:ground + 32, :128]
    model = view.build().turned(math.radians(view.turn), (0, 0), (0, 0))
    model = scaled(model, 1 / view.tile)
    got = render(model, SquareCamera(
        screen_center_y=ground, ambient=AMBIENT,
        img_size=max(ground + 32, 128)))
    return ref, got[:ground + 32, :128]


def score(ref: np.ndarray, got: np.ndarray) -> dict[str, float]:
    a, b = ref[..., 3] > 0, got[..., 3] > 0
    off = np.abs(ref[..., :3].astype(int) - got[..., :3]).max(-1)
    either = (a | b).sum()

    def size(mask, axis):
        on = np.nonzero(mask.any(axis))[0]
        return on[-1] - on[0] + 1
    return {"shape": (a & b).sum() / either,
            "colour": (a & b & (off <= NEAR)).sum() / either,
            "height": size(b, 1) / size(a, 1),
            "width": size(b, 0) / size(a, 0)}


def difference(ref: np.ndarray, got: np.ndarray) -> np.ndarray:
    a, b = ref[..., 3] > 0, got[..., 3] > 0
    off = np.abs(ref[..., :3].astype(int) - got[..., :3]).max(-1)
    out = np.zeros_like(ref)
    out[..., :3] = off[..., None]
    out[..., 3] = 255 * (a & b)
    out[a & ~b] = RED
    out[b & ~a] = BLUE
    return out


def sheet(rows, out: Path, columns: int = 4) -> None:
    """The panels of `rows`, `(name, ref, got)`, at twice their size."""
    panels = []
    for name, ref, got in rows:
        top = min(np.nonzero(im[..., 3].any(1))[0][0] for im in (ref, got))
        im = Image.new("RGBA", (3 * 128, len(ref) - top), GRASS)
        for i, part in enumerate((ref, got, difference(ref, got))):
            im.alpha_composite(Image.fromarray(part[top:]), (128 * i, 0))
        im = im.resize((2 * im.width, 2 * im.height), Image.NEAREST)
        ImageDraw.Draw(im).text((4, 2), name, fill=(255, 255, 255))
        panels.append(im)
    lines = [panels[i:i + columns] for i in range(0, len(panels), columns)]
    heights = [max(p.height for p in line) + 8 for line in lines]
    im = Image.new("RGBA", (columns * 776, sum(heights)), (30, 30, 30, 255))
    for i, line in enumerate(lines):
        for j, p in enumerate(line):
            im.paste(p, (776 * j, sum(heights[:i + 1]) - 8 - p.height))
    im.save(out)


def _measured(view: View):
    ref, got = pair(view)
    name = view.path.rsplit("/", 1)[1] + (f" [{view.layout}]" if view.layout
                                          else "")
    return name, ref, got, score(ref, got)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("scene", help="module of the scene")
    ap.add_argument("names", nargs="*", help="buildings, by default all")
    ap.add_argument("-o", "--out", type=Path, help="write the panels here")
    a = ap.parse_args()
    views = [v for v in importlib.import_module(a.scene).square_views()
             if not a.names or v.path.rsplit("/", 1)[1] in a.names]
    rows = sorted(map(_measured, views),
                  key=lambda r: r[3]["shape"] + r[3]["colour"])
    for name, _, _, s in rows:
        print("  ".join(f"{k} {v:.2f}" for k, v in s.items()), "", name)
    if a.out:
        sheet([r[:3] for r in rows], a.out)


if __name__ == "__main__":
    main()
