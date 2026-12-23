#!/usr/bin/env python3
"""Rank the hex remakes by how far they are from the pak128 buildings
they remake: which ones to work on, and where they differ.

    python3 -m tools.threed.square_diff [SCENE...] [NAME...] [-o sheet.png]
    python3 -m tools.threed.square_diff \\
        special_buildings.hex_landmarks.scene Windmill -o diff.png

Without a scene it takes every one, without a name all its buildings.
A model is drawn through pak128's square camera at the size of the
original and laid over it, as `square_stitch.py` has it from the
history.  The list starts with the worst; the columns are

- `shape`: the share of the pixels either image draws that both draw;
- `colour`: the share of them within 32 of 255 in every channel;
- `height`, `width`: of the model in shares of the original.

`-o` draws the original, the model and the difference side by side: red
is missing from the model, blue is extra, grey is how far a colour is off.
Red on one side of a part and blue on the other: it is out of place.
One of them all round: it is too small or too large.

It tells what to look at, not what is right: the texture of a wall always
differs, and ground beyond the square plot counts as extra unless the
scene leaves it out of its views, as those in a `TO_HEX` or with
a `Site.to_hex` do.
Small things strewn about, the shoal of `fish_swarm`, hardly overlap
however good they are: judge their size, number and colour by eye.

A scene says how its models lie on the original in `square_views()`,
a `View` each.  One that lists `SITES` needs them only for those of which
pak128 drew several sides, or whose ground is another on the hexes than
on the square; the rest are compared with layout 0 (`site_views`).
"""
from __future__ import annotations

import argparse
import importlib
import math
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
from PIL import Image, ImageDraw

from tools.bake_all import modules

from .building import tile_centre
from .building_kit import AMBIENT
from .old_sheets import REPO
from .render import Model, SquareCamera, render
from .sites import Site, models
from .square_stitch import canvas

GRASS = (90, 130, 60, 255)
RED, BLUE = (255, 0, 0, 255), (0, 90, 255, 255)
NEAR = 32       # of 255, a colour that counts as the same
MARGIN = 128    # px above the original that a taller model may take
TILE = 1.24     # `View.tile` of the buildings with a plot to fill


class View(NamedTuple):
    path: str           # `<dat>/<name>`, as `tools.reviews` lists it
    build: Callable[[], Model]
    turn: float         # degrees that bring it on the square grid
    tile: float         # world units that a side of the square tile became
    layout: int = 0     # of the original that it is laid over
    middle: tuple = (0.0, 0.0)  # of the footprint, in the model's plan


# --- Sites --------------------------------------------------------------------

def off_grid(model: Model) -> int:
    """The degrees, -30, 0 or 30, that turn a model facing S or 30° to
    a side of it square to the grid: the ones that bring the most of its
    level edges along the axes."""
    p = np.array(model.verts)[[q[:4] for q in model.quads]]
    edge = (np.roll(p, -1, axis=1) - p).reshape(-1, 3)
    edge = edge[np.abs(edge[:, 2]) < 1e-6]
    angle = np.degrees(np.arctan2(edge[:, 1], edge[:, 0]))

    def squared(turn):
        off = np.abs((angle + turn + 45) % 90 - 45)
        return np.hypot(edge[:, 0], edge[:, 1])[off < 2].sum()
    return max((0, 30, -30), key=squared)


def first_phase(scene: str, name: str) -> Model:
    """By name, since a `Site` with a shader does not go to a worker."""
    site = importlib.import_module(scene).SITES[name]
    return models(site, square=True)[0][0]


def middle(site: Site) -> tuple[float, float]:
    return tile_centre(*((n - 1) / 2 for n in site.dims))


def site_views(scene) -> list[tuple[View, View]]:
    """Two views of each of a scene's `SITES`.  A model faces S, or as
    near to it as the hexes let its walls; an original shows its front
    to the camera, on its S or its E side."""
    root = Path(scene.__file__).parent.parent.relative_to(REPO)
    out = []
    for name, site in scene.SITES.items():
        build = partial(first_phase, scene.__name__, name)
        turn = off_grid(build())
        out.append(tuple(
            View(f"{root}/{site.stem}.dat/{name}", build, t, TILE,
                 middle=middle(site)) for t in (turn, turn + 90)))
    return out


def all_sides(scene: str, name: str, path: str, turn: float) -> list[View]:
    """The four views pak128 drew of a site: `turn` brings the model on
    the first, a quarter turn more on each of the others."""
    site = importlib.import_module(scene).SITES[name]
    return [View(path, partial(first_phase, scene, name), turn + 90 * k, TILE,
                 k, middle(site)) for k in range(4)]


def views(scene) -> list[tuple[View, ...]]:
    """What a scene has to compare, each as the views to take the best
    of."""
    own = [(v,) for v in getattr(scene, "square_views", tuple)()]
    if not hasattr(scene, "SITES"):
        return own
    done = {v.path for v, in own}
    return own + [c for c in site_views(scene) if c[0].path not in done]


# --- Comparing ----------------------------------------------------------------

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
    im, (col, row) = canvas(view.path, view.layout)
    ref = np.pad(np.asarray(im), ((MARGIN, 0), (0, 0), (0, 0)))
    h, w = ref.shape[:2]
    # The camera has the origin in column 64; this is a step to the right.
    right = (col - 64) / 128
    model = view.build().turned(math.radians(view.turn), view.middle, (0, 0))
    model = scaled(model, 1 / view.tile).turned(0, (0, 0), (right, right))
    got = render(model, SquareCamera(
        screen_center_y=row + MARGIN, ambient=AMBIENT, img_size=max(h, w)))
    return ref, got[:h, :w]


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


def sheet(rows, out: Path, width: int = 3104) -> None:
    """The panels of `rows`, `(name, ref, got)`, at twice their size, in
    columns of the widest."""
    panels = []
    for name, ref, got in rows:
        box = Image.fromarray(np.maximum(ref, got)[..., 3]).getbbox()
        parts = [Image.fromarray(im).crop(box)
                 for im in (ref, got, difference(ref, got))]
        w, h = parts[0].size
        im = Image.new("RGBA", (3 * w, h), GRASS)
        for i, part in enumerate(parts):
            im.alpha_composite(part, (w * i, 0))
        im = im.resize((2 * im.width, 2 * im.height), Image.NEAREST)
        ImageDraw.Draw(im).text((4, 2), name, fill=(255, 255, 255))
        panels.append(im)
    pitch = 8 + max(p.width for p in panels)
    columns = max(1, min(len(panels), width // pitch))
    lines = [panels[i:i + columns] for i in range(0, len(panels), columns)]
    heights = [max(p.height for p in line) + 8 for line in lines]
    im = Image.new("RGBA", (columns * pitch, sum(heights)), (30, 30, 30, 255))
    for i, line in enumerate(lines):
        for j, p in enumerate(line):
            im.paste(p, (pitch * j, sum(heights[:i + 1]) - 8 - p.height))
    im.save(out)


def closeness(s: dict[str, float]) -> float:
    return s["shape"] + s["colour"]


def measured(choice: tuple[View, ...]):
    """`(name, ref, got, score)` of the view that is the closest."""
    rows = []
    for view in choice:
        ref, got = pair(view)
        name = view.path.rsplit("/", 1)[1] + (
            f" [{view.layout}]" if view.layout else "")
        rows.append((name, ref, got, score(ref, got)))
    return max(rows, key=lambda r: closeness(r[3]))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("what", nargs="*",
                    help="modules of scenes and names of buildings")
    ap.add_argument("-o", "--out", type=Path, help="write the panels here")
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    known = [m for m in modules() if m.endswith(".scene")]
    scenes = [w for w in a.what if w in known]
    names = [w for w in a.what if w not in known]
    choices = [c for m in scenes or known
               for c in views(importlib.import_module(m))
               if not names or c[0].path.rsplit("/", 1)[1] in names]
    if not choices:
        raise SystemExit("nothing to compare")
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = sorted(pool.map(measured, choices),
                      key=lambda r: closeness(r[3]))
    for name, _, _, s in rows:
        print("  ".join(f"{k} {v:.2f}" for k, v in s.items()), "", name)
    print(f"mean {np.mean([closeness(r[3]) for r in rows]):.3f} of 2"
          f" over {len(rows)}")
    if a.out:
        sheet([r[:3] for r in rows], a.out)


if __name__ == "__main__":
    main()
