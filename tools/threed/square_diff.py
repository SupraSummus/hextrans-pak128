#!/usr/bin/env python3
"""Rank the hex remakes by how far they are from the pak128 objects
they remake: which ones to work on, and where they differ.

    python3 -m tools.threed.square_diff [SCENE...] [NAME...] [-o sheet.png]
    python3 -m tools.threed.square_diff --winter SCENE...
    python3 -m tools.threed.square_diff \\
        special_buildings.hex_landmarks.scene Windmill -o diff.png

Without a scene it takes every one, without a name all its objects.
A model is drawn through pak128's square camera at the size of the
original and laid over it, as `square_stitch.py` has it from the
history.  The list starts with the worst; the columns are

- `shape`: the share of the pixels either image draws that both draw;
- `colour`: the share of them within 32 of 255 in every channel;
- `height`, `width`: of the model in shares of the original.

Glass, drawn as every other pixel, counts as whole: a clear pixel with
three of its four neighbours drawn is filled on both sides (`filled`).
A hole two pixels wide stays one, as does a slit but for its ends;
the pixels between the bars of a tight lattice do not.
A pane that should be glass and is solid shows in `colour` only.

`--winter` compares what pak128 drew under snow with the models under
it.  A building's `build` takes `snow=True` for that, and a way, a bridge
or a tunnel is `snow.snowed`.

`-o` draws the original, the model and the difference side by side: red
is missing from the model, blue is extra, grey is how far a colour is off.
Red on one side of a part and blue on the other: it is out of place.
One of them all round: it is too small or too large.

It tells what to look at, not what is right: the texture of a wall always
differs, that of a road or a bed too, and ground beyond the square plot
counts as extra, unless it is an `apron`, which is left out.
A line ends in how much closer the model would be a few pixels aside,
if that is much: pak128 shifted some views of a building on its plot, and
where the others lie right the model is not to blame.

Small things strewn about, the shoal of `fish_swarm`, hardly overlap
however good they are: judge their size, number and colour by eye.
A search that climbs the score hides small parts: it paints them like
the wall, buries them or squeezes them flat.  Let it move a part, but keep
the part's size and contrast.

A scene says how its models lie on the original in `square_views()`,
a `View` each.  One that lists `SITES` needs them only for those of which
pak128 drew several sides, or whose ground is another on the hexes than
on the square; the rest are compared with layout 0 (`site_views`).
Of a way only the straights have a square counterpart (`straights`).
What is drawn before and behind the vehicles, the two sides of a bridge,
is compared as one image.
"""
from __future__ import annotations

import argparse
import importlib
import math
import os
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
from PIL import Image, ImageDraw

from tools.bake_all import modules

from .building import tile_centre
from .building_kit import AMBIENT, APRON
from .old_sheets import REPO
from .render import Model, SquareCamera, face_shade, render
from .sites import Site, models
from .snow import snowed
from .square_stitch import canvas, has_key, has_winter, is_sign, keyed
from .way_topology import StraightPath

GRASS = (90, 130, 60, 255)
RED, BLUE = (255, 0, 0, 255), (0, 90, 255, 255)
NEAR = 32       # of 255, a colour that counts as the same
SLIP = 8        # px a view may lie off where its layout puts it
MARGIN = 128    # px above the original that a taller model may take
TILE = 1.24     # `View.tile` of the buildings with a plot to fill


class View(NamedTuple):
    path: str           # `<dat>/<name>`, as `tools.reviews` lists it
    build: Callable[[], Model]
    turn: float         # degrees that bring it on the square grid
    tile: float         # world units that a side of the square tile became
    layout: int = 0     # of the original that it is laid over
    middle: tuple = (0.0, 0.0)  # of the footprint, in the model's plan
    key: str = ""       # in the `.dat`, of what has no layouts: `image[ns]`
    ambient: float = AMBIENT
    winter: Callable[[], Model] | None = None   # of a way, if not `snowed`
    season: int = 0

    def has_winter(self) -> bool:
        if not self.key:
            return has_winter(self.path, self.layout)
        # The second index of a sign or signal is its state.
        return not is_sign(self.path) and has_key(self.path, self.key + "[1]")

    def under_snow(self) -> "View":
        if not self.key:
            return self._replace(season=1,
                                 build=partial(self.build, snow=True))
        return self._replace(key=self.key + "[1]",
                             build=self.winter or partial(_snowed, self))


def _snowed(view: View) -> Model:
    return snowed(view.build(), face_shade((0.0, 0.0, 1.0), view.ambient))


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


def first_phase(scene: str, name: str, snow=False) -> Model:
    """By name, since a `Site` with a shader does not go to a worker."""
    site = importlib.import_module(scene).SITES[name]
    return models(site, snow, square=True)[0][0]


def middle(site: Site) -> tuple[float, float]:
    return tile_centre(*((n - 1) / 2 for n in site.dims))


def path_of(scene, name: str) -> str:
    root = Path(scene.__file__).parent.parent.relative_to(REPO)
    return f"{root}/{scene.SITES[name].stem}.dat/{name}"


def site_views(scene) -> list[tuple[View, View]]:
    """Two views of each of a scene's `SITES`.  A model faces S, or as
    near to it as the hexes let its walls; an original shows its front
    to the camera, on its S or its E side."""
    out = []
    for name, site in scene.SITES.items():
        build = partial(first_phase, scene.__name__, name)
        turn = off_grid(build())
        out.append(tuple(
            View(path_of(scene, name), build, t, TILE,
                 middle=middle(site)) for t in (turn, turn + 90)))
    return out


def sides(scene: str, name: str, turn: float = 0.0,
          quarters=range(4)) -> list[View]:
    """The views of a site of which pak128 drew more than one: `turn`
    brings the model on the square grid, and so many `quarters` more on
    the original's layout 0, 1, ..."""
    module = importlib.import_module(scene)
    site = module.SITES[name]
    return [View(path_of(module, name), partial(first_phase, scene, name),
                 turn + 90 * q, TILE, k, middle(site))
            for k, q in enumerate(quarters)]


# --- Ways ---------------------------------------------------------------------

def _straight(cs, turn: float) -> Model:
    a = math.radians(turn)
    x, y = -math.sin(a) / 2, math.cos(a) / 2
    cap = (-2 * y, 2 * x)
    m = Model()
    cs.paint_straight(m, StraightPath((-x, -y), (x, y), cap, cap))
    return m


def straights(path: str, cs, south: bool = False) -> list[View]:
    """The two straights of the way `path` with the cross-section `cs`,
    which is laid before a camera in the `south`, as on the hexes, if it
    asks there which side of the way is the near one (`wires`)."""
    off = 45 if south else 0
    return [View(path, partial(_straight, cs, turn - off), off, 1, key=key,
                 ambient=cs.ambient)
            for key, turn in (("image[ns]", 0.0), ("image[ew]", 90.0))]


def tier_views(tiers: dict, root: Path) -> list[View]:
    """The straights of each of `tiers`, by the stem of its `.dat` in
    `root`, where the object has that name in any case."""
    return [v for name, cs in tiers.items() for v in straights(
        f"{root.relative_to(REPO)}/{name}.dat/{name}", cs)]


# --- Comparing ----------------------------------------------------------------

def views(scene) -> list[tuple[View, ...]]:
    """What a scene has to compare, each as the views to take the best
    of."""
    own = [(v,) for v in getattr(scene, "square_views", tuple)()]
    if not hasattr(scene, "SITES"):
        return own
    done = {v.path for v, in own}
    return own + [c for c in site_views(scene) if c[0].path not in done]


def pair(view: View) -> tuple[np.ndarray, np.ndarray]:
    """The original and the model on one canvas."""
    im, (col, row) = (keyed(view.path, view.key) if view.key
                      else canvas(view.path, view.layout, view.season))
    ref = np.pad(np.asarray(im), ((MARGIN, 0), (0, 0), (0, 0)))
    h, w = ref.shape[:2]
    # The camera has the origin in column 64; this is a step to the right.
    right = (col - 64) / 128
    model = view.build()
    model.quads = [q for q in model.quads if q[5] != APRON]
    model = model.turned(math.radians(view.turn), view.middle, (0, 0))
    model = model.scaled(1 / view.tile).turned(0, (0, 0), (right, right))
    camera = SquareCamera(screen_center_y=row + 0.5 + MARGIN,
                          ambient=view.ambient,
                          img_size=max(h, w))
    if not view.key:
        return ref, render(model, camera)[:h, :w]
    # The engine draws the front of a way over its back.
    got, front = (Image.fromarray(render(model, camera, layer))
                  for layer in ("back", "front"))
    got.alpha_composite(front)
    return ref, np.asarray(got)[:h, :w]


def filled(im: np.ndarray) -> np.ndarray:
    """`im` with every clear pixel that has at least three of its four
    neighbours drawn, as those of glass, in their mean colour.  Else two
    panes alike score by whether they begin on the same pixel."""
    on = np.pad(im[..., 3] > 0, 1).astype(np.uint8)
    n = on[:-2, 1:-1] + on[2:, 1:-1] + on[1:-1, :-2] + on[1:-1, 2:]
    y, x = np.nonzero((n >= 3) & (im[..., 3] == 0))
    total = np.zeros((len(y), 3), int)
    for v, u in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
        there = on[v + 1, u + 1] > 0
        total[there] += im[v[there], u[there], :3]
    out = im.copy()
    out[y, x, :3] = total // n[y, x][:, None]
    out[y, x, 3] = 255
    return out


def score(ref: np.ndarray, got: np.ndarray) -> dict[str, float]:
    ref, got = filled(ref), filled(got)
    a, b = ref[..., 3] > 0, got[..., 3] > 0
    both = a & b
    off = np.abs(ref[both][:, :3].astype(int) - got[both][:, :3]).max(-1)
    either = (a | b).sum()

    def size(mask, axis):
        on = np.nonzero(mask.any(axis))[0]
        return on[-1] - on[0] + 1
    return {"shape": both.sum() / either,
            "colour": (off <= NEAR).sum() / either,
            "height": size(b, 1) / size(a, 1),
            "width": size(b, 0) / size(a, 0)}


def difference(ref: np.ndarray, got: np.ndarray) -> np.ndarray:
    ref, got = filled(ref), filled(got)
    a, b = ref[..., 3] > 0, got[..., 3] > 0
    off = np.abs(ref[..., :3].astype(int) - got[..., :3]).max(-1)
    out = np.zeros_like(ref)
    out[..., :3] = off[..., None]
    out[..., 3] = 255 * (a & b)
    out[a & ~b] = RED
    out[b & ~a] = BLUE
    return out


def tiled(panels: list[Image.Image], out: Path, width: int) -> None:
    """The `panels` in columns of the widest, on a sheet about `width`
    wide."""
    pitch = 8 + max(p.width for p in panels)
    columns = max(1, min(len(panels), width // pitch))
    lines = [panels[i:i + columns] for i in range(0, len(panels), columns)]
    heights = [max(p.height for p in line) + 8 for line in lines]
    im = Image.new("RGBA", (columns * pitch, sum(heights)), (30, 30, 30, 255))
    for i, line in enumerate(lines):
        for j, p in enumerate(line):
            im.paste(p, (pitch * j, sum(heights[:i + 1]) - 8 - p.height))
    im.save(out)


def sheet(rows, out: Path) -> None:
    """The panels of `rows`, `(name, ref, got)`, at twice their size."""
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
    tiled(panels, out, 3104)


def closeness(s: dict[str, float]) -> float:
    return s["shape"] + s["colour"]


def slipped(ref: np.ndarray, got: np.ndarray) -> tuple[int, int, float]:
    """The step right and down of the model that brings it closer to the
    original than any step a pixel longer or shorter, and what the score
    gains by it."""
    ref, got = (np.pad(im, ((SLIP, SLIP), (SLIP, SLIP), (0, 0)))
                for im in (ref, got))

    @cache
    def close(x, y):
        return closeness(score(ref, np.roll(got, (y, x), (0, 1))))
    at, last = (0, 0), None
    while at != last and max(map(abs, at)) < SLIP:
        x, y = last = at
        at = max(((x + i, y + j) for i in (0, -1, 1) for j in (0, -1, 1)),
                 key=lambda q: close(*q))
    return *at, close(*at) - close(0, 0)


def measured(choice: tuple[View, ...]):
    """`(name, ref, got, score, slip)` of the view that is the closest."""
    rows = []
    for view in choice:
        ref, got = pair(view)
        name = view.path.rsplit("/", 1)[1] + (
            f" [{view.layout}]" if view.layout else "") + (
            f" {view.key}" if view.key else "")
        rows.append((name, ref, got, score(ref, got)))
    best = max(rows, key=lambda r: closeness(r[3]))
    return *best, slipped(*best[1:3])


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("what", nargs="*",
                    help="modules of scenes and names of objects")
    ap.add_argument("--winter", action="store_true",
                    help="compare what pak128 drew under snow")
    ap.add_argument("-o", "--out", type=Path, help="write the panels here")
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    known = [m for m in modules() if m.endswith(".scene")]
    scenes = [w for w in a.what if w in known]
    names = [w for w in a.what if w not in known]
    choices = [c for m in scenes or known
               for c in views(importlib.import_module(m))
               if not names or c[0].path.rsplit("/", 1)[1] in names]
    if a.winter:
        choices = [tuple(v.under_snow() for v in c) for c in choices
                   if c[0].has_winter()]
    if not choices:
        raise SystemExit("nothing to compare")
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = sorted(pool.map(measured, choices),
                      key=lambda r: closeness(r[3]))
    for name, _, _, s, (x, y, gain) in rows:
        print("  ".join(f"{k} {v:.2f}" for k, v in s.items()), "", name,
              f" {gain:.2f} more at {x:+d},{y:+d} px" if gain > 0.05 else "")
    print(f"mean {np.mean([closeness(r[3]) for r in rows]):.3f} of 2"
          f" over {len(rows)}")
    if a.out:
        sheet([r[:3] for r in rows], a.out)


if __name__ == "__main__":
    main()
