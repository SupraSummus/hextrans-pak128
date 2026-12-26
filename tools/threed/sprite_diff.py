#!/usr/bin/env python3
"""Rank the vehicles, people and trees by how far they are from the
pak128 drawings they remake, in all the directions pak128 drew.

    python3 -m tools.threed.sprite_diff [SCENE...] [GROUP...] [NAME...]
        [-o sheet.png] [--worst N]

As `square_diff.py`, whose scores these are, does for buildings: a model
is drawn through pak128's square camera and laid over the original, here
at the place where the two overlap most, since pak128 drew the lane of a
road into its images and the hex engine wants them on the axis.
An object scores the mean of its views.
First comes a line a group, then its worst objects.

`-o` draws a block an object: a row of originals, one of models and one
of differences, a column a direction.

A scene lists what it has to compare in `originals()`, a `Sprite` each.
"""
from __future__ import annotations

import argparse
import functools
import importlib
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
from PIL import Image, ImageDraw

from tools.bake_all import modules

from .old_sheets import Directory
from .sprite_kit import SQUARE_ANGLES, Body
from .square_diff import GRASS, closeness, difference, score, tiled


class Sprite(NamedTuple):
    group: str
    folder: str
    cell: int
    name: str
    key: str            # of its images in the old `.dat`; `%s` a direction
    build: Callable[[], Body]
    view: Callable = Directory.view     # `(rgb, drawn)` of a cell of them

    def __str__(self):
        state = self.key.split("[%s]")[0]
        return self.name + ("" if state in ("image", "emptyimage")
                            else f" {state}")


@functools.lru_cache(2)
def directory(folder: str, cell: int):
    old = Directory(folder, cell)
    return old, {keys["name"]: keys for keys in old.objects()}


def drawn_views(old: Directory, keys, key: str, view=Directory.view,
                ) -> dict[str, np.ndarray]:
    """Direction -> the original as RGBA, of the views that were drawn:
    a sheet may name one image for two directions."""
    refs: dict[str, str] = {}
    for h in SQUARE_ANGLES if "%s" in key else ("",):
        ref = keys.get(key % h if "%s" in key else key)
        if ref and ref not in refs.values():
            refs[h] = ref
    out = {}
    for h, ref in refs.items():
        rgb, drawn = view(old, ref)
        if drawn.any():
            out[h] = np.dstack([rgb, 255 * drawn]).astype(np.uint8)
    return out


def views_of(sprite: Sprite) -> dict[str, np.ndarray]:
    old, objects = directory(sprite.folder, sprite.cell)
    return drawn_views(old, objects[sprite.name], sprite.key,
                       sprite.view)


@functools.lru_cache(64)
def on_canvas(shape, data: bytes):
    """A drawing in the middle of a square canvas, and the transform of its
    outline: a fit lays many models over each drawing."""
    ref = np.frombuffer(data, np.uint8).reshape(shape)
    ys, xs = np.nonzero(ref[..., 3])
    ref = ref[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = ref.shape[:2]
    # Room for a model twice as large, and its way from the origin.
    n = (2 * max(h, w) + 71) // 32 * 32
    canvas = np.zeros((n, n, 4), np.uint8)
    top, left = (n - h) // 2, (n - w) // 2
    canvas[top:top + h, left:left + w] = ref
    canvas.flags.writeable = False
    return canvas, np.fft.rfft2(canvas[..., 3] > 0)


def overlaid(ref: np.ndarray, body: Body, heading: str):
    """`(ref, model)` on a canvas, the model where it overlaps most."""
    canvas, a = on_canvas(ref.shape, ref.tobytes())
    n = len(canvas)
    got = body.draw_square(heading, n)
    b = np.fft.rfft2(got[..., 3] > 0)
    both = np.fft.irfft2(a * np.conj(b), (n, n)).round()
    dy, dx = np.unravel_index(both.argmax(), both.shape)
    return canvas, np.roll(got, (dy, dx), (0, 1))


def measured(sprite: Sprite):
    body = sprite.build()
    pairs = {h: overlaid(ref, body, h)
             for h, ref in views_of(sprite).items()}
    scores = {h: score(*p) for h, p in pairs.items()}
    mean = {k: float(np.mean([s[k] for s in scores.values()]))
            for k in ("shape", "colour", "height", "width")}
    return mean, {h: closeness(s) for h, s in scores.items()}


def block(sprite: Sprite) -> Image.Image:
    body = sprite.build()
    columns = []
    for h, ref in views_of(sprite).items():
        ref, got = overlaid(ref, body, h)
        box = Image.fromarray(np.maximum(ref, got)[..., 3]).getbbox()
        columns.append([Image.fromarray(im).crop(box)
                        for im in (ref, got, difference(ref, got))])
    w = [c[0].width + 4 for c in columns]
    high = max(c[0].height for c in columns) + 4
    out = Image.new("RGBA", (sum(w), 3 * high), GRASS)
    for i, column in enumerate(columns):
        for j, im in enumerate(column):
            out.alpha_composite(im, (sum(w[:i]), high * (j + 1) - im.height))
    out = out.resize((2 * out.width, 2 * out.height), Image.NEAREST)
    ImageDraw.Draw(out).text((4, 0), str(sprite), fill=(255, 255, 255))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("what", nargs="*", metavar="SCENE|GROUP|NAME")
    ap.add_argument("-o", "--out", type=Path, help="draw the worst here")
    ap.add_argument("--worst", type=int, default=10, metavar="N",
                    help="how many of a group to list (10)")
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    known = [m for m in modules() if m.endswith(".scene")]
    scenes = [w for w in a.what if w in known]
    wanted = set(a.what) - set(known)
    sprites = [s for m in scenes or known
               for s in getattr(importlib.import_module(m), "originals",
                                tuple)()
               if not wanted or wanted & {s.group, s.name}]
    if not sprites:
        raise SystemExit("nothing to compare")
    with ProcessPoolExecutor(a.jobs) as pool:
        groups: dict[str, list] = {}
        for s, m in zip(sprites, pool.map(measured, sprites, chunksize=4)):
            groups.setdefault(s.group, []).append((closeness(m[0]), s, *m))
        worst = []
        for name, rows in sorted(groups.items(), key=lambda g: np.mean(
                [r[0] for r in g[1]])):
            rows.sort(key=lambda r: r[0])
            print(f"{np.mean([r[0] for r in rows]):.3f}  worst "
                  f"{rows[0][0]:.3f}  {name} ({len(rows)})")
            for _, s, mean, by_view in rows[:a.worst]:
                print("    " + "  ".join(f"{k} {v:.2f}"
                                         for k, v in mean.items())
                      + f"  {s}  worst {min(by_view, key=by_view.get)}")
                worst.append(s)
        everything = [r[0] for rows in groups.values() for r in rows]
        print(f"mean {np.mean(everything):.3f} of 2 over {len(everything)}")
        if a.out:
            tiled(list(pool.map(block, worst)), a.out, 2000)


if __name__ == "__main__":
    main()
