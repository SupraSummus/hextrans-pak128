"""The atlas of an asset whose `.dat` names its cells by row and column:
the baker of a scene renders them, `bake_atlas` lays them in a grid."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from .special_colours import SHOWN, SPECIAL, among


def in_256_colours(atlas: np.ndarray) -> Image.Image:
    """The atlas in a palette spread over all its colours, so that none is
    off by more than a few of 255; the first entry is transparent.  The
    `SHOWN` stay as they are, and nothing else becomes a special colour."""
    rgb, palette = atlas[..., :3], np.zeros((256, 3), np.uint8)
    lights = [c for c in sorted(SHOWN) if among(rgb, [c]).any()]
    found = Image.fromarray(rgb).quantize(
        255 - len(lights), method=Image.Quantize.MAXCOVERAGE,
        dither=Image.Dither.NONE)
    others = np.reshape(found.getpalette(), (-1, 3))[:255 - len(lights)]
    palette[1:len(others) + 1] = others
    palette[among(palette, SPECIAL), 2] -= 1
    index = np.where(atlas[..., 3] > 0, np.asarray(found) + 1, 0)
    for k, light in enumerate(lights, 256 - len(lights)):
        palette[k] = light
        index[among(rgb, [light]) & (atlas[..., 3] > 0)] = k
    image = Image.fromarray(index.astype(np.uint8), mode="P")
    image.putpalette(palette.tobytes())
    image.info["transparency"] = 0
    return image


def bake_atlas(out_png: Path, cells: Iterable[np.ndarray], cols: int,
               palette: bool = False) -> list[str]:
    """Write `out_png`, the RGBA `cells`, all of one shape, row by row in
    `cols` columns; the `<stem>.<row>.<col>` a `.dat` names each by, in
    order.

    `palette`: write a PNG `in_256_colours`, less than half the size for
    grainy art, unless it has soft shadows; makeobj expands it."""
    cells = list(cells)
    h, w = cells[0].shape[:2]
    rows = -(-len(cells) // cols)

    atlas = np.zeros((rows * h, cols * w, 4), dtype=np.uint8)
    for i, cell in enumerate(cells):
        r, c = divmod(i, cols)
        atlas[r * h:(r + 1) * h, c * w:(c + 1) * w] = cell

    out_png.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(atlas, mode="RGBA")
    if palette and np.isin(atlas[..., 3], (0, 255)).all():
        image = in_256_colours(atlas)
    image.save(out_png, optimize=palette)

    print(f"wrote {os.path.relpath(out_png)} "
          f"({atlas.shape[1]}x{atlas.shape[0]} px, {len(cells)} cells)")
    return [f"{out_png.stem}.{i // cols}.{i % cols}"
            for i in range(len(cells))]


def bake_distinct(out_png: Path, cells: Iterable[np.ndarray],
                  cols: int) -> list[str]:
    """`bake_atlas` that holds each distinct image once, in the order they
    first come."""
    cells = [(im.tobytes(), im) for im in cells]
    distinct = {}
    for look, im in cells:
        distinct.setdefault(look, im)
    refs = dict(zip(distinct, bake_atlas(out_png, distinct.values(), cols)))
    return [refs[look] for look, _ in cells]
