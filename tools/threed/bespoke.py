"""Shared plumbing for bespoke 3D assets (vehicles, bridges, buildings, …).

Counterpart to `hex_synth.bake_pakset`, which is specific to slope-keyed
parametric ground bakers (`Obj=ground` .dat header, `Image[<slope>][k]`
keys).  Bespoke assets ship a hand-written .dat that already references
sheet cells by row/col; the renderer's job is just to compose
per-entry RGBA renders into a flat one-row atlas the .dat points at.

A scene file's `bake_pakset()` reduces to:

    HEX_ENTRIES = [
        ("BackImage[NS][0]", lambda: render_segment("NS", "hex")[0]),
        ...
    ]

    def bake_pakset() -> None:
        bake_atlas(out_png=HERE.parent / "rail_060_bridge_hex.png",
                   entries=HEX_ENTRIES)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from PIL import Image

CellFn = Callable[[], np.ndarray]


def in_256_colours(atlas: np.ndarray) -> Image.Image:
    """The atlas in a palette spread over all its colours, so that none is
    off by more than a few of 255; the first entry is transparent."""
    found = Image.fromarray(atlas[..., :3]).quantize(
        255, method=Image.Quantize.MAXCOVERAGE, dither=Image.Dither.NONE)
    index = np.where(atlas[..., 3] > 0, np.asarray(found) + 1, 0)
    image = Image.fromarray(index.astype(np.uint8), mode="P")
    image.putpalette([0, 0, 0] + found.getpalette())
    image.info["transparency"] = 0
    return image


def bake_atlas(*, out_png: Path, entries: Iterable[tuple[str, CellFn]],
               cols_per_row: int | None = None, palette: bool = False,
               verbose: bool = True) -> None:
    """Render each entry's RGBA cell, place them in an atlas grid,
    write `out_png`, print a per-cell bbox summary.

    `entries`: iterable of `(label, cell_fn)`.  `label` is the .dat key
    the cell maps to (e.g. `"BackImage[NS][0]"`); used only for the
    summary printout.  `cell_fn()` returns an HxWx4 uint8 RGBA array;
    every cell must have the same shape.

    `cols_per_row`: atlas grid width.  `None` (default) lays all cells
    in one row — matches small atlases (≤ ~20 cells) where a single
    row is fine and keeps existing PNGs byte-identical.  Pass an
    explicit value when the cell count makes a single row absurdly
    wide; sheet rows fill in entry order, last row may be partial.
    Atlas size is `cols_per_row × cell_w` by `ceil(n/cols) × cell_h`.

    `palette`: write a PNG `in_256_colours`, less than half the size for
    grainy art, unless it has soft shadows; makeobj expands it.
    `verbose`: print the per-cell summary.
    """
    entries = list(entries)
    if not entries:
        raise ValueError("bake_atlas: empty entries")
    cells = [fn() for _label, fn in entries]
    h, w = cells[0].shape[:2]
    cols = cols_per_row if cols_per_row is not None else len(cells)
    rows = (len(cells) + cols - 1) // cols

    atlas = np.zeros((rows * h, cols * w, 4), dtype=np.uint8)
    for i, cell in enumerate(cells):
        r, c = divmod(i, cols)
        atlas[r * h:(r + 1) * h, c * w:(c + 1) * w] = cell

    out_png.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(atlas, mode="RGBA")
    if palette and np.isin(atlas[..., 3], (0, 255)).all():
        image = in_256_colours(atlas)
    image.save(out_png, optimize=palette)

    label_w = max(len(label) for label, _ in entries)
    rel = os.path.relpath(out_png)
    print(f"wrote {rel} "
          f"({atlas.shape[1]}x{atlas.shape[0]} px, {len(cells)} cells)")
    if not verbose:
        return
    for i, ((label, _), cell) in enumerate(zip(entries, cells)):
        r, c = divmod(i, cols)
        m = cell[..., 3] > 0
        if m.any():
            ys, xs = np.where(m)
            bbox = (f"bbox=({int(xs.min())},{int(ys.min())})-"
                    f"({int(xs.max())},{int(ys.max())}) px={int(m.sum())}")
        else:
            bbox = "EMPTY"
        print(f"  r{r}c{c}: {label:<{label_w}s} {bbox}")


def bake_distinct(out_png: Path, cells: Iterable[np.ndarray],
                  cols: int) -> list[str]:
    """Atlas of `cells` holding each distinct image once, in the order
    they first come; the `<stem>.<row>.<col>` reference of every cell
    given, in order."""
    index: dict[bytes, int] = {}
    distinct, refs = [], []
    for img in cells:
        i = index.setdefault(img.tobytes(), len(index))
        if i == len(distinct):
            distinct.append(img)
        refs.append(f"{out_png.stem}.{i // cols}.{i % cols}")
    bake_atlas(out_png=out_png,
               entries=[(ref, lambda img=img: img)
                        for ref, img in zip(refs, distinct)],
               cols_per_row=cols, verbose=False)
    return refs
