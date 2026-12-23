"""City buildings for the hex grid, one tile each, and their bake.

pak128 has well over a thousand city buildings, each a hand-drawn
square sprite.  `cityhouses/measure.py` reads a description of each off
its original, and a `Family` of them bakes in one pass: `measured`
builds the model of one.

A city building turns to face its road on any of the six hex sides:
`stadt_t::orient_city_building` uses layouts 0..5 of an 8-layout
building as S, SE, N, NW, NE, SW (`ribi_t::layout_to_ribi`).  The
bake renders those six and points layouts 6 and 7 at 0 and 1.
Season 1, where the `.dat` has one, is winter: snow on the roofs and
the ground.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image

from .bespoke import bake_atlas
from .building import composite, ground_cell, render_tiles
from .building_kit import AMBIENT, rewrite_images
from .hex_synth import HexGeom
from .plot import PLOT, Look
from .render import Model
from .shaders import grid_shader
from .square_diff import View
from .solids import Frame, add_block, add_face, add_frustum
from .textures import felt, foliage, render_coat, roofing, yard
from .trees import BROAD, SKIRTS, tree
from .way import edge_frame

FACES = ("S", "SE", "N", "NW", "NE", "SW")
SNOW = (238, 240, 244)


# --- Measured buildings ---------------------------------------------------------

TILE = 2 * PLOT     # what a side of pak128's square tile becomes
LOW = 0.04          # a lower block is ground, not a building
SUNK = 0.03         # a roof behind a parapet, and the parapet's width


def leafy(rgb) -> bool:
    r, g, b = rgb
    return g > 0.9 * r and b < 0.75 * g


def hedge(block) -> bool:
    return "roof" not in block and "foot" not in block \
        and block["z"] < 0.8 and leafy(block["top"])


def measured(spec: dict, face: str, snow: bool = False,
             to_hex: bool = True) -> Model:
    """The building `spec` describes, as `cityhouses/measure.py` read it
    off the original.  A plot paved all over is carried on `to_hex`,
    where the neighbours' paving goes on; a garden ends where the
    original's does."""
    model = Model()
    fr = edge_frame(face)
    look = Look(snow, to_hex)
    for i, b in enumerate(spec["blocks"]):
        # Where two share a wall or a top, the first is seen.
        s0, s1, p0, p1 = (TILE * v + d * i for v, d in zip(
            b["plan"], (4e-4, -4e-4, 4e-4, -4e-4)))
        z = max(TILE * b["z"], 0.012) - 4e-4 * i
        if b["z"] <= LOW and "roof" not in b:
            if min(s1, -s0, p1, -p0) > 0.9 * PLOT and not leafy(b["top"]) \
                    and max(b["top"]) < 1.3 * min(b["top"]):
                s0, s1, p0, p1 = (look.out(math.copysign(PLOT, v))
                                  for v in (s0, s1, p0, p1))
            colour = look.lawn(b["top"])
            add_block(model, fr, s0, s1, p0, p1, 0.0, z, colour,
                      top_shader=yard(fr, colour, setts=None if leafy(
                          b["top"]) else 0.07))
        else:
            beside = [_edges(o) for o in spec["blocks"] if o is not b
                      and o["z"] > b["z"] - SUNK]
            _block(model, fr, b, (s0, s1, p0, p1), z, look, beside)
    for t in spec["trees"]:
        _tree(model, fr, t, snow)
    return model


def square_view(path: str, spec: dict, view: int) -> View:
    """The model over the original's layout `view`, a quarter turn
    from the one before."""
    return View(path, partial(measured, spec, "S", to_hex=False),
                90.0 * view, TILE, view)


def _edges(b: dict) -> tuple[float, ...]:
    return tuple(TILE * v for v in b["plan"])


def _block(model, fr: Frame, b: dict, plan, z, look: Look, beside):
    """A box and its roof; `beside` are the plans of the blocks as high."""
    s0, s1, p0, p1 = plan
    roof, wall = b.get("roof", "flat"), b["wall"]
    foot = TILE * b.get("foot", 0.0)
    colour = look.roof(b["top"])
    if roof == "round":
        middle, r = ((s0 + s1) / 2, (p0 + p1) / 2), (s1 - s0) / 2
        add_frustum(model, fr, *middle, r, r, foot, z, wall, n=16,
                    side_shader=render_coat(fr, wall),
                    top_shader=felt(fr, colour))
        return
    if roof == "balcony":
        storey, w = TILE * b["rise"], 0.02
        floor = tuple(0.55 * c for c in wall)
        # On the front or the back, and no rail against the wall.
        outer = s1 - w if s0 + s1 > 0 else s0
        rails = ((outer, outer + w, p0, p1),
                 (s0, s1, p0, p0 + w), (s0, s1, p1 - w, p1))
        while z > storey:
            low = z - 0.45 * storey
            add_block(model, fr, *plan, low, low + w, floor, side_color=wall)
            for rail in rails:
                add_block(model, fr, *rail, low + w, z, wall)
            z -= storey
        return
    leaves = hedge(b) and foliage(b["top"], 0.05, snow=look.snow)
    corners = {"S": ((s1, p0), (s1, p1)), "E": ((s1, p1), (s0, p1)),
               "N": ((s0, p1), (s0, p0)), "W": ((s0, p0), (s1, p0))}
    if "parapet" in b:
        z -= TILE * SUNK
        for side in corners:
            _parapet(model, fr, side, plan, z, b, look, beside)
    inside = fr.world((s0 + s1) / 2, (p0 + p1) / 2, z / 2)
    for side, (c, d) in corners.items():
        add_face(model, [fr.world(*c, foot), fr.world(*d, foot),
                         fr.world(*d, z), fr.world(*c, z)], wall, outward=inside,
                 shader=leaves or _wall(fr, c, d, b, side))
    if roof == "flat":
        add_face(model, [fr.world(*c, z) for c, _ in corners.values()],
                 colour, outward=inside,
                 shader=leaves or felt(fr, colour))
        return
    top, o = z + TILE * b["rise"], 0.02
    along_s = roof == "gable_s" or roof == "hip" and s1 - s0 > p1 - p0
    # The ridge runs along `a` of the frame that has it for its axis.
    if along_s:
        rf, a0, a1, w = Frame(fr.u, fr.world(0, (p0 + p1) / 2, 0)[:2]), \
            s0, s1, (p1 - p0) / 2
    else:
        rf, a0, a1, w = Frame(fr.v, fr.world((s0 + s1) / 2, 0, 0)[:2]), \
            p0, p1, (s1 - s0) / 2
    cut = w if roof == "hip" else 0.0
    ridge = [rf.world(a0 + cut, 0, top), rf.world(a1 - cut, 0, top)]
    if roof == "hip":
        o = 0.0
    for q in (-w, w):
        low = z - o * (top - z) / w
        out = q + math.copysign(o, q)
        add_face(model, [rf.world(a0, out, low), rf.world(a1, out, low),
                         ridge[1], ridge[0]], colour, outward=inside,
                 shader=roofing(rf, colour))
    for a, r in ((a0, ridge[0]), (a1, ridge[1])):
        end = [rf.world(a, -w, z), rf.world(a, w, z), r]
        if roof == "hip":
            turned = Frame(rf.v, rf.world(a, 0, 0)[:2])
            add_face(model, end, colour, outward=inside,
                     shader=roofing(turned, colour))
        else:
            add_face(model, end, wall, outward=inside,
                     shader=render_coat(fr, wall))


def _parapet(model, fr: Frame, side: str, plan, z, b: dict, look: Look,
             beside):
    """The strip round a flat roof at `z` on one side, but not where the
    roof goes on in a block of `beside`."""
    s0, s1, p0, p1 = plan
    w = TILE * SUNK
    s0, s1 = {"S": (s1 - w, s1), "N": (s0, s0 + w)}.get(side, (s0, s1))
    p0, p1 = {"E": (p1 - w, p1), "W": (p0, p0 + w)}.get(side, (p0, p1))
    along_p = side in "SN"
    free = [(p0, p1) if along_p else (s0, s1)]
    for a0, a1, b0, b1 in beside:
        if not along_p:
            a0, a1, b0, b1, at = b0, b1, a0, a1, (p0 + p1) / 2
        else:
            at = (s0 + s1) / 2
        if a0 < at < a1:
            free = [q for c, d in free
                    for q in ((c, min(d, b0 + w)), (max(c, b1 - w), d))
                    if q[1] - q[0] > 0.01]
    for c, d in free:
        strip = (s0, s1, c, d) if along_p else (c, d, p0, p1)
        add_block(model, fr, *strip, z, z + w, look.roof(b["parapet"]),
                  side_color=b["wall"])


def _wall(fr: Frame, c, d, b: dict, side: str):
    grid, panels = (b.get(k, {}).get(side) for k in ("windows", "panels"))
    if not grid and not panels:
        return render_coat(fr, b["wall"])
    grid = {k: [(TILE * v, TILE * w) for v, w in grid[k]]
            if k in ("cols", "rows") else grid[k] for k in grid or ()}
    return grid_shader(fr, c, d, b["wall"], grid, [
        (*(TILE * v for v in p[:4]), p[4]) for p in panels or ()])


def _tree(model, fr: Frame, t: dict, snow):
    s, p, r, h = (TILE * v for v in (*t["at"], t["r"], t["h"]))
    fir = t["kind"] == "fir"
    tree(model, fr, s, p, h, r, t["colour"], SKIRTS if fir else BROAD,
         foot=0.1 if fir else 0.14, evergreen=fir, snow=snow)


# --- Bake ---------------------------------------------------------------------

def layout_face(layout: int) -> int:
    """The face a layout shows: 0..5 their own, 6 and 7 those of 0, 1."""
    return layout if layout < 6 else layout - 6


def bake_city(models: list[list[Model]], out_png: Path, layouts: int
              ) -> list[str]:
    """Write the atlas of a one-tile city building, `models[season][face]`
    over the six faces, a column per face and a row per season and
    height; return the `.dat` image lines for `layouts` layouts."""
    stacks = [[render_tiles(m, (1, 1), levels=6, ambient=AMBIENT)[(0, 0)]
               for m in row]
              for row in models]
    heights = max(len(s) for row in stacks for s in row)
    blank = np.zeros_like(stacks[0][0][0])
    entries, lines = [], []
    for season, row in enumerate(stacks):
        for z in range(heights):
            for face, s in enumerate(row):
                entries.append((f"[{face}][{z}][{season}]",
                                lambda c=(s[z] if z < len(s) else blank): c))
    bake_atlas(out_png=out_png, entries=entries, cols_per_row=len(FACES),
               palette=True, verbose=False)
    for season, row in enumerate(stacks):
        for layout in range(layouts):
            face = layout_face(layout)
            for z in range(len(row[face])):
                lines.append(f"BackImage[{layout}][0][0][{z}][0][{season}]="
                             f"{out_png.stem}.{season * heights + z}.{face}")
    return lines


def city_buildings(dat: Path) -> list[dict[str, str]]:
    """The `key=value` fields of each building in `dat` (keys
    lower-case), with `seasons`: how many its images have."""
    out = []
    text = dat.read_text(errors="replace")
    for block in re.split(r"(?im)^\s*obj\s*=", text)[1:]:
        if not block.strip().lower().startswith("building"):
            continue
        f = {}
        for line in block.splitlines():
            m = re.match(r"^\s*([A-Za-z_]+)\s*=\s*(.*?)\s*$", line)
            if m:
                f.setdefault(m.group(1).lower(), m.group(2))
        keys = re.findall(r"(?im)^\s*backimage((?:\[\d+\])+)", block)
        f["seasons"] = str(1 + max((int(re.findall(r"\d+", k)[5])
                                     for k in keys if k.count("[") >= 6),
                                    default=0))
        out.append(f)
    return out


class Family:
    """The buildings of some folders of `cityhouses`, and the `specs.json`
    beside their scene that says what each looks like."""

    def __init__(self, scene: str, *folders: str):
        self.home = Path(scene).resolve().parent
        self.folders = [self.home.parent / f for f in folders]

    @functools.cached_property
    def specs(self) -> dict[str, dict]:
        return json.loads((self.home / "specs.json").read_text())

    def buildings(self) -> list[tuple[Path, dict[str, str]]]:
        """Each building's `.dat` and its fields."""
        return [(dat, f) for folder in self.folders
                for dat in sorted(folder.glob("*.dat"))
                for f in city_buildings(dat)]

    def square_views(self):
        """What `tools.threed.square_diff` compares: the views each spec
        was read from."""
        for dat, f in self.buildings():
            path = dat.relative_to(self.home.parents[1]) / f["name"]
            spec = self.specs[f["name"]]
            for view in spec["views"]:
                yield square_view(str(path), spec, view)

    def bake_one(self, dat: Path, f: dict[str, str]) -> None:
        models = [[measured(self.specs[f["name"]], face, season == 1)
                   for face in FACES] for season in range(int(f["seasons"]))]
        png = dat.with_name(f"{dat.stem}_hex.png")
        rewrite_images(dat, {f["name"]: bake_city(models, png, 8)})

    def preview(self, out: Path, count: int, start: int, snow: bool) -> None:
        """`count` buildings from `start`, each facing a different side."""
        grass = ground_cell(HexGeom())
        cells = [composite(render_tiles(
                     measured(self.specs[f["name"]], FACES[k % 6], snow),
                     (1, 1), levels=6, ambient=AMBIENT), grass)
                 for k, (_, f) in enumerate(
                     self.buildings()[start:start + count])]
        w = max(c.width for c in cells)
        h = max(c.height for c in cells)
        cols = 8
        sheet = Image.new("RGBA", (w * cols, h * -(-len(cells) // cols)))
        for k, c in enumerate(cells):
            sheet.alpha_composite(c, ((k % cols) * w,
                                      (k // cols) * h + h - c.height))
        sheet.save(out)

    def main(self) -> None:
        ap = argparse.ArgumentParser()
        ap.add_argument("--preview", type=Path,
                        help="write --count buildings from --start, each "
                             "facing a side, here instead of baking")
        ap.add_argument("--count", type=int, default=24)
        ap.add_argument("--start", type=int, default=0)
        ap.add_argument("--snow", action="store_true")
        a = ap.parse_args()
        if a.preview:
            self.preview(a.preview, a.count, a.start, a.snow)
            return
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
            list(pool.map(self.bake_one, *zip(*self.buildings()),
                          chunksize=8))
        print(f"baked {len(self.buildings())} buildings")
