#!/usr/bin/env python3
"""Contact sheet of way tiers: hex bake laid out as a small network on
grass, next to the tier's legacy pak128 cells.

    python3 -m tools.threed.way_preview infrastructure/roads \
        road_030 road_040 ... -o sheet.png

Each row is one tier.  Left: the legacy square cells named in
`LEGACY_CELLS` (straight, curve, crossing).  Right: the tier's
`<name>_hex.png` cells, with the `<name>_hex_front.png` cell over each
when the tier has one, composited onto temperate ground in the same
draw order the engine uses (back to front), so tile-to-tile joins,
bends of both angles and junctions are visible at once.  The point is
comparing tiers with each other and with pak128, not checking one
cell, so every row shares the same network.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .building import SKY, composite, ground_cell
from .hex_synth import HexGeom
from .old_sheets import REPO
from .square_stitch import cell

ROAD_050 = REPO / "infrastructure/roads/road_050.dat"

# Hex directions in `.dat` key order; axial offsets with +q = SE, +r = S.
DIRS = ("se", "s", "sw", "nw", "n", "ne")
STEP = {"se": (1, 0), "s": (0, 1), "sw": (-1, 1),
        "nw": (-1, 0), "n": (0, -1), "ne": (1, -1)}

# Paths of consecutive tiles; ways connect along each path only, as
# built in game (a side branch on hex touches two spine tiles, so
# connecting by adjacency would invent junctions).  Covers straights,
# both bend angles, a chord street of gentle bends, a 4-way and two
# 3-way junctions, and dead ends.
NETWORK = [
    [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)],      # N-S spine
    [(-1, 2), (0, 2)],                             # 4-way at (0, 2)
    [(0, 2), (1, 2), (2, 2), (3, 1), (3, 0)],      # gentle bends
    [(2, 2), (2, 3)],                              # 3-way at (2, 2)
    [(0, 4), (-1, 5), (-2, 5), (-2, 6)],           # gentle + sharp bend
    [(2, 4), (3, 4), (4, 3), (5, 3), (6, 2)],      # chord street, eastward
    [(4, 3), (4, 4)],                              # 3-way on it
]

# Legacy square cells per tier sheet: straight, curve, crossing.
LEGACY_CELLS = ((1, 5), (2, 5), (1, 7))


def dat_cells(dat: Path, png_stem: str) -> dict[str, tuple[int, int, int]]:
    """`Image[<ribi>]`, or `FrontImage[<ribi>]` of a front atlas, → (row,
    col) in `<png_stem>.png` and how many pixels lower the engine draws the
    cell, from the .dat."""
    cells = {}
    for line in dat.read_text(errors="replace").splitlines():
        line = line.strip().removeprefix("Front")
        if not line.startswith("Image[") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        if not val.startswith(png_stem + "."):
            continue
        ribi = key[len("Image["):key.index("]")]
        ref, *offset = val.split(",")
        row, col = ref[len(png_stem) + 1:].split(".")
        cells.setdefault(ribi, (int(row), int(col),
                                int(offset[1]) if offset else 0))
    return cells


def _network_ribis() -> dict[tuple[int, int], set[str]]:
    by_step = {v: k for k, v in STEP.items()}
    ribis: dict[tuple[int, int], set[str]] = {}
    for path in NETWORK:
        for a, b in zip(path, path[1:]):
            d = by_step[(b[0] - a[0], b[1] - a[1])]
            back = by_step[(a[0] - b[0], a[1] - b[1])]
            ribis.setdefault(a, set()).add(d)
            ribis.setdefault(b, set()).add(back)
    return ribis


def render_network(atlases: list[tuple[Image.Image, dict]], geom: HexGeom,
                   ground: Image.Image) -> Image.Image:
    """`atlases`: the back atlas, then the front one if any, each with its
    `dat_cells`; a tile's front cell is drawn over its back cell."""
    tiles = {}
    for (q, r), ribi in _network_ribis().items():
        key = "_".join(d for d in DIRS if d in ribi)
        at = [cells[key] for _, cells in atlases if key in cells]
        if at:
            both = Image.new("RGBA", (geom.w, geom.h + max(
                drop for *_, drop in at)))
            for (atlas, _), (row, col, drop) in zip(atlases, at):
                both.alpha_composite(atlas.crop(
                    (col * geom.w, row * geom.h,
                     (col + 1) * geom.w, (row + 1) * geom.h)), (0, drop))
            tiles[(q, r)] = [np.asarray(both)]
    return composite(tiles, ground)


def legacy_strip(dat: str, name: str) -> Image.Image:
    """The tier as pak128 drew it, from the history."""
    out = Image.new("RGB", (128 * len(LEGACY_CELLS), 96), SKY)
    for i, (r, c) in enumerate(LEGACY_CELLS):
        # pak128 key colour (231, 255, 255) already matches SKY.
        out.paste(cell(dat, f"{name}.{r}.{c}").convert("RGB").crop(
            (0, 32, 128, 128)), (i * 128, 0))
    return out


def build_sheet(way_dir: Path, names: list[str]) -> Image.Image:
    geom = HexGeom()
    ground = ground_cell(geom)

    rows = []
    for name in names:
        dat = way_dir / f"{name}.dat"
        atlases = [(Image.open(png).convert("RGBA"), dat_cells(dat, png.stem))
                   for png in (way_dir / f"{name}_hex.png",
                               way_dir / f"{name}_hex_front.png")
                   if png.exists()]
        net = render_network(atlases, geom, ground)
        legacy = legacy_strip(dat.as_posix(), name)
        rows.append((name, legacy, net))

    lw = 128 * len(LEGACY_CELLS)
    nw = max(n.width for _, _, n in rows)
    nh = max(n.height for _, _, n in rows)
    sheet = Image.new("RGB", (lw + nw + 24, len(rows) * (nh + 20)), SKY)
    d = ImageDraw.Draw(sheet)
    for i, (name, legacy, net) in enumerate(rows):
        y = i * (nh + 20)
        d.text((4, y + 2), name, fill=(0, 0, 0))
        sheet.paste(legacy, (0, y + 20 + (nh - 96) // 2))
        sheet.paste(net.convert("RGB"), (lw + 24, y + 20))
    return sheet


def junction_preview(renders, out: Path, way_dat: Path = ROAD_050) -> None:
    """Each of `renders` (face -> {layer: cell}) six times round a 6-way
    junction, every one facing it, on the way of `way_dat`, side by side."""
    geom = HexGeom()
    stem = f"{way_dat.stem}_hex"
    road = Image.open(way_dat.with_name(f"{stem}.png")).convert("RGBA")
    cells = dat_cells(way_dat, stem)

    def road_cell(key):
        row, col, _ = cells[key]
        return road.crop((col * geom.w, row * geom.h,
                          (col + 1) * geom.w, (row + 1) * geom.h))

    back = {v: k for k, v in STEP.items()}
    sheets = []
    for render_face in renders:
        tiles = {(0, 0): [np.asarray(road_cell("se_s_sw_nw_n_ne"))]}
        for dq, dr in STEP.values():
            face = back[(-dq, -dr)]
            im = road_cell(face)
            for layer in render_face(face.upper()).values():
                im.alpha_composite(Image.fromarray(layer))
            tiles[(dq, dr)] = [np.asarray(im)]
        sheets.append(composite(tiles, ground_cell(geom)))
    sheet = Image.new("RGBA", (sum(s.width for s in sheets),
                               max(s.height for s in sheets)))
    x = 0
    for s in sheets:
        sheet.alpha_composite(s, (x, 0))
        x += s.width
    sheet.save(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("way_dir", type=Path)
    ap.add_argument("names", nargs="+")
    ap.add_argument("-o", "--out", type=Path, default=Path("way_preview.png"))
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    sheet = build_sheet(a.way_dir, a.names)
    if a.scale != 1.0:
        sheet = sheet.resize((int(sheet.width * a.scale),
                              int(sheet.height * a.scale)), Image.NEAREST)
    sheet.save(a.out)


if __name__ == "__main__":
    main()
