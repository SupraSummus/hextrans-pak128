"""Parts and bake plumbing shared by the 3D building scenes.

Buildings on a `Dims=2,2` rhombus stand on its back triangle and keep
the front tile as a yard (see CLAUDE.md, "Multi-tile buildings"):
`RHOMBUS_FRAME` has its origin on the vertex the triangle's three
hexes share and `s` pointing at the front tile's centre, `FRONT_S`
away.  On an odd `Dims=n,n` rhombus they stand on the hex disc round
its centre tile and keep the two tips outside it as yards
(`centre_frame`).  Walls, roofs and facades take a `Palette`, so a brick hall and
a plastered mine house are the same parts.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from . import icons
from .bespoke import bake_atlas, bake_distinct
from .building import (
    ASIDE, NEIGHBOURS, SKY, SQRT3, composite, footprint, ground_cell,
    layout_frame, layout_tile, layout_turn, render_tiles, tile_centre)
from .dat import OBJ_LINE, edit_dat
from .hex_synth import HEX_CORNER_XY, HexGeom
from .render import (
    SUN_DIR, HexCamera, Model, face_shade, plan_turn, render, unit)
from .shaders import course_shader, speckle_shader
from .solids import Frame, add_block, add_face, add_roof, add_solid

RHOMBUS_FRAME = Frame((0.5, -SQRT3 / 2), origin=(0.5, -SQRT3 / 2))
FRONT_S = 2.0
# 3.3 m: the rail gauge (`rail_params`, 0.0948) puts a world unit at 15 m.
STOREY = 0.22
# The wall away from the sun gets 0.7 of the light of the other, as in
# pak128 (TODO.md, "pak128 is lit from lower").
AMBIENT = 0.55
# No wall takes all of the light, so 255 comes out grey: a white wall has
# this paint, which shows as 255 on the brightest one.  A flat top takes
# more light: give it a paint of its own, up to 255.
WHITEST = 255 / face_shade((0.0, -1.0, 0.0), AMBIENT, SUN_DIR)
# Of what is drawn in layers of its own and not by `render_tiles`.
CAMERA = HexCamera(centre=ASIDE, ambient=AMBIENT)
# A turn of the map by 60° turns every building to the layout facing the
# next side; with fewer layouts the engine would show a folded layout's
# images on the turned footprint (`building_desc_t::adjust_layout`).
LAYOUTS = 6


@dataclass(frozen=True)
class Palette:
    wall: tuple[int, int, int]
    trim: tuple[int, int, int]
    roof: tuple[int, int, int]
    plinth: tuple[int, int, int] = (150, 142, 128)
    glass: tuple[int, int, int] = (52, 62, 84)
    door: tuple[int, int, int] = (70, 44, 32)



def centre_frame(dims) -> Frame:
    """Frame of a `Dims=w,h` rhombus: the origin on its middle, `s`
    along the long diagonal towards the front tip.  Tile `(x, y)` lies
    `1.5 (dx + dy)` along `s` and `SQRT3 / 2 (dx - dy)` across, `dx`
    and `dy` its steps from the middle.  On an odd `Dims=n,n` the
    origin is the centre tile, the disc of tiles within `(n - 1) / 2`
    steps of it reaches 2 world units along `s` and 2.6 across it, and
    the tip tile centres lie at `s = ±1.5 (n - 1)`."""
    return Frame(RHOMBUS_FRAME.u, origin=tile_centre((dims[0] - 1) / 2,
                                                     (dims[1] - 1) / 2))


def plot_corners(fr: Frame, half_s, half_p, inset=0.0):
    """World plan corners of the rectangle `|s| <= half_s`,
    `|p| <= half_p` of `fr`, moved `inset` into it: a plot to fence and
    to pass to `ground` as `outline`."""
    s, p = half_s - inset, half_p - inset
    return [fr.world(a * s, b * p, 0.0)[:2]
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


# --- Ground -------------------------------------------------------------------

def outside_distance(dims, wx, wy):
    """Distance from a plan point to the nearest hex outside the
    footprint (negative inside one)."""
    tiles = set(footprint(dims))
    ring = {(x + dx, y + dy) for x, y in tiles for dx, dy in NEIGHBOURS}
    d = np.full(np.shape(wx), np.inf)
    for x, y in ring - tiles:
        cx, cy = tile_centre(x, y)
        ax, ay = np.abs(wx - cx), np.abs(wy - cy)
        d = np.minimum(d, np.maximum(ay, (SQRT3 * ax + ay) / 2) - SQRT3 / 2)
    return d


def footprint_outline(dims, inset: float = 0.0
                      ) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """The hex edges round the footprint as world plan segments, moved
    `inset` into it; neighbouring segments still meet, so a fence or a
    hedge that follows them closes."""
    tiles = set(footprint(dims))
    edges = []                  # two corners and the inward normal
    for x, y in sorted(tiles):
        cx, cy = tile_centre(x, y)
        for dx, dy in NEIGHBOURS:
            if (x + dx, y + dy) in tiles:
                continue
            nx, ny = tile_centre(x + dx, y + dy)
            ux, uy = (nx - cx) / SQRT3, (ny - cy) / SQRT3
            mx, my = cx + ux * SQRT3 / 2, cy + uy * SQRT3 / 2
            edges.append(((mx + 0.5 * uy, my - 0.5 * ux),
                          (mx - 0.5 * uy, my + 0.5 * ux), (-ux, -uy)))
    meeting = {}
    for a, b, n in edges:
        for c in (a, b):
            meeting.setdefault((round(c[0], 6), round(c[1], 6)), []).append(n)

    def moved(c):
        # Where the two edges at `c`, each moved `inset` along its own
        # normal, cross.
        (ax, ay), (bx, by) = meeting[(round(c[0], 6), round(c[1], 6))]
        det = ax * by - ay * bx
        return (c[0] + inset * (by - ay) / det, c[1] + inset * (ax - bx) / det)

    return [(moved(a), moved(b)) for a, b, _ in edges]


def ground(model: Model, shader, dims=(2, 2), outline=None):
    """One flat quad over the whole footprint, coloured by `shader`;
    each tile's render clips it to its own hex.  With `outline`, four
    plan corners, the quad covers only that and the engine's ground
    shows round it."""
    if outline is None:
        xs, ys = zip(*(tile_centre(x, y) for x, y in footprint(dims)))
        x0, x1, y0, y1 = min(xs) - 1, max(xs) + 1, min(ys) - 1, max(ys) + 1
        outline = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    pts = [(x, y, 0.002) for x, y in outline]
    add_face(model, pts, (0, 0, 0), outward=(*outline[0], -1.0),
             shader=shader)


# --- Walls --------------------------------------------------------------------

def wall_quad(model, fr, a, b, z0, z1, off, color, inward):
    """Quad on the wall from plan point `a` to `b` (frame `(s, p)`),
    pushed `off` along the outward normal `-inward`."""
    ns, np_ = -inward[0], -inward[1]
    pts = [fr.world(a[0] + ns * off, a[1] + np_ * off, z0),
           fr.world(b[0] + ns * off, b[1] + np_ * off, z0),
           fr.world(b[0] + ns * off, b[1] + np_ * off, z1),
           fr.world(a[0] + ns * off, a[1] + np_ * off, z1)]
    inside = fr.world(a[0] + inward[0], a[1] + inward[1], (z0 + z1) / 2)
    add_face(model, pts, color, outward=inside)


def facade(model, fr, a, b, inward, pal: Palette, *, storeys, bays,
           door=False):
    """Windows, storey bands, plinth and corner quoins on one wall."""
    length = math.dist(a, b)
    d = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)

    def at(t):
        return (a[0] + d[0] * t, a[1] + d[1] * t)

    def quad(t0, t1, z0, z1, off, color):
        wall_quad(model, fr, at(t0), at(t1), z0, z1, off, color, inward)

    top = storeys * STOREY
    quad(0, length, 0, 0.06, 0.004, pal.plinth)
    for k in range(1, storeys + 1):
        quad(0, length, k * STOREY - 0.02, k * STOREY, 0.004, pal.trim)
    for t0 in (0, length - 0.05):
        quad(t0, t0 + 0.05, 0.06, top, 0.006, pal.trim)
    pitch = length / bays
    for k in range(storeys):
        z0 = k * STOREY + 0.08
        for i in range(bays):
            c = (i + 0.5) * pitch
            if door and k == 0 and i == bays // 2:
                quad(c - 0.08, c + 0.08, 0.0, 0.2, 0.006, pal.trim)
                quad(c - 0.055, c + 0.055, 0.0, 0.17, 0.01, pal.door)
                continue
            quad(c - 0.05, c + 0.05, z0 - 0.015, z0 + 0.15, 0.006, pal.trim)
            quad(c - 0.034, c + 0.034, z0, z0 + 0.135, 0.01, pal.glass)


def stepped_gable(model, fr, s, w, z_eave, z_ridge, pal: Palette, steps=4):
    """Gable at `s` stepping up to the ridge, each step capped in trim;
    it faces `+s`."""
    for k in range(steps):
        half = w * (1 - (k + 0.5) / steps)
        z0 = z_eave + (z_ridge - z_eave) * k / steps
        z1 = z_eave + (z_ridge - z_eave) * (k + 1) / steps
        add_block(model, fr, s - 0.06, s, -half, half, z0, z1, pal.wall,
                  side_shader=speckle_shader(pal.wall))
        add_block(model, fr, s - 0.07, s + 0.01, -half - 0.01, half + 0.01,
                  z1, z1 + 0.025, pal.trim)


def gabled_block(model, fr, s0, s1, w, storeys, pal: Palette, *,
                 pitch=0.36, door=False, stepped=True, bays=None,
                 wall_shader=None):
    """Block from `s0` to `s1`, `w` either side of the frame axis, under
    a roof with its ridge along `s`: a plain gable at `s0` and, at `s1`,
    the end that faces out, a stepped one or a plain one.  The walls
    are brick or plaster unless `wall_shader` says otherwise."""
    z_eave = storeys * STOREY
    z_ridge = z_eave + pitch
    add_block(model, fr, s0, s1, -w, w, 0, z_eave, pal.wall,
              side_shader=wall_shader or speckle_shader(pal.wall))
    add_block(model, fr, s0 - 0.015, s1 + 0.015, -w - 0.015, w + 0.015,
              z_eave - 0.04, z_eave, pal.trim)
    o = 0.05
    slope = pitch / w
    s_end = s1 - 0.04 if stepped else s1 + 0.04
    for side in (-1, 1):
        add_roof(model, fr, s0 - 0.02 if stepped else s0 - 0.04, s_end,
                 side * (w + o), 0, z_eave - o * slope, z_ridge, 0.03,
                 pal.roof, shader=course_shader(fr, pal.roof))
    gables = [s0] if stepped else [s0, s1]
    for s in gables:
        add_face(model, [fr.world(s, p, z) for p, z in
                         ((-w, z_eave), (w, z_eave), (0, z_ridge))],
                 pal.wall, outward=fr.world((s0 + s1) / 2, 0, z_eave))
    if stepped:
        stepped_gable(model, fr, s1, w + 0.02, z_eave, z_ridge + 0.08, pal)
    bays = bays or max(2, round((s1 - s0) / 0.3))
    for side in (-1, 1):
        facade(model, fr, (s0, side * w), (s1, side * w), (0, -side), pal,
               storeys=storeys, bays=bays)
    facade(model, fr, (s1, -w), (s1, w), (-1, 0), pal, storeys=storeys,
           bays=max(3, round(2 * w / 0.3)), door=door)
    return z_eave, z_ridge


def gable(w, eave, ridge):
    """Cross-section of a pitched roof, `w` either side of the ridge."""
    return [(-w, eave), (0.0, ridge), (w, eave)]


def vault(w, eave, rise, n=10):
    """Cross-section of an arched roof `rise` above the eaves (a half
    ellipse from the ground when `eave` is 0)."""
    return [(-w * math.cos(math.pi * k / n),
             eave + rise * math.sin(math.pi * k / n)) for k in range(n + 1)]


def hall(model, fr, s0, s1, profile, pal: Palette, *, roof_shader=None):
    """A hall from `s0` to `s1` under one cross-section, `profile`
    ((p, z) across, wall to wall): the roof in strips a little past both
    ends, the end walls under it and, when the profile starts above the
    ground, the side walls."""
    shader = roof_shader or speckle_shader(pal.roof)
    for (p0, z0), (p1, z1) in zip(profile, profile[1:]):
        add_roof(model, fr, s0 - 0.03, s1 + 0.03, p0, p1, z0, z1, 0.025,
                 pal.roof, shader=shader)
    inside = fr.world((s0 + s1) / 2, 0, 0.1)
    for s in (s0, s1):
        for (p0, z0), (p1, z1) in zip(profile, profile[1:]):
            add_face(model, [fr.world(s, p0, 0), fr.world(s, p1, 0),
                             fr.world(s, p1, z1), fr.world(s, p0, z0)],
                     pal.wall, outward=inside)
    (w0, eave), w1 = profile[0], profile[-1][0]
    if eave > 0:
        for p in (w0, w1):
            side = 1 if p > 0 else -1
            add_block(model, fr, s0, s1, p - side * 0.02, p, 0, eave,
                      pal.wall, side_shader=speckle_shader(pal.wall))


def side_frame(side, s_centre, fr=RHOMBUS_FRAME):
    """Frame of a wing across `fr`: `s` runs out from `fr`'s axis."""
    return Frame((side * fr.v[0], side * fr.v[1]),
                 origin=fr.world(s_centre, 0, 0)[:2])


def add_beam(model, a, b, w, color, *, up=(0.0, 0.0, 1.0), **kw):
    """Square beam `w` thick between world points `a` and `b`."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    d = unit(d)
    side = np.cross(d, up)
    if math.hypot(*side) < 1e-6:
        side = np.cross(d, (1.0, 0.0, 0.0))
    side = unit(side)
    lift = np.cross(side, d)
    h = w / 2
    ring = [side * h + lift * h, -side * h + lift * h,
            -side * h - lift * h, side * h - lift * h]
    add_solid(model, [tuple(a + r) for r in ring], [tuple(b + r) for r in ring],
              color, **kw)


# --- Bake ---------------------------------------------------------------------

def bake_tiles(model: Model, dims, out_png: Path, *, levels: int = 4,
               uncovered=None, leave_out: bool = False,
               **camera) -> list[str]:
    """Write the atlas of `model` sliced over `dims` tiles, one column
    per tile of each of the `LAYOUTS` and one row per height;
    return the `.dat` image lines.  `model` faces S on layout 0, the
    other layouts turn it (`building.layout_turn`).  With `leave_out`,
    a tile outside the hexagon round the tiles the model draws on is
    left out of the footprint (`cell[l][y][x]=0`), free for roads and
    other buildings; the engine takes no other shape
    (`footprint_t::is_convex`), and that only from a factory
    (`building_desc_t::init_cells`).
    `uncovered`, true at the plan points of layout 0 the images leave
    uncovered, frees the tile corners there (`free_corners`).
    `levels` is the most heights a tile may take; `camera` goes to
    `HexCamera`."""
    tiles = {(lo, x, y): stack for lo in range(LAYOUTS)
             for (x, y), stack in render_tiles(model, dims, levels=levels,
                                               ambient=AMBIENT, layout=lo,
                                               **camera).items()}
    kept = {key for lo in range(LAYOUTS)
            for key in hex_hull(lo, dims, [k for k, s in tiles.items()
                                           if k[0] == lo and s], tiles)
            } if leave_out else set(tiles)
    if len({sum(k[0] == lo for k in kept) for lo in range(LAYOUTS)}) > 1:
        raise ValueError("the layouts leave out different tiles: the model "
                         "reaches a sliver of one, seen from some sides only")
    keys = list(tiles)
    rows = max(len(c) for c in tiles.values())
    blank = np.zeros_like(next(c for c in tiles.values() if c)[0])
    entries = [(f"{key}[{z}]",
                lambda c=(tiles[key][z] if z < len(tiles[key]) else blank): c)
               for z in range(rows) for key in keys]
    bake_atlas(out_png=out_png, entries=entries, cols_per_row=len(keys))
    stem = out_png.stem
    free = free_corners(uncovered, dims) if uncovered else {}
    return [f"BackImage[{lo}][{y}][{x}][{z}][0][0]={stem}.{z}.{col}"
            for col, (lo, x, y) in enumerate(keys)
            for z in range(len(tiles[(lo, x, y)]))] + [
        f"cell[{lo}][{y}][{x}]=0" for lo, x, y in keys
        if (lo, x, y) not in kept] + [
        f"free_corners[{lo}][{y}][{x}]={','.join(free[(lo, x, y)])}"
        for lo, x, y in keys if free.get((lo, x, y)) and (lo, x, y) in kept]


# The names of `HEX_CORNER_XY`'s corners in a `.dat`.
CORNERS = ("E", "SE", "SW", "W", "NW", "NE")


def free_corners(uncovered, dims) -> dict[tuple[int, int, int], list[str]]:
    """The corners of each tile `(layout, x, y)` where the ground under
    the building may move anywhere (`surface_t::is_corner_movable`):
    those that, turned back to layout 0 (`building.layout_turn`), lie
    where `uncovered` is true.  So they turn with every 60° step of the
    map, as the engine wants (`building_desc_t::tiles_take_steps`)."""
    out = {}
    for lo in range(LAYOUTS):
        angle, pivot, to = layout_turn(dims, lo)
        back = plan_turn(-angle, to, pivot)
        for x, y in footprint(layout_frame(lo, dims)[2]):
            cx, cy = tile_centre(*layout_tile(lo, dims, x, y))
            out[(lo, x, y)] = [
                name for name, (dx, dy) in zip(CORNERS, HEX_CORNER_XY)
                if uncovered(back((cx + dx, cy + dy)))]
    return out


def hex_hull(layout: int, dims, drawn, keys):
    """The keys `(layout, x, y)` among `keys` whose tiles lie in the
    hexagon round the `drawn` ones: between their least and greatest
    axial q, r and q + r."""
    def axes(key):
        q, r = layout_tile(layout, dims, key[1], key[2])
        return q, r, q + r
    span = list(zip(*map(axes, drawn)))
    return [k for k in keys if k[0] == layout
            and all(min(a) <= c <= max(a) for a, c in zip(span, axes(k)))]


def bake_rotations(models: list[Model], out_png: Path, *, levels: int = 4
                   ) -> list[str]:
    """Write the atlas of a 1x1 building with one model per layout, a
    column per layout and a row per height; return the `.dat` image
    lines (`BackImage` only: nothing on the tile drives under it)."""
    stacks = [render_tiles(m, (1, 1), levels=levels, ambient=AMBIENT)[(0, 0)]
              for m in models]
    rows = max(len(s) for s in stacks)
    blank = np.zeros_like(stacks[0][0])
    entries = [(f"[{lo}][{z}]",
                lambda c=(s[z] if z < len(s) else blank): c)
               for z in range(rows) for lo, s in enumerate(stacks)]
    bake_atlas(out_png=out_png, entries=entries, cols_per_row=len(models))
    return [f"BackImage[{lo}][0][0][{z}][0][0]={out_png.stem}.{z}.{lo}"
            for lo, s in enumerate(stacks) for z in range(len(s))]


def bake_seasons(dat: Path, name: str, seasons: list[list[Model]], *,
                 levels: int = 4) -> None:
    """Bake the 1x1 building `name` of `dat`, for each season one model
    per layout (`bake_rotations`), into `<dat>_hex.png` and, for winter,
    `<dat>_hex_winter.png`, and rewrite its image lines."""
    lines = []
    for season, models in enumerate(seasons):
        out = dat.with_name(f"{dat.stem}_hex{'_winter' * season}.png")
        lines += [line.replace("[0]=", f"[{season}]=")
                  for line in bake_rotations(models, out, levels=levels)]
    rewrite_images(dat, {name: lines})


def bake_layers(cells: list[dict[str, np.ndarray]], out_png: Path
                ) -> list[str]:
    """Write the back and front cell of each layout of a 1x1 building
    side by side; return the `.dat` image lines."""
    bake_atlas(out_png=out_png,
               entries=[(f"{layer}[{lo}]", lambda c=c[layer]: c)
                        for lo, c in enumerate(cells)
                        for layer in ("back", "front")])
    return [f"{key}Image[{lo}][0][0][0][0][0]={out_png.stem}.0.{2 * lo + i}"
            for lo in range(len(cells))
            for i, key in enumerate(("Back", "Front"))]


def cut_at_centre(model: Model, camera) -> dict[str, np.ndarray]:
    """Back and front image of a 1x1 building that stands across the
    tile centre, cut on the plane through it: the camera side in front,
    drawn over a vehicle on the tile."""
    return {"back": render(model, camera, plan_keep=lambda wx, wy: wy >= 0),
            "front": render(model, camera, plan_keep=lambda wx, wy: wy < 0)}


DIMS = re.compile(r"(?i)^(dims\s*=\s*\d+\s*,\s*\d+)(\s*,\s*\d+)?")


def set_layouts(dat: Path, layouts: int | dict[str, int]) -> None:
    """`Dims=w,h,n` for buildings in `dat`: `n` by object name, or an
    `n` for every building whose `Dims` already gives a count.  The
    others in the file are legacy art, left to makeobj's count."""
    def edit(lines):
        out, name = [], None
        for line in lines:
            if line.lower().startswith("name="):
                name = line[len("name="):].strip()
            if isinstance(layouts, int):
                m = DIMS.match(line)
                n = layouts if m and m.group(2) else None
            else:
                n = layouts.get(name)
            out.append(line if n is None
                       else DIMS.sub(rf"\g<1>,{n}", line))
        return out
    edit_dat(dat, edit)


# What a bake writes into an object: its images under any key, commented
# out ones too, and what only qualifies them.
IMAGE_LINE = re.compile(
    r"^\s*#?\s*((?!freightimagetype)\w*(Image|Diagonal)\w*|"
    r"(back|front)(start|ramp|pillar)2?|crossing|nomast|cell|free_corners)\[|^\s*animation_time\s*=", re.I)

def rewrite_images(dat: Path, images: dict[str, list[str]]) -> None:
    """In `dat`, put the lines `images[name]` in place of the
    `IMAGE_LINE`s of each object named, where the first of them was; the
    comments among them described the old cells and go too.  Names match
    in any case, so a file stem can name its object; one without image
    lines is an error.  The sheets the lines name are written already: the
    icons and cursors are cut from them (`icons.bake`)."""
    images = {name.lower(): lines for name, lines in images.items()}

    def edit(lines):
        name, own = None, {}
        for i, line in enumerate(lines):
            if OBJ_LINE.match(line):
                name = None
            elif line.lower().startswith("name="):
                name = line.split("=", 1)[1].strip().lower()
            if name in images and IMAGE_LINE.match(line):
                own.setdefault(name, []).append(i)
        if missing := images.keys() - own.keys():
            raise ValueError(f"{dat}: no image lines for {sorted(missing)}")
        put = {at[0]: images[name] for name, at in own.items()}
        gone = {i for at in own.values() for i in range(at[0], at[-1] + 1)
                if i in at or lines[i].startswith("#")}
        return [new for i, line in enumerate(lines)
                for new in put.get(i, () if i in gone else (line,))]
    edit_dat(dat, edit)
    icons.bake(dat)


def at_foot(img: np.ndarray, size: int) -> np.ndarray:
    """`img` at the foot, on the left, of an empty cell of `size` px."""
    h, w = img.shape[:2]
    if img[:max(0, h - size), :, 3].any():
        raise ValueError(f"image is taller than its cell of {size} px")
    out = np.zeros((size, size, 4), np.uint8)
    out[-min(h, size):, :w] = img[-size:]
    return out


def bake_keyed(dat: Path, cells: Iterable[tuple[str, str, np.ndarray]],
               cols: int = 6, extra: Iterable[str] = (),
               size: int = 128) -> None:
    """Atlas `<dat>_hex.png` of the distinct images among `cells`,
    `(object, key, image)`, and the image lines of each object of `dat`
    keyed on it, followed by the `extra` ones; an empty image is `-`.
    In a directory packed with cells of `size` px the tile is drawn at
    the foot of one, and the key lifts it back into place."""
    cells = [(name, key, at_foot(img, size)) for name, key, img in cells]
    lift = f",0,{128 - size}" if size > 128 else ""
    drawn = [img[..., 3].any() for _, _, img in cells]
    refs = iter(bake_distinct(dat.with_name(f"{dat.stem}_hex.png"),
                              [c[2] for c, d in zip(cells, drawn) if d],
                              cols))
    lines: dict[str, list[str]] = {}
    for (name, key, _), d in zip(cells, drawn):
        lines.setdefault(name, []).append(
            f"{key}={next(refs) + lift if d else '-'}")
    rewrite_images(dat, {name: [*own, *extra] for name, own in lines.items()})


def preview(models: list[Model], dims, out: Path, *, levels: int = 4,
            layouts: int = 1, cols: int | None = None, **camera) -> None:
    """The models side by side on grass, as the engine draws them, in
    each of their first `layouts` layouts; a new row every `cols`."""
    grass = ground_cell(HexGeom())
    sheets = [composite({layout_tile(lo, dims, x, y): stack
                         for (x, y), stack in render_tiles(
                             m, dims, levels=levels, ambient=AMBIENT,
                             layout=lo, **camera).items()}, grass)
              for m in models for lo in range(layouts)]
    rows = [sheets[i:i + (cols or len(sheets))]
            for i in range(0, len(sheets), cols or len(sheets))]
    heights = [max(s.height for s in row) for row in rows]
    sheet = Image.new("RGBA", (max(sum(s.width for s in row) for row in rows),
                               sum(heights)), (*SKY, 255))
    for i, row in enumerate(rows):
        x = 0
        for s in row:
            sheet.alpha_composite(s, (x, sum(heights[:i + 1]) - s.height))
            x += s.width
    sheet.save(out)
