"""Multi-tile buildings on the hex grid: one model, one image per tile.

A building `Dims=W,H` covers the axial tiles `(x, y)` for `x < W`,
`y < H` from its origin, the tile `BackImage[layout][y][x][h]` is
drawn on.  Each tile's image is the model clipped to that tile's hex
prism, drawn from the tile's centre; what leans out of the building's
tiles, a crown or a jib, goes with the nearest of them.  The engine
draws a southern tile after a northern one that shares screen columns
with it, which is the order the camera sees the prisms in, so the
clipped images composite back into the whole model.  Heights stack one
raster width apart.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from .hex_synth import HexGeom, silhouette_mask
from .render import HexCamera, Model, render

SQRT3 = math.sqrt(3)
# Axial steps to the six neighbours.
NEIGHBOURS = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))
CLIMATE_PNG = (Path(__file__).resolve().parents[2]
               / "landscape/grounds/texture-climate.png")
TEMPERATE = 4  # climate index in texture-climate.dat
SKY = (231, 255, 255)


def tile_centre(x: int, y: int) -> tuple[float, float]:
    """World centre of axial tile `(x, y)`: +x is SE, +y is S."""
    return 1.5 * x, -SQRT3 * (x / 2 + y)


def footprint(dims: tuple[int, int]) -> list[tuple[int, int]]:
    return [(x, y) for y in range(dims[1]) for x in range(dims[0])]


# The edge each layout faces, as an index of NEIGHBOURS: S, SE, N, NW,
# NE, SW (the engine's ribi_t::layout_to_ribi).
LAYOUT_EDGE = (1, 0, 4, 3, 5, 2)


def layout_frame(layout: int, dims: tuple[int, int]):
    """The axial steps `(u, v)` from tile `(x, y)` to `(x + 1, y)` and
    `(x, y + 1)` of `layout`, and its dims: the engine's
    `building_desc_t::get_footprint` for a building that has the layout.
    Layout 0 has +x SE and +y S."""
    e = LAYOUT_EDGE[layout]
    along, across = NEIGHBOURS[e % 3], NEIGHBOURS[(e + 2) % 3]
    if layout & 1:
        return along, across, (dims[1], dims[0])
    return across, along, dims


def layout_tile(layout: int, dims, x: int, y: int) -> tuple[int, int]:
    """Axial offset of tile `(x, y)` of `layout` from its origin."""
    u, v, _ = layout_frame(layout, dims)
    return u[0] * x + v[0] * y, u[1] * x + v[1] * y


def layout_turn(dims, layout: int):
    """`(angle, pivot, to)` that turn a model built facing S on layout
    0's tiles to face the side of `layout` on that layout's tiles
    (`render.Model.turned`): the two footprints are the same set of
    tiles turned, so their middles meet."""
    def middle(lo):
        _, _, (w, h) = layout_frame(lo, dims)
        return tile_centre(*np.add(layout_tile(lo, dims, w - 1, h - 1),
                                   layout_tile(lo, dims, 0, 0)) / 2)

    def angle(lo):
        x, y = tile_centre(*NEIGHBOURS[LAYOUT_EDGE[lo]])
        return math.atan2(y, x)
    return angle(layout) - angle(0), middle(0), middle(layout)


def outside_distance(tiles, wx, wy):
    """Distance from a plan point to the nearest hex outside the axial
    `tiles` (negative inside one)."""
    tiles = set(tiles)
    ring = {(x + dx, y + dy) for x, y in tiles for dx, dy in NEIGHBOURS}
    d = np.full(np.shape(wx), np.inf)
    for x, y in ring - tiles:
        cx, cy = tile_centre(x, y)
        ax, ay = np.abs(wx - cx), np.abs(wy - cy)
        d = np.minimum(d, np.maximum(ay, (SQRT3 * ax + ay) / 2) - SQRT3 / 2)
    return d


# How far from there the shadow on the open ground grows thin.
FADE = 0.35


def fade(im: np.ndarray, camera: HexCamera, tiles=((0, 0),)) -> np.ndarray:
    """`im` with the shadow on the open ground gone at the edge of the
    axial `tiles`: past those that have an image there is none."""
    y, x = np.nonzero((im[..., 3] > 0) & (im[..., 3] < 255))
    far = outside_distance(tiles, *camera.ground_at(x + 0.5, y + 0.5))
    im[y, x, 3] = im[y, x, 3] * np.minimum(far / FADE, 1.0).clip(0.0)
    return im


# The heights a tile may take, room for the tallest.  One number for all:
# a shader counts the rows from the top, so with another one the grain of
# every building would be drawn anew.
LEVELS = 6


def render_tiles(model: Model, dims: tuple[int, int], *,
                 ground: bool = True, layout: int = 0,
                 **camera) -> dict[tuple[int, int], list[np.ndarray]]:
    """Per tile of `layout`, the stack of cell images from the ground
    up, without empty cells on top.  The engine stops at the first
    empty height, so an empty cell under a drawn one is an error.
    `ground`: the engine's flat ground lies round the model (see
    `render`); a cell holding only the shadow the model throws on it
    counts as empty.  `model` faces S on layout 0's tiles, and is turned
    to `layout` (`layout_turn`)."""
    model = model.turned(*layout_turn(dims, layout))
    out, stacks = {}, {}
    middles = {t: tile_centre(*layout_tile(layout, dims, *t))
               for t in footprint(layout_frame(layout, dims)[2])}
    for (x, y), centre in middles.items():
        view = HexCamera(centre=centre, levels=LEVELS, others=tuple(
            c for c in middles.values() if c != centre), **camera)
        im = render(model, view, ground=ground)
        w = im.shape[1]
        cells = [im[im.shape[0] - (h + 1) * w:im.shape[0] - h * w]
                 for h in range(LEVELS)]
        drawn = [(c[..., 3] == 255).any() for c in cells]
        n = max((h + 1 for h, d in enumerate(drawn) if d), default=0)
        if not all(drawn[:n]):
            raise ValueError(f"tile {(x, y)}: empty height under a drawn one")
        if drawn[-1]:
            raise ValueError(f"tile {(x, y)}: model reaches the top of "
                             f"{LEVELS} levels; raise LEVELS")
        out[(x, y)] = cells[:n]
        if n:
            stacks[layout_tile(layout, dims, x, y)] = im, view
    for im, view in stacks.values():
        fade(im, view, stacks)
    return out


def ground_cell(geom: HexGeom) -> Image.Image:
    """Temperate grass cut to the flat tile."""
    climate = Image.open(CLIMATE_PNG).convert("RGBA")
    grass = climate.crop((TEMPERATE * 128, 0,
                          TEMPERATE * 128 + geom.w, geom.h))
    mask = Image.fromarray(silhouette_mask(0, geom))
    cell = Image.new("RGBA", grass.size, (0, 0, 0, 0))
    cell.paste(grass, (0, 0), mask)
    return cell


def over(*images) -> np.ndarray:
    """The RGBA `images`, each drawn over the one before."""
    under = Image.fromarray(images[0])
    for image in images[1:]:
        under.alpha_composite(Image.fromarray(image))
    return np.array(under)


def composite(tiles, ground=None) -> Image.Image:
    """Cell stacks per axial tile, drawn as the engine draws them: back
    to front, heights a cell apart, on `ground` cells over the tiles and
    their neighbours.  For previews."""
    w = next(c for c in tiles.values() if c)[0].shape[1]
    u = w // 4
    area = {(x + dx, y + dy) for x, y in tiles
            for dx, dy in ((0, 0),) + NEIGHBOURS}
    xs = [3 * u * x for x, y in area]
    ys = [u * x + 2 * u * y for x, y in area]
    top = max(len(c) for c in tiles.values()) * w
    ox, oy = -min(xs), -min(ys) + top
    canvas = Image.new("RGBA", (max(xs) + ox + w, max(ys) + oy + w),
                       SKY + (255,))
    order = sorted(area, key=lambda t: (t[0] + 2 * t[1], t[0]))
    if ground is not None:
        for x, y in order:
            canvas.alpha_composite(ground, (3 * u * x + ox,
                                            u * x + 2 * u * y + oy - w))
    for x, y in order:
        for h, cell in enumerate(tiles.get((x, y), [])):
            canvas.alpha_composite(Image.fromarray(cell),
                                   (3 * u * x + ox,
                                    u * x + 2 * u * y + oy - w - h * w))
    return canvas
