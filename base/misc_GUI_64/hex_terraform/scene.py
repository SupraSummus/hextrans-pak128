"""The menu buttons that show a tile: the terraforming toolbar, the grid,
a station's coverage, the underground views, the tools that take ways away; and the cursor of the
slope tools and the button that turns the map.

    python3 -m base.misc_GUI_64.hex_terraform.scene

Each button is drawn from its line in `menuconf.tab`, so it shows what it
does: to add, drop or change one, edit the toolbar there and bake.
The bake writes the buttons into the menu `BarTools` of `new_menus.dat`.
Rows 0 and 1 of the sheet hold those that are not in that toolbar (`fixed`),
which that file names by hand.

The ground is the map's own, `hex_synth.HexGeom` in small, with its height
steps drawn higher, or a ramp one step high would be 3 px of the button.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image

from infrastructure.airport_ways_items.hex_airways.scene import (
    WAYS, AirwaySurface)
from infrastructure.rail_tracks.rail_params import RailCrossSection
from infrastructure.rail_tracks.rail_120_tracks.scene import CS as RAILS
from infrastructure.roads.road_050.scene import CS as TOWN_ROAD
from infrastructure.roads.road_070.scene import CS as ROAD
from infrastructure.tram_tracks.hex_trams.scene import TIERS as TRAMS
from landscape.grounds.back_wall.render import FACE_COLOR
from landscape.grounds.sidewalk.render import BARE, render_sidewalk
from infrastructure.rail_stations.hex_platforms.scene import STOPS
from tools.threed import hex_synth, through_stop
from tools.threed.building import CLIMATE_PNG, TEMPERATE
from tools.threed.buttons import BUTTON, RIM, button, fitted, laid, over
from tools.threed.special_colours import TRANSPARENT
from tools.threed.way_bake import render_flat

MENU = Path(__file__).resolve().parents[1]
CURSORS = MENU.parent / "misc_GUI"
MENUCONF = MENU.parents[1] / "pak128.prototype/config/menuconf.tab"

# `toolbar[2][n]=general_tool[tool],icon,key,parameter #comment`
BUTTON_LINE = re.compile(
    r"(?m)^toolbar\[2\]\[\d+\]=general_tool\[(\d+)\],([^#\n]*)")
FIRST_ICON = 50
# The bake writes the rest of the menu after this line.
WRITTEN = "# terraforming toolbar, written by hex_terraform/scene.py\n"

# Tools and parameters of the engine: `tool/simmenu.h`, `simconst.h`.
SET_SLOPE, CHANGE_WATER, SET_CLIMATE = 4, 38, 39
ALL_UP, ALL_DOWN = 4097, 4098
WATER, ROCKY = 0, 6     # climates, as TEMPERATE

CELL, COLUMNS = 64, 8
FIXED_ROWS = 2

# A tile 28 px wide with a height step of 5 px.
GEOM = hex_synth.HexGeom(raster_w=28, height_step=12)
LEFT = 2        # of the tile on the button
FOOT = 28       # the row under the ground at height 0

ARROW, ARROW_EDGE = (232, 120, 16), (112, 24, 8)
LETTERS = {"U": ("#..#", "#..#", "#..#", "#..#", ".##."),
           "D": ("###.", "#..#", "#..#", "#..#", "###.")}

NE_SW = "SW", "NE"        # the way of a button, like pak128's
GRID_LINE = (104, 52, 0)
SERVED, SERVED_LINE = (174, 209, 255), (255, 128, 0)
STOP_NE = 8     # layout of a stop on a NE-SW way, alone (`through_stop`)
DOZER = 1, 1    # of `wkz_icons.png`
BOX, POST = (255, 255, 0), (248, 144, 64)


def climate_texture(climate: int, geom=GEOM) -> np.ndarray:
    """A `geom` cell of the climate's ground, at half its size."""
    x, y = climate * 128 + 64 - geom.w, 128 - 2 * geom.h
    crop = Image.open(CLIMATE_PNG).convert("RGB").crop(
        (x, y, x + 2 * geom.w, y + 2 * geom.h))
    return np.asarray(crop.reduce(2), dtype=float)


def lay_tile(plate, left: int, foot: int, climate: int, slope: int = 0,
             height: int = 0, geom=GEOM) -> None:
    """Draw a tile of `slope` on `plate`, `height` steps above the ground
    round it, and the earth that shows between the two: under its near
    edges, or behind its far ones where it lies lower.  `(left, foot)` is
    its corner on the ground; the bevel of the button cuts it off."""
    if not hex_synth.slope_is_valid(slope):
        raise ValueError(f"the pakset has no ground for slope {slope}")

    def paint(mask, colour, up=0):
        cell = np.zeros((*mask.shape, 4), dtype=np.uint8)
        cell[mask, :3], cell[mask, 3] = colour, 255
        laid(plate, cell, left, foot - geom.h - up)

    corners = hex_synth.decode_corner_heights(slope)
    for wall, ends in enumerate(hex_synth.CLIFF_WALL_ENDPOINTS):
        far = wall < hex_synth.BACK_WALL_COUNT
        tops = [(-height if far else height + corners[c]) * geom.lift
                for c in ends]
        if min(tops) >= 0:
            # the tools leave brick walls;
            # opposite ones show the camera faces that look the same way
            paint(hex_synth.wall_mask(wall, 0, *tops, geom),
                  FACE_COLOR[True, wall % hex_synth.BACK_WALL_COUNT])
    texture = climate_texture(climate, geom)
    for mask, light in hex_synth.iter_region_shading(
            slope, hex_synth.find_min_partition(slope), geom):
        paint(mask, np.clip(texture[mask] * light[:, None], 0, 255),
              max(height, 0) * geom.lift)


def tile(climate: int = TEMPERATE, slope: int = 0,
         height: int = 0) -> np.ndarray:
    """A button with one tile, as `lay_tile` draws it."""
    plate = button()
    lay_tile(plate, LEFT, FOOT, climate, slope, height)
    return plate


def arrow(plate, up: bool, key: str = "", x: int = 16,
          y: int = 4) -> np.ndarray:
    """`plate` with an arrow, its top at `(x, y)`, and the tool's key, if it
    has one, in the top right corner."""
    half = [0, 1, 2, 3, 4, 5] + [2] * 9    # half widths from the tip
    shape = np.zeros((BUTTON, BUTTON), dtype=bool)
    for row, w in enumerate(half if up else half[::-1], start=y):
        shape[row, x - 1 - w:x + 1 + w] = True
    inner = shape.copy()
    for axis in (0, 1):
        for step in (-1, 1):
            inner &= np.roll(shape, step, axis)
    plate[shape] = ARROW_EDGE
    plate[inner] = ARROW
    for y, row in enumerate(LETTERS.get(key, ()), start=3):
        for x, c in enumerate(row, start=25):
            if c == "#":
                plate[y, x] = 255
    return plate


def picture(tool: int, parameter: int) -> np.ndarray:
    """The button that starts `tool` with `parameter`."""
    if tool == SET_CLIMATE:
        return tile(climate=parameter)
    if tool == CHANGE_WATER:
        return arrow(tile(climate=WATER), parameter > 0)
    if tool == SET_SLOPE:
        if parameter in (ALL_UP, ALL_DOWN):
            return tile(height=1 if parameter == ALL_UP else -1)
        return tile(slope=parameter)
    raise ValueError(f"no picture for general_tool[{tool}]")


# --- Many tiles on one button -------------------------------------------------

# Small enough that a whole one shows with its neighbours.
GRID = hex_synth.HexGeom(raster_w=20, height_step=16)


def tiles(geom=GRID):
    """The tiles the face of a button shows, back to front: the axial
    `(x, y)` of each, +x SE and +y S, and its place for `lay_tile`.  Tile
    `(0, 0)` lies a little below the middle."""
    u = geom.u
    for y in range(-6, 7):
        for x in range(-3, 4):
            # a row of the screen at a time
            row = y - x // 2 if x % 2 == 0 else y - (x + 1) // 2
            yield x, row, 6 + 3 * u * x, 27 + u * x + 2 * u * row


def lines(plate, left, foot, colour, geom=GRID) -> None:
    """The outline of a flat tile along its far edges: its neighbours draw
    the others."""
    cell = np.zeros((geom.h, geom.w, 4), dtype=np.uint8)
    cell[hex_synth.outline_mask(0, hex_synth.HEX_BACK_PATH, geom)] = (
        *colour, 255)
    laid(plate, cell, left, foot - geom.h)


def grid() -> np.ndarray:
    """The button that shows the grid."""
    plate = button()
    for _, _, left, foot in tiles():
        lines(plate, left, foot, GRID_LINE)
    return plate


def coverage() -> np.ndarray:
    """The button that shows what a station serves: tiles marked round a
    platform on the right."""
    plate = button()
    plate[RIM:-RIM, RIM:-RIM] = SERVED
    for _, _, left, foot in tiles():
        lines(plate, left, foot, SERVED_LINE)
    stop = next(st for st in STOPS if st.name == "train_station_modern")
    img = over(*through_stop.render_layers(stop, STOP_NE).values())
    laid(plate, fitted(img, 0.5), 6, -24)
    return plate


def underground(slice_: bool) -> np.ndarray:
    """The view below ground: a gallery to the north-east between tiles of
    solid rock, and with `slice_` the land behind it, cut open."""
    plate = button()
    plate[RIM:-RIM, RIM:-RIM] = 0
    for x, y, left, foot in tiles():
        behind = x + y < 0
        if x + y == 0:
            lay_tile(plate, left, foot, ROCKY, geom=GRID)
        if behind and slice_:
            lay_tile(plate, left, foot, TEMPERATE, height=1, geom=GRID)
            foot -= GRID.lift
        lines(plate, left, foot, GRID_LINE)
    return plate


# --- Ways ---------------------------------------------------------------------

def bulldozer() -> np.ndarray:
    """pak128's bulldozer, off the button that has it alone (its key is in
    the corner)."""
    r, c = DOZER
    plate = np.asarray(Image.open(MENU / "wkz_icons.png").convert("RGB"))[
        r * CELL:r * CELL + BUTTON, c * CELL:c * CELL + BUTTON]
    off = np.abs(plate.astype(int) - button()).max(-1) > 8
    off[:8] = off[:, :RIM] = off[-RIM:] = False
    return np.dstack((plate, off * np.uint8(255)))


def tile_of(*cells) -> np.ndarray:
    """The 128 px cells of a tile, one over another, as small as `tile`."""
    foot = hex_synth.HexGeom().bot_y
    return fitted(over(*cells)[foot - 80:foot], GEOM.w / 128)


def remover(plate=None, way=None) -> np.ndarray:
    """The tool that takes a way off: the bulldozer over a tile of it, or
    over a stretch of `way` at the size of the map."""
    plate = button() if plate is None else plate
    if way is not None:
        cell = render_flat(way, NE_SW)
        laid(plate, cell, BUTTON // 2 - 64, 19 - hex_synth.HexGeom().mid_y)
    laid(plate, bulldozer(), 0, -3)
    return plate


def paved(*cells) -> np.ndarray:
    """A button with a tile made of `cells`."""
    plate, img = button(), tile_of(*cells)
    laid(plate, img, LEFT, FOOT - img.shape[0])
    return plate


def town_road() -> np.ndarray:
    """A street between its pavements."""
    return paved(render_sidewalk(BARE, hex_synth.HexGeom()),
                 render_flat(TOWN_ROAD, NE_SW))


def fixed() -> list[np.ndarray]:
    """The toolbar's own button, those that raise and lower land, the one
    that turns the map, on which the engine draws the compass; the grid, the
    view underground, whole and in slices, and one slice up and down; the
    tools that remove rails, water, runways, roads and trams, the one that
    builds a town's road, and what a station serves."""
    runway = AirwaySurface(
        next(w for w in WAYS if w.stem == "modern_runway"))
    tram = next(p for p in TRAMS if p.name == "tram_track_070_b")
    return [
        tile(height=2), arrow(tile(), True, "U"), arrow(tile(), False, "D"),
        button(), grid(), underground(False), underground(True),
        arrow(underground(True), True, x=24, y=15),
        arrow(underground(True), False, x=24, y=14),
        remover(way=RAILS), remover(tile(climate=WATER)),
        remover(paved(render_flat(runway, NE_SW))),
        remover(paved(render_flat(ROAD, NE_SW))),
        remover(way=RailCrossSection(tram)), town_road(), coverage()]


def cursor() -> Image.Image:
    """The box of the slope tools: the outline of the tile, and the same
    two steps up, as high as a ramp can rise."""
    geom = hex_synth.HexGeom()
    cell = np.zeros((geom.h, geom.w, 4), dtype=np.uint8)
    for x, foot in zip(geom.vx, geom.vy_base):
        x = min(max(x, 1), geom.w - 2)
        cell[foot - 2 * geom.lift:foot, x - 1:x + 2] = (*POST, 255)
    for height in (0, 2):
        slope = height * sum(hex_synth.CORNER_WEIGHTS)
        for path in (hex_synth.HEX_BACK_PATH, hex_synth.HEX_FRONT_PATH):
            cell[hex_synth.outline_mask(slope, path, geom)] = (*BOX, 255)
    return Image.fromarray(cell, mode="RGBA")


def toolbar() -> dict[int, np.ndarray]:
    """The buttons `menuconf.tab` gives an icon, by its number."""
    buttons = {}
    for tool, rest in BUTTON_LINE.findall(
            MENUCONF.read_text(encoding="latin-1")):
        icon, _, parameter = rest.split(",")
        if int(icon) in buttons:
            raise ValueError(f"two buttons with icon {icon}")
        buttons[int(icon)] = picture(int(tool), int(parameter))
    # makeobj drops, without a word, every image after a missing number
    if sorted(buttons) != list(range(FIRST_ICON, FIRST_ICON + len(buttons))):
        raise ValueError(f"icons must count up from {FIRST_ICON}")
    return buttons


def main() -> None:
    cells = dict(enumerate(fixed()))
    lines = []
    for icon, plate in sorted(toolbar().items()):
        n = FIXED_ROWS * COLUMNS + icon - FIRST_ICON
        cells[n] = plate
        lines.append(f"Image[{icon}]=> terraform_icons_hex."
                     f"{n // COLUMNS}.{n % COLUMNS}\n")

    rows = max(cells) // COLUMNS + 1
    sheet = np.full((rows * CELL, COLUMNS * CELL, 3), TRANSPARENT,
                    dtype=np.uint8)
    for n, plate in cells.items():
        y, x = n // COLUMNS * CELL, n % COLUMNS * CELL
        sheet[y:y + BUTTON, x:x + BUTTON] = plate
    Image.fromarray(sheet).save(MENU / "terraform_icons_hex.png")
    cursor().save(CURSORS / "slope_cursor_hex.png")

    dat = MENU / "new_menus.dat"
    by_hand, _, _ = dat.read_text().partition(WRITTEN)
    dat.write_text(by_hand + WRITTEN + "".join(lines))


if __name__ == "__main__":
    main()
