"""The buttons of the terraforming toolbar, the cursor of its slope tools
and the button that turns the map.

    python3 -m base.misc_GUI_64.hex_terraform.scene

Each button is drawn from its line in `menuconf.tab`, so it shows what it
does: to add, drop or change one, edit the toolbar there and bake.
The bake writes the buttons into the menu `BarTools` of `new_menus.dat`.
Row 0 of the sheet holds those without a parameter (`fixed`),
which that file names by hand.

The ground is the map's own, `hex_synth.HexGeom` in small, with its height
steps drawn higher, or a ramp one step high would be 3 px of the button.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image

from landscape.grounds.back_wall.render import FACE_COLOR
from tools.threed import hex_synth
from tools.threed.building import CLIMATE_PNG, TEMPERATE
from tools.threed.special_colours import TRANSPARENT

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
WATER = 0       # climate, as TEMPERATE

CELL, BUTTON, COLUMNS = 64, 32, 8

# A tile 28 px wide with a height step of 5 px.
GEOM = hex_synth.HexGeom(raster_w=28, height_step=12)
LEFT = 2        # of the tile on the button
FOOT = 28       # the row under the ground at height 0

ARROW, ARROW_EDGE = (232, 120, 16), (112, 24, 8)
LETTERS = {"U": ("#..#", "#..#", "#..#", "#..#", ".##."),
           "D": ("###.", "#..#", "#..#", "#..#", "###.")}

BOX, POST = (255, 255, 0), (248, 144, 64)


def climate_texture(climate: int) -> np.ndarray:
    """A `GEOM` cell of the climate's ground, at half its size."""
    x, y = climate * 128 + 64 - GEOM.w, 128 - 2 * GEOM.h
    crop = Image.open(CLIMATE_PNG).convert("RGB").crop(
        (x, y, x + 2 * GEOM.w, y + 2 * GEOM.h))
    return np.asarray(crop.reduce(2), dtype=float)


def button() -> np.ndarray:
    """An empty button: a grey plate, lit from the top left."""
    y, x = np.mgrid[0:BUTTON, 0:BUTTON]
    grey = 204 - (x + y) * 4 // 3
    for ring, (light, dark) in enumerate(((223, 83), (245, 107))):
        last = BUTTON - 1 - ring
        inside = (x >= ring) & (y >= ring) & (x <= last) & (y <= last)
        grey[inside & ((x == ring) | (y == ring))] = light
        grey[inside & ((x == last) | (y == last))] = dark
    return np.repeat(grey[..., None], 3, axis=2).astype(np.uint8)


def tile(climate: int = TEMPERATE, slope: int = 0,
         height: int = 0) -> np.ndarray:
    """A button with a tile of `slope`, `height` steps above the ground
    round it, and the earth that shows between the two: under its near
    edges, or behind its far ones where it lies lower."""
    if not hex_synth.slope_is_valid(slope):
        raise ValueError(f"the pakset has no ground for slope {slope}")
    plate = button()

    def paint(mask, colour, up=0):
        y, x = np.nonzero(mask)
        plate[y + FOOT - GEOM.h - up, x + LEFT] = colour

    corners = hex_synth.decode_corner_heights(slope)
    for wall, ends in enumerate(hex_synth.CLIFF_WALL_ENDPOINTS):
        far = wall < hex_synth.BACK_WALL_COUNT
        tops = [(-height if far else height + corners[c]) * GEOM.lift
                for c in ends]
        if min(tops) >= 0:
            # the tools leave brick walls;
            # opposite ones show the camera faces that look the same way
            paint(hex_synth.wall_mask(wall, 0, *tops, GEOM),
                  FACE_COLOR[True, wall % hex_synth.BACK_WALL_COUNT])
    texture = climate_texture(climate)
    for mask, light in hex_synth.iter_region_shading(
            slope, hex_synth.find_min_partition(slope), GEOM):
        paint(mask, np.clip(texture[mask] * light[:, None], 0, 255),
              max(height, 0) * GEOM.lift)
    return plate


def arrow(plate, up: bool, key: str = "") -> np.ndarray:
    """`plate` with an arrow over the tile and the tool's key, if it has
    one, in the top right corner."""
    half = [0, 1, 2, 3, 4, 5] + [2] * 9    # half widths from the tip
    shape = np.zeros((BUTTON, BUTTON), dtype=bool)
    for y, w in enumerate(half if up else half[::-1], start=4):
        shape[y, 15 - w:17 + w] = True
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


def fixed() -> list[np.ndarray]:
    """The toolbar's own button, those that raise and lower land, and the
    one that turns the map, on which the engine draws the compass."""
    return [tile(height=2), arrow(tile(), True, "U"),
            arrow(tile(), False, "D"), button()]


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
        n = COLUMNS + icon - FIRST_ICON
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
