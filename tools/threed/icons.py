"""The `icon` and `cursor` of the objects a player builds, made of the cells
their `.dat` names.

pak128 cut an icon from the object's own sheet: a piece of a way at the size
of the map or a whole building made small, on the plate of a button, under
badges that say what it carries and how fast.  Its cursor showed the object
on the outline of a tile.

`building_kit.rewrite_images` calls `bake` last, so the icons follow their
sheets.  A `.dat` has them in one sheet `<stem>_hex_icon.png`, a row for
each object: the icon, then the cursor.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Iterator, NamedTuple

import numpy as np
from PIL import Image

from . import buttons
from .buttons import BUTTON, RIM, button, fitted, laid
from .dat import OBJ_LINE, edit_dat
from .hex_synth import (
    HEX_BACK_PATH, HEX_FRONT_PATH, HexGeom, outline_mask)
from .special_colours import TRANSPARENT

ROOT = Path(__file__).resolve().parents[2]
FACE = BUTTON - 2 * RIM
OUTLINE = (255, 128, 0)
# Objects that cross the tile: an icon has a piece of them.
ALONG = ("way", "bridge", "way-object")
# The view of an icon: a way to the north-east, as pak128's go, the end of a
# wire there, and a tunnel that opens to the camera; that of the cursor of a
# way, all its directions.
VIEWS = {"way": "sw_ne", "bridge": "sw_ne", "way-object": "ne",
         "tunnel": "s", "roadsign": "sw_ne"}
CROSSING = "se_s_sw_nw_n_ne"
# The engine draws the cursor of these tools so many px below its tile:
# `Z_PLAN` of the `zeiger_t`, added twice (`zeiger_t::get_screen_pos`).
LOW = 16
APART = 8       # px between two signs of one tile
SIGN = 2        # how many times a sign is enlarged, if there is room
FACE_ON = 1.5   # how much more colour the face of a sign has than its back
STOP_NE = 11    # layout of a stop on a NE-SW way, alone (`through_stop`)


class Placed(NamedTuple):
    """A cell, and where its tile's lies from that of the object's first."""
    cell: np.ndarray
    x: int
    y: int


class Object:
    """What the `.dat` says of one object."""

    def __init__(self, dat: Path, keys: dict[str, str]):
        self.dat, self.keys = dat, keys
        self.kind = keys["obj"].lower()
        self.size = 176 if dat.parent in wide_directories() else 128
        self.geom = HexGeom()

        self.w, self.h, self.layouts = (
            *map(int, keys.get("dims", "1").split(",")), 1, 1)[:3]
        # A stop that a way runs through, as `through_stop` numbers them.
        self.through = self.layouts > 6

        # On the runways of the air `system_type` says something else.
        self.elevated = (self.kind == "way" and keys.get("waytype") != "air"
                         and self.number("system_type") == 1)

    def number(self, key: str) -> int:
        return int(self.keys.get(key, "0").split()[0])

    def cell(self, key: str, x=0, y=0) -> Placed | None:
        """The cell the `.dat` names under `key`, moved by its offset;
        none if nothing is drawn there."""
        ref, *offset = self.keys.get(key, "-").split(",")
        if ref.strip("> ") in ("", "-"):
            return None
        stem, row, col = ref.strip("> ").rsplit(".", 2)
        dx, dy = map(int, offset or (0, 0))
        r, c, n = int(row), int(col), self.size
        cell = sheet(self.dat.parent / f"{stem}.png")[
            r * n:(r + 1) * n, c * n:(c + 1) * n]
        return Placed(cell, x + dx, y + dy) if cell[..., 3].any() else None

    def signals(self) -> tuple[int, ...]:
        """The first of the states of each signal it is: one with four or
        more has the second half of them for a track under a wire."""
        states = sum(k.startswith("image[n][") for k in self.keys)
        return (0, states // 2) if states >= 4 else (0,)

    def view(self, *names: str, state=0) -> list[Placed]:
        """The first of the views `names` it has, else its first: the layer
        behind the vehicles, then that before them."""
        layers = [k.split("[")[0] for k in self.keys
                  if re.match(r"(back|front|light)?image\[", k)]
        layers = sorted(set(layers), key=lambda k: k == "frontimage")
        for name in (*names, None):
            cells = []
            for layer in layers:
                keys = [k for k in self.keys if k.startswith(f"{layer}[")
                        and (name is None or k.startswith(f"{layer}[{name}]"))]
                cells += filter(None, map(self.cell, keys[state:state + 1]))
            if cells:
                return cells
        raise ValueError(f"{self.dat}: no image")

    def building(self) -> list[tuple[bool, Placed]]:
        """The tiles of one layout, back to front, and whether each is of
        the layer before the vehicles."""
        # One that faces S would show no other side.
        layout = STOP_NE if self.through else int(
            self.layouts > 1 and self.w == self.h == 1)
        u, cells = self.geom.u, []
        pattern = re.compile(
            rf"(back|front)image\[{layout}\]\[(\d+)\]\[(\d+)\]\[(\d+)\]"
            r"(\[0\])*$")
        for key in self.keys:
            if m := pattern.match(key):
                y, x, up = map(int, m.group(2, 3, 4))
                cells.append(((x + 2 * y, x, m[1] == "front", up), key,
                              3 * u * x, u * x + 2 * u * y - up * self.size))
        return [(at[2], cell) for at, key, x, y in sorted(cells)
                if (cell := self.cell(key, x, y))]


@lru_cache(maxsize=8)
def _read(path: Path, _stamp: int) -> np.ndarray:
    img = np.array(Image.open(path).convert("RGBA"))
    img[(img[..., :3] == TRANSPARENT).all(-1)] = 0
    return img


def sheet(path: Path) -> np.ndarray:
    return _read(path, path.stat().st_mtime_ns)


@lru_cache(maxsize=None)
def wide_directories() -> frozenset[Path]:
    """Those the Makefile packs with cells of 176 px."""
    return frozenset(ROOT / d for d in re.findall(
        r"(?m)^DIRS176 \+= (\S+)", (ROOT / "Makefile").read_text()))


def stacked(cells: list[Placed]) -> tuple[np.ndarray, int, int]:
    """`cells` on one image, and the place of its corner."""
    x0, y0 = min(c.x for c in cells), min(c.y for c in cells)
    n = cells[0].cell.shape[0]
    img = Image.new("RGBA", (max(c.x for c in cells) - x0 + n,
                             max(c.y for c in cells) - y0 + n))
    for c in cells:
        img.alpha_composite(Image.fromarray(c.cell), (c.x - x0, c.y - y0))
    return np.asarray(img), x0, y0


def cropped(img: np.ndarray) -> tuple[np.ndarray, int, int]:
    """`img` without its clear margins, and what was cut off its left and
    its top."""
    ys, xs = np.nonzero(img[..., 3])
    return (img[ys.min():ys.max() + 1, xs.min():xs.max() + 1],
            int(xs.min()), int(ys.min()))


def badges(plate: np.ndarray, o: Object) -> None:
    """pak128's marks: at the top left the speed of a way or what a stop
    serves, at the lower right what carries the way or leads it through a
    hill, and for a way object its current and its speed."""
    def corner(img, right: bool, low: bool):
        h, w = img.shape[:2]
        laid(plate, img, BUTTON - RIM - w if right else RIM,
             BUTTON - RIM - h if low else RIM)

    waytype = o.keys.get("waytype")
    # On an airfield pak128 marks nothing.
    speed = 0 if waytype == "air" else o.number("topspeed")
    if o.kind == "way-object":
        if o.keys.get("own_waytype", "").startswith("electrified"):
            corner(buttons.POWER, right=True, low=False)
        if waytype == "road":
            corner(buttons.BUS, right=True, low=True)
        elif speed:
            corner(buttons.speed_plate(speed, tram=waytype == "tram_track"),
                   right=True, low=True)
        return
    if o.kind == "bridge":
        corner(buttons.ARCH, right=True, low=True)
    elif o.kind == "tunnel":
        corner(buttons.PORTAL, right=True, low=True)
    elif o.elevated:
        corner(buttons.PIER, right=True, low=True)
    signs = []
    if speed:
        signs.append(buttons.speed_sign(speed))
    elif o.kind == "way" and waytype == "water":
        signs.append(buttons.NO_ENTRY)      # a river for no ship
    if waytype == "power":
        signs.append(buttons.POWER)
    if o.kind == "building":
        signs += [mark for key, mark in (
            ("enables_pax", buttons.PASSENGERS), ("enables_post", buttons.MAIL),
            ("enables_ware", buttons.GOODS)) if o.number(key)]
    x = RIM
    for sign in signs:
        laid(plate, sign, x, RIM)
        x += sign.shape[1]


def whole(img: np.ndarray) -> np.ndarray:
    """What `img` draws, no larger than the face of a button."""
    img, _, _ = cropped(img)
    h, w = img.shape[:2]
    # Again: what is too small to show may have stood at the margin.
    return cropped(fitted(img, min(1, FACE / w, FACE / h)))[0]


def standing(o: Object) -> np.ndarray:
    """What the icon of an object that stands on its tile shows."""
    if o.kind == "roadsign":
        faces = [cropped(brightest(stacked(facing(o, state))[0]))[0]
                 for state in o.signals()]
        img = beside(faces)
        # Its face; the post runs off the plate.
        k = min(SIGN, FACE // img.shape[1])
        if k > 1:
            return img.repeat(k, 0).repeat(k, 1)
        return whole(img)
    if o.kind == "tunnel":
        # Of the hill over it only the foot, with the portal.
        img, _, _ = cropped(stacked(o.view(VIEWS[o.kind]))[0])
        return fitted(img, FACE / img.shape[1])
    cells = o.building()
    views = [cells]
    if o.through:
        # One side of the way is enough, and larger.
        views = [side for near in (True, False) if (
            side := [c for c in cells if c[0] == near])]
    return max((whole(stacked([c for _, c in view])[0]) for view in views),
               key=lambda img: int((img[..., 3] > 0).sum()))


def colour(img: np.ndarray) -> int:
    """How much bright colour `img` has: the back of a sign has none."""
    rgb = img[..., :3].astype(int)
    high = rgb.max(-1)
    return int(((high - rgb.min(-1)) * (high > 160) * (img[..., 3] > 0)
                ).sum())


def beside(images: list[np.ndarray]) -> np.ndarray:
    """`images` in a row, a pixel apart, their tops level."""
    out = np.zeros((max(img.shape[0] for img in images),
                    sum(img.shape[1] + 1 for img in images) - 1, 4), np.uint8)
    x = 0
    for img in images:
        out[:img.shape[0], x:x + img.shape[1]] = img
        x += img.shape[1] + 1
    return out


def facing(o: Object, state=0) -> list[Placed]:
    """A sign or signal seen by those who go away from the camera, or by the
    others if its face is on that side."""
    away, towards = (o.view(edge, VIEWS[o.kind], state=state)
                     for edge in ("n", "s"))
    return towards if colour(stacked(towards)[0]) > FACE_ON * colour(
        stacked(away)[0]) else away


def brightest(img: np.ndarray) -> np.ndarray:
    """The most colourful of the things in `img` that stand side by side."""
    xs = np.flatnonzero(img[..., 3].any(0))
    parts = np.split(xs, np.flatnonzero(np.diff(xs) > APART) + 1)
    return max((img[:, p[0]:p[-1] + 1] for p in parts), key=colour)


def icon(o: Object) -> np.ndarray:
    plate = button()
    if o.kind in ALONG:
        cells = o.view(VIEWS[o.kind])
        if o.kind != "way-object" and not o.keys.get(
                "waytype", "").startswith("monorail"):
            # What stands before a way would hide it; a monorail hangs there.
            cells = cells[:1]
        img, _, _ = stacked(cells)
        # The middle of what is drawn, clear of the sign at the top left.
        y, x = (int(np.median(at)) for at in np.nonzero(img[..., 3]))
        left, top = BUTTON // 2 + 2 - x, BUTTON // 2 + 4 - y
        if o.keys.get("waytype") in ("water", "air"):
            # Wide and plain but for its edge: the far one is on the plate.
            far = int(np.argmax(img[:, 3 * BUTTON // 4 - left, 3] > 0))
            top = max(top, 3 * RIM - far)
        laid(plate, img, left, top)
    else:
        img = standing(o)
        h, w = img.shape[:2]
        laid(plate, img, (BUTTON - w) // 2, max(RIM, (BUTTON - h) // 2)
             if o.kind == "roadsign" else BUTTON - RIM - h)
    badges(plate, o)
    return plate


def cursor(o: Object) -> tuple[np.ndarray, int]:
    """The object on the outline of its tile, a building at half its size:
    the cell, and how far down the engine is to draw it."""
    if o.kind == "building":
        img, x, y = stacked([c for _, c in o.building()])
        img, dx, dy = cropped(img)
        k = min(0.5, o.size / img.shape[1], o.geom.bot_y / img.shape[0])
        img = fitted(img, k)
        h, w = img.shape[:2]
        # It stands on the middle of the tile.
        middle = middle_of(o)
        x = round((x + dx - middle[0]) * k) + o.geom.w // 2
        y = round((y + dy - middle[1]) * k) + o.geom.mid_y
        x, y = (min(max(at, 0), o.size - n) for at, n in ((x, w), (y, h)))
        drop = 0
    else:
        cells = facing(o) if o.kind == "roadsign" else o.view(
            CROSSING, VIEWS[o.kind])
        if o.elevated:
            # Its cells hang below the level of its tile; it is built from
            # the ground.
            cells = [c._replace(y=0) for c in cells]
        drop = max(c.y for c in cells)
        img, x, y = stacked(cells)
    cell = Image.new("RGBA", (o.size, o.size))

    def outline(path):
        line = np.zeros((o.geom.h, o.geom.w, 4), dtype=np.uint8)
        line[outline_mask(0, path, o.geom)] = (*OUTLINE, 255)
        cell.paste(Image.fromarray(line), (0, -drop), Image.fromarray(line))

    outline(HEX_BACK_PATH)
    over = Image.new("RGBA", cell.size)
    over.paste(Image.fromarray(img), (x, y - drop))
    cell.alpha_composite(over)
    outline(HEX_FRONT_PATH)
    out = np.array(cell)
    out[out[..., 3] < 128] = 0
    out[out[..., 3] >= 128, 3] = 255
    return out, drop - LOW


def middle_of(o: Object) -> tuple[float, float]:
    """Where the middle of the building's ground lies, on the image whose
    corner is that of its first tile."""
    x, y, u = (o.w - 1) / 2, (o.h - 1) / 2, o.geom.u
    return 3 * u * x + o.geom.w // 2, u * x + 2 * u * y + o.geom.mid_y


def objects(dat: Path) -> Iterator[tuple[Object, dict[str, int]]]:
    """The objects of `dat` with an icon or a cursor, and the lines that
    name them."""
    lines = dat.read_bytes().decode(errors="replace").splitlines()
    starts = [i for i, line in enumerate(lines) if OBJ_LINE.match(line)]
    for start, end in zip(starts, [*starts[1:], len(lines)]):
        keys, at = {}, {}
        for i in range(start, end):
            key, eq, value = lines[i].partition("=")
            if eq and not key.startswith("#"):
                key = key.strip().lower()
                keys[key], at[key] = value.split("#")[0].strip(), i
        menu = {key: at[key] for key in ("icon", "cursor")
                if keys.get(key, "-").strip("> ") != "-"}
        if "obj" in keys and menu:
            yield Object(dat, keys), menu


def bake(dat: Path) -> None:
    """Draw the icon and the cursor of each object of `dat` that has one
    in the `.dat`, and name them there."""
    found = list(objects(dat))
    if not found:
        return
    size = found[0][0].size
    out = np.zeros((len(found) * size, 2 * size, 4), dtype=np.uint8)
    stem, new = f"{dat.stem}_hex_icon", {}
    for row, (o, at) in enumerate(found):
        cells = out[row * size:(row + 1) * size]
        if "icon" in at:
            cells[:BUTTON, :BUTTON, :3] = icon(o)
            cells[:BUTTON, :BUTTON, 3] = 255
            new[at["icon"]] = f"icon=> {stem}.{row}.0"
        if "cursor" in at:
            cells[:, size:], drop = cursor(o)
            new[at["cursor"]] = f"cursor={stem}.{row}.1,0,{drop}"
    Image.fromarray(out).save(dat.with_name(f"{stem}.png"))
    edit_dat(dat, lambda lines: [new.get(i, line)
                                 for i, line in enumerate(lines)])
