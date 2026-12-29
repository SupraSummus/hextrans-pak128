"""Sprites that are not cut to a tile, vehicles, people and trees: a model
in its own frame, painted in the colours the player should see.  What
moves is drawn in the twelve headings of the engine's
`documentation/moving-object-art.md`.

A model's frame is `(s, p, z)`: `s` forwards from the point the engine
moves, `p` to the left, `z` up from the way.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from .bespoke import bake_distinct
from .building_kit import rewrite_images
from .hex_synth import HexGeom
from .render import (
    HEX_SUN_DIR, SQUARE_VIEW, SUN_DIR, SpriteCamera, dot, hex_view)
from .render_cache import cached
from .special_colours import lit

# The headings in the order the engine has them, clockwise from SE.
HEADINGS = ("se", "se_s", "s", "s_sw", "sw", "sw_nw",
            "nw", "nw_n", "n", "n_ne", "ne", "se_ne")
ANGLES = {h: math.radians(-30 - 30 * i) for i, h in enumerate(HEADINGS)}

# The same of pak128's eight views.
SQUARE_ANGLES = {h: math.radians(45 * i) for i, h in enumerate(
    ("e", "ne", "n", "nw", "w", "sw", "s", "se"))}
# What has no heading is drawn once, as `draw("se")` shows it: forwards is
# 30 degrees below the right of the screen, where "e" is 45 below it.
SQUARE_STILL = math.radians(15)


def light(normal, sun=HEX_SUN_DIR) -> float:
    """How bright a face shows its paint: a roof and a wall square to the
    camera as painted, a wall lighter towards the sun and darker away
    from it, so that a vehicle turns in the light as it drives."""
    x, y, z = normal
    flat = math.hypot(x, y)
    if flat < 1e-6:
        return 1.0
    towards = -(x * sun[0] + y * sun[1]) / flat / math.hypot(*sun[:2])
    wall = 0.80 + 0.28 * max(towards, 0.0)
    return wall + (1.0 - wall) * max(z, 0.0)


# Letters five pixels high, the rows of each from its top.
LETTERS = {letter: rows.split("|") for letter, rows in {
    "A": " # |# #|###|# #|# #", "B": "###|# #|## |# #|###",
    "C": " ##|#  |#  |#  | ##", "D": "## |# #|# #|# #|## ",
    "E": "###|#  |## |#  |###", "G": " ##|#  |# #|# #| ##",
    "H": "# #|# #|###|# #|# #", "I": "#|#|#|#|#",
    "J": "  #|  #|  #|# #| # ", "K": "# #|# #|## |# #|# #",
    "L": "#  |#  |#  |#  |###", "M": "#   #|## ##|# # #|#   #|#   #",
    "N": "# #|###|###|# #|# #", "O": "###|# #|# #|# #|###",
    "P": "###|# #|###|#  |#  ", "Q": "###|# #|# #|###|  #",
    "R": "## |# #|## |# #|# #",
    "S": " ##|#  | # |  #|## ", "T": "###| # | # | # | # ",
    "U": "# #|# #|# #|# #|###", "V": "# #|# #|# #|# #| # ",
    "W": "#   #|#   #|# # #|## ##|#   #", "1": " #|##| #| #| #",
    "0": "###|# #|# #|# #|###", "3": "###|  #| ##|  #|###",
    "9": "###|# #|###|  #|###",
    " ": " | | | | ", "-": "  |  |##|  |  "}.items()}


def across(a, b, c):
    """The cross product of the ways from `a` to `b` and to `c`."""
    (x, y, z), (u, v, w) = ([q - p for p, q in zip(a, end)] for end in (b, c))
    return [y * w - z * v, z * u - x * w, x * v - y * u]


def sunlit(paint, own, normal, sun):
    """The colour of a face, by its paint, its normal in the frame of the
    thing, the same as it is turned, and the sun."""
    return lit(paint, light(normal, sun))


class Body:
    """Faces in the frame of a thing that moves, each one colour."""

    def __init__(self):
        self.faces: list[tuple] = []
        self.words: list[tuple] = []
        self.lamps: list[tuple] = []
        self.shown = sunlit

    def face(self, pts, colour, outward=None) -> None:
        """A plane face of 3 or 4 points, turned away from the point
        `outward`; None for a colour draws nothing."""
        if colour is None:
            return
        pts = [tuple(map(float, p)) for p in pts]
        if len(pts) == 3:
            pts.append(pts[2])
        # plain numbers, many times faster here than arrays of three
        n = across(pts[0], pts[1], pts[2])
        if not any(n):
            n = across(pts[0], pts[2], pts[3])
        size = math.hypot(*n)
        if size < 1e-12:
            return
        n = [v / size for v in n]
        if outward is not None and sum(
                v * (sum(q) / 4 - o) for v, q, o in
                zip(n, zip(*pts), outward)) < 0:
            pts, n = pts[::-1], [-v for v in n]
        self.faces.append((np.array(pts), np.array(n), tuple(colour)))

    def write(self, word: str, s, p, z, colour) -> None:
        """The `word` on the flank at `p`, its middle at `s`, its foot at
        `z`.  Its strokes are a pixel wide in every view, as one that is of
        the size of the thing falls between the pixels in most of them."""
        self.words.append((word, s, p, z, tuple(colour)))

    def lamp(self, at, way: int, colour) -> None:
        """A light at the point `at`, a pixel in every view too, that shines
        forwards, 1, or back, -1, and to the sides, or 0, all round."""
        self.lamps.append((np.array(at), way, colour))

    def lights(self, turn, view) -> list[tuple]:
        """The lamps as `lettered` gives the words, each in the pixel where
        `painted` would look for it, and two pixels nearer: a wall that slants
        away is nearer in a part of that pixel than at the lamp."""
        out, eye = [], view.to_camera()
        right = np.array((-eye[1], eye[0], 0.0)) / -math.hypot(*eye[:2])
        up = np.array([across((0, 0, 0), eye, right)]).ravel()
        for at, way, colour in self.lamps:
            if dot(turn(np.array((way, 0.0, 0.0))), eye) < -1e-6:
                continue
            at = turn(at) + 2 * eye / view.scale
            x, y, _ = view.screen(at, 0, 0).round(6)
            x, y = math.floor(x - ASIDE) - x, y - math.floor(y)
            out.append((np.array([
                at + ((x + i) * right + (y - k) * up) / view.scale
                for i, k in ((0, 0), (1, 0), (1, 1), (0, 1))]), colour))
        return out

    def lettered(self, turn, view) -> list[tuple]:
        """The dots of all the words that `view` shows, each a pixel, as
        `(corners, colour)`.  A word stays within the length of the thing,
        and is left out where it is longer."""
        along, up = (view.screen(turn(np.array(way)), 0, 0)
                     for way in ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
        if not self.words or abs(along[0]) < 1e-6:
            return []
        pixel, line, out = 1 / along[0], abs(1 / up[1]), []
        ends = [f(pts[:, 0].min() if f is min else pts[:, 0].max()
                  for pts, *_ in self.faces) for f in (min, max)]
        for word, s, p, z, colour in self.words:
            rows = [" ".join(LETTERS[c][k] for c in word) for k in range(5)]
            half = len(rows[0]) / 2 * abs(pixel)
            facing = turn(np.array((0.0, math.copysign(1, p), 0.0)))
            if dot(facing, view.to_camera()) <= 0 \
                    or 2 * half > ends[1] - ends[0]:
                continue
            s = min(max(s, ends[0] + half), ends[1] - half)
            left = s - len(rows[0]) / 2 * pixel
            # onto whole pixels, so that no edge of a dot is where one is
            # sampled, nor half a pixel off, which a slope of 1:2 leads to
            x, y, _ = view.screen(turn(np.array((left, p, z))), 0, 0)
            left += (round(x) - x) * pixel
            z += (y - round(y) + 0.25) * line
            for k, row in enumerate(rows):
                for i, mark in enumerate(row):
                    if mark == "#":
                        a, b = (left + (i + d) * pixel for d in (0, 1))
                        low, high = (z + (4 - k + d) * line for d in (0, 1))
                        out.append((turn(np.array(
                            [(a, p, low), (b, p, low), (b, p, high),
                             (a, p, high)])), colour))
        return out

    def add(self, other: Body, s=0.0, p=0.0) -> None:
        """All of `other`, moved."""
        self.faces += [(pts + (s, p, 0.0), n, c) for pts, n, c in other.faces]
        self.words += [(word, s + a, p + b, z, colour)
                       for word, a, b, z, colour in other.words]
        self.lamps += [(at + (s, p, 0.0), way, colour)
                       for at, way, colour in other.lamps]

    def solid(self, bottom, top, colour, top_colour=None) -> None:
        """Between two rings of as many points."""
        centre = np.mean([*bottom, *top], 0)
        k = len(top)
        for i in range(1, k - 1):
            self.face([top[0], top[i], top[i + 1]], top_colour or colour,
                      centre)
        for i in range(k):
            j = (i + 1) % k
            self.face([bottom[i], bottom[j], top[j], top[i]], colour, centre)

    def box(self, s0, s1, p0, p1, z0, z1, colour, top_colour=None) -> None:
        ring = [(s0, p0), (s1, p0), (s1, p1), (s0, p1)]
        self.solid([(*q, z0) for q in ring], [(*q, z1) for q in ring],
                   colour, top_colour)

    def bar(self, a, b, w, colour, high=None) -> None:
        """A bar from `a` to `b`, `w` wide and as thick, or `high`."""
        a, b = np.array(a, float), np.array(b, float)
        if math.hypot(*(b - a)) < 1e-9:
            return
        d = (b - a) / math.hypot(*(b - a))
        side = np.cross(d, (0.0, 0.0, 1.0) if abs(d[2]) < 0.9
                        else (1.0, 0.0, 0.0))
        side = side / math.hypot(*side) * w / 2
        up = np.cross(side, d) * ((high or w) / w)
        ring = [side + up, side - up, -side - up, -side + up]
        self.solid([a + r for r in ring], [b + r for r in ring], colour)

    def tube(self, rings, colours) -> None:
        """A round body along `s`: `rings` of `(s, p, z, half width, half
        height)`; `colours(i, angle)` paints the face between ring `i`
        and the next at `angle` round it, 0 left and 90 degrees up."""
        n = 12
        turn = [2 * math.pi * k / n for k in range(n + 1)]
        pts = [[(s, p + rw * math.cos(a), z + rh * math.sin(a))
                for a in turn] for s, p, z, rw, rh in rings]
        for i in range(len(rings) - 1):
            mid = np.mean([pts[i][k] for k in range(n)]
                          + [pts[i + 1][k] for k in range(n)], 0)
            for k in range(n):
                self.face([pts[i][k], pts[i][k + 1], pts[i + 1][k + 1],
                           pts[i + 1][k]],
                          colours(i, (turn[k] + turn[k + 1]) / 2), mid)

    def posed(self, angle: float, view, sun):
        """The faces that `view` shows of it turned by `angle` radians:
        `(corners, colours)`, four points and a colour to each."""
        if not self.faces:
            return np.empty((0, 4, 3)), np.empty((0, 3), np.uint8)
        c, s = math.cos(angle), math.sin(angle)
        eye = view.to_camera()
        pts, normals = (np.array(part) for part in list(zip(*self.faces))[:2])

        def spun(v):
            # products and sums one by one, not a BLAS product (`render.dot`)
            return np.stack([c * v[..., 0] - s * v[..., 1],
                             s * v[..., 0] + c * v[..., 1], v[..., 2]], -1)
        pts, normals = spun(pts), spun(normals)
        towards = normals[:, 0] * eye[0] + normals[:, 1] * eye[1] \
            + normals[:, 2] * eye[2]
        # what is turned away is not drawn; one sees through a gap
        seen = np.nonzero(towards > 1e-9)[0]
        colours = []
        for i, normal in zip(seen.tolist(), normals[seen].tolist()):
            _, own, colour = self.faces[i]
            colours.append(self.shown(colour, own, normal, sun))
        dots = self.lettered(spun, view) + self.lights(spun, view)
        # rounded, for the last bit of a sine differs from CPU to CPU
        return (np.concatenate([pts[seen], *([q] for q, _ in dots)]).round(9),
                np.array(colours + [lit(q, 1.0) for _, q in dots],
                         np.uint8).reshape(-1, 3))

    def draw(self, heading: str, camera: SpriteCamera) -> np.ndarray:
        view, middle = hex_view(HexGeom()), (camera.cx, camera.cy)
        corners, colours = self.posed(ANGLES[heading], view, HEX_SUN_DIR)
        at = view.screen(corners, *middle)[..., :2]
        if at.size and (at.min() < 0 or at.max() > camera.size):
            raise ValueError(f"larger than a cell of {camera.size} px")
        return painted(corners, colours, view, camera.size, middle)

    def draw_square(self, heading: str, size: int) -> np.ndarray:
        """The view of it that pak128 has, in the middle of `size` px;
        `heading` is "" for what has none.  Not kept as other images are
        (`render_cache.py`), for a fit looks at each of many once."""
        return painted.__wrapped__(
            *self.posed(SQUARE_ANGLES.get(heading, SQUARE_STILL), SQUARE_VIEW,
                        SUN_DIR), SQUARE_VIEW, size, (size / 2, size / 2))


# How far beside the middle of a pixel one looks what is there, in px.  The
# middle of a thing is where two pixels meet, and seen from there whatever
# is as wide on either side of it would be an even number of them wide; from
# halfway to the next one a car 11 wide is 11, and one 12 wide is 12.
ASIDE = 0.25


@cached
def painted(corners, colours, view, size: int, middle) -> np.ndarray:
    """What `render` makes of faces whose light is in their colours, in a
    cell `size` square with the origin at `middle`, many times faster: no
    plan to clip by, no shader, no light, and all triangles at once."""
    rgba = np.zeros((size, size, 4), np.uint8)
    if not len(corners):
        return rgba
    colours = colours.repeat(2, 0)
    screen = view.screen(corners, *middle)[:, [0, 1, 2, 0, 2, 3]]
    x, y, z = screen.reshape(-1, 3, 3).transpose(2, 1, 0)
    area = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])

    def runs(first, last):
        """Every number of each run `first` to `last`, and whose it is."""
        many = np.maximum(last - first + 1, 0)
        of = np.arange(len(many)).repeat(many)
        return first[of] + np.arange(len(of)) \
            - (np.cumsum(many) - many)[of], of

    # Every row of pixels each triangle `t` reaches, and in it the pixels
    # between its sides, with one to spare at both ends, in their order.
    y0 = np.maximum(np.floor(y.min(0)), 0).astype(int)
    y1 = np.minimum(np.ceil(y.max(0)), size - 1).astype(int)
    row, t = runs(y0, np.where(np.abs(area) < 1e-9, -1, y1))
    x_, y_, rise = x[:, t], y[:, t], np.roll(y, -1, 0)[:, t] - y[:, t]
    with np.errstate(divide="ignore", invalid="ignore"):
        way = (row + 0.5 - y_) / rise
    side = x_ + way.clip(0, 1) * (np.roll(x_, -1, 0) - x_)
    off = ~((way >= -0.01) & (way <= 1.01))
    x0 = np.where(off, size, side).min(0)
    x1 = np.where(off, -1, side).max(0)
    col, of = runs(np.maximum(np.floor(x0) - 1, 0).astype(int),
                   np.minimum(np.ceil(x1) + 1, size - 1).astype(int))
    row, t = row[of], t[of]

    # Those inside it, and how near they are.
    x, y, z = x[:, t], y[:, t], z[:, t]
    dx, dy = col + 0.5 + ASIDE - x[2], row + 0.5 - y[2]
    a = ((y[1] - y[2]) * dx + (x[2] - x[1]) * dy) / area[t]
    b = ((y[2] - y[0]) * dx + (x[0] - x[2]) * dy) / area[t]
    c = 1.0 - a - b
    inside = (a >= 0) & (b >= 0) & (c >= 0)
    depth = (a * z[0] + b * z[1] + c * z[2])[inside]
    pixel, t = (row * size + col)[inside], t[inside]

    # The first triangle of each pixel, then the second over it, and so on.
    order = np.argsort(pixel, kind="stable")
    pixel, depth, t = pixel[order], depth[order], t[order]
    start = np.nonzero(np.diff(pixel, prepend=-1))[0]
    count = np.diff(start, append=len(pixel))
    near = np.full(size * size, -np.inf, np.float32)
    out = rgba.reshape(-1, 4)
    for k in range(count.max(initial=0)):
        at = start[count > k] + k
        at = at[depth[at] > near[pixel[at]]]
        near[pixel[at]] = depth[at]
        out[pixel[at], :3] = colours[t[at]]
        out[pixel[at], 3] = 255
    return rgba


# --- Sheets ---------------------------------------------------------------------

# Cell of a directory's images in px -> its camera and what the `.dat` adds
# to a reference to lift the middle of the cell's tile into place.
CELLS = {128: (SpriteCamera(), ""),
         176: (SpriteCamera(176, 88, 132), ",-24,-36"),
         250: (SpriteCamera(250, 125, 187), ",-61,-91")}

OBJECT = re.compile(r"(?m)^(-.*\n)")


def objects(dat: Path) -> list[dict[str, str]]:
    """The keys of each object in `dat`, in lower case."""
    return [{k.strip().lower(): v.strip() for k, v in
             re.findall(r"(?m)^([A-Za-z][^=#\n]*)=(.*)$", block)}
            for block in OBJECT.split(dat.read_text("latin-1"))[::2]]


def bake_headings(dat: Path, states: dict[str, dict[str, Body]],
                  cell: int = 128) -> None:
    """Bake `<dat>_hex.png` and point the objects of `dat` at it.
    `states[name][key]` is the model an object shows under the image key
    `key`, such as `emptyimage`; `key` may hold `%s` for the heading."""
    camera, offset = CELLS[cell]
    keyed = [(name, key if "%s" in key else key + "[%s]", h, body)
             for name, own in states.items() for key, body in own.items()
             for h in HEADINGS]
    refs = bake_distinct(dat.with_name(f"{dat.stem}_hex.png"),
                         [body.draw(h, camera) for _, _, h, body in keyed],
                         len(HEADINGS))
    lines: dict[str, list[str]] = {}
    for (name, key, h, _), ref in zip(keyed, refs):
        lines.setdefault(name, []).append(f"{key % h}={ref}{offset}")
    rewrite_images(dat, lines)
