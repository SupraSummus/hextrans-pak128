"""Road signs for the hex grid: plates on posts, motorway signs, a road
block and rising bollards.

`image[<edge>]` belongs to the traffic that leaves over the edge, which
finds the sign on its right (`signs.stand`).
A one-way sign speaks to the traffic of both ways:
its road is closed to who leaves over the edge,
and a second plate stands on the right of who comes in there.
The motorway signs say it from the other side:
the entrance is at the edge its traffic comes in over,
the exit at the edge opposite, where that traffic leaves.

A one-way sign has a plate on either side of the road, so it gives
`image`, behind the vehicles, and `frontimage`, before them;
the engine takes the two for a sign with one direction only
(`roadsign_t::calc_image`), so the others give `image` alone.
`image_left` and `frontimage_left` are the same where traffic drives on
the left.

The bollards stand in the lanes, one at each end of the tile,
and sink into the road for who may pass.

The icons and the cursors stay on the legacy sheets.

    python3 -m infrastructure.road_signs.hex_road_signs.scene
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path

from tools.threed.building_kit import bake_keyed
from tools.threed.livery import render_owned
from tools.threed.render import HexCamera, Model
from tools.threed.signs import (
    EDGES, FACE, PIXEL_H, axis_cells, axis_views, in_front, picture, stand)
from tools.threed.solids import Frame, add_block, add_frustum
from tools.threed.special_colours import PLAYER
from tools.threed.way import HEX_OPPOSITE_EDGE
from tools.threed.way_surface import APOTHEM

SIGNS_DIR = Path(__file__).resolve().parent.parent

POST_RGB = (196, 196, 200)
# Seen from the side the light does not reach, like the plates.
# The plates of a choose area are the owner's.
COLOURS = {"R": (255, 24, 70), "B": (20, 110, 255), "W": (255, 255, 255),
           "L": PLAYER[0][7], "D": PLAYER[0][2], "U": (30, 40, 255),
           "E": (176, 176, 255)}
RED_BACK, BLUE_BACK = (190, 10, 10), (20, 60, 140)
GREY_BACK, PALE_BACK = (120, 120, 126), (150, 146, 172)

NO_ENTRY = ("...RRRRR...",
            ".RRRRRRRRR.",
            ".RRRRRRRRR.",
            "RRRRRRRRRRR",
            "RWWWWWWWWWR",
            "RWWWWWWWWWR",
            "RRRRRRRRRRR",
            ".RRRRRRRRR.",
            ".RRRRRRRRR.",
            "...RRRRR...")
ONE_WAY = ("BBBBBBBBBBB",
           "BBBBBWBBBBB",
           "BBBBWWWBBBB",
           "BBBWWWWWBBB",
           "BBWWBWBWWBB",
           "BBBBBWBBBBB",
           "BBBBBWBBBBB",
           "BBBBBWBBBBB",
           "BBBBBWBBBBB",
           "BBBBBBBBBBB")
MIN_80 = ("...BBBBB...",
          ".BBBBBBBBB.",
          ".BWWWBWWWB.",
          "BBWBWBWBWBB",
          "BBWWWBWBWBB",
          "BBWBWBWBWBB",
          "BBWWWBWWWBB",
          ".BBBBBBBBB.",
          ".BBBBBBBBB.",
          "...BBBBB...")
MIN_100 = ("...BBBBB...",
           ".BBBBBBBBB.",
           "BWBWWWBWWWB",
           "BWBWBWBWBWB",
           "BWBWBWBWBWB",
           "BWBWBWBWBWB",
           "BWBWWWBWWWB",
           ".BBBBBBBBB.",
           ".BBBBBBBBB.",
           "...BBBBB...")
CLOSED = ("...RRRRR...",
          ".RRRWWWRRR.",
          ".RWWWWWWWR.",
          "RRWWWWWWWRR",
          "RWWWWWWWWWR",
          "RWWWWWWWWWR",
          "RRWWWWWWWRR",
          ".RWWWWWWWR.",
          ".RRRWWWRRR.",
          "...RRRRR...")
END = ("...RRRRR...",
       ".RRRWWWRRR.",
       ".RWWWWWRRR.",
       "RRWWWWRRWRR",
       "RWWWWRRWWWR",
       "RWWWRRWWWWR",
       "RRWRRWWWWRR",
       ".RRRWWWWWR.",
       ".RRRWWWRRR.",
       "...RRRRR...")
CHOOSE = (".LLLLLLLLLL..",
          ".LDDLDLDDLLL.",
          ".LLLLLLLLLLLL",
          ".LLLLLLLLLLL.",
          ".............",
          "..LLLLLLLLLL.",
          ".LLLDDLDLDDL.",
          "LLLLLLLLLLLL.",
          ".LLLLLLLLLLL.")
KEEP = ("...BBBBB...",
        ".BBBBBBBBB.",
        ".BWBBBBBBB.",
        "BBWWBBBBBBB",
        "BBBWWBBBWBB",
        "BBBBWWBBWBB",
        "BBBBBWWBWBB",
        ".BBBBBWWWB.",
        ".BBBWWWWWB.",
        "...BBBBB...")
MOTORWAY = ("UUUUUUUUUUUUUUU",
            "UUUUUWUUUWUUUUU",
            "UUUUWWUUUWWUUUU",
            "UUUUWWUUUWWUUUU",
            "UWWWWWWWWWWWWWU",
            "UUWUUUUUUUUUWUU",
            "UUUUWWUUUWWUUUU",
            "UUUWWWUUUWWWUUU",
            "UUUWWWUUUWWWUUU",
            "UUWWWWUUUWWWWUU",
            "UUWWWWUUUWWWWUU",
            "UWWWWWUUUWWWWWU",
            "UUUUUUUUUUUUUUU")


def struck(rows):
    """The picture struck through in red, from the lower left."""
    h, w = len(rows), len(rows[0])
    return tuple("".join(
        "R" if abs(c / (w - 1) + r / (h - 1) - 1) < 0.09 else ch
        for c, ch in enumerate(row)) for r, row in enumerate(rows))


def framed(rows):
    """The picture in the pale frame of a lit sign."""
    bar = "E" * (len(rows[0]) + 2)
    return (bar, *(f"E{row}E" for row in rows), bar)


def pole(m: Model, fr: Frame, p: float, top: float) -> None:
    add_block(m, fr, -0.012, 0.012, p - 0.012, p + 0.012, 0.0, top, POST_RGB,
              material=FACE)


@dataclass(frozen=True)
class Plate:
    """A picture on one post, or on two if it is wide."""
    rows: tuple
    back: tuple
    z: float = 0.36
    # An arrow at the road turns with the side the plate stands on.
    turns: bool = False

    def build(self, m, fr, left):
        two = len(self.rows[0]) > 13
        top = self.z + len(self.rows) * PIXEL_H / 2
        for p in ((-0.055, 0.055) if two else (0.0,)):
            pole(m, fr, p, top - 0.01 if two else top + 0.02)
        picture(m, fr, 0.013, 0.0, self.z, self.rows, COLOURS, self.back,
                mirror=self.turns and left)


@dataclass(frozen=True)
class Block:
    """The round sign of a closed road, and a striped barrier in the
    lane beside it."""

    def build(self, m, fr, left):
        Plate(CLOSED, RED_BACK).build(m, fr, left)
        # The lane is on the left of who reads the sign.
        side = 1 if left else -1
        mid, half = side * 0.2, 0.11
        for end in (-1, 1):
            p = mid + end * (half - 0.015)
            add_block(m, fr, -0.045, 0.045, p - 0.007, p + 0.007, 0.0, 0.015,
                      POST_RGB)
            add_block(m, fr, -0.007, 0.007, p - 0.007, p + 0.007, 0.0, 0.06,
                      POST_RGB)
        n = 8
        for k in range(n):
            add_block(m, fr, -0.01, 0.01, mid - half + 2 * half * k / n,
                      mid - half + 2 * half * (k + 1) / n, 0.05, 0.115,
                      COLOURS["W" if k % 2 else "R"])


@dataclass(frozen=True)
class Post:
    """What stands on the right of the traffic that crosses the sign's
    edge, or the `opposite` one, into the tile or out of it, or `across`
    the road from there."""
    part: Plate | Block
    inward: bool = False
    opposite: bool = False
    across: bool = False

    def frame(self, edge, left):
        return stand(HEX_OPPOSITE_EDGE[edge] if self.opposite else edge,
                     inward=self.inward, left=left != self.across)


def motorway(rows, entrance):
    """The motorway sign on the right of its traffic, and on the left
    an arrow into the road or, at the exit, the other end of one way."""
    sign = Plate(rows, GREY_BACK, z=0.35)
    if entrance:
        return (Post(sign, inward=True),
                Post(Plate(KEEP, BLUE_BACK, z=0.33, turns=True), inward=True,
                     across=True))
    return (Post(sign, opposite=True),
            Post(Plate(NO_ENTRY, RED_BACK, z=0.33), inward=True,
                 opposite=True))


MISC = {
    "NoEntry": (Post(Plate(NO_ENTRY, RED_BACK)),
                Post(Plate(ONE_WAY, BLUE_BACK), inward=True)),
    "Minimum80": (Post(Plate(MIN_80, BLUE_BACK)),),
    "Minimum100": (Post(Plate(MIN_100, BLUE_BACK)),),
    "RoadClosed": (Post(Block()),),
    "choose_point": (Post(Plate(CHOOSE, PALE_BACK)),),
    "end_of_choose_point": (Post(Plate(END, RED_BACK)),),
}
AUTOBAHN = {
    "autobahn_classic_entrance": motorway(MOTORWAY, True),
    "autobahn_classic_exit": motorway(struck(MOTORWAY), False),
    "autobahn_modern_entrance": motorway(framed(MOTORWAY), True),
    "autobahn_modern_exit": motorway(framed(struck(MOTORWAY)), False),
}


def cells(signs):
    for name, posts in signs.items():
        for side, left in (("", False), ("_left", True)):
            for key, edge in EDGES:
                layers = {"image": Model()}
                if len(posts) > 1:
                    layers["frontimage"] = Model()
                for post in posts:
                    fr = post.frame(edge, left)
                    front = len(posts) > 1 and in_front(fr)
                    post.part.build(layers["frontimage" if front
                                           else "image"], fr, left)
                for layer, m in layers.items():
                    yield name, f"{layer}{side}[{key}][0]", \
                        render_owned(m, HexCamera())


# --- Bollards -----------------------------------------------------------------

BOLLARD_RGB = (206, 206, 206)
CAP_RGB = (40, 42, 44)
RING_RGB = PLAYER[0][2]
# On the way from the middle of the tile to its edge, and out from its axis.
BOLLARD_AT = (0.87, 0.2)


def bollards(open_: int, fr: Frame, reach: float = APOTHEM) -> Model:
    """The pair on the way along `fr`, its edges at `reach`."""
    m = Model()
    for sign in (-1, 1):
        s, p = sign * BOLLARD_AT[0] * reach, sign * BOLLARD_AT[1]
        add_frustum(m, fr, s, p, 0.036, 0.036, 0.0, 0.006, RING_RGB, n=12)
        top = 0.012 if open_ else 0.07
        if not open_:
            add_frustum(m, fr, s, p, 0.024, 0.024, 0.0, top - 0.015,
                        BOLLARD_RGB, n=12)
        add_frustum(m, fr, s, p, 0.024, 0.022, top - 0.015, top, CAP_RGB,
                    n=12)
        add_block(m, fr, s - 0.01, s + 0.01, p - 0.01, p + 0.01, top,
                  top + 0.004, (1, 221, 1) if open_ else (255, 33, 29))
    return m


def square_views():
    return axis_views("infrastructure/road_signs/p128_sign_road_bollards.dat/"
                      "RisingBollards", partial(bollards, reach=0.5))


def bake_pakset() -> None:
    for stem, art, cols in (("misc", cells(MISC), 6),
                            ("autobahn", cells(AUTOBAHN), 6),
                            ("bollards", axis_cells(
                                "RisingBollards", bollards), 3)):
        bake_keyed(SIGNS_DIR / f"p128_sign_road_{stem}.dat", art, cols)


if __name__ == "__main__":
    bake_pakset()
