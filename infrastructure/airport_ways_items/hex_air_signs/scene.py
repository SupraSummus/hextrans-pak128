"""The one-way signs of the airport for the hex grid.

`airport_oneway` is a pair of white arrows painted on the runway, along
the traffic: `image[<edge>]` is a way open to who comes in over the edge
(`hex_road_signs`).
`air_one-way` is a low pair of boards at the edge itself, a yellow one
with an aeroplane for who comes in there and a red one, no entry, for
who would leave.

The icons and the cursors stay on the legacy sheets.

    python3 -m infrastructure.airport_ways_items.hex_air_signs.scene
"""
from __future__ import annotations

from pathlib import Path

from tools.threed.building_kit import bake_keyed
from tools.threed.render import HexCamera, Model, render
from tools.threed.signs import EDGES, PIXEL_H, in_front, picture, stand
from tools.threed.solids import Frame, add_block, add_face
from tools.threed.way import HEX_OPPOSITE_EDGE, edge_frame

AIRWAYS_DIR = Path(__file__).resolve().parent.parent

WHITE = (255, 255, 255)
# Of an arrow: how far off the axis, half its length and its widths.
ARROW_OFF, ARROW_HALF = 0.2, 0.2
SHAFT_HALF_W, HEAD_HALF_W, HEAD_LEN = 0.03, 0.075, 0.13

COLOURS = {"R": (214, 16, 16), "W": (255, 236, 236), "Y": (236, 196, 40),
           "K": (110, 88, 20)}
NO_ENTRY = ("WWWWWWWWWWW",
            "WRRRRRRRRRW",
            "WRRWWWWWRRW",
            "WRWRRRRRWRW",
            "WRWRWWWRWRW",
            "WRWRRRRRWRW",
            "WRRWWWWWRRW",
            "WRRRRRRRRRW",
            "WWWWWWWWWWW")
TAXI = ("KKKKKKKKKKK",
        "KYYYYKYYYYK",
        "KYYYYKYYYYK",
        "KYYYKKKYYYK",
        "KYKKKKKKKYK",
        "KYYYYKYYYYK",
        "KYYYYKYYYYK",
        "KYYYKKKYYYK",
        "KKKKKKKKKKK")
BOARD_Z = 0.03 + len(NO_ENTRY) * PIXEL_H / 2
LEG_RGB = (90, 90, 96)


def arrows(edge: str) -> Model:
    m = Model()
    fr = edge_frame(HEX_OPPOSITE_EDGE[edge])
    z, tip, neck = 0.012, ARROW_HALF, ARROW_HALF - HEAD_LEN
    for p in (-ARROW_OFF, ARROW_OFF):
        for poly in ([(-ARROW_HALF, -SHAFT_HALF_W), (neck, -SHAFT_HALF_W),
                      (neck, SHAFT_HALF_W), (-ARROW_HALF, SHAFT_HALF_W)],
                     [(neck, -HEAD_HALF_W), (tip, 0.0),
                      (neck, HEAD_HALF_W)]):
            add_face(m, [fr.world(s, p + dp, z) for s, dp in poly], WHITE,
                     outward=(0.0, 0.0, -1.0))
    return m


def boards(edge: str, front: bool) -> Model:
    """The pair of boards at either end of `edge`, those before the
    vehicles or those behind them."""
    m = Model()
    for left in (False, True):
        fr = stand(edge, inward=True, left=left)
        if in_front(fr) != front:
            continue
        back = Frame((-fr.u[0], -fr.u[1]), origin=fr.origin)
        for p in (-0.05, 0.05):
            add_block(m, fr, -0.008, 0.008, p - 0.008, p + 0.008, 0.0,
                      BOARD_Z, LEG_RGB)
        picture(m, fr, 0.016, 0.0, BOARD_Z, TAXI, COLOURS, LEG_RGB)
        picture(m, back, 0.016, 0.0, BOARD_Z, NO_ENTRY, COLOURS, LEG_RGB)
    return m


def cells(name, layers):
    for key, edge in EDGES:
        for layer, build in layers:
            yield name, f"{layer}[{key}][0]", render(build(edge), HexCamera())


def bake_pakset() -> None:
    bake_keyed(AIRWAYS_DIR / "p128_sign_air_oneway_runway.dat",
               cells("airport_oneway", (("image", arrows),)))
    bake_keyed(AIRWAYS_DIR / "p128_sign_air_oneway_taxiway.dat",
               cells("air_one-way", (
                   ("image", lambda e: boards(e, front=False)),
                   ("frontimage", lambda e: boards(e, front=True)))))


if __name__ == "__main__":
    bake_pakset()
