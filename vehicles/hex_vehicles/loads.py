"""The states a vehicle is drawn in, empty and with each of its goods, and
the paints of those goods on what is written by hand: shades that pak128
drew them in on `TS_Mack_Bulk_Trailer_0`, `Bulk_Truck_4` and
`VSYS_Tatra_138_Grain`, from the shadows between the lumps to the few
bright ones.  Milk stands in churns."""
from __future__ import annotations

from itertools import product

from tools.threed.sprite_kit import Body

from .parts import PIXEL, box, put

SOIL = ((40, 38, 24), (62, 31, 31), (62, 62, 31), (72, 36, 36), (83, 42, 42),
        (83, 83, 42), (96, 48, 48), (96, 96, 48), (72, 72, 72), (132, 83, 42),
        (152, 96, 48), (200, 152, 48))
LOADS = {
    "kohle": ((42, 42, 42), (56, 56, 56), (65, 65, 65), (75, 75, 75),
              (90, 90, 90), (119, 119, 119)),
    "eisenerz": ((114, 63, 27), (131, 73, 31), (151, 84, 36), (165, 90, 42),
                 (178, 97, 42)),
    "stone": ((75, 75, 75), (96, 96, 96), (110, 110, 110), (127, 127, 127),
              (139, 139, 139), (160, 160, 160), (194, 194, 194)),
    "sand": ((120, 96, 14), (132, 104, 14), (152, 120, 16), (160, 136, 48),
             (168, 152, 72), (184, 160, 88), (200, 184, 128)),
    "fertilizer": SOIL,
    "waste": SOIL,
    "grain": ((140, 140, 50), (165, 165, 30), (178, 178, 40), (183, 183, 90),
              (198, 198, 97), (208, 208, 110)),
    "bretter": ((255, 177, 100), (255, 206, 157), (255, 151, 47),
                (255, 228, 202)),
    "holz": ((178, 119, 59), (193, 131, 70), (130, 87, 43), (153, 102, 51)),
    "cement": ((131, 116, 91), (142, 125, 98), (150, 135, 105)),
}


def freights(keys) -> list[str]:
    """The prefixes of an object's image keys, one per state it is drawn
    in: empty, then each freight."""
    many = [f"freightimage[{i}]" for i in range(127)
            if any(k.startswith(f"freightimage[{i}][") for k in keys)]
    return ["emptyimage"] + (many or (["freightimage"] if any(
        k.startswith("freightimage[") for k in keys) else []))


def goods_of(keys) -> dict[str, str]:
    """What a vehicle carries in each state but the empty one."""
    return {key: keys.get(key.replace("image", "imagetype"),
                          keys.get("freight", "")).lower()
            for key in freights(keys)[1:]}


def churned(keys) -> list[str]:
    """The states with milk on an open lorry, which pak128 only marked, in
    magenta, as a picture still to be drawn."""
    return [key for key in freights(keys)
            if keys.get(key.replace("image", "imagetype")) == "milk"]


def bed_of(spec):
    """Where a load lies, `(from, to, width, floor, rim)` in pixels: in what is
    painted so, or in the open sections as high as the longest."""
    for paint, back, front, *_ in spec.get("parts", ()):
        if paint == "load":
            return back[0], front[0], *back[1:]
    longest = max((sec for sec in spec["sections"] if "bed" in sec),
                  key=lambda sec: sec["s"][1] - sec["s"][0])
    rim = max(longest["h"])
    ends = [s for sec in spec["sections"]
            if "bed" in sec and abs(max(sec["h"]) - rim) < 0.005
            for s in sec["s"]]
    along, across, up = PIXEL
    return (min(ends) / along + 1, max(ends) / along - 1,
            spec["w"] / across - 2, (rim - longest["bed"]) / up, rim / up)


CAN, LID, ROOM = (150, 154, 158), (206, 210, 214), 3.2


def churns(s0, s1, wide, floor, rim, paints=(CAN, LID)) -> list:
    """Rows of them, their necks over the rim."""
    along, across = ([way * (i - (n - 1) / 2) for i in range(n)]
                     for way, n in ((long / int(long / ROOM),
                                     int(long / ROOM))
                                    for long in (s1 - s0, wide)))
    return [box(paint, s + (s0 + s1) / 2 - half, s + (s0 + s1) / 2 + half,
                2 * half, low, high, p=p, only=1)
            for s, p in product(along, across)
            for paint, half, low, high in (
                (paints[0], 1.2, floor, rim + 0.8),
                (paints[1], 0.75, rim + 0.8, rim + 1.8))]


def with_churns(build, bed) -> Body:
    """The model of an empty lorry with churns on its `bed`."""
    m = build()
    put(m, churns(*bed))
    return m


def loaded(keys, spec) -> dict[str, dict]:
    """Every state of an object whose parts are written: those painted
    `load` are there, in the paints of its goods, when it carries some."""
    return {"emptyimage": spec} | {key: spec | {"loaded": True, "paints": {
        "load": LOADS.get(name)} | spec["paints"]}
        for key, name in goods_of(keys).items()}
