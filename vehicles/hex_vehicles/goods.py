"""The shape that a body has for its goods, which the outline of a closed
one does not tell: `measure.py` fits what follows from the freight of the
`.dat` to the views of the empty vehicle."""
from __future__ import annotations

from functools import partial

import numpy as np

from tools.threed.render import ELEV
from tools.threed.sprite_diff import drawn_views

from .reading import Sheets, preferred
from .scene import model

# Goods that lie in an open body, and that may travel in a tank.
DUMPED, POURED = ("kohle", "grain"), ("milk", "cement", "concrete")
# A body of the shape its goods ask for may lie this much worse over the
# drawings than a closed box, whose paint is of what was drawn inside.
SLACK = 0.1
LIDS = 0.0             # the same of grain on a train, which may be covered

# Barges that are an open hold from this share of their length to the bow:
# how deep, the paint of its floor, its walls and its rim.
HOLDS = {
    "MHz-C11C_Bulk_Barge": (0.26, 0.08, (102, 109, 106), (109, 105, 96),
                            (24, 24, 21)),
    "MHz-C11C_Wood_Barge": (0.26, 0.08, (94, 101, 106), (49, 99, 0),
                            (254, 254, 0)),
    "MHz-P11C_Bulk_Boat": (0.26, 0.06, (104, 104, 104), (99, 104, 97),
                           (20, 17, 14)),
    "MHz-P11C_Wood_Boat": (0.26, 0.1, (96, 97, 106), (34, 69, 0),
                           (253, 253, 0)),
}


def refined(sheets: Sheets, keys, spec) -> dict:
    """The `spec` of what carries goods, empty, with the shape its body has
    for them: open for coal, a tank for what is poured."""
    goods = keys.get("freight", "").lower()
    if "deck" in spec or "round" in spec or goods not in (*DUMPED, *POURED):
        return spec
    build = partial(model, sheets.family, keys)
    views = drawn_views(sheets, keys, "emptyimage[%s]")

    shaped = partial(preferred, build, views)
    if goods in DUMPED:
        lid = goods == "grain" and not sheets.road
        return shaped(spec, other_beds(spec), LIDS if lid else SLACK)
    return shaped(spec, [{**spec, "round": level(spec)}], 0.0)


def level(spec) -> list[int]:
    """The longest section and those as high as it."""
    longest = max(spec["sections"], key=lambda sec: sec["s"][1] - sec["s"][0])
    return [i for i, sec in enumerate(spec["sections"])
            if abs(max(sec["h"]) - max(longest["h"])) < 0.015]


def other_beds(spec):
    """Open on top: a load or a floor lies lower than the boards round
    it."""
    own = level(spec)
    height = max(spec["sections"][own[0]]["h"])
    for deep in (0.03, 0.045, 0.06, 0.08):
        if deep > height - 0.015:
            break
        yield {**spec, "sections": [
            {**sec, "bed": deep} if i in own else sec
            for i, sec in enumerate(spec["sections"])]}


def with_hold(spec, share, deep, floor, wall, rim) -> dict:
    """The `spec` of one of the barges in `HOLDS`, empty."""
    longest = max(spec["sections"], key=lambda sec: sec["s"][1] - sec["s"][0])
    aft, bow = spec["sections"][0]["s"][0], spec["sections"][-1]["s"][1]
    deck, start = max(longest["h"]), round(aft + share * (bow - aft), 3)
    house = [{**sec, "s": [sec["s"][0], min(sec["s"][1], start)]}
             for sec in spec["sections"] if sec["s"][0] < start - 0.02]
    house[-1]["s"][1] = start
    # the far rim is no rigging
    far = deck + spec["w"] / 2 * float(np.tan(ELEV))
    return {**spec, "deck": deck, "plan": ["square", "square"],
            "rig": [q for q in spec["rig"]
                    if q[1] < start + 0.02 or q[3] > far + 0.05],
            "sections": [*house, {
                **longest, "s": [start, bow], "h": [deck, deck], "bed": deep,
                "rim": rim, "roof": [[0.0, 0.7, floor, []],
                                     [0.7, 1.0, wall, []]]}]}
