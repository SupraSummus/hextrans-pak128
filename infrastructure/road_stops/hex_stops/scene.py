"""3D models of the pak128 road stops for the hex grid.

A cobbled platform on each side of the road and on it, by size and era,
a sign, a hut, a canopy or a letter box; `CargoHighStop` has a loading
bank instead.  `STOPS` lists them, `parts` builds the parts and
`tools/threed/through_stop.py` says how a stop lies on its way.

The platforms and lines are the back image, as in pak128, and only what
stands on the near side is drawn over the vehicles.

    python3 -m infrastructure.road_stops.hex_stops.scene
    python3 -m infrastructure.road_stops.hex_stops.scene --preview out.png
"""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from infrastructure.road_stops.hex_terminals.scene import junction_preview
from tools.threed import through_stop
from tools.threed.through_stop import Stop

from .parts import (
    BROWN, SUN, YELLOW, canopy, crates, letter_box, loading_bank, pavement,
    post_sign, shelter, sides, stop_sign, zigzag)

STOPS_DIR = Path(__file__).resolve().parent.parent


def bus(under, house, over, fr, reach, look, *, bay=True, hut=None, roof=None,
        wooden=False):
    """A bus stop, with a `bay` painted on the road from the classic era
    on, a `hut` or a `roof` of `tin` or `glass`."""
    foot = YELLOW if bay else None
    for k, (f, r) in enumerate(sides(fr, reach)):
        model = under if k else over
        pavement(under, f, r)
        if bay:
            zigzag(under, f, r)
        if hut:
            shelter(model, f, hut)
        if roof:
            # pak128 has the letter box on the far side alone.
            canopy(model, f, r, glass=roof == "glass", foot=foot,
                   post=k and r.ends[0])
        if r.ends[1]:
            kw = dict(colour=BROWN, ink=SUN) if wooden else dict(foot=foot)
            stop_sign(model, f, r, **kw)


def mail(under, house, over, fr, reach, look):
    """A letter box under the post's sign on either side."""
    for k, (f, r) in enumerate(sides(fr, reach)):
        model, p = under if k else over, 0.03 if k else -0.03
        pavement(under, f, r)
        zigzag(under, f, r)
        post_sign(model, f, p)
        letter_box(model, f, 0.53, p)


def cargo(under, house, over, fr, reach, look):
    for k, (f, r) in enumerate(sides(fr, reach)):
        model = under if k else over
        loading_bank(model, f, r)
        zigzag(under, f, r)
        row = -0.25, 0.44
        crates(model, f, [row] if k else [(-0.42, 0.11)])
        for p in () if any(r.ends) else (0.32,) if k else (-0.1, 0.4):
            crates(model, f, [(p, 0.11)])


STOPS = [
    Stop("small_early_bus_stop", "bus_stops_11", partial(bus, bay=False)),
    Stop("small_classic_bus_stop", "bus_stops_12", bus),
    Stop("medium_early_bus_stop", "bus_stops_21",
         partial(bus, bay=False, hut="wood", wooden=True)),
    Stop("medium_classic_bus_stop", "bus_stops_22", partial(bus, hut="tin")),
    Stop("medium_modern_bus_stop", "bus_stops_23", partial(bus, hut="glass")),
    Stop("big_early_bus_stop", "bus_stops_41",
         partial(bus, bay=False, roof="tin")),
    Stop("big_classic_bus_stop", "bus_stops_42", partial(bus, roof="tin")),
    Stop("big_modern_bus_stop", "bus_stops_43", partial(bus, roof="glass")),
    Stop("classic_mailbox", "bus_stops_m2", mail),
    Stop("CargoHighStop", "cargohighstop", cargo),
]
square_views = partial(through_stop.square_views, "infrastructure/road_stops",
                       STOPS, ((0, False), (6, True)))
bake_pakset = partial(through_stop.bake, STOPS_DIR, STOPS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path,
                    help="write the stops on the legs of junctions, side "
                         "by side, instead of baking")
    a = ap.parse_args()
    if a.preview:
        junction_preview([through_stop.straight(st) for st in STOPS],
                         a.preview)
    else:
        bake_pakset()
