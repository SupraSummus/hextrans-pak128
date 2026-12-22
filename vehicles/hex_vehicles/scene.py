"""Bakes every vehicle and private car for the hex grid, in twelve
headings each, from the measurements in `specs/` (`measure.py`).

    python3 -m vehicles.hex_vehicles.scene            # all of them
    python3 -m vehicles.hex_vehicles.scene citycars   # one directory
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tools.threed.sprite_kit import bake_headings, objects

from . import body, plane, ship, team

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

# Directory -> cell in px.
FAMILIES = {
    "citycars": 128,
    "vehicles/airplanes": 176,
    "vehicles/monorail": 128,
    "vehicles/rail-cargo": 128,
    "vehicles/rail-engines": 128,
    "vehicles/rail-psg+mail": 128,
    "vehicles/road-cargo": 128,
    "vehicles/road-horses": 128,
    "vehicles/road-psg+mail": 128,
    "vehicles/ships-cargo": 250,
    "vehicles/ships-ferries": 250,
    "vehicles/trams": 128,
}

# Underside of the rail a monorail hangs from.
BEAM = 0.46


def tank(name: str, keys) -> bool:
    return keys.get("freight", "").lower() == "oel" or "tank" in name.lower()


def longest(spec) -> int:
    lengths = [sec["s"][1] - sec["s"][0] for sec in spec["sections"]]
    return lengths.index(max(lengths))


def model(family: str, keys, spec):
    """The model of one state of an object: `keys` of its `.dat`, `spec`
    from its measurements."""
    name = keys["name"]
    engine = keys.get("engine_type", "").lower()
    if family == "vehicles/airplanes":
        return plane.build(name, spec)
    if family.startswith("vehicles/ships"):
        return ship.model(name, spec)
    if family == "vehicles/road-horses" and (m := team.model(name, spec)):
        return m
    if family == "vehicles/monorail":
        m = body.build({**spec, "posts": []})
        body.hang(m, spec, BEAM)
        return m
    round_ = ()
    steam = family == "vehicles/rail-engines" and engine == "steam"
    if steam:
        heights = [max(sec["h"]) for sec in spec["sections"]]
        cab = heights.index(max(heights))
        round_ = range(cab + 1, len(heights))
    elif tank(name, keys):
        round_ = (longest(spec),)
    m = body.build(spec, electric=engine == "electric", round_=round_)
    if steam and not spec["posts"]:
        body.funnel(m, spec)
    return m


def bake(family: str, dat: Path, specs) -> None:
    states = {}
    for keys in objects(dat):
        own = specs.get(keys.get("name"))
        if own:
            states[keys["name"]] = {key: model(family, keys, spec)
                                    for key, spec in own.items()}
    if states:
        bake_headings(dat, states, FAMILIES[family])


def main(families) -> None:
    # As many at once as the machine has processors: the bakes of the
    # other scenes run beside this one, but it is by far the longest.
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        jobs = []
        for family in families:
            stem = family.rsplit("/", 1)[-1]
            specs = {s["name"]: s["states"] for s in json.loads(
                (HERE / "specs" / f"{stem}.json").read_text())}
            for dat in sorted((REPO / family).glob("*.dat")):
                names = {k.get("name") for k in objects(dat)}
                own = {n: specs[n] for n in names if n in specs}
                jobs.append(pool.submit(bake, family, dat, own))
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main(sys.argv[1:] or FAMILIES)
