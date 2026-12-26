"""Bakes every vehicle and private car for the hex grid, in twelve
headings each, from what is in `specs/`.  A `.toml` there says what parts a
vehicle has (`named.py`, and `afloat.py` for ships), and all are to be
written so.  Of the aircraft the `.json` still holds measured sections.

    python3 -m vehicles.hex_vehicles.scene            # all of them
    python3 -m vehicles.hex_vehicles.scene citycars   # one directory
"""
from __future__ import annotations

import json
import sys
from functools import cache, partial
from pathlib import Path

from tools.threed import jobs
from tools.threed.sprite_diff import Sprite
from tools.threed.sprite_kit import bake_headings, objects

from . import afloat, bikes, named, plane
from .loads import churned, goods_of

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


# What is of parts too thin to be found in a drawing.
BY_HAND = {name: partial(bikes.model, name) for name in bikes.BIKES}


def states_of(family: str, keys, specs) -> dict:
    """What builds the model of an object for each image key it draws."""
    name = keys.get("name")
    if name in BY_HAND:
        return {key: BY_HAND[name]
                for key in ("image", "emptyimage", "freightimage")
                if any(k.startswith(key) for k in keys)}
    if name in named.written():
        empty = "image" if family == "citycars" else "emptyimage"
        of = afloat if "ships" in family else named
        return {key: partial(of.model, name, goods) for key, goods in
                {empty: None, **goods_of(keys)}.items()}
    return {key: partial(plane.build, name, spec)
            for key, spec in specs.get(name, {}).items()}


def bake(dat: Path, family: str) -> None:
    specs = specs_of(family)
    states = {keys["name"]: {key: build() for key, build in own.items()}
              for keys in objects(dat)
              if (own := states_of(family, keys, specs))}
    if states:
        bake_headings(dat, states, FAMILIES[family])


@cache
def specs_of(family: str) -> dict[str, dict]:
    """Name -> its measurements by state."""
    path = HERE / "specs" / f"{family.rsplit('/', 1)[-1]}.json"
    return {spec["name"]: spec["states"]
            for spec in json.loads(path.read_text())} if path.exists() else {}


def group(family: str, keys) -> str:
    """The kind of vehicle, by which the scores are listed."""
    stem = family.rsplit("/", 1)[-1]
    engine = keys.get("engine_type", "").lower()
    powered = int(keys.get("power", 0)) > 0
    if stem == "rail-engines":
        return f"{engine if engine in ('steam', 'electric') else 'diesel'}" \
            " engines" if powered else "tenders"
    if stem == "rail-psg+mail":
        return "multiple units" if powered else "coaches"
    if stem.startswith("ships"):
        return "ships"
    return {"rail-cargo": "goods wagons", "road-psg+mail": "buses",
            "road-cargo": "lorries" if powered else "lorry trailers",
            "road-horses": "horses", "citycars": "private cars",
            "airplanes": "aircraft"}.get(stem, stem)


def originals() -> list[Sprite]:
    out = []
    for family, cell in FAMILIES.items():
        specs = specs_of(family)
        for dat in sorted((REPO / family).glob("*.dat")):
            for keys in objects(dat):
                own = states_of(family, keys, specs)
                out += [Sprite(group(family, keys), family, cell,
                               keys["name"], key + "[%s]", build)
                        for key, build in own.items()
                        if key not in churned(keys)]
    return out


def main(families) -> None:
    jobs.each(bake, [(dat, family) for family in families
                     for dat in sorted((REPO / family).glob("*.dat"))])


if __name__ == "__main__":
    main(sys.argv[1:] or FAMILIES)
