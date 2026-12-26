"""Bakes every vehicle and private car for the hex grid, in twelve
headings each, from what is in `specs/`: measures of the parts (`fit.py`)
of what is written (`Table`), sections (`measure.py`) of the others.

    python3 -m vehicles.hex_vehicles.scene            # all of them
    python3 -m vehicles.hex_vehicles.scene citycars   # one directory
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import NamedTuple

from tools.threed.sprite_diff import Sprite
from tools.threed.sprite_kit import bake_headings, objects

from . import bikes, body, buses, cars, heads, lorries, mended, parts, \
    plane, sail, ship, steam, team, vessels, wagons
from .loads import bed_of, churned, loaded, with_churns
from .shapes import Shape, specs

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


class Table(NamedTuple):
    """Vehicles whose nose or bonnet sections cannot draw, such as cars,
    lorries and some heads of trains: their parts are written by hand.
    `fit.py` finds their light and paints, which are in `specs/` under the
    name of the table.  All other vehicles are measured (`measure.py`)."""
    family: str
    key: str
    shapes: list[Shape]


TABLES = {"buses": Table("vehicles/road-psg+mail", "emptyimage",
                         buses.SHAPES),
          "citycars": Table("citycars", "image", cars.SHAPES),
          "heads": Table("vehicles/rail-psg+mail", "emptyimage",
                         heads.SHAPES),
          "lorries": Table("vehicles/road-cargo", "emptyimage",
                           lorries.SHAPES),
          "steam": Table("vehicles/rail-engines", "emptyimage",
                         steam.SHAPES),
          "wagons": Table("vehicles/rail-cargo", "emptyimage",
                          wagons.SHAPES)}

# What is of parts too thin to be found in a drawing.
BY_HAND = {**{name: partial(sail.model, name) for name in sail.SHIPS},
           **{name: partial(bikes.model, name) for name in bikes.BIKES},
           "Horse_Carriage_For_2_public": team.fiacre}
# What has something by hand on or in place of a measured body.
PARTLY = {name: partial(own.build, name)
          for own, names in ((mended, mended.VEHICLES),
                             (team, (*team.TEAMS, *team.CARRIAGES)),
                             (vessels, vessels.RACKS)) for name in names}

# The height of the wheels a monorail hangs from: under the middle of its
# beam, so that the near edge of it, `BEAM_W` nearer, hides their tops.
RAIL = 0.41


def model(family: str, keys, spec):
    """The model of one state of an object: `keys` of its `.dat`, `spec`
    from its measurements."""
    if "parts" in spec:
        return parts.build(spec)
    name = keys["name"]
    if family == "vehicles/airplanes":
        return plane.build(name, spec)
    if family.startswith("vehicles/ships"):
        return ship.model(name, spec)
    build = PARTLY.get(name, body.build)
    if family == "vehicles/monorail":
        m = build({**spec, "posts": [], "arms": []})
        body.hang(m, spec, RAIL)
        return m
    return build(spec)


def states_of(family: str, keys, specs) -> dict:
    """What builds the model of an object for each image key it draws."""
    name = keys.get("name")
    if name in BY_HAND:
        return {key: BY_HAND[name]
                for key in ("image", "emptyimage", "freightimage")
                if any(k.startswith(key) for k in keys)}
    own = specs.get(name, {})
    empty = own.get("emptyimage", {})
    if empty.get("parts"):
        own = loaded(keys, empty)
    states = {key: partial(model, family, keys, spec)
              for key, spec in own.items()}
    return states | {key: partial(with_churns, states["emptyimage"],
                                  bed_of(empty)) for key in churned(keys)}


def bake(family: str, dat: Path, specs) -> None:
    states = {keys["name"]: {key: build() for key, build in own.items()}
              for keys in objects(dat)
              if (own := states_of(family, keys, specs))}
    if states:
        bake_headings(dat, states, FAMILIES[family])


def specs_of(family: str) -> dict[str, dict]:
    """Name -> its measurements by state."""
    def read(name):
        return json.loads((HERE / "specs" / f"{name}.json").read_text())

    out = {}
    if family not in TABLES:
        out = {spec["name"]: spec["states"]
               for spec in read(family.rsplit("/", 1)[-1])}
    for name, table in TABLES.items():
        if table.family == family:
            out |= {k: {table.key: s}
                    for k, s in specs(table.shapes, read(name)).items()}
    return out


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
        return "sailing ships" if keys["name"] in sail.SHIPS else "ships"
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
    # As many at once as the machine has processors: the bakes of the
    # other scenes run beside this one, but it is by far the longest.
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        jobs = []
        for family in families:
            specs = specs_of(family)
            for dat in sorted((REPO / family).glob("*.dat")):
                names = {k.get("name") for k in objects(dat)}
                own = {n: specs[n] for n in names if n in specs}
                jobs.append(pool.submit(bake, family, dat, own))
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main(sys.argv[1:] or FAMILIES)
