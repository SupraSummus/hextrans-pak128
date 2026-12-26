"""The `specs.json` of the city's families, one part of a building to a line.

    python3 -m tools.threed.city_specs

lays them out again after an edit by hand, so that the next tool to write one
changes nothing but what it means to.
"""
from __future__ import annotations

import json
from pathlib import Path

from .old_sheets import REPO

DEFAULTS = {"views": [0], "trees": []}      # not written out
WIDTH = 100
PARTS = ("blocks", "trees", "cars", "signs", "things", "bodies", "boxes",
         "windows", *"SENW")                # the keys of lists of parts


def read(path: Path) -> dict[str, dict]:
    return {name: DEFAULTS | spec
            for name, spec in json.loads(path.read_text()).items()}


def write(path: Path, specs: dict[str, dict]) -> None:
    path.write_text(laid_out({
        name: {k: v for k, v in spec.items() if DEFAULTS.get(k) != v}
        for name, spec in sorted(specs.items())}) + "\n")


def _place(key: str) -> int:
    return PARTS.index(key) if key in PARTS else -1


def laid_out(value, pad: str = "\n", key: str = "", parts: bool = True) -> str:
    """JSON with the items of `value`, if they are `parts`, on lines of
    their own, those under one of the `PARTS` last, and the rest of it
    filled up to `WIDTH`."""
    line = key + json.dumps(value)
    if not isinstance(value, (dict, list)) or not value \
            or not parts and len(pad + line) <= WIDTH:
        return line
    first = pad + " " if key else ""
    pad += " "
    if isinstance(value, dict):
        some = [(parts and not key or k in PARTS, laid_out(
            value[k], pad, json.dumps(k) + ": ", k in PARTS))
            for k in sorted(value, key=_place)]
    else:
        some = [(parts, laid_out(v, pad, "", False)) for v in value]
    rows, alone = [], True
    for own, item in some:
        if alone or own or len(pad + rows[-1] + item) > WIDTH - 3:
            rows.append(item)
        else:
            rows[-1] += ", " + item
        alone = own
    ends = "{}" if isinstance(value, dict) else "[]"
    return key + ends[0] + first + ("," + pad).join(rows) + ends[1]


if __name__ == "__main__":
    for found in REPO.glob("cityhouses/*/specs.json"):
        write(found, read(found))
