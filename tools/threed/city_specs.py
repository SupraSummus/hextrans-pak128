"""The `specs.json` of the city's families, one part of a building to a line.

    python3 -m tools.threed.city_specs

lays them out again after an edit by hand, so that the next tool to write one
changes nothing but what it means to.  They are short there, and `read`
gives them at length:

    [5, 10.4, "x4"]     a row, `[5, 15.4, 25.8, 36.2]`, among the windows of a
                        wall, their heights and the places of boxes
    {"0 2": ...}        the same windows in the walls 0 and 2
    [[5, 9], 3]         the boxes at `[5, 3]` and `[9, 3]`
"""
from __future__ import annotations

import json
from pathlib import Path

from .old_sheets import REPO

DEFAULTS = {"views": [0], "trees": []}      # not written out
WIDTH = 100
PARTS = ("grounds", "trees", "cars", "signs", "things", "bodies", "boxes",
         "windows", "balconies")                # the keys of lists of parts


def in_rows(some: list) -> list:
    """The numbers `some`, as a row if they are one."""
    if len(some) < 3 or isinstance(some[0], str) or some[1] == some[0]:
        return some
    first, step = some[0], round(some[1] - some[0], 3)
    row = [first, step, f"x{len(some)}"]
    return row if at_length(row) == some else some


def at_length(row):
    if not isinstance(row, list) or not str(row[-1]).startswith("x"):
        return row
    first, step, n = row
    return [round(first + k * step, 3) for k in range(int(n[1:]))]


def each(part, places, at, z):
    """The building or the part of one with its windows and the places of its
    boxes and all that has a list of heights rewritten."""
    if isinstance(part, list):
        return [each(v, places, at, z) for v in part]
    if not isinstance(part, dict):
        return part
    within = "bodies", "windows", "balconies"
    out = {k: each(v, places, at, z) if k in within else v
           for k, v in part.items()}
    if isinstance(out.get("at"), dict):
        out["at"] = at(out["at"])
    if isinstance(out.get("at"), list) and "size" in out:
        out["at"] = z(out["at"])
    if isinstance(out.get("z"), list):
        out["z"] = z(out["z"])
    for k in {"bands", "courses"} & out.keys():
        out[k] = [[z(q[0]) if isinstance(q[0], list) else q[0], *q[1:]]
                  for q in out[k]]
    if "boxes" in out:
        out["boxes"] = [
            [*b[:2], *(z(h) if isinstance(h, list) else h for h in b[2:4]),
             b[4], places(b[5])] for b in out["boxes"]]
    return out


def grouped(places: list) -> list:
    """Those of one depth together, then those of one row."""
    out = places
    for k in (1, 0):
        some = {}
        for q in out:
            some.setdefault(str(q[k]), []).append(q)
        out = []
        for q in some.values():
            if len(q) == 1 or any(isinstance(v[1 - k], list) for v in q):
                out += q
                continue
            row = in_rows([v[1 - k] for v in q])
            out.append([row, q[0][1]] if k else [q[0][0], row])
    return out


def scattered(places: list) -> list:
    out = []
    for q in places:
        a, b = (v if isinstance(v, list) else [v] for v in map(at_length, q))
        out += [[c, d] for d in b for c in a]
    return out


def walls_together(at: dict) -> dict:
    some = {}
    for k, v in at.items():
        some.setdefault(json.dumps(v), []).append(k)
    return {" ".join(ks): in_rows(at[ks[0]]) for ks in some.values()}


def walls_apart(at: dict) -> dict:
    return {k: at_length(v) for ks, v in at.items()
            for k in ks.split()}


def read(path: Path) -> dict[str, dict]:
    return {name: DEFAULTS | each(spec, scattered, walls_apart, at_length)
            for name, spec in json.loads(path.read_text()).items()}


def write(path: Path, specs: dict[str, dict]) -> None:
    path.write_text(laid_out({
        name: {k: v for k, v in each(
            spec, grouped, walls_together, in_rows).items()
            if DEFAULTS.get(k) != v}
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
