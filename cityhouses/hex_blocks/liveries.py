"""The blocks of `flats.toml`, for `flats`.

A table there is the lowest of a row: each other one is a storey higher and
stands six numbers on, for all the `storeys` over the ground floor.  They
wear the `liveries` of the row by turns.  The windows of the tall ones are
`bright`, from eight storeys if the livery does not say another number.
"""
from __future__ import annotations

import tomllib
from pathlib import Path

from tools.threed.building_kit import WHITEST
from tools.threed.special_colours import (
    WINDOW, WINDOW_GREY, WINDOW_LILAC)

STOREYS = 3, 4, 5, 6, 7, 8, 9
STEP = 6


def painted(paints, worn, storeys) -> dict:
    """The paint of every part, from the few that a livery names."""
    def wall(name, share=1.0, less=0):
        return [(v * share - less) * WHITEST / 255 for v in paints[name]]
    walls, frame, roof = worn["wall"], worn["frame"], paints[worn["roof"]]
    glass = (WINDOW, WINDOW_GREY) if storeys < worn.get("bright", 8) \
        else (WINDOW_LILAC, WINDOW)
    return {
        "wall": wall(walls), "accent": wall(worn["accent"]),
        "plinth": wall(walls, less=43), "rim": wall(walls, 0.7),
        "edge": wall(walls, 0.85), "frame": wall(frame),
        "lattice": wall(worn.get("lattice", frame)),
        "rail": wall(worn.get("rail", frame)),
        "roof": roof, "hut": roof, "slab": paints[worn.get("slab", "slate")],
        "floor": paints[worn.get("floor", "concrete")],
        "pipe": wall(worn.get("pipe", "pipe")), "soot": paints["soot"],
        "ground": paints["cobbles"], "glass": glass[0], "shaded": glass[1]}


def blocks() -> dict[str, dict]:
    rows = tomllib.loads(Path(__file__).with_name("flats.toml").read_text())
    paints, liveries = rows.pop("paints"), rows.pop("liveries")
    out = {}
    for name, row in rows.items():
        scheme, first = name.rsplit("_", 1)
        storeys = row.get("storeys", STOREYS)
        for k, n in enumerate(storeys):
            worn = liveries[row["liveries"][k % len(row["liveries"])]]
            paint = painted(paints, worn, n)
            if "foot" in row:
                paint["plinth"] = paint[row["foot"]]
            number = int(first) + STEP * (n - storeys[0])
            out[f"{scheme}_{number}"] = row | {
                "storeys": n, "paint": paint, "views": range(4)}
    return out
