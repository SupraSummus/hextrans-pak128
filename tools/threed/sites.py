"""Bake a scene of multi-tile buildings, factories or any other object
that takes `Dims`, with a winter image and phases of an animation.

A scene lists its buildings in `SITES`, `name: Site(...)`, and ends in
`main(SITES, root)`.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Callable, NamedTuple

from .building_kit import (
    bake_tiles, ground, plot_corners, preview, rewrite_images, set_layouts)
from .factory_kit import outside_plot, set_smoke
from .props import snowed

# A turn of the map by 60° turns every building to the layout facing the
# next side; with fewer layouts the engine would show a folded layout's
# images on the turned footprint (`building_desc_t::adjust_layout`).
LAYOUTS = 6

# Room for the tallest.  The grain of the paint shifts with it.
LEVELS = 6


class Site(NamedTuple):
    """`stem` names the `.dat` under the scene's root.  `build` gives the
    model facing S, or it and the mouth of its chimney; with `phases` it
    is called with the phase, `0 .. phases - 1`, each shown for
    `frame_ms`.  `plot` is `props.plot_of`'s, `None` when the ground
    covers the whole footprint.  `winter` bakes the model under snow
    (`props.snowed`) as the second season.  `to_hex` is the shader of a
    ground that goes on past the `plot` to the edges of the hexes, which
    `build` then leaves out; it is kept clear of snow."""
    stem: str
    dims: tuple[int, int]
    build: Callable
    plot: tuple | None = None
    winter: bool = False
    phases: int = 1
    frame_ms: int = 0
    to_hex: Callable | None = None


def models(site: Site, snow=False,
           square=False) -> tuple[list, tuple | None]:
    """The model of each phase, under `snow` if need be, and the
    chimney's mouth.  With `square` a `to_hex` ground ends with the plot."""
    out, mouth = [], None
    for k in range(site.phases):
        got = site.build(k) if site.phases > 1 else site.build()
        model, mouth = got if isinstance(got, tuple) else (got, None)
        if snow:
            model = snowed(model)
        if site.to_hex:
            ground(model, site.to_hex, site.dims,
                   plot_corners(*site.plot) if square else None)
        out.append(model)
    return out, mouth


IMAGE = re.compile(r"\[0\]\[0\]=")


def is_factory(dat: Path, name: str) -> bool:
    kind = None
    for line in dat.read_text(errors="replace").splitlines():
        key, _, value = line.partition("=")
        if key.strip().lower() == "obj":
            kind = value.strip().lower()
        elif key.strip().lower() == "name" and value.strip() == name:
            return kind == "factory"
    raise ValueError(f"no {name} in {dat}")


def bake_site(name: str, site: Site, root: Path) -> None:
    dat = root / f"{site.stem}.dat"
    factory = is_factory(dat, name)
    lines = []
    for season in range(1 + site.winter):
        phases, mouth = models(site, snow=bool(season))
        for k, model in enumerate(phases):
            tag = ("_winter" if season else "") + (f"_{k}" if k else "")
            got = bake_tiles(
                model, site.dims,
                dat.with_name(f"{dat.stem}_hex{tag}.png"), layouts=LAYOUTS,
                levels=LEVELS, leave_out=factory,
                uncovered=outside_plot(*site.plot)
                if site.plot and not site.to_hex else None)
            lines += [IMAGE.sub(f"[{k}][{season}]=", line, count=1)
                      for line in got
                      if line.startswith("BackImage") or not (k or season)]
    if site.phases > 1:
        lines.insert(0, f"animation_time={site.frame_ms}")
    rewrite_images(dat, {name: lines})
    set_layouts(dat, {name: LAYOUTS})
    if mouth is not None:
        set_smoke(dat, mouth, site.dims, LAYOUTS)


def main(sites: dict[str, Site], root: Path, bake=bake_site) -> None:
    """The command line of a scene: bake, or `--preview FILE` to draw
    each building on grass in its six layouts instead.  A scene with a
    building that takes more passes a `bake` of its own."""
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="only these buildings")
    ap.add_argument("--preview", type=Path)
    a = ap.parse_args()
    for name in a.names or sites:
        site = sites[name]
        if a.preview:
            preview(models(site)[0][:1], site.dims,
                    a.preview.with_stem(f"{a.preview.stem}_{name}"),
                    layouts=LAYOUTS, levels=LEVELS)
        else:
            bake(name, site, root)
