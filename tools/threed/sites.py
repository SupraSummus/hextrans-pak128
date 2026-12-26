"""Bake a scene of buildings, factories or any other object that takes
`Dims`, with a winter image and phases of an animation.

A scene lists its buildings in `SITES`, `name: Site(...)`, and ends in
`main(SITES, root)`.
"""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np

from . import jobs
from .building import footprint, outside_distance
from .building_kit import (
    LAYOUTS, bake_tiles, preview, rewrite_images, set_layouts)
from .frame import Frame
from .render import Model
from .smoke import set_smoke
from .snow import under_snow


class Site(NamedTuple):
    """`stem` names the `.dat` under the scene's root.  `build` gives the
    model facing S, or it and the mouth of its chimney; with `phases` it
    is called with the phase, `0 .. phases - 1`, each shown for
    `frame_ms`.  `plot` is `props.plot_of`'s: the engine may move the
    corners of the tiles outside it (`building_kit.free_corners`).
    Without one it moves none: the ground covers them all, or the plot is
    that of a single tile (`one_tile`).
    `winter` bakes the model under snow (`snow.under_snow`) as the second
    season; a function in its place builds the model of a site that
    changes more than that.
    A `plot` larger than the hexes hold makes the whole model smaller,
    until it fits; without `shrink` the hexes cut it.
    `dug`: the model reaches below z = 0, into the ground
    (`HexCamera.dug`).
    `sheet` names the image, less its `_hex`, where a `.dat` holds more
    than one building.
    `layouts` fewer than all six are for a building that pak128 shows
    from one side only, or two."""
    stem: str
    dims: tuple[int, int]
    build: Callable
    plot: tuple | None = None
    winter: bool | Callable = False
    phases: int = 1
    frame_ms: int = 0
    shrink: bool = True
    dug: bool = False
    sheet: str | None = None
    layouts: int = LAYOUTS


def one_tile(draw: Callable, fr: Frame = Frame((1.0, 0.0))) -> Callable:
    """The `build` of a `Site` of one tile that `draw(model, fr)`, with
    phases `draw(model, fr, phase)`, draws on its plot (`plot.PLOT`); its
    front looks along `-p`, unless the scene gives another frame."""
    return partial(_drawn, draw, fr)


def _drawn(draw, fr: Frame, *phase) -> Model:
    model = Model()
    draw(model, fr, *phase)
    return model


def scaled(model: Model, k: float, about=(0.0, 0.0)) -> Model:
    """`model` at `k` of its size, the plan point `about` in its place;
    shaders see it unscaled."""
    ox, oy = about
    return model.moved(
        lambda p: (ox + k * (p[0] - ox), oy + k * (p[1] - oy), k * p[2]),
        lambda p: (ox + (p[0] - ox) / k, oy + (p[1] - oy) / k, p[2] / k))


def share(site: Site) -> float:
    """How large a `site` is baked, a share of what `build` gives: 1, or
    where its plot leaves the hexes the most hundredths at which it does
    not.  It keeps clear of the next hex: on its edge a layout or two
    would draw pixels there, and all six have to leave out the same
    tiles."""
    if not (site.plot and site.shrink):
        return 1.0
    fr, *half = site.plot
    s, p = np.meshgrid(*(np.linspace(-h, h, 41) for h in half))

    def room(k):
        x, y, _ = fr.world(k * s, k * p, 0.0)
        return outside_distance(footprint(site.dims), x, y).min()
    if room(1.0) > -0.01:
        return 1.0
    return next(k / 100 for k in range(99, 0, -1) if room(k / 100) > 0.002)


def models(site: Site, snow=False,
           square=False) -> tuple[list, tuple | None]:
    """The model of each phase, under `snow` if need be, and the
    chimney's mouth.  With `square` they are as on the square grid: not
    shrunk."""
    out, mouth = [], None
    build = site.winter if snow and callable(site.winter) else site.build
    for phase in range(site.phases):
        got = build(phase) if site.phases > 1 else build()
        model, mouth = got if isinstance(got, tuple) else (got, None)
        if snow:
            model = under_snow(model)
        if (k := 1.0 if square else share(site)) != 1:
            at = site.plot[0].origin
            model = scaled(model, k, at)
            mouth = mouth and (*(o + k * (m - o) for o, m in zip(at, mouth)),
                               k * mouth[2])
        out.append(model)
    return out, mouth


def outside_plot(fr: Frame, half_s, half_p):
    """True at the plan points outside a plot, where the images leave the
    ground uncovered.  A point on its rim is covered."""
    def outside(p):
        s, q = fr.local(*p)
        return abs(s) > half_s + 1e-6 or abs(q) > half_p + 1e-6
    return outside


def is_factory(dat: Path, name: str) -> bool:
    kind = None
    for line in dat.read_text(errors="replace").splitlines():
        key, _, value = line.partition("=")
        if key.strip().lower() == "obj":
            kind = value.strip().lower()
        elif key.strip().lower() == "name" and value.strip() == name:
            return kind == "factory"
    raise ValueError(f"no {name} in {dat}")


def bake_site(dat: Path, name: str, site: Site) -> None:
    factory = is_factory(dat, name)
    plot = site.plot and (site.plot[0],
                          *(share(site) * half for half in site.plot[1:]))
    lines = []
    for season in range(1 + bool(site.winter)):
        phases, mouth = models(site, snow=bool(season))
        got = bake_tiles(
            phases, site.dims, dat.with_name(
                f"{site.sheet or dat.stem}_hex{'_winter' * season}.png"),
            layouts=site.layouts, season=season, leave_out=factory,
            uncovered=outside_plot(*plot) if plot else None, dug=site.dug)
        # The footprint is that of the summer.
        lines += [line for line in got
                  if line.startswith("BackImage") or not season]
    if site.phases > 1:
        lines.insert(0, f"animation_time={site.frame_ms}")
    rewrite_images(dat, {name: lines})
    set_layouts(dat, {name: site.layouts})
    if mouth is not None:
        set_smoke(dat, mouth, site.dims, site.layouts)


def main(sites: dict[str, Site], root: Path, bake=bake_site) -> None:
    """The command line of a scene: bake, or `--preview FILE` to draw
    each building on grass in its layouts instead, its winter too.
    A scene with a building that takes more passes a `bake` of its own."""
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="only these buildings")
    ap.add_argument("--preview", type=Path)
    a = ap.parse_args()
    chosen = {name: sites[name] for name in a.names or sites}
    if not a.preview:
        jobs.each(bake, [(root / f"{site.stem}.dat", name, site)
                         for name, site in chosen.items()])
        return
    for name, site in chosen.items():
        for season in range(1 + bool(site.winter)):
            tag = f"{name}_winter" if season else name
            preview(models(site, snow=bool(season))[0][:1], site.dims,
                    a.preview.with_stem(f"{a.preview.stem}_{tag}"),
                    layouts=site.layouts, dug=site.dug)
