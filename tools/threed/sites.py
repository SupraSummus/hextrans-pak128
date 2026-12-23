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

import numpy as np

from .building_kit import (
    bake_tiles, ground, outside_distance, plot_corners, preview, rewrite_images,
    set_layouts)
from .factory_kit import outside_plot, set_smoke
from .props import snowed
from .render import Model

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
    (`props.snowed`) as the second season; a function in its place builds
    the model of a site that changes more than that.  `to_hex` is the
    shader of a ground that goes on past the `plot` to the edges of the
    hexes, which `build` then leaves out; it is kept clear of snow.
    `shrink` goes with a `plot` of the original that is larger than the
    hexes hold: the bake makes the whole model smaller until it fits.
    `dug`: the model reaches below z = 0, into the ground
    (`HexCamera.dug`)."""
    stem: str
    dims: tuple[int, int]
    build: Callable
    plot: tuple | None = None
    winter: bool | Callable = False
    phases: int = 1
    frame_ms: int = 0
    to_hex: Callable | None = None
    shrink: bool = False
    dug: bool = False


def scaled(model: Model, k: float, about=(0.0, 0.0)) -> Model:
    """`model` at `k` of its size, the plan point `about` in its place;
    shaders see it unscaled."""
    ox, oy = about

    def unscaled(shader):
        def at(wx, wy, sx, sy, *wz):
            return shader(ox + (wx - ox) / k, oy + (wy - oy) / k, sx, sy,
                          *(z / k for z in wz))
        at.wants_z = getattr(shader, "wants_z", False)
        return at

    out = Model()
    out.verts = [(ox + k * (x - ox), oy + k * (y - oy), k * z)
                 for x, y, z in model.verts]
    out.quads = [q[:7] + (q[7] and unscaled(q[7]),) + q[8:]
                 for q in model.quads]
    return out


def share(site: Site) -> float:
    """How large a `site` is baked, a share of what `build` gives: 1, or
    with `shrink` the most hundredths at which its plot fits the hexes.
    It keeps clear of the next hex: on its edge a layout or two would draw
    pixels there, and all six have to leave out the same tiles."""
    if not site.shrink:
        return 1.0
    fr, *half = site.plot
    s, p = np.meshgrid(*(np.linspace(-h, h, 41) for h in half))

    def fits(k):
        x, y, _ = fr.world(k * s, k * p, 0.0)
        return outside_distance(site.dims, x, y).min() > 0.002
    return next(k / 100 for k in range(100, 0, -1) if fits(k / 100))


def models(site: Site, snow=False,
           square=False) -> tuple[list, tuple | None]:
    """The model of each phase, under `snow` if need be, and the
    chimney's mouth.  With `square` they are as on the square grid: not
    shrunk, and a `to_hex` ground ends with the plot."""
    out, mouth = [], None
    build = site.winter if snow and callable(site.winter) else site.build
    for phase in range(site.phases):
        got = build(phase) if site.phases > 1 else build()
        model, mouth = got if isinstance(got, tuple) else (got, None)
        if snow:
            model = snowed(model)
        if (k := 1.0 if square else share(site)) != 1:
            at = site.plot[0].origin
            model = scaled(model, k, at)
            mouth = mouth and (*(o + k * (m - o) for o, m in zip(at, mouth)),
                               k * mouth[2])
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
    plot = site.plot and (site.plot[0],
                          *(share(site) * half for half in site.plot[1:]))
    lines = []
    for season in range(1 + bool(site.winter)):
        phases, mouth = models(site, snow=bool(season))
        for k, model in enumerate(phases):
            tag = ("_winter" if season else "") + (f"_{k}" if k else "")
            got = bake_tiles(
                model, site.dims,
                dat.with_name(f"{dat.stem}_hex{tag}.png"), layouts=LAYOUTS,
                levels=LEVELS, leave_out=factory,
                uncovered=outside_plot(*plot)
                if plot and not site.to_hex else None,
                dug=site.dug)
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
    each building on grass in its six layouts instead, its winter too.
    A scene with a building that takes more passes a `bake` of its own."""
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="only these buildings")
    ap.add_argument("--preview", type=Path)
    a = ap.parse_args()
    for name in a.names or sites:
        site = sites[name]
        if a.preview:
            for season in range(1 + bool(site.winter)):
                tag = f"{name}_winter" if season else name
                preview(models(site, snow=bool(season))[0][:1], site.dims,
                        a.preview.with_stem(f"{a.preview.stem}_{tag}"),
                        layouts=LAYOUTS, levels=LEVELS, dug=site.dug)
        else:
            bake(name, site, root)
