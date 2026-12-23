"""A stop that a way runs through: its frame, layouts and bake.

The engine gives it 12 layouts, `4 * axis + ends`
(`building_desc_t::has_axis_layouts`): axes 0, 1 and 2 run N-S, NW-SE
and NE-SW, and the two end bits say where a row of stops ends, bit 0 at
the S, SE or SW end and bit 1 at the other.

It is modelled on the plot of `plot.py`, the way along `p` and the side
nearer the camera at `+s`.  What lines the way reaches (`Reach`) from
one end of the plot to the other, as pak128 drew it; where the row goes
on, it reaches the edge of the hex, to meet that of the next stop.
"""
from __future__ import annotations

from dataclasses import replace
from functools import partial
from itertools import product
from pathlib import Path
from typing import Callable, NamedTuple

from .building_kit import AMBIENT, bake_layers, rewrite_images, set_layouts
from .plot import APOTHEM, PLOT, Look
from .props import along
from .render import HexCamera, Model
from .shelter import joined, wide_layers
from .solids import Frame, add_prism
from .square_diff import View
from .way import edge_frame

AXES = ("N", "NW", "NE")    # the edge of end bit 1
LAYOUTS = 4 * len(AXES)


class Reach(NamedTuple):
    p0: float
    p1: float
    ends: tuple[bool, bool]     # whether the row ends at `p0`, at `p1`
    mirrored: bool = False

    def at(self, p):
        """The place `p` on a stop of which pak128 did not turn the N-S
        view to draw the E-W one, but mirrored it: `-p` is towards the
        camera in both."""
        return -p if self.mirrored else p


# Builds a stop into the parts of `shelter.py`.
Build = Callable[[Model, Model, Model, Frame, Reach, Look], None]


class Stop(NamedTuple):
    name: str           # the .dat object
    dat: str            # its stem
    build: Build
    winter: bool = False
    png: str = ""       # stem of the sheet, if not that of the .dat


def stop_frame(axis: int) -> tuple[Frame, bool]:
    """The frame, and whether `p` runs to the end of bit 0: the way
    turned round to have the camera at `+s`."""
    fr = along(edge_frame(AXES[axis]), 0.0, 0.0, -90)
    flip = fr.u[1] > 1e-6
    return (along(fr, 0.0, 0.0, 180) if flip else fr), flip


def in_parts(build: Build, fr: Frame, reach: Reach, snow=False) -> Model:
    under, house, over = Model(), Model(), Model()
    build(under, house, over, fr, reach, Look(snow))
    return joined(floor=under, house=house, roof=over)


def model_of(build: Build, layout: int, snow=False) -> Model:
    fr, flip = stop_frame(layout // 4)
    ends = bool(layout & 1), bool(layout & 2)
    ends = ends[::-1] if flip else ends
    p0, p1 = (PLOT if end else APOTHEM for end in ends)
    return in_parts(build, fr, Reach(-p0, p1, ends, flip), snow)


def square_model(build: Build, lone: bool, mirrored: bool) -> Model:
    """The stop as pak128 has it: its plot is all of the tile."""
    return in_parts(build, stop_frame(0)[0],
                    Reach(-PLOT, PLOT, (lone, lone), mirrored))


def square_views(root: str, stops: list[Stop], drawn=((0, True),)):
    """What `square_diff` compares: for each of `drawn`, `(layout, lone)`,
    this layout of pak128's with the way N-S and the next with it E-W,
    of a stop in a row or a `lone` one."""
    for st, (first, lone), k in product(stops, drawn, range(2)):
        yield View(f"{root}/{st.dat}.dat/{st.name}",
                   partial(square_model, st.build, lone, bool(k)),
                   -90.0 * k, 2 * PLOT, first + k)


# A platform past `s = 0.5` also hangs below the cell where the row runs
# aslant.  So the cells are drawn this many pixels up, and the `.dat`
# puts them back.
UP = 8


def render_layers(st: Stop, layout: int, snow=False, up=0):
    camera = HexCamera(ambient=AMBIENT)
    return wide_layers(model_of(st.build, layout, snow),
                       replace(camera, anchor_y=camera.geom.mid_y - up))


def bake(directory: Path, stops: list[Stop]) -> None:
    for st in stops:
        lines = []
        for season in range(1 + st.winter):
            out = directory / f"{st.png or st.dat}_hex{'_winter' * season}.png"
            lines += [line.replace("[0]=", f"[{season}]=") + f",0,{UP}"
                      for line in
                      bake_layers([render_layers(st, layout, bool(season), UP)
                                   for layout in range(LAYOUTS)], out)]
        dat = directory / f"{st.dat}.dat"
        rewrite_images(dat, {st.name: lines})
        set_layouts(dat, LAYOUTS)


def straight(st: Stop):
    """`st` in the middle of a row, for `junction_preview`."""
    axis = {"N": 0, "S": 0, "NW": 1, "SE": 1, "NE": 2, "SW": 2}
    return lambda face: render_layers(st, 4 * axis[face])


def spaced(reach: Reach, pitch) -> list[float]:
    """Places about `pitch` apart along the way, half a step from either
    end, so that they go on evenly in the next stop."""
    n = round((reach.p1 - reach.p0) / pitch)
    step = (reach.p1 - reach.p0) / n
    return [reach.p0 + step * (k + 0.5) for k in range(n)]


def slab(model, fr: Frame, reach: Reach, s0, s1, z, colour, **kw):
    """A platform `z` high from `s0` to `s1`.  Past `s = 0.5` a cell is
    narrower than the row: the next stop's draws the corner it cuts off,
    so a joined end leans over there."""
    def lean(s, p, end):
        past = 0.0 if end else max(0.0, abs(s) - 0.5) / 3 ** 0.5
        return s, p + (past if p > 0 else -past)
    across = [s0, *(m for m in (-0.5, 0.5) if s0 < m < s1), s1]
    ring = [lean(s, reach.p0, reach.ends[0]) for s in across] \
        + [lean(s, reach.p1, reach.ends[1]) for s in reversed(across)]
    for i in range(len(across) - 1):
        add_prism(model, fr, [ring[i], ring[i + 1], ring[-2 - i],
                              ring[-1 - i]], 0.0, z, colour, **kw)
