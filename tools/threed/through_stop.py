"""A stop that a way runs through: its frame, layouts and bake.

The engine gives it 12 layouts, `4 * axis + ends`
(`building_desc_t::has_axis_layouts`): axes 0, 1 and 2 run N-S, NW-SE
and NE-SW, and the two end bits say where a row of stops ends, bit 0 at
the S, SE or SW end and bit 1 at the other.

It is modelled on the plot of `plot.py`, the way along `p` and the side
nearer the camera at `+s`.  What lines the way reaches (`Reach`) from
one end of the plot to the other, as pak128 drew it; where the row goes
on, it reaches the edge of the hex, to meet that of the next stop.  The
plot is wider than pak128's tile, but a way and what runs on it are not,
so what stands beside the way comes nearer to it (`Reach.beside`).

A stop with its platform on one side (`Stop.sided`) has 24 layouts, 12
more for the other side: side 0 is left of the way looking from its S,
SE or SW end.  The engine lets two of them on parallel ways face each
other, so the platform goes out to `ROW`, where it meets the other.
"""
from __future__ import annotations

from dataclasses import replace
from functools import partial
from itertools import product
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np

from . import jobs
from .building_kit import CAMERA, bake_layers, rewrite_images, set_layouts
from .plot import APOTHEM, PLOT
from .props import along
from .render import Model
from .shelter import append, joined, wide_layers
from .snow import under_snow
from .solids import Frame, add_prism
from .square_diff import View
from .way import edge_frame

AXES = ("N", "NW", "NE")    # the edge of end bit 1
LAYOUTS = 4 * len(AXES)
ROW = 0.75      # half way to the middle of a parallel way
TRACK = 0.12    # from the middle of a track to a platform, on pak128's plot
LAP = 0.02      # a joined end goes this far under the next stop


class Reach(NamedTuple):
    p0: float
    p1: float
    ends: tuple[bool, bool]     # whether the row ends at `p0`, at `p1`
    mirrored: bool = False
    way: float = 0.0            # the `s` of its middle
    edge: float = -TRACK        # that of the edge of a one-sided platform
    near: bool = False          # whether that is on the camera's side
    on_hex: bool = False        # or on a square, to compare it

    def beside(self, s):
        """Where on the plot lies what pak128 has at `s` beside the way."""
        return s / (2 * PLOT) if self.on_hex else s

    def at(self, p):
        """The place `p` on a stop of which pak128 did not turn the N-S
        view to draw the E-W one, but mirrored it: `-p` is towards the
        camera in both.  Of the sides of a one-sided stop some are such
        mirror images of the others, `mirrored` if their `p0` end is not
        that of ends bit 0 on N-S."""
        return -p if self.mirrored else p

    def turned(self) -> "Reach":
        """That of the frame with `p` the other way."""
        return self._replace(p0=-self.p1, p1=-self.p0, ends=self.ends[::-1],
                             mirrored=not self.mirrored)

    def end(self, k, s):
        """The `p` at which end `k` of the row lies at `s`.  Past 0.5 from
        the way a cell is narrower than the row: the next stop's draws the
        corner it cuts off, so a joined end leans over there.  It also
        laps over: a lit bake shows an end face in the joint as a line."""
        p = self.p1 if k else self.p0
        past = LAP + max(0.0, abs(s - self.way) - 0.5) / 3 ** 0.5
        return p if abs(p) <= PLOT else p + (past if k else -past)

    def roof(self):
        """The ends of a roof, which laps over the next stop's too."""
        return self.end(0, self.way), self.end(1, self.way)


# Builds a stop into the parts of `shelter.py`.  A one-sided stop comes in
# other parts, and always as if on the far side of the way: what stands on
# its platform, at `-s`; what stands beyond the way; and the roof over it.
# Its frame may be a mirror image, as the views are of each other: the `p0`
# end is the nearer the camera.  On a hex the platform is wider, and all of
# this but `Reach.way` and `Reach.edge` keeps its place from the outer side.
Build = Callable[[Model, Model, Model, Frame, Reach], None]


class Stop(NamedTuple):
    name: str           # the .dat object
    dat: str            # its stem
    build: Build
    winter: bool = False
    png: str = ""       # stem of the sheet, if not that of the .dat
    sided: bool = False
    both: bool = False  # of a `sided` one, a platform on either side

    @property
    def layouts(self) -> int:
        return LAYOUTS * (1 + (self.sided and not self.both))


def stop_frame(axis: int) -> tuple[Frame, bool]:
    """The frame, and whether `p` runs to the end of bit 0: the way
    turned round to have the camera at `+s`."""
    fr = along(edge_frame(AXES[axis]), 0.0, 0.0, -90)
    flip = fr.u[1] > 1e-6
    return (along(fr, 0.0, 0.0, 180) if flip else fr), flip


def in_parts(build: Build, fr: Frame, reach: Reach, snow=False) -> Model:
    under, house, over = Model(), Model(), Model()
    build(under, house, over, fr, reach)
    model = joined(floor=under, house=house, roof=over)
    return under_snow(model) if snow else model


def side_frame(side: int, away, out=0.0) -> Frame:
    """The frame of a one-sided stop: `p` runs `away` from the camera and
    `s` from the platform to the way, `out` further than on the square."""
    left = Frame(away).v
    k = 1 if side else -1       # the platform lies to `-k` of it
    fr = Frame((k * left[0], k * left[1]),
               origin=(-k * out * left[0], -k * out * left[1]))
    fr.v = away
    return fr


def on_sides(build: Build, sides, snow=False) -> Model:
    """A stop with a platform on each of the `sides`, `(frame, reach)`."""
    under, over = Model(), Model()
    for fr, reach in sides:
        # The E-W image of the far side has the camera's left at `p1`, and
        # so has that of the near side.
        left = fr.u[0] * fr.v[1] - fr.u[1] * fr.v[0] > 0
        reach = reach._replace(mirrored=left == reach.near)
        here, there = (over, under) if reach.near else (under, over)
        build(here, there, over, fr, reach)
    model = joined(floor=under, roof=over)
    return under_snow(model) if snow else model


def model_of(st: Stop, layout: int, snow=False) -> Model:
    build = st.build
    ends = bool(layout & 1), bool(layout & 2)
    if st.sided:
        side, axis = divmod(layout // 4, len(AXES))
        away, out = edge_frame(AXES[axis]).u, ROW - PLOT
        p0, p1 = (PLOT if end else APOTHEM for end in ends)
        edge = out - TRACK / (2 * PLOT)

        def one(side):
            fr = side_frame(side, away, out)
            near = fr.u[1] > 1e-6 or (axis == 0 and side == 1)
            return fr, Reach(-p0, p1, ends, way=out, edge=edge,
                             near=near, on_hex=True)
        return on_sides(build, map(one, (0, 1) if st.both else (side,)), snow)
    fr, flip = stop_frame(layout // 4)
    ends = ends[::-1] if flip else ends
    p0, p1 = (PLOT if end else APOTHEM for end in ends)
    return in_parts(build, fr, Reach(-p0, p1, ends, flip, on_hex=True),
                    snow)


def square_model(build: Build, lone: bool, mirrored: bool,
                 snow=False) -> Model:
    """The stop as pak128 has it: its plot is all of the tile."""
    return in_parts(build, stop_frame(0)[0],
                    Reach(-PLOT, PLOT, (lone, lone), mirrored), snow)


def square_side(st: Stop, layout: int, snow=False) -> Model:
    """`layout` of pak128's 16 of a one-sided stop, turned to have the way
    N-S: bit 0 has it E-W, bits 1 and 2 are the ends and 3 the near side;
    or of its 8 of one with a platform on either side."""
    away = (0.0, -1.0 if layout & 1 else 1.0)
    ends = bool(layout & 2), bool(layout & 4)
    return on_sides(st.build, [
        (side_frame(near ^ (layout & 1), away),
         Reach(-PLOT, PLOT, ends, near=near))
        for near in ((False, True) if st.both else (bool(layout & 8),))], snow)


def square_views(root: str, stops: list[Stop], drawn=((0, True),)):
    """What `square_diff` compares: for each of `drawn`, `(layout, lone)`,
    this layout of pak128's with the way N-S and the next with it E-W,
    of a stop in a row or a `lone` one; of a one-sided stop both sides,
    in a row and alone."""
    for st in stops:
        for layout in range(16) if st.sided else ():
            if layout & 7 not in (0, 1, 6, 7) or (st.both and layout & 8):
                continue
            yield View(f"{root}/{st.dat}.dat/{st.name}",
                       partial(square_side, st, layout),
                       -90.0 * (layout & 1), 2 * PLOT, layout)
    stops = [st for st in stops if not st.sided]
    for st, (first, lone), k in product(stops, drawn, range(2)):
        yield View(f"{root}/{st.dat}.dat/{st.name}",
                   partial(square_model, st.build, lone, bool(k)),
                   -90.0 * k, 2 * PLOT, first + k)


# A platform past `s = 0.5` also hangs below the cell where the row runs
# aslant.  So the cells are drawn this many pixels up, and the `.dat`
# puts them back.
UP = 12


def in_row(st: Stop, layout: int, snow=False) -> Model:
    """A stop with those the row goes on with beside it, not drawn, so
    that the shadows run on over the joint."""
    model = model_of(st, layout, snow)
    along_row = np.multiply(edge_frame(AXES[layout // 4 % len(AXES)]).u,
                            2 * APOTHEM)
    for bit, sign in ((1, -1), (2, 1)):
        if not layout & bit:
            beside = model_of(st, layout & ~3, snow).turned(
                0.0, (0.0, 0.0), sign * along_row)
            append(model, beside, "beside")
    return model


def own_ground(axis: int):
    """Whether a plan point is on the strip of the way: the engine draws
    another stop's platform from `ROW` on."""
    fr = edge_frame(AXES[axis])

    def own(wx, wy):
        p, s = fr.local(wx, wy)
        return (np.abs(s) < ROW) & (np.abs(p) < APOTHEM)
    return own


def render_layers(st: Stop, layout: int, snow=False, up=0):
    return wide_layers(in_row(st, layout, snow),
                       replace(CAMERA, anchor_y=CAMERA.geom.mid_y - up),
                       own_ground(layout // 4 % len(AXES)))


def _bake(dat: Path, st: Stop) -> None:
    lines = []
    for season in range(1 + st.winter):
        out = dat.with_name(
            f"{st.png or st.dat}_hex{'_winter' * season}.png")
        lines += [line.replace("[0]=", f"[{season}]=") + f",0,{UP}"
                  for line in
                  bake_layers([render_layers(st, layout, bool(season), UP)
                               for layout in range(st.layouts)], out)]
    rewrite_images(dat, {st.name: lines})
    set_layouts(dat, {st.name: st.layouts})


def bake(directory: Path, stops: list[Stop]) -> None:
    jobs.each(_bake, [(directory / f"{st.dat}.dat", st) for st in stops])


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


def bays(reach: Reach, s0, s1):
    """The row from `s0` to `s1` in four-cornered pieces, ends as
    `Reach.end`."""
    across = [s0, *(m for m in (reach.way - 0.5, reach.way + 0.5)
                    if s0 < m < s1), s1]
    for a, b in zip(across, across[1:]):
        yield [(a, reach.end(0, a)), (b, reach.end(0, b)),
               (b, reach.end(1, b)), (a, reach.end(1, a))]


def slab(model, fr: Frame, reach: Reach, s0, s1, z, colour, *, z0=0.0, **kw):
    """A platform from `s0` to `s1`, its top at `z`."""
    for piece in bays(reach, s0, s1):
        add_prism(model, fr, piece, z0, z, colour, **kw)
