"""Ways on viaducts and bridges: a way surface, the deck it lies on, and
what stands beside it and carries it.

`Viaduct` is a `CrossSection`: it paints the way it carries at z=0,
as on the ground, so the two meet, and builds its parts along the
sides of the deck (`girders.py`, `parapets.py`, `piers.py`).  A tile of an
elevated way lies two height steps over the ground, one of a bridge
(`bridge.py`) as its `Lie` says, on a climb perhaps; a part sees the
heights through the `Plan` (`deck.py`).

What stands above the deck on the camera's side of it goes to the
"front" layer, drawn over the vehicles.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Protocol

import numpy as np

from . import way_surface as ws
from . import way_topology as wt
from .building_kit import AMBIENT
from .deck import STEP, Lie, Plan, Straight, Terminus, clipped
from .render import LIT, HexCamera, Model, face_shade, quad_normal, recast
from .special_colours import OWNER, SECOND
from .stonework import RGB, Stone


# The deck's height over the ground, pak128's `way_height_clearance`
# of two steps, in pixels of the image.
DROP = 32


class Part(Protocol):
    """What stands along, on or under a deck `half_w` wide either side of
    the way, whose top is z=0.  It climbs with the deck, but one that is
    `level` lies at the height of the deck's second end all along."""
    def build(self, model: Model, plan: Plan, half_w: float) -> None: ...


@dataclass(frozen=True)
class Ballast:
    """A `Viaduct.floor` of gravel from side to side, clear of snow up to
    `swept_w` from its middle."""
    colour: RGB
    grain: ws.Grain
    swept_w: float | None = None

    def __call__(self, f, sx, sy):
        return np.array(self.colour, float) * ws.grained(
            self.grain, f.s, f.v, f.length, sx, sy,
            cell=ws.STONES, streak=ws.STRIPES)


@dataclass(frozen=True)
class Viaduct(wt.CrossSection):
    """`way`, a `CrossSection` if there is one, on a deck `half_w` wide
    either side with its `parts`, covered by the `floor` where the way
    leaves it bare, or open where there is none.  Lit as
    buildings are, for it is mostly walls, girders and piers.  On pak128's
    grid what is under the deck is as much of the steps down to the ground
    as on the hexes, and what is over it too if the vehicles are `hung`.
    A way that ends `runs_on` or stops in the middle of the tile."""
    way: wt.CrossSection | None
    half_w: float
    parts: tuple[Part, ...] = ()
    floor: Ballast | None = None
    lie: Lie = Lie()
    hung: bool = False
    runs_on: bool = False
    ambient = AMBIENT

    def plus(self, *parts) -> "Viaduct":
        """The same with more parts."""
        return replace(self, parts=(*self.parts, *parts))

    def climbing(self) -> "Viaduct":
        return replace(self, way=self.way and self.way.climbing())

    def paint_edges(self, model, edges) -> None:
        self.paint_on(model, Terminus(edges, self.lie, self.half_w)
                      if self.runs_on and len(edges) < 2
                      else Plan(tuple(edges), self.lie))

    def paint_straight(self, model, path) -> None:
        self.paint_on(model, Straight(path, self.lie))

    def paint_on(self, model, plan: Plan) -> None:
        """Lay it on `plan`: built round z=0, then set at the height of the
        deck and cut off at the ground."""
        height = plan.step * plan.lie.deck[1]

        def over(p):
            return p[2] - plan.land_at(*p[:2])
        for level in (False, True):
            m = Model()
            if not level:
                self._lay_way(m, plan)
            build(m, plan, self.half_w, [
                p for p in self.parts if getattr(p, "level", False) == level])
            if plan.step != STEP:
                m = squashed(m, plan.step / STEP, self.hung)
            put(model, m, (lambda x, y: height) if level else plan.deck_at,
                over)

    def _lay_way(self, model, plan) -> None:
        if self.floor is not None:
            floor, half_w = self.floor, self.half_w

            def shader(wx, wy, sx, sy, wz):
                f = plan.field(wx, wy)
                return floor(f, sx, sy), f.d < half_w

            def across(wx, wy):
                f = plan.field(wx, wy)
                return f.d, f.s, f.length
            if floor.swept_w:
                shader = ws.swept(shader, floor.swept_w, across)
            model.add_quad(plan.cover(half_w, 0.004), (0, 0, 0),
                           shader=shader)
        if self.way is not None:
            plan.lay(self.way, model)
            relight(model, 0, self.way.ambient)


def build(model, plan: Plan, half_w: float, parts) -> None:
    """Add the `parts` of a deck."""
    for part in parts:
        first = len(model.quads)
        part.build(model, plan, half_w)
        if isinstance(stone := getattr(part, "stone", None), Stone):
            stone.light(model, first)


def squashed(model, k: float, above: bool):
    """`model` with what is under the deck `k` as high, and what is `above`
    it."""
    return model.moved(
        lambda p: (*p[:2], p[2] * k if above or p[2] < 0.0 else p[2]),
        lambda p: (*p[:2], np.where(above | (p[2] < 0), p[2] / k, p[2])))


def put(model, m, deck, over) -> None:
    """Add `m`, built round z=0, to `model` at the height `deck(x, y)`, but
    only the part of it where `over(p)` is not negative (`cut`)."""
    m = m.moved(lambda p: (*p[:2], p[2] + deck(*p[:2])),
                lambda p: (*p[:2], p[2] - deck(*p[:2])))
    for *corners, colour, layer, keep, shader, material, normals in m.quads:
        face = [m.verts[v] for v in corners]
        for quad in cut(face, over):
            model.add_quad(quad, colour, layer, keep, shader,
                           material=material,
                           normals=normals if quad is face else None)


def cut(face: list, over: Callable) -> list:
    """The quads of what is left of `face` (`clipped`)."""
    line = clipped(face, over)
    if line is face:
        return [face]
    # A fan of quads, a triangle as one with its last corner doubled.
    fan = [line[:1] + line[k:k + 3] for k in range(1, len(line) - 1, 2)]
    return [q + q[-1:] * (4 - len(q)) for q in fan]


def relight(model, first: int, made: float = HexCamera.ambient,
            shown: float = AMBIENT) -> None:
    """Repaint the quads from `first` on, a way's, painted for the ambient
    light `made` of the ways' camera, so that the structures' `shown`
    shows them alike.  What glows and the owner's colours, which
    `render` finds by their value, stay as they are."""
    for i in range(first, len(model.quads)):
        q = model.quads[i]
        if q[8] == LIT or (q[7] is None and tuple(q[4]) in OWNER + SECOND):
            continue
        n = quad_normal([model.verts[v] for v in q[:4]])
        k = face_shade(n, made) / face_shade(n, shown)
        shader = scaled(q[7], k)
        model.quads[i] = (*q[:4], tuple(c * k for c in q[4]), *q[5:7],
                          shader, *q[8:])


def scaled(shader, k):
    def lighter(shader):
        def at(*args):
            rgb, keep = shader(*args)
            return rgb * k, keep
        return at
    return recast(shader, lighter)
