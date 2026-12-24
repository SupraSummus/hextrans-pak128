"""Bridges whose deck is built as a viaduct's is (`viaduct.py`), so a
tier has the same arches and parapets on its bridge as on its elevated
way: `RoadDeck` sets a `Viaduct` on the tiles of the bridge generator
(`bridge.py`), `arches` makes the bridge that belongs to an elevated way
on arches.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import viaduct as vd
from . import way_surface as ws
from . import bridge as br
from .bridge import GRIDS, SPANS, Emit, cut
from .frame import Frame
from .hex_synth import hash_noise01
from .render import Model, engine_z_per_step
from .stonework import BLOCKS, PLINTH, TRIM, Stone

# The edges a tile's way joins, by the bridge's turn in plan
# (`bridge.HEX_EDGE_TURNS`).
EDGES = {0.0: ("N", "S"), -60.0: ("NE", "SW"), -120.0: ("SE", "NW")}
EDGES |= {(a + 180.0): e for a, e in EDGES.items()}


@dataclass(frozen=True)
class RoadDeck:
    """The way and what stands along it, `section`, built level, lifted
    onto the climb of the tile's deck and cut off at the ground; a tile
    between two piers has the parts `span` as well, and `high` if it is
    two steps and more over the ground.  `shell` runs level
    at the height of the bridge and stands on the ground on an end tile."""
    section: vd.Viaduct
    span: tuple[vd.Part, ...] = ()
    shell: vd.Shell | None = None
    high: tuple[vd.Part, ...] = ()

    def build(self, add: Emit, span, deck) -> None:
        section, plan = self.section, _plan(add, span)
        parts, shell = section.parts, self.shell
        if span.kind in SPANS:
            parts = (*parts, *self.span,
                     *(self.high if span.kind == "span2" else ()))
        elif shell:
            shell = shell.standing(plan.ground)
        ax, ay, _ = add._rot((0.0, 1.0, 0.0))
        m = Model()
        vd.Viaduct(section.way, section.half_w, parts,
                   floor=section.floor).paint_on(m, plan)
        _set(add.model, m, lambda x, y: span.deck_at(x * ax + y * ay),
             lambda x, y: span.ground_at(x * ax + y * ay))
        if shell:
            m = Model()
            vd.build(m, plan, section.half_w, (shell,))
            _set(add.model, m, lambda x, y: span.level,
                 lambda x, y: span.ground_at(x * ax + y * ay))


def _set(model, m, deck, ground) -> None:
    """Add `m`, built round z=0, to `model` at the height `deck(x, y)`,
    as far as it is over the `ground(x, y)`."""
    for *corners, colour, layer, keep, shader, material, normals in m.quads:
        face = [(x, y, z + deck(x, y))
                for x, y, z in (m.verts[v] for v in corners)]
        for quad in cut(face, lambda p: p[2] - ground(*p[:2])):
            model.add_quad(quad, colour, layer, keep,
                           shader and _to_deck(shader, deck),
                           material=material,
                           normals=normals if quad is face else None)


def _to_deck(shader, deck):
    """`shader` for a wall that climbs with the deck."""
    if not getattr(shader, "wants_z", False):
        return shader

    def at(wx, wy, sx, sy, wz):
        return shader(wx, wy, sx, sy, wz - deck(wx, wy))
    at.wants_z = True
    return at


def _plan(add: Emit, span) -> vd.Plan:
    """The plan of a tile of the bridge for the parts of a viaduct."""
    ground = min(g - d for g, d in zip(span.ground, span.deck)) \
        / span.grid.step * engine_z_per_step(1)
    if span.grid is GRIDS["hex"]:
        return vd.Plan(EDGES[add.turn], 0.5, ground)
    (ax, ay, _), cap = (add._rot(p) for p in (
        (0.0, span.length_half, 0.0), (1.0, 0.0, 0.0)))
    return vd.Straight(vd.wt.StraightPath(
        (-ax, -ay), (ax, ay), cap[:2], cap[:2]), 0.0, ground)


@dataclass(frozen=True)
class Planks(ws.Painted):
    """A deck of boards laid across the way."""
    outer_w: float
    colour: vd.RGB

    def shade(self, f, sx, sy, *, legs=2, edge=None):
        board = f.s / (ws.STRAIGHT / 28)
        n = np.floor(board)
        tone = hash_noise01(n.astype(np.uint32), (f.v > 0).astype(np.uint32))
        k = 0.9 + 0.15 * tone + 0.1 * ws.pixel_noise(sx, sy, 1)
        k = np.where(board - n < 0.2, k * 0.62, k)
        return np.array(self.colour, float) * k[:, None] / ws.FLAT_SHADE, \
            f.d < self.outer_w


@dataclass(frozen=True)
class Abutment:
    """A solid between the ground and the deck, `half_w` either side, on
    a plinth with a band of dressed stone if it is of `masonry`."""
    half_w: float
    stone: Stone
    masonry: bool = False

    def build(self, add: Emit, span, deck) -> None:
        h, w = span.length_half, self.half_w
        add(-h, h, -w, w, span.ground, span.z(-0.01),
            self.stone.colour, force_layer="back",
            shader=self._coat(add, span))

    def _coat(self, add, span):
        ax, ay, _ = add._rot((0.0, 1.0, 0.0))
        wall, foot = (s.coat(Frame((ax, ay))) for s in (self.stone, PLINTH))
        if not self.masonry:
            return wall
        trim, at = np.array(TRIM, float), span.ground_at

        def shader(wx, wy, sx, sy, wz):
            over = wz - at(wx * ax + wy * ay)
            rgb, keep = wall(wx, wy, sx, sy, wz)
            low, _ = foot(wx, wy, sx, sy, wz)
            rgb = np.where((over < 0.07)[:, None], trim, rgb)
            return np.where((over < 0.045)[:, None], low, rgb), keep
        shader.wants_z = True
        return shader


def arches(name, viaduct: vd.Viaduct, ramp2=False) -> br.BridgeParams:
    """The bridge of the elevated way `viaduct`, an `Arcade` its first
    part: the end tiles are solid."""
    arcade, *edge = viaduct.parts
    half_w = viaduct.half_w
    return br.BridgeParams(
        name=name,
        ends=(Abutment(half_w, arcade.stone, masonry=arcade.stone.h > 0),),
        pillar=br.BoxPillar(
            half_w - 0.004, arcade.pier, arcade.stone,
            ends=BLOCKS if arcade.stone.h else arcade.stone),
        high=True, ramp2=ramp2,
        track=RoadDeck(vd.Viaduct(viaduct.way, half_w, edge,
                                  floor=viaduct.floor), (arcade,)))


@dataclass(frozen=True)
class Bow:
    """A tied arch over each side of the deck, one to a tile, `rise`
    high, with a hanger every `pitch`, and struts over the way between
    the two where it is highest."""
    rise: float
    colour: vd.RGB
    pitch: float = 0.125
    half: float = 0.03
    inset: float = 0.03

    def build(self, model, plan, half_w) -> None:
        sides = plan.sides(half_w - self.inset)
        for side in sides:
            ts = [k / 20 for k in range(21)]
            layer = side.layer(0.5)
            tops = [(*side.point(t), self.height(t)) for t in ts]
            for p, q in zip(tops, tops[1:]):
                vd.beam(model, p, q, self.half, self.colour, layer)
            for t in side.nodes(self.pitch)[1:-1]:
                p = side.point(t)
                vd.beam(model, (*p, 0.0), (*p, self.height(t)),
                        self.half * 0.5, self.colour, layer)
        for t in (0.3, 0.5, 0.7):
            a, b = sides[0].point(t), sides[1].point(1 - t)
            z = self.height(t)
            vd.beam(model, (*a, z), (*b, z), self.half * 0.7, self.colour,
                    "front")

    def height(self, t):
        return self.rise * float(np.sqrt(1.0 - (2.0 * t - 1.0) ** 2))
