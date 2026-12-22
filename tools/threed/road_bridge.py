"""Road bridges: the bridge generator (`bridge.py`) under a deck built
as a viaduct's is (`viaduct.py`), so a road tier has the same parapet
on its bridge as on its elevated way.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import viaduct as vd
from . import way_surface as ws
from .bridge import Emit
from .hex_synth import hash_noise01
from .render import Model

# The edges a tile's way joins, by the bridge's turn in plan
# (`bridge.Orient.rot_deg`).
EDGES = {0.0: ("N", "S"), -60.0: ("NE", "SW"), -120.0: ("SE", "NW")}
EDGES |= {(a + 180.0): e for a, e in EDGES.items()}


@dataclass(frozen=True)
class RoadDeck:
    """The way and what stands along it, `section`, built level and then
    lifted onto the climb of the tile's deck."""
    section: vd.Viaduct

    def build(self, add: Emit, span, deck) -> None:
        m = Model()
        self.section.paint_edges(m, EDGES[add.orient.rot_deg])
        ax, ay, _ = add._rot((0.0, 1.0, 0.0))
        first = len(add.model.verts)
        add.model.verts += [(x, y, z + span.deck_at(x * ax + y * ay))
                            for x, y, z in m.verts]
        add.model.quads += [(*(first + v for v in q[:4]), *q[4:])
                            for q in m.quads]


@dataclass(frozen=True)
class Planks(vd.wt.CrossSection):
    """A deck of boards laid across the way."""
    half_w: float
    colour: vd.RGB

    def paint_edges(self, model, edges) -> None:
        half_w, base = self.half_w, np.array(self.colour, float)

        def shader(wx, wy, sx, sy):
            f = ws.centreline_field(edges, wx, wy)
            board = f.s / (ws.STRAIGHT / 22)
            n = np.floor(board)
            tone = hash_noise01(n.astype(np.uint32), (f.v > 0).astype(np.uint32))
            k = 0.82 + 0.3 * tone + 0.1 * ws.pixel_noise(sx, sy, 1)
            k = np.where(board - n < 0.2, k * 0.62, k)
            return base * k[:, None] / ws.FLAT_SHADE, f.d < half_w
        model.add_quad(ws.hex_cover_quad(0.01), (0, 0, 0), shader=shader)


@dataclass(frozen=True)
class Abutment:
    """A solid between the ground and the deck on the end tiles."""
    colour: vd.RGB
    block: tuple[float, float] | None = None

    def build(self, add: Emit, span, deck) -> None:
        if span.kind == "span":
            return
        h, w = span.length_half, deck.half_w - 0.005
        add(-h, h, -w, w, span.ground, span.z(deck.bottom_z), self.colour,
            force_layer="back", shader=add.stone(self.colour, self.block))


@dataclass(frozen=True)
class Bow:
    """A tied arch over each side of the deck, one to a span, `rise`
    high, with a hanger every `pitch`, and struts over the way between
    the two where it is highest."""
    rise: float
    colour: vd.RGB
    pitch: float = 0.17
    half: float = 0.022
    inset: float = 0.03

    def build(self, add: Emit, span, deck) -> None:
        if span.kind != "span":
            return
        model = add.model
        sides = vd.Plan(EDGES[add.orient.rot_deg]).sides(
            deck.half_w - self.inset)
        for side in sides:
            ts = [k / 20 for k in range(21)]
            layer = side.layer(0.5)
            tops = [(*side.point(t), self.height(t)) for t in ts]
            for p, q in zip(tops, tops[1:]):
                vd.beam(model, p, q, self.half, self.colour, layer)
            for t in side.nodes(self.pitch)[1:-1]:
                p = side.point(t)
                vd.beam(model, (*p, 0.0), (*p, self.height(t)),
                        self.half * 0.45, self.colour, layer)
        for t in (0.36, 0.5, 0.64):
            a, b = sides[0].point(t), sides[1].point(1 - t)
            z = self.height(t)
            vd.beam(model, (*a, z), (*b, z), self.half * 0.8, self.colour,
                    "front")

    def height(self, t):
        return self.rise * float(np.sqrt(1.0 - (2.0 * t - 1.0) ** 2))
