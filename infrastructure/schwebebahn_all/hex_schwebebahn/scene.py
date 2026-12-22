"""The suspended monorail of Wuppertal: its track over the ground and
raised two steps, its bridge and its stop.

The track is a lattice beam over the vehicles, which hang under it, on
a pair of leaning lattice legs where it crosses each edge of the tile.
The beam and the tops of the legs are front images; the feet, up to
`SPLIT` over the way, are back ones, drawn lower in their cell, for the
whole is taller than one cell on a double ramp.

The bridge is the beam alone, on legs at both its ends.  The stop is a
platform beside the track (`hex_platforms`) under a glass hall.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from infrastructure.rail_stations.hex_platforms import scene as platforms
from tools.threed import bridge as br
from tools.threed import road_bridge as rb
from tools.threed import viaduct as vd
from tools.threed import way_surface as ws
from tools.threed.bespoke import bake_atlas
from tools.threed.building_kit import rewrite_images, set_layouts
from tools.threed.way import edge_midpoint
from tools.threed.way_bake import back_front, bake_way_atlases, dat_image_lines

ROOT = Path(__file__).resolve().parents[1]

RUST, RUST_DARK = (196, 88, 28), (138, 52, 18)
STEEL = (122, 164, 204)
STEEL_DARK = (72, 104, 140)

BEAM_W = 0.095             # half the beam's width
LOW, HIGH = 0.46, 0.55     # its foot and top
SPLIT = 0.12


@dataclass(frozen=True)
class Beam(vd.wt.CrossSection):
    """The top of the beam: a rusty plate, cross-ribs of steel on it."""

    def paint_edges(self, model, edges) -> None:
        rust, steel = np.array(RUST, float), np.array(STEEL, float)

        def shader(wx, wy, sx, sy):
            f = ws.centreline_field(edges, wx, wy)
            t = f.s / (ws.STRAIGHT / 12)
            u = t - np.floor(t)
            zig = np.where(np.floor(t) % 2 < 1, u, 1.0 - u)
            rib = (u < 0.14) | \
                (np.abs(zig * 2 - 1 - f.v / BEAM_W) < 0.22)
            k = 0.86 + 0.24 * ws.pixel_noise(sx, sy, 1)
            rgb = np.where(rib[:, None], steel, rust * k[:, None])
            return rgb / ws.FLAT_SHADE, f.d < BEAM_W
        model.add_quad(ws.hex_cover_quad(HIGH - 0.02), (0, 0, 0),
                       layer="front", shader=shader)


@dataclass(frozen=True)
class Girders:
    """The lattice sides of the beam."""

    def build(self, model, plan, half_w):
        for side in plan.sides(half_w):
            ts = side.nodes(0.12)
            for k, (t0, t1) in enumerate(zip(ts, ts[1:])):
                a, b = side.point(t0), side.point(t1)
                for z, half, colour in ((LOW, 0.013, RUST),
                                        (HIGH, 0.013, STEEL)):
                    vd.beam(model, (*a, z), (*b, z), half, colour, "front")
                z0, z1 = (LOW, HIGH)[::1 if k % 2 else -1]
                vd.beam(model, (*a, z0), (*b, z1), 0.009, RUST_DARK, "front")


@dataclass(frozen=True)
class Portals:
    """Legs from the ground, `ground` under the way, leaning in to a
    cross-beam over the track, at each edge of the tile in `at`, or at
    all the way crosses."""
    ground: float
    at: tuple[str, ...] | None = None
    foot: float = 0.46
    head: float = 0.2

    def build(self, model, plan, half_w):
        for e in self.at or plan.edges:
            m = np.array(edge_midpoint(e))
            fr = vd.Frame(-m, origin=tuple(m))
            top = HIGH + 0.05
            for sign in (-1, 1):
                self._leg(model, fr, sign, top)
            vd.beam(model, fr.world(0.0, -self.head - 0.05, top),
                    fr.world(0.0, self.head + 0.05, top), 0.022, RUST,
                    "front")

    def _leg(self, model, fr, sign, top):
        """Two posts laced together, drawn to `SPLIT` in the back layer
        and from there in the front."""
        def at(z, s):
            f = (z - self.ground) / (top - self.ground)
            p = sign * (self.foot + (self.head - self.foot) * f)
            return fr.world(s * (1.0 - 0.4 * f), p, z)

        for lo, hi, layer in ((self.ground, SPLIT, "back"),
                              (SPLIT, top, "front")):
            n = max(1, round((hi - lo) / 0.12))
            zs = np.linspace(lo, hi, n + 1)
            for s in (0.0, 0.07):
                vd.beam(model, at(lo, s), at(hi, s), 0.016, STEEL, layer)
            for k, (z0, z1) in enumerate(zip(zs, zs[1:])):
                s0, s1 = (0.0, 0.07)[::1 if k % 2 else -1]
                vd.beam(model, at(z0, s0), at(z1, s1), 0.01, STEEL_DARK,
                        layer)


def track(*portals):
    return vd.Viaduct(Beam(), BEAM_W, (Girders(), *portals))


# Name in the `.dat`, the atlases' stem, the way, and how much lower
# its feet are drawn.
WAYS = (
    ("Suspended_Monorail_Track", "schwebebahn_p", track(Portals(vd.GROUND)),
     vd.DROP),
    ("Schwebebahn_p_ground", "schwebebahn_p_ground", track(Portals(0.0)), 0),
)


@dataclass(frozen=True)
class Hanging:
    """The track of a bridge tile: legs at the landward end, on the
    ground there, and at the far end down to the ground under a start."""

    def build(self, add, span, deck):
        ways = track()
        if span.kind != "span":
            inland = rb.EDGES[add.orient.rot_deg]
            # The edge at the tile's landward end.
            ax, ay, _ = add._rot((0.0, 1.0, 0.0))
            edge = min(inland, key=lambda e: ax * edge_midpoint(e)[0]
                       + ay * edge_midpoint(e)[1])
            ways = track(Portals(0.0, at=(edge,)))
        rb.RoadDeck(ways).build(add, span, deck)


BRIDGE = br.BridgeParams(
    name="schwebebahn_p_bridge", track=Hanging())

STOP = replace(
    next(p for p in platforms.PLATFORMS
         if p.name == "train_big_station_modern_ext"),
    name="schwebebahn_bahnhof")


def bake_pakset() -> None:
    dat = ROOT / "SchwebebahnWays.dat"
    lines = {}
    for name, stem, way, drop in WAYS:
        kw = dict(has_double_slopes=True, lone=True,
                  layers=back_front(back=drop))
        bake_way_atlases(way, out_dir=ROOT, name=stem, **kw)
        lines[name] = dat_image_lines(stem, **kw)
    rewrite_images(dat, lines)
    br.bake_pakset(BRIDGE, ROOT, dat=dat.name)

    bake_atlas(out_png=ROOT / f"{STOP.name}_hex.png", cols_per_row=8,
               entries=[(f"{layer}[{layout}]",
                         lambda lo=layout, la=layer:
                         platforms.render_layer(STOP, lo, la))
                        for layout in range(STOP.layouts)
                        for layer in ("back", "front")])
    dat = ROOT / "schwebebahn_bahnhof.dat"
    name = "Suspended_Monorail_Bahnhof_Modern"
    rewrite_images(dat, {name: platforms.image_lines(STOP)})
    set_layouts(dat, {name: STOP.layouts})


if __name__ == "__main__":
    bake_pakset()
