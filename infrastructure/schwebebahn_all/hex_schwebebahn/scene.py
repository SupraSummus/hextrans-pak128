"""The suspended monorail of Wuppertal: its track over the ground and
raised two steps, its bridge and its stop (`station.py`).

The track is a lattice beam over the vehicles, which hang under it, on
a pair of leaning lattice legs where it crosses each edge of the tile.
The beam and the tops of the legs are front images; the feet, up to
`SPLIT` over the way, are back ones, drawn lower in their cell, for the
whole is taller than one cell on a double ramp.

The bridge is the beam alone, on legs at both its ends.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from tools.threed import bridge as br
from tools.threed import road_bridge as rb
from tools.threed import through_stop
from tools.threed import viaduct as vd
from tools.threed import way_surface as ws
from tools.threed.building_kit import rewrite_images
from tools.threed.old_sheets import REPO
from tools.threed.square_diff import straights
from tools.threed.way_bake import back_front, bake_way_atlases

from .station import station

ROOT = Path(__file__).resolve().parents[1]

RUST, RUST_DARK = (160, 84, 8), (150, 30, 6)
STEEL, STEEL_DARK = vd.RAILING, vd.STEEL_DARK

BEAM_W = 0.085             # half the beam's width
LOW, HIGH = 0.46, 0.53     # its foot and top
SPLIT = 0.12


class Beam(ws.Painted):
    """The floor of the beam: a rusty plate between its lower chords, along
    each way through a junction."""
    z, layer, outer_w = LOW + 0.012, "front", BEAM_W

    def shade(self, f, sx, sy, *, legs=2, edge=None):
        k = 0.86 + 0.24 * ws.pixel_noise(sx, sy, 1)
        return np.array(RUST, float) * k[:, None] / ws.FLAT_SHADE, \
            np.maximum(f.d, np.abs(f.v)) < BEAM_W


@dataclass(frozen=True)
class Girders:
    """The lower chords of the beam, a rail to each side, and struts from
    them to the one chord on top, over the middle of the way."""

    def build(self, model, plan, half_w):
        for side, ridge in zip(plan.sides(half_w), plan.sides(0.004)):
            ts = side.nodes(0.125)
            for t0, t1 in zip(ts, ts[1:]):
                a, b = (*side.point(t0), LOW), (*side.point(t1), LOW)
                c, d = (*ridge.point(t0), HIGH), (*ridge.point(t1), HIGH)
                vd.beam(model, a, b, 0.012, RUST_DARK, "front")
                vd.beam(model, c, d, 0.011, STEEL, "front")
                vd.beam(model, a, c, 0.007, STEEL, "front")
                vd.beam(model, b, c, 0.006, STEEL, "front")


@dataclass(frozen=True)
class Portals:
    """Legs from the ground, `ground` under the way, leaning in to a
    cross-beam over the track, at each edge of the tile the way
    crosses, or those `toward` that direction."""
    ground: float
    toward: tuple[float, float] | None = None
    foot: float = 0.47
    head: float = 0.3

    def build(self, model, plan, half_w):
        for m, _ in plan.ends:
            if self.toward and \
                    m[0] * self.toward[0] + m[1] * self.toward[1] < 0.0:
                continue
            fr = vd.Frame(-m, origin=tuple(m))
            top = HIGH + 0.03
            for sign in (-1, 1):
                self._leg(model, fr, sign, top)
            vd.beam(model, fr.world(0.0, -self.head - 0.01, top),
                    fr.world(0.0, self.head + 0.01, top), 0.026, RUST,
                    "front")

    def _leg(self, model, fr, sign, top):
        """Two posts laced together, drawn to `SPLIT` in the back layer
        and from there in the front."""
        def at(z, s):
            f = (z - self.ground) / (top - self.ground)
            p = sign * (self.foot + (self.head - self.foot) * f)
            return fr.world(s, p, z)

        for lo, hi, layer in ((self.ground, SPLIT, "back"),
                              (SPLIT, top, "front")):
            n = max(1, round((hi - lo) / 0.08))
            zs = np.linspace(lo, hi, n + 1)
            for s in (0.0, 0.045):
                vd.beam(model, at(lo, s), at(hi, s), 0.012, STEEL, layer)
            for k, (z0, z1) in enumerate(zip(zs, zs[1:])):
                s0, s1 = (0.0, 0.045)[::1 if k % 2 else -1]
                vd.beam(model, at(z0, s0), at(z1, s1), 0.007, STEEL_DARK,
                        layer)


def track(*portals):
    return vd.Viaduct(Beam(), BEAM_W, (Girders(), *portals))


# Name in the `.dat`, the atlases' stem, the way, and how much lower
# its feet are drawn.
WAYS = (
    ("Suspended_Monorail_Track", "schwebebahn_p",
     track(Portals(vd.GROUND, head=0.2)), vd.DROP),
    ("Schwebebahn_p_ground", "schwebebahn_p_ground", track(Portals(0.0)), 0),
)


@dataclass(frozen=True)
class Hanging:
    """The track of a bridge tile: legs at the landward end, on the
    ground there, and at the far end down to the ground under a start."""

    def build(self, add, span, deck):
        ways = track()
        if span.kind not in br.SPANS:
            ways = track(Portals(0.0, toward=add._rot((0.0, -1.0, 0.0))[:2]))
        rb.RoadDeck(ways).build(add, span, deck)


BRIDGE = br.BridgeParams(
    name="schwebebahn_p_bridge", track=Hanging(), ramp2=True)

STOPS = [through_stop.Stop("Suspended_Monorail_Bahnhof_Modern",
                           "schwebebahn_bahnhof", station)]


def _squashed(build):
    """The model as high in pixels on pak128's grid as it is on the
    hexes, where the vehicles hang (`vd.SQUARE_STEP`)."""
    m = build()
    m.verts = [(x, y, z * vd.SQUARE_STEP) for x, y, z in m.verts]
    return m


def square_views():
    """What `square_diff` compares: the ways, the bridge and the stop,
    which pak128 drew in one state, one that does not end."""
    folder = ROOT.relative_to(REPO)
    dat = folder / "SchwebebahnWays.dat"
    ways = (v._replace(build=partial(_squashed, v.build))
            for name, _, way, _ in WAYS
            for v in straights(f"{dat}/{name}", way))
    return [*ways, *br.square_views((BRIDGE,), ROOT, dat.name),
            *through_stop.square_views(folder.as_posix(), STOPS,
                                       drawn=((0, False),))]


def bake_pakset() -> None:
    dat = ROOT / "SchwebebahnWays.dat"
    lines = {}
    for name, stem, way, drop in WAYS:
        lines[name] = bake_way_atlases(
            way, out_dir=ROOT, name=stem, has_double_slopes=True, lone=True,
            layers=back_front(back=drop))
    rewrite_images(dat, lines)
    br.bake_pakset(BRIDGE, ROOT, dat=dat.name, winter=False)

    through_stop.bake(ROOT, STOPS)


if __name__ == "__main__":
    bake_pakset()
