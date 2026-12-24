"""The suspended monorail of Wuppertal: its track over the ground and
raised two steps, its bridge and its stop (`station.py`).

The track is a lattice beam over the vehicles, which hang under it, on
a pair of leaning lattice legs where it crosses each edge of the tile.
The beam and the tops of the legs are front images; the feet, up to
`SPLIT` over the way, are back ones, drawn lower in their cell and the
front ones `UP`, for the whole is taller than one cell on a double ramp.

The bridge is the beam alone, on legs at both its ends.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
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
from tools.threed.render import engine_z_per_step
from tools.threed.solids import add_block
from tools.threed.square_diff import straights
from tools.threed.way_bake import back_front, bake_way_atlases

from .station import station

ROOT = Path(__file__).resolve().parents[1]

RUST, RUST_DARK = (152, 78, 4), (150, 10, 6)
OLIVE = (140, 136, 68)      # the top of a cross-beam
OLIVE_EDGE = (150, 142, 8)
STEEL, STEEL_DARK = vd.RAILING, vd.STEEL_DARK

BEAM_W = 0.08              # half the beam's width
LOW, HIGH = 0.475, 0.64    # its foot and top
HEAD = 0.59               # the middle of the cross-beam of the legs
SPLIT = 0.12
UP = 4      # the pixels the front images are drawn up, to fit in the cell
LACE = 0.036               # between the two posts of a leg


class Beam(ws.Painted):
    """The floor of the beam: a rusty plate between its lower chords, along
    each way through a junction."""
    z, layer, outer_w = LOW + 0.012, "front", BEAM_W

    def shade(self, f, sx, sy, *, legs=2, edge=None):
        k = 0.9 + 0.1 * ws.pixel_noise(sx, sy, 1)
        return np.array(RUST, float) * k[:, None] / ws.FLAT_SHADE, \
            np.maximum(f.d, np.abs(f.v)) < BEAM_W


@dataclass(frozen=True)
class Girders:
    """The lower chords of the beam, red inside and olive outside, the one
    chord on top, over the middle of the way, and struts to it: a pair every
    eighth of a unit, with a tie zigzagging over the floor between them and
    a brace up to the top in every other bay."""

    def build(self, model, plan, half_w):
        inner, outer, ridge = (plan.sides(w) for w in (
            0.8 * half_w, 0.96 * half_w, 0.001))
        for k, (chord, edge, top) in enumerate(zip(inner, outer, ridge)):
            ts = chord.nodes(0.125)
            for n, (t0, t1) in enumerate(zip(ts, ts[1:])):
                a, b = (*chord.point(t0), LOW + 0.014), \
                    (*chord.point(t1), LOW + 0.014)
                c, d = (*top.point(t0), HIGH), (*top.point(t1), HIGH)
                vd.beam(model, a, b, 0.006, RUST_DARK, "front")
                vd.beam(model, (*edge.point(t0), LOW), (*edge.point(t1), LOW),
                        0.008, OLIVE_EDGE, "front")
                vd.beam(model, c, d, 0.0065, STEEL, "front")
                vd.beam(model, a, c, 0.004, STEEL, "front")
                m = (*(0.5 * (np.array(top.point(t0))
                              + np.array(top.point(t1)))), LOW + 0.021)
                vd.beam(model, b if n % 2 else a, m, 0.004, STEEL, "front")
                if n % 2:
                    vd.beam(model, b, c, 0.004, STEEL_DARK, "front")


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
            top = HEAD
            for sign in (-1, 1):
                self._leg(model, fr, sign, top)
            add_block(model, fr, -0.026, 0.026, -self.head - 0.03,
                      self.head + 0.03, top - 0.026, top + 0.026, OLIVE,
                      side_color=RUST, layer="front")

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
            for s in (0.0, LACE):
                vd.beam(model, at(lo, s), at(hi, s), 0.012, STEEL, layer)
            for k, (z0, z1) in enumerate(zip(zs, zs[1:])):
                s0, s1 = (0.0, LACE)[::1 if k % 2 else -1]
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
    """The track of a bridge tile: legs at both ends of a ramp or start, on
    the ground there."""

    def build(self, add, span, deck):
        ways = track()
        if span.kind not in br.SPANS:
            land, over = (add._rot((0.0, y, 0.0))[:2] for y in (-1.0, 1.0))
            steps = br.TILES[span.kind]
            drop = steps[1][1] - steps[0][1]
            ways = track(Portals(0.0, toward=land),
                         Portals(engine_z_per_step(1) * drop, toward=over,
                                 head=0.3 + 0.05 * drop))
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
    which pak128 drew in one state, one that does not end.  A tile of
    its ways has the legs at the far end alone, the next tile the others;
    ours at both, since the next may be another way or none."""
    folder = ROOT.relative_to(REPO)
    dat = folder / "SchwebebahnWays.dat"
    ways = [view for name, _, way, _ in WAYS
            for view in straights(f"{dat}/{name}", track(
                *(replace(p, toward=(-1.0, 1.0)) for p in way.parts[1:])))]
    ways += br.square_views((BRIDGE,), ROOT, dat.name, grid=br.GRIDS[
        "square"]._replace(step=engine_z_per_step(1)))
    return [*(v._replace(build=partial(_squashed, v.build)) for v in ways),
            *through_stop.square_views(folder.as_posix(), STOPS,
                                       drawn=((0, False),))]


def bake_pakset() -> None:
    dat = ROOT / "SchwebebahnWays.dat"
    lines = {}
    for name, stem, way, drop in WAYS:
        lines[name] = bake_way_atlases(
            way, out_dir=ROOT, name=stem, has_double_slopes=True, lone=True,
            layers=back_front(back=drop, front=-UP))
    rewrite_images(dat, lines)
    br.bake_pakset(BRIDGE, ROOT, dat=dat.name, winter=False)

    through_stop.bake(ROOT, STOPS)


if __name__ == "__main__":
    bake_pakset()
