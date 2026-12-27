"""The lift bridges that take a road or a track over a canal, on all
three axis pairs.

The engine keys a crossing's art by the ordered pair of axes, the land
way's first (`road_rail_crossings/hex_crossings`), and draws the canal
over that way, so an open bridge lays its deck over the canal and a
closed one, lifted for a boat, leaves the canal open.  The deck is a
rectangle along its way, however the canal runs under it.  Four
lattice towers at its corners guide it.  Those of the road are
joined in pairs over it; the track runs in a truss of its own.  What
stands on the camera side of the way or of the canal, what is over the
way, and the lifted deck go to the front images, over the vehicles and
the boats.

    python3 -m infrastructure.road_water_crossings.hex_drawbridges.scene
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np

from infrastructure.rail_tracks.rail_params import (
    RAIL_180, RailCrossSection)
from infrastructure.roads.road_params import (
    ROAD_070, SOLID, RoadSurface)
from tools.threed import viaduct as vd
from tools.threed import way_surface as ws
from tools.threed import way_topology as wt
from tools.threed.building_kit import AMBIENT
from tools.threed.crossing import bake
from tools.threed.old_sheets import REPO
from tools.threed.render import LIT, HexCamera, Model
from tools.threed.solids import Frame, add_block
from tools.threed.special_colours import LAMP_GREEN, LAMP_RED, PLAYER
from tools.threed.square_diff import View

INFRASTRUCTURE = Path(__file__).resolve().parents[2]

WHITE_STEEL, CAP = (226, 224, 216), (232, 230, 224)
FOOT = (170, 146, 130)
STEEL = PLAYER[0][7]
FLOOR, UNDER = (150, 150, 150), (190, 190, 188)
LINE = (216, 216, 212)
WHITE, BLACK = (246, 246, 242), (22, 22, 24)
# The lamps from the top, as they shine and as they don't.
LAMPS = ((LAMP_RED, (74, 14, 12)), (None, (126, 120, 0)),
         (LAMP_GREEN, (0, 58, 8)))

QUAY = 0.47                # from the canal's middle to the deck's corners
TOWER = 0.0625             # half a tower's side
TOP = 0.72
THICK = 0.035
TRUSS = 0.44               # height of the truss round a track


@dataclass(frozen=True)
class Drawbridge:
    """The object `name` in `dat`, its deck `half_w` wide either side and
    lifted by `lift`.  All of it is laid out in the frame of the `way` it
    carries, `half` its length either way of the canal's middle."""
    name: str
    dat: Path
    half_w: float = 0.36
    lift: float = 0.5

    def top(self, way: Frame, half: float):
        """Shader of the deck's top."""
        raise NotImplementedError

    def furnish(self, m: Model, way: Frame, half: float, z: float,
                layer: str) -> None:
        """What the deck carries, its top at `z`."""
        raise NotImplementedError

    def equip(self, m: Model, way: Frame, half: float, feet,
              lifted: bool) -> None:
        """What stands at the ends besides the towers, whose frames and
        layers are `feet[end, side]`."""

    def sides(self, way: Frame, half: float, panel: float, layer: str):
        """For each side of the deck, `p` of what stands along it, its
        layer, and `s` of its posts, about `panel` apart."""
        ss = np.linspace(-half, half, round(2 * half / panel) + 1)
        for p in (0.015 - self.half_w, self.half_w - 0.015):
            own = "front" if p * way.front_sign() > 0 else layer
            yield p, own, ss


@dataclass(frozen=True)
class RoadBridge(Drawbridge):
    """Railings along the deck, and at each end a lattice beam from tower
    to tower, a stop line and a signal."""

    def top(self, way, half):
        surface, path = RoadSurface(
            replace(ROAD_070, centre=SOLID)), centreline(way, half)

        def shader(wx, wy, sx, sy):
            rgb = surface.shade(ws.straight_field(path, wx, wy), sx, sy)[0]
            return rgb / ws.FLAT_SHADE, np.ones(len(sx), bool)
        return shader

    def furnish(self, m, way, half, z, layer):
        for p, own, ss in self.sides(way, half, 0.094, layer):
            for s in ss:
                bar(m, way, (s, p, z), (s, p, z + 0.095), 0.007, own)
            bar(m, way, (-half, p, z + 0.095), (half, p, z + 0.095), 0.009,
                own)

    def equip(self, m, way, half, feet, lifted):
        for end in (-1, 1):
            a, b = (feet[end, side][0].world(0.0, 0.0, TOP + 0.02)
                    for side in (-1, 1))
            vd.lattice_strip(m, a, b, 0.06, 0.08, 0.012, CAP, "front")
            # On the side of the traffic that comes from this end.
            a, b = (way.world(end * (half + 0.06), end * p, -0.012)
                    for p in (0.05, 0.3))
            vd.beam(m, a, b, 0.016, LINE, "back")
            signal(m, *feet[end, end], lifted)


@dataclass(frozen=True)
class TrackBridge(Drawbridge):
    """The track runs in a box of trusses."""

    def top(self, way, half):
        def shader(wx, wy, sx, sy):
            groove = way.local(wx, wy)[1] / 0.045 % 1.0 < 0.3
            tone = 0.95 + 0.1 * ws.pixel_noise(sx, sy, 1)
            rgb = np.outer(tone * np.where(groove, 0.9, 1.0), FLOOR)
            return rgb / ws.FLAT_SHADE, np.ones(len(sx), bool)
        return shader

    def furnish(self, m, way, half, z, layer):
        verts, quads = len(m.verts), len(m.quads)
        RailCrossSection(replace(RAIL_180, ballast_bands=())
                         ).paint_straight(m, centreline(way, half))
        # Sunk half way into the deck.
        m.verts[verts:] = [(x, y, z + 0.5 * dz) for x, y, dz in
                           m.verts[verts:]]
        m.quads[quads:] = [(*q[:5], layer, *q[6:]) for q in m.quads[quads:]]
        for p, own, ss in self.sides(way, half, 0.235, layer):
            truss(m, way, p, ss, z, own)
        for s in ss:
            bar(m, way, (s, -p, z + TRUSS), (s, p, z + TRUSS), 0.013,
                "front")


ROAD = RoadBridge("CrossingRoadWater", INFRASTRUCTURE / "road_water_crossings"
                  / "Canal_crossing.dat")
TRACK = TrackBridge("CrossingTrackWater", INFRASTRUCTURE
                    / "rail_water_crossings" / "Canal_crossing.dat", lift=0.4)


def centreline(way: Frame, half: float) -> wt.StraightPath:
    a, b = (way.world(s, 0.0, 0.0)[:2] for s in (-half, half))
    return wt.StraightPath(start=a, end=b, cap_a=way.v, cap_b=way.v)


def bar(m: Model, fr: Frame, a, b, thick: float, layer: str) -> None:
    """Steel between two points `(s, p, z)`."""
    vd.beam(m, fr.world(*a), fr.world(*b), thick, STEEL, layer)


def truss(m: Model, fr: Frame, p: float, ss, z: float, layer: str) -> None:
    """One side of the box a track runs in: a plate girder below and a
    plate at each end, a post at each of `ss` and crossed cables between
    them."""
    a, b = ss[0], ss[-1]

    def plate(s0, s1, z0, z1, half=0.012):
        add_block(m, fr, s0, s1, p - half, p + half, z + z0, z + z1, STEEL,
                  layer)
    plate(a, b, 0.0, 0.055)
    plate(a, b, 0.055, 0.075, 0.02)
    for s in (a, b - 0.075):
        plate(s, s + 0.075, 0.075, TRUSS)
    bar(m, fr, (a, p, z + TRUSS), (b, p, z + TRUSS), 0.016, layer)
    for s in ss[1:-1]:
        bar(m, fr, (s, p, z), (s, p, z + TRUSS), 0.015, layer)
    for s, t in zip(ss, ss[1:]):
        for lo, hi in ((s, t), (t, s)):
            bar(m, fr, (lo, p, z + 0.07), (hi, p, z + TRUSS - 0.02), 0.005,
                layer)


def lattice(fr: Frame, half: float):
    """Riveted steel for the sides of a post `half` either way of `fr`:
    crossed bars between two angles, open between them."""
    base = np.array(WHITE_STEEL, float) * 1.3

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        s = np.where(np.abs(s) > np.abs(p), p, s)
        bar = np.minimum(*(np.abs((wz + k * s) / 0.06 % 1.0 - 0.5)
                           for k in (-1, 1)))
        solid = np.abs(s) > half - 0.022
        rgb = base * np.where(solid, 1.0, 0.9)[:, None]
        return rgb, solid | (bar < 0.17)
    shader.wants_z = True
    return shader


def tower(m: Model, fr: Frame, layer: str) -> None:
    """A tower at the origin of `fr`, which looks away from the canal."""
    t = TOWER
    add_block(m, fr, -t, t, -t, t, 0.05, TOP, WHITE_STEEL, layer,
              side_shader=lattice(fr, t))
    add_block(m, fr, -t, t, -t, t, TOP, TOP + 0.03, CAP, layer)
    add_block(m, fr, -t, t, -t, t, 0.0, 0.05, FOOT, layer)
    # Hazard stripes for the boats, on the side over the water.
    for k in range(6):
        add_block(m, fr, -t - 0.012, -t, -0.02, 0.02, 0.02 * k,
                  0.02 * (k + 1), (WHITE, BLACK)[k % 2], layer)


def signal(m: Model, fr: Frame, layer: str, lifted: bool) -> None:
    """Three lamps over one another, on the tower of `fr`."""
    t = TOWER
    add_block(m, fr, t, t + 0.02, -0.03, 0.03, 0.26, 0.44, BLACK, layer)
    for k, (on, off) in enumerate(LAMPS):
        lit = k == (0 if lifted else 2)
        z = 0.41 - 0.06 * k
        add_block(m, fr, t + 0.02, t + 0.03, -0.022, 0.022, z - 0.022,
                  z + 0.022, on if lit else off, layer,
                  material=LIT if lit else None)


def deck(m: Model, st: Drawbridge, way: Frame, half: float, z: float,
         layer: str) -> None:
    """The deck with its top at `z`, hazard stripes along its edges, and
    what it carries."""
    def edge(wx, wy, sx, sy):
        s, p = way.local(wx, wy)
        stripe = np.floor((s + 10.0) / 0.06) % 2 < 1
        rgb = np.where(stripe[:, None], WHITE, BLACK) * 1.3
        side = np.abs(p) > st.half_w - 0.01
        return np.where(side[:, None], rgb, np.array(UNDER, float)), \
            np.ones(len(sx), bool)

    add_block(m, way, -half, half, -st.half_w, st.half_w, z - THICK, z,
              UNDER, layer, side_shader=edge, top_shader=st.top(way, half))
    st.furnish(m, way, half, z, layer)


def half_length(st: Drawbridge, way: Frame, water: Frame) -> float:
    """Half the deck, so that the corner nearest to the canal's middle
    is `QUAY` from it."""
    along, across = (abs(water.local(*d)[1]) for d in (way.u, way.v))
    return (QUAY + st.half_w * across) / along


def model(st: Drawbridge, way: Frame, water: Frame, lifted: bool) -> Model:
    m, half, feet = Model(), half_length(st, way, water), {}
    for end in (-1, 1):
        for side in (-1, 1):
            at = way.world(end * (half - TOWER + 0.02),
                           side * (st.half_w + TOWER + 0.01), 0.0)[:2]
            front = any(fr.local(*at)[1] * fr.front_sign() > 0
                        for fr in (way, water))
            feet[end, side] = (Frame((end * way.u[0], end * way.u[1]), at),
                               "front" if front else "back")
            tower(m, *feet[end, side])
    st.equip(m, way, half, feet, lifted)
    deck(m, st, way, half, st.lift if lifted else 0.02,
         "front" if lifted else "back")
    return m


def square_views():
    """What `square_diff` compares: open and closed to the land way."""
    ns, ew = Frame((0.0, 1.0)), Frame((1.0, 0.0))
    return [View(f"{st.dat.relative_to(REPO)}/{st.name}",
                 partial(model, st, *frames, lifted), 0, 1,
                 key=f"{state}image[{axis}]")
            for st in (ROAD, TRACK)
            for lifted, state in enumerate(("open", "closed"))
            for axis, frames in (("ns", (ns, ew)), ("ew", (ew, ns)))]


def bake_pakset() -> None:
    for st in (ROAD, TRACK):
        bake(st.dat, st.name, partial(model, st), HexCamera(ambient=AMBIENT))


if __name__ == "__main__":
    bake_pakset()
