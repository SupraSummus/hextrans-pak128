"""Tunnel-portal parameters and the shared portal builder.

Counterpart of `rail_tracks/rail_params.py` and `roads/road_params.py`,
shared by the rail and road tunnels:
every tunnel is a `TunnelParams` instance
plus a short scene file that pipes it into `make_tunnel`.

Engine spec is `tunnel_desc_t` in
`hextrans/src/simutrans/descriptor/tunnel_desc.{h,cc}`:
a Front / Back image pair per hex edge, keyed by the LOW edge,
the one the portal opens through
(`frontimage[n][0]`: the mouth opens N, the hill rises S).
Legacy pak128 keys (`FrontImage[N]`) name the HIGH edge,
so a legacy `[N]` cell supervises the hex `s` portal
(`verify_tunnel` pairs them that way).

The engine draws the ramp, the back image, the vehicle, the front image,
and no way of its own: the way is part of the portal.
So the images cut the portal into the ramp:

- `back`: the way in its trench, the wing wall on the far side
  and the inside of the tunnel;
- `front`: the head wall, the wing wall on the near side
  and the deck, a strip of roof up to the high edge.
  It hides the vehicle once it is inside.

What the ramp hides is left out of both:
the model holds the ground, open over the portal (`_Builder.add_ground`).

At pak128's `way_height_clearance` 2 a tunnel starts on a double ramp only,
so the portal is built for that one (`HEX`).
It is built once, with the low edge at +y, then turned to the edge.
The same geometry in pak128's proportions (`SQUARE`)
is diffed against the legacy cells.

Distances are in world units, 1 unit = 1 entry-edge length = 1
square-tile side = 1 hex-edge length (`tools/threed/way.py::
HEX_TILE_RADIUS`).
"""
from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from infrastructure.rail_tracks import rail_params as rail
from infrastructure.roads import road_params as road
# The rail_060 bridge's stone and the bridges' turns, so a tunnel
# approach composes with a bridge end joining it.
from infrastructure.rail_bridges.rail_060_bridge.scene import STONE_GREY
from tools.threed import crop_ref
from tools.threed import diff as diff_mod
from tools.threed.bespoke import bake_atlas
from tools.threed.bridge import HEX_EDGE_TURNS
from tools.threed.hex_synth import hash_noise01
from tools.threed.render import (
    GROUND, SQUARE_VIEW, HexCamera, Model, SquareCamera, engine_z_per_step,
    hex_view, render,
)
from tools.threed.solids import Frame, add_block
from tools.threed.way import HEX_TILE_RADIUS
from tools.threed.way_topology import CrossSection, StraightPath


RGB = tuple[int, int, int]


@dataclass(frozen=True)
class Wall:
    """How a wall is laid: courses `course` high of stones `length`
    long, each darker by up to `spread` of its red, green and blue, over
    a joint that takes `joint` of the course."""
    course: float
    length: float
    spread: tuple[float, float, float]
    joint: float = 0.0


BRICK = Wall(0.03, 0.065, (0.22, 0.42, 0.5))
STONE = Wall(0.032, 0.045, (0.5, 0.5, 0.5))
CONCRETE = Wall(0.17, 1.0, (0.0, 0.0, 0.0), joint=0.07)

COPING_GREY: RGB = (186, 184, 172)
ROOF_GREY: RGB = (118, 115, 106)
TUBE_GREY: RGB = (205, 206, 210)
ROOF_COBBLE: RGB = (122, 134, 108)
RAILING_BLUE: RGB = (62, 104, 148)


# --- Per-tunnel parameter type ----------------------------------------------

@dataclass(frozen=True)
class TunnelParams:
    """Portal proportions and materials of one tunnel."""
    # Asset name: `<name>.png` / `<name>.dat` in the family dir
    # (`rail_tunnels/` or `road_tunnels/`), model dir `<name>/`.
    name: str
    way: CrossSection
    wall_color: RGB
    # Half-width of the head wall and of the opening, and the heights
    # of their tops above the way.  (`measure_tunnel.py` reads them off
    # the legacy cell.)
    face_half_w: float
    opening_half_w: float
    face_top_z: float
    opening_top_z: float
    # Where the head wall stands: 0 at the tile centre, 1 on the low edge.
    face_out: float = 0.0
    wall: Wall = CONCRETE
    # The slab on top of the walls (None: the wall's colour), its depth
    # on the head wall, and steps on it, `(half width, rise)`.
    coping: RGB | None = None
    coping_depth: float = 0.06
    crown: tuple[tuple[float, float], ...] = ()
    # Stones around the opening.
    ring: RGB | None = None
    roof: RGB = ROOF_GREY
    railing: bool = False
    # A bare round tube in the colour of `roof`,
    # instead of a square head wall under a deck.
    tube: bool = False


# --- Per-tunnel instances ---------------------------------------------------

# Sizes and wall colours are `python3 -m infrastructure.measure_tunnel
# <name>` output on the legacy cell (the method, and its precision of
# about 0.03, are in that module's docstring), and `face_out` is its
# face plane; the rest is read by eye.  Colours are model colours; the
# pale concretes all sit at the top of the range because pak128 paints
# them brighter than this lighting can render.  rail_060, road_070 and
# highway_110 are all set by eye (`TODO.md`).

# rail_060 — dark stone; the opening is rail_080's.
RAIL_060_TUNNEL = TunnelParams(
    name="rail_060_tunnel", way=rail.RailCrossSection(rail.RAIL_060),
    wall_color=STONE_GREY, wall=STONE, ring=COPING_GREY,
    face_half_w=0.312, opening_half_w=0.203,
    face_top_z=0.444, opening_top_z=0.387,
)

# rail_080 — stone arch.
RAIL_080_TUNNEL = TunnelParams(
    name="rail_080_tunnel",
    way=rail.RailCrossSection(rail.RAIL_080),
    wall_color=(218, 200, 166),
    face_half_w=0.312, opening_half_w=0.203,
    face_top_z=0.444, opening_top_z=0.387,
    wall=STONE, crown=((0.24, 0.03),),
)

# rail_080b — rail_080 in concrete.
RAIL_080B_TUNNEL = TunnelParams(
    name="rail_080b_tunnel",
    way=rail.RailCrossSection(rail.RAIL_080B),
    wall_color=(247, 251, 255),
    face_half_w=0.312, opening_half_w=0.203,
    face_top_z=0.444, opening_top_z=0.387,
    crown=((0.24, 0.03),),
)

# rail_100 — brick, stone-ringed arch: rail_080's opening in a wider wall.
RAIL_100_TUNNEL = TunnelParams(
    name="rail_100_tunnel",
    way=rail.RailCrossSection(rail.RAIL_100),
    wall_color=(255, 227, 192),
    face_half_w=0.391, opening_half_w=0.203,
    face_top_z=0.432, opening_top_z=0.387,
    wall=BRICK, coping=COPING_GREY, ring=COPING_GREY,
    crown=((0.27, 0.035),),
)

# rail_120 — stone arch with a grey ring.
RAIL_120_TUNNEL = TunnelParams(
    name="rail_120_tunnel",
    way=rail.RailCrossSection(rail.RAIL_120),
    wall_color=(246, 245, 230),
    face_half_w=0.391, opening_half_w=0.188,
    face_top_z=0.5, opening_top_z=0.436,
    face_out=0.53, wall=STONE, coping=COPING_GREY, ring=COPING_GREY,
    crown=((0.32, 0.03), (0.16, 0.03)),
)

# rail_120b — concrete arch, the wall wider than rail_080b's.
RAIL_120B_TUNNEL = TunnelParams(
    name="rail_120b_tunnel",
    way=rail.RailCrossSection(rail.RAIL_120B),
    wall_color=(249, 251, 255),
    face_half_w=0.414, opening_half_w=0.203,
    face_top_z=0.429, opening_top_z=0.387,
    crown=((0.27, 0.035),),
)

# rail_140 — rail_120 in brick.
RAIL_140_TUNNEL = TunnelParams(
    name="rail_140_tunnel",
    way=rail.RailCrossSection(rail.RAIL_140),
    wall_color=(255, 233, 207),
    face_half_w=0.391, opening_half_w=0.188,
    face_top_z=0.5, opening_top_z=0.436,
    face_out=0.53, wall=BRICK, coping=COPING_GREY, ring=COPING_GREY,
    crown=((0.32, 0.03), (0.16, 0.03)),
)

# rail_160 — concrete block spanning the tile, round-topped opening.
RAIL_160_TUNNEL = TunnelParams(
    name="rail_160_tunnel",
    way=rail.RailCrossSection(rail.RAIL_160),
    wall_color=(252, 252, 255),
    face_half_w=0.492, opening_half_w=0.219,
    face_top_z=0.51, opening_top_z=0.43,
    face_out=0.44, coping_depth=0.2,
)

# rail_180 — rail_160's block with a narrower, lower opening.
RAIL_180_TUNNEL = TunnelParams(
    name="rail_180_tunnel",
    way=rail.RailCrossSection(rail.RAIL_180),
    wall_color=(252, 252, 255),
    face_half_w=0.492, opening_half_w=0.172,
    face_top_z=0.447, opening_top_z=0.424,
    face_out=0.28, coping_depth=0.2,
)

# rail_200 — concrete box, a wider opening than any arch.
RAIL_200_TUNNEL = TunnelParams(
    name="rail_200_tunnel",
    way=rail.RailCrossSection(rail.RAIL_200),
    wall_color=(250, 251, 255),
    face_half_w=0.5, opening_half_w=0.312,
    face_top_z=0.556, opening_top_z=0.467,
    face_out=0.88, coping_depth=0.2,
)

# rail_240 — concrete box.
# rail_280, rail_320 and rail_400 share its geometry and its pale concrete.
RAIL_240_TUNNEL = TunnelParams(
    name="rail_240_tunnel",
    way=rail.RailCrossSection(rail.RAIL_240),
    wall_color=(255, 255, 255),
    face_half_w=0.5, opening_half_w=0.289,
    face_top_z=0.537, opening_top_z=0.42,
    face_out=0.83, coping_depth=0.25,
)

RAIL_280_TUNNEL = replace(
    RAIL_240_TUNNEL, name="rail_280_tunnel",
    way=rail.RailCrossSection(rail.RAIL_280))

RAIL_320_TUNNEL = replace(
    RAIL_240_TUNNEL, name="rail_320_tunnel",
    way=rail.RailCrossSection(rail.RAIL_320))

RAIL_400_TUNNEL = replace(
    RAIL_240_TUNNEL, name="rail_400_tunnel",
    way=rail.RailCrossSection(rail.RAIL_400))

# highway_130 — concrete tube across the whole tile edge.
HIGHWAY_130_TUNNEL = TunnelParams(
    name="highway_130_tunnel",
    way=road.RoadSurface(road.HIGHWAY_130),
    wall_color=(250, 251, 255),
    face_half_w=0.492, opening_half_w=0.438,
    face_top_z=0.604, opening_top_z=0.543,
    face_out=0.81, roof=TUBE_GREY, tube=True,
)

# road_040 — brick wall with an arch under a road deck.
ROAD_040_TUNNEL = TunnelParams(
    name="road_040_tunnel",
    way=road.RoadSurface(road.ROAD_040),
    wall_color=(255, 222, 190),
    face_half_w=0.5, opening_half_w=0.359,
    face_top_z=0.422, opening_top_z=0.384,
    face_out=0.97, wall=BRICK, coping=COPING_GREY, ring=COPING_GREY,
    roof=ROOF_COBBLE, railing=True,
)

# road_050 — concrete version of road_040's wall.
ROAD_050_TUNNEL = TunnelParams(
    name="road_050_tunnel",
    way=road.RoadSurface(road.ROAD_050),
    wall_color=(252, 252, 255),
    face_half_w=0.5, opening_half_w=0.359,
    face_top_z=0.422, opening_top_z=0.384,
    face_out=0.97, roof=ROOF_COBBLE, railing=True,
)

# road_090 — concrete tube, highway_130's portal narrower.
ROAD_090_TUNNEL = TunnelParams(
    name="road_090_tunnel",
    way=road.RoadSurface(road.ROAD_090),
    wall_color=(253, 252, 255),
    face_half_w=0.492, opening_half_w=0.414,
    face_top_z=0.585, opening_top_z=0.515,
    face_out=0.86, roof=TUBE_GREY, tube=True,
)

# road_070 — concrete arch under stone copings.
ROAD_070_TUNNEL = TunnelParams(
    name="road_070_tunnel",
    way=road.RoadSurface(road.ROAD_070),
    wall_color=(235, 236, 240),
    face_half_w=0.44, opening_half_w=0.34,
    face_top_z=0.47, opening_top_z=0.41,
    face_out=0.25, coping=(196, 188, 158), roof=(100, 106, 108),
    crown=((0.3, 0.03), (0.18, 0.03)),
)

# highway_110 — concrete arch framed by a stone band.
HIGHWAY_110_TUNNEL = TunnelParams(
    name="highway_110_tunnel",
    way=road.RoadSurface(road.HIGHWAY_110),
    wall_color=(235, 235, 238),
    face_half_w=0.5, opening_half_w=0.42,
    face_top_z=0.54, opening_top_z=0.47,
    face_out=0.45, coping=(196, 188, 158), roof=(100, 106, 108),
)


# --- Surfaces ---------------------------------------------------------------
# Shaders for `Model.add_quad`, in the portal's own frame.

# Walls are painted lighter than their colour: under the hex sun those
# of the se portal get ambient light only and would sink to black.
WALL_GAIN = 1.3


def _noise(a, b):
    def cell(v):
        return (np.floor(v).astype(np.int64) + 4096).astype(np.uint32)
    return hash_noise01(cell(a), cell(b))


def _wall(wall: Wall, color: RGB):
    base = np.array(color, float) * WALL_GAIN

    def shader(wx, wy, sx, sy, wz):
        # Every wall runs along x or y, so the sum runs along it.
        up, along = wz / wall.course, (wx + wy) / wall.length
        row = np.floor(up)
        dark = 1 - _noise(along + row % 2 * 0.5, row)
        tone = (0.94 + 0.12 * _noise(sx, sy)) \
            * np.where(up - row < wall.joint, 0.93, 1.0)
        return base * (1 - dark[:, None] * np.array(wall.spread)) \
            * tone[:, None], np.ones(len(wx), bool)
    shader.wants_z = True
    return shader


def _speckle(color: RGB, amount: float):
    base = np.array(color, float)

    def shader(wx, wy, sx, sy):
        tone = 1 + amount * (_noise(sx, sy) - 0.5)
        return base * tone[:, None], np.ones(len(wx), bool)
    return shader


# --- Geometry ---------------------------------------------------------------

@dataclass(frozen=True)
class Ramp:
    """The double ramp the portal is cut into: `edge` from the tile
    centre to its low edge at +y and its high edge at -y, `top` high."""
    edge: float
    top: float

    @property
    def rise(self) -> float:
        return self.top / (2 * self.edge)

    def z(self, y):
        return self.rise * (self.edge - y)

    def y(self, z):
        """Where the ramp is `z` high, or its high edge."""
        return max(-self.edge, self.edge - z / self.rise)


HEX = Ramp(HEX_TILE_RADIUS * math.sqrt(3.0) / 2.0, engine_z_per_step(2))
# pak128's ramp, its height read off the rear corner of a legacy cell.
SQUARE = Ramp(0.5, 0.39)

WALL_T = 0.06        # thickness of the wing walls
RING_W = 0.045       # width of the stones around the opening
COPING_H = 0.03
OVERHANG = 0.012     # of a coping
WING_STEP = 0.24     # length of a step of a wing wall
RAILING_H = 0.1
RAILING_STEP = 0.26  # from post to post
DARK_WITHIN = 0.4    # the daylight ends this far behind the opening
CURVE_PIECES = 24    # a multiple of 4, so a box has its corners
GROUND_REACH = 2.0   # the ground drawn past the tile, enough to hide all
LIFT = 2e-4          # keeps a surface clear of the one it lies on


def _curve(half_w: float, top: float, *, box: bool = False):
    """An arch from foot to foot, `(x, z)` with x rising: upright sides
    as far as half a circle on them leaves room for.  With `box`, a box
    of that size.  Every curve has the same number of points, so any
    two bound a strip."""
    spring = top / 2 if box else max(0.0, top - half_w)
    points = [(-half_w, 0.0)]
    for i in range(CURVE_PIECES + 1):
        c = math.cos(math.pi * i / CURVE_PIECES)
        s = math.sin(math.pi * i / CURVE_PIECES)
        r = 1 / max(abs(c), s) if box else 1.0
        points.append((-half_w * c * r, spring + (top - spring) * s * r))
    return points + [(half_w, 0.0)]


class _Builder:
    """One portal in its own frame, its low edge at +y.  `near_x` is
    positive where the +x side faces the camera, 0 where neither does."""

    def __init__(self, params: TunnelParams, ramp: Ramp,
                 near_x: float) -> None:
        p = params
        self.p, self.ramp, self.near_x = params, ramp, near_x
        self.model = Model()
        self.frame = Frame((1, 0))
        self.face_y = p.face_out * ramp.edge
        self.half_w = min(0.5, p.face_half_w + WALL_T)
        # The roof is level, a little below the top of the face.
        self.roof_z = min(p.face_top_z - 0.02, ramp.top)
        self.wall = _wall(p.wall, p.wall_color)
        self.slab = _speckle(p.coping or p.wall_color, 0.1)

    def outline(self, top: float):
        return _curve(self.half_w, top, box=not self.p.tube)

    def strip(self, line_a, line_b, shader, layer) -> None:
        """The surface between two lines of as many points; it faces
        the viewer who sees both run right, `line_b` nearer or lower."""
        for a0, a1, b0, b1 in zip(line_a, line_a[1:], line_b, line_b[1:]):
            self.model.add_quad([a0, a1, b1, b0], (0, 0, 0), layer,
                                shader=shader)

    def block(self, x0, x1, y0, y1, z0, z1, side_shader, layer) -> None:
        add_block(self.model, self.frame, x0, x1, y0, y1, z0, z1, (0, 0, 0),
                  layer, top_shader=self.slab, side_shader=side_shader)

    def coped(self, x0, x1, y0, y1, z0, z1, layer) -> None:
        """A piece of wall under a coping."""
        self.block(x0, x1, y0, y1, z0, z1, self.wall, layer)
        self.block(x0 - OVERHANG, x1 + OVERHANG, y0, y1 + OVERHANG,
                   z1, z1 + COPING_H, self.slab, layer)

    def add_ground(self) -> None:
        """The ramp and the hilltop behind it, open over the trench and
        as far up as the roof stands out of the ramp."""
        w, e, far = self.half_w, self.ramp.edge, GROUND_REACH
        hole = [(-far, e), (-w, e)] \
            + [(x, self.ramp.y(z)) for x, z in self.outline(self.roof_z)] \
            + [(w, e), (far, e)]

        def line(y, z):
            return [(x, y, z) for x, _ in hole]
        top = self.ramp.top
        self.strip(line(-e, top), [(x, y, self.ramp.z(y)) for x, y in hole],
                   None, GROUND)
        # The hilltop laps over the ramp: no pixel falls between them.
        self.strip(line(-far, top), line(-e + LIFT, top), None, GROUND)

    def add_way(self) -> None:
        """The way from the low edge into the dark, on a bed of gravel."""
        e, w = self.ramp.edge, self.half_w
        self.strip([(-w, -e, 0), (w, -e, 0)], [(-w, e, 0), (w, e, 0)],
                   _speckle((150, 146, 128), 0.5), "back")
        self.p.way.paint_straight(
            self.model, StraightPath((0, e), (0, -e), (1, 0), (1, 0)))

    def add_wings(self) -> None:
        """Walls along the trench, stepped down with the ramp."""
        f, w = self.face_y, self.half_w
        steps = round((self.ramp.edge - f) / WING_STEP)
        ys = np.linspace(f, self.ramp.edge, steps + 1).tolist()
        for side in (-1, 1):
            # A wall along the view hides nothing and stays behind.
            layer = "front" if side * self.near_x > 1e-6 else "back"
            x0, x1 = sorted((side * (w - WALL_T), side * w))
            for y0, y1 in zip(ys, ys[1:]):
                self.coped(x0, x1, y0, y1, 0, self.ramp.z(y0), layer)

    def add_bore(self) -> None:
        """The face, the stones round its opening, the inside behind it
        and the outside, down into the ramp."""
        p = self.p

        def at(y, curve):
            return [(x, y, z) for x, z in curve]
        f, back = self.face_y, -self.ramp.edge
        opening = _curve(p.opening_half_w, p.opening_top_z)
        ring = opening
        if p.ring:
            ring = _curve(p.opening_half_w + RING_W, p.opening_top_z + RING_W)
            self.strip(at(f, ring), at(f, opening), _speckle(p.ring, 0.12),
                       "front")
        self.strip(at(f, self.outline(p.face_top_z)), at(f, ring), self.wall,
                   "front")
        self.strip(at(f, opening), at(back, opening), self.wall, "back")
        outside = self.outline(self.roof_z)
        self.strip(at(back, outside), at(f, outside),
                   _speckle(p.roof, 0.1) if p.tube else self.wall, "front")

    def add_deck(self) -> None:
        """What covers the roof and goes on up the ramp to the hilltop."""
        w = self.half_w
        line = [(y, max(self.roof_z, self.ramp.z(y)) + LIFT) for y in
                (-self.ramp.edge, self.ramp.y(self.roof_z), self.face_y)]
        for (y0, z0), (y1, z1) in zip(line, line[1:]):
            self.strip([(-w, y0, z0), (w, y0, z0)],
                       [(-w, y1, z1), (w, y1, z1)],
                       _speckle(self.p.roof, 0.4), "front")
            if self.p.railing:
                for x in (-w, w):
                    self.add_railing(x, y0, z0, y1, z1)

    def add_railing(self, x, y0, z0, y1, z1) -> None:
        """Lattice panels between posts of the wall's stone."""
        def shader(wx, wy, sx, sy, wz):
            post = (self.face_y - wy) / RAILING_STEP % 1 < 0.25
            gap = (sx + sy) % 2 == 0
            rgb = np.where(gap[:, None], np.array((206.0, 220.0, 230.0)),
                           np.array(RAILING_BLUE, float)) * WALL_GAIN
            stone, keep = self.wall(wx, wy, sx, sy, wz)
            return np.where(post[:, None], stone, rgb), keep
        shader.wants_z = True
        low = [(x, y0, z0), (x, y1, z1)]
        high = [(x, y, z + RAILING_H) for x, y, z in low]
        # Its one face is the side the camera sees.
        a, b = (low, high) if self.near_x > 0 else (high, low)
        self.strip(a, b, shader, "front")

    def add_parapet(self) -> None:
        """The head wall above the deck and the steps of its crown."""
        # Just behind the face, which is drawn already.
        y1 = self.face_y - LIFT
        z = self.roof_z
        for half_w, rise in ((self.half_w, self.p.face_top_z - z),) \
                + self.p.crown:
            self.coped(-half_w, half_w, y1 - self.p.coping_depth, y1,
                       z, z + rise, "front")
            z += rise

    def darken(self) -> None:
        """Let the daylight end behind the opening."""
        def darkened(shader):
            def dark(wx, wy, *rest):
                rgb, keep = shader(wx, wy, *rest)
                behind = self.face_y - wy
                light = np.where(
                    behind > 1e-4,
                    np.clip(0.65 * (1 - behind / DARK_WITHIN), 0.05, 1), 1.0)
                return rgb * light[:, None], keep
            dark.wants_z = getattr(shader, "wants_z", False)
            return dark
        self.model.quads = [
            q[:7] + (darkened(q[7] or _speckle(q[4], 0)),) + q[8:]
            if q[5] == "back" else q for q in self.model.quads]

    def build(self) -> Model:
        self.add_ground()
        self.add_way()
        self.add_wings()
        self.add_bore()
        if not self.p.tube:
            self.add_deck()
            self.add_parapet()
        self.darken()
        return self.model


def build_portal(params: TunnelParams, ramp: Ramp, rot_deg: float,
                 view) -> Model:
    """The portal turned by `rot_deg`, for the camera of `view`."""
    turn = math.radians(rot_deg)
    x, y, _ = view.to_camera()
    near_x = math.cos(turn) * x + math.sin(turn) * y
    return _Builder(params, ramp, near_x).build().turned(turn, (0, 0), (0, 0))


# Square portal directions, by where the portal OPENS: rotation of the
# canonical frame, whose portal opens at +y (N onscreen) at 0°.
# Not the legacy pak128 key letters, which name the high edge (see the
# module docstring).
SQUARE_DIR_TO_ROT_DEG = {
    "N":    0.0,
    "S":  180.0,
    "E":  -90.0,
    "W":   90.0,
}
OPPOSITE_DIR = {"N": "S", "S": "N", "E": "W", "W": "E"}

# Hex atlas layout: one row per layer, one column per edge, in
# `hex_keys::edge_names` order so a visual diff matches column index
# against `tunnel_desc_t::slope_index`.
EDGE_ORDER = ("n", "s", "ne", "se", "sw", "nw")


class Portal:
    """One tunnel's portal, rendered through either camera."""

    def __init__(self, params: TunnelParams, out_dir: Path) -> None:
        self.params = params
        self.out_dir = out_dir
        # Scratch (refs, candidate renders) and legacy art live here.
        self.model_dir = out_dir / params.name

    def render_square(self, direction: str, layer: str) -> np.ndarray:
        """Render one portal sprite through the pak128 square dimetric
        camera, with the portal opening towards `direction`."""
        m = build_portal(self.params, SQUARE,
                         SQUARE_DIR_TO_ROT_DEG[direction], SQUARE_VIEW)
        return render(m, SquareCamera(), layer_filter=layer)

    def render_hex(self, low_edge: str, layer: str) -> np.ndarray:
        """Render one portal sprite through the hex camera, oriented so
        the low edge / portal opening points along `low_edge`."""
        camera = HexCamera()
        m = build_portal(self.params, HEX, HEX_EDGE_TURNS[low_edge],
                         hex_view(camera.geom))
        return render(m, camera, layer_filter=layer)

    def hex_entries(self):
        entries = []
        for layer_name, layer in (("FrontImage", "front"),
                                  ("BackImage", "back")):
            for edge in EDGE_ORDER:
                entries.append(
                    (f"{layer_name}[{edge}][0]",
                     lambda edge=edge, layer=layer:
                         self.render_hex(edge, layer)))
        return entries

    def menu_entries(self):
        """pak128's build menu icon and cursor, copied as they are."""
        src = self.model_dir / "src"
        dat = (src / f"{self.params.name}.dat").read_text(errors="replace")
        sheet = Image.open(src / f"{self.params.name}.png").convert("RGB")
        entries = []
        for key in ("icon", "cursor"):
            row, col = map(int, re.search(
                rf"^{key}=(?:> )?[\w\-]+\.(\d+)\.(\d+)", dat, re.M).groups())
            cell = crop_ref.mask_transparent(
                crop_ref.crop_tile(sheet, row, col, crop_ref.DEFAULT_TILE_SIZE),
                crop_ref.PAK128_TRANSPARENT)
            entries.append((key, lambda cell=cell: np.asarray(cell)))
        return entries


def make_tunnel(params: TunnelParams, *, out_dir: Path):
    """Wire one tunnel up for hex bake + square verification.

    Each tunnel's `scene.py` reduces to::

        from pathlib import Path
        from infrastructure.tunnel_params import RAIL_060_TUNNEL, make_tunnel

        PORTAL, bake_pakset = make_tunnel(
            RAIL_060_TUNNEL, out_dir=Path(__file__).resolve().parent.parent)

        if __name__ == "__main__":
            bake_pakset()

    `PORTAL` is consumed by `verify_tunnel`; `bake_pakset()` writes the
    hex atlas `<out_dir>/<name>_hex.png` (6 columns in `EDGE_ORDER`,
    row 0 = FrontImage, row 1 = BackImage, row 2 = icon and cursor)
    that the sibling .dat points at.
    """
    portal = Portal(params, out_dir)

    def bake_pakset() -> None:
        bake_atlas(
            out_png=out_dir / f"{params.name}_hex.png",
            entries=portal.hex_entries() + portal.menu_entries(),
            cols_per_row=len(EDGE_ORDER),
        )

    return portal, bake_pakset


# --- Square verification ----------------------------------------------------

def legacy_cells(dat_path: Path) -> dict[tuple[str, str], tuple[int, int]]:
    """`(layer, legacy key letter) -> (row, col)` of the summer cells a
    legacy tunnel .dat names (`FrontImage[N][0]=name.1.0`); `-` and
    absent keys are left out."""
    pattern = re.compile(
        r"^\s*(front|back)image\[([nsew])\]\[0\]\s*=\s*[\w\-]+\.(\d+)\.(\d+)\b",
        re.IGNORECASE)
    cells = {}
    for line in dat_path.read_text(errors="replace").splitlines():
        m = pattern.match(line)
        if m:
            cells[(m.group(1).lower(), m.group(2).upper())] = (
                int(m.group(3)), int(m.group(4)))
    return cells


def verify_tunnel(scene_mod) -> None:
    """Crop the legacy cells, render the candidates, run the hex bake,
    diff each pair.

    `scene_mod` exposes `PORTAL` and `bake_pakset()`.  The legacy art is
    `src/<name>.png` with its .dat, in the model dir; per-cell outputs
    land next to it: `refs/<layer>_<key>.png` (cropped pak128 cell),
    `out_<layer>_<key>.png` (square render) and `diff_debug_*.png`
    (side-by-side), `<key>` being the legacy letter.  A legacy `[N]`
    cell is paired with the candidate whose portal opens S (see the
    module docstring).
    """
    portal = scene_mod.PORTAL
    name = portal.params.name
    here = portal.model_dir
    cells = legacy_cells(here / "src" / f"{name}.dat")
    sheet = Image.open(here / "src" / f"{name}.png").convert("RGB")

    refs_dir = here / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    pairs = []
    for (layer, key), (row, col) in sorted(cells.items()):
        tile = crop_ref.crop_tile(sheet, row, col, crop_ref.DEFAULT_TILE_SIZE)
        tile = crop_ref.mask_transparent(tile, crop_ref.PAK128_TRANSPARENT)
        stem = f"{layer}_{key.lower()}"
        tile.save(refs_dir / f"{stem}.png")
        cand = portal.render_square(OPPOSITE_DIR[key], layer)
        Image.fromarray(cand, mode="RGBA").save(here / f"out_{stem}.png")
        pairs.append((stem, f"{layer.title()}Image[{key}][0] (cell {row}.{col})"))

    scene_mod.bake_pakset()

    print()
    for stem, label in pairs:
        ref = diff_mod.load_rgba(refs_dir / f"{stem}.png")
        cand = diff_mod.load_rgba(here / f"out_{stem}.png")
        diff_mod.make_debug(ref, cand, here / f"diff_debug_{stem}.png")
        print(f"=== {label} ===")
        json.dump(diff_mod.score(ref, cand), sys.stdout, indent=2)
        sys.stdout.write("\n")
