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
so a legacy `[N]` cell shows what the hex `s` portal does
(`SQUARE_TURNS`).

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

import math
import re
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np

from infrastructure.rail_tracks import rail_params as rail
from infrastructure.roads import road_params as road
from tools.threed import viaduct as vd
from tools.threed.bespoke import bake_atlas
from tools.threed.bridge import HEX_EDGE_TURNS
from tools.threed.building_kit import AMBIENT, rewrite_images
from tools.threed.hex_synth import hash_noise01
from tools.threed.livery import render_owned
from tools.threed.old_sheets import REPO
from tools.threed.render import (
    GROUND, LIT, SQUARE_VIEW, HexCamera, Model, SquareCamera,
    engine_z_per_step, face_shade, hex_view,
)
from tools.threed.snow import ON_WAYS, drift, snowed, whitened
from tools.threed.solids import Frame, add_block, add_face, steady
from tools.threed.square_diff import View
from tools.threed.stonework import (
    BRICK, CONCRETE, PLINTH, RUBBLE, TRIM, Stone)
from tools.threed.way import HEX_TILE_RADIUS
from tools.threed.viaduct import shade
from tools.threed.way_bake import WINTER
from tools.threed.way_topology import CrossSection, StraightPath


RGB = tuple[int, int, int]


ROOF_GREY: RGB = (118, 115, 106)
TUBE_GREY: RGB = (205, 206, 210)
ROOF_COBBLE: RGB = (138, 146, 128)
ROOF_SLATE: RGB = (108, 111, 110)
SANDSTONE: RGB = (206, 198, 170)
PLATE, INK = (250, 250, 250), (150, 150, 156)
DARK_RUBBLE = replace(RUBBLE, colour=(168, 154, 128))
# pak128 has two concretes: the pale one of rail_180 and of rail_240 on, and
# this one of the other portals.
GREY_CONCRETE = replace(CONCRETE, colour=(202, 202, 205))

STRIPES = ((214, 30, 62), (244, 246, 244))


# --- Per-tunnel parameter type ----------------------------------------------

@dataclass(frozen=True)
class TunnelParams:
    """Portal proportions and materials of one tunnel."""
    # Asset name: `<name>.png` / `<name>.dat` in the family dir
    # (`rail_tunnels/` or `road_tunnels/`), model dir `<name>/`.
    name: str
    way: CrossSection
    # What the walls are built of.
    stone: Stone
    # Half-width of the head wall and of the opening, and the heights
    # of their tops above the way.  (`measure_tunnel.py` reads them off
    # the legacy cell.)
    face_half_w: float
    opening_half_w: float
    face_top_z: float
    opening_top_z: float
    # Where the head wall stands: 0 at the tile centre, 1 on the low edge.
    face_out: float = 0.0
    # The slab on top of the walls (None: the wall's own stone), its depth
    # on the head wall, and steps on it, `(half width, rise)`.
    coping: RGB | None = None
    coping_depth: float = 0.06
    crown: tuple[tuple[float, float], ...] = ()
    # Dressed stones around the opening.
    ring: bool = False
    # How far the wall with the opening stands back in a frame of
    # pilasters under a lintel.
    porch: float = 0.0
    # Wing walls that slope down from the head wall's top, not in steps.
    rake: bool = False
    wing_step: float = 0.24     # length of a step of one
    roof: RGB = ROOF_GREY
    # What stands along the sides of the roof.
    parapet: vd.Parapet | None = None
    # Whether a panel is sunk in each spandrel and two in each side.
    panels: bool = False
    # A name plate over the opening.
    plate: bool = False
    # A bare tube, half an oval, in the colour of `roof` instead of a square
    # head wall under a deck, and how far its mouth leans back for its height.
    tube: bool = False
    lean: float = 0.0


# --- Per-tunnel instances ---------------------------------------------------

# Sizes are `python3 -m infrastructure.measure_tunnel
# <name>` output on the legacy cell (the method, and its precision of
# about 0.03, are in that module's docstring), and `face_out` is its
# face plane; the rest is read by eye.  rail_060, road_070 and
# highway_110 are all set by eye (`TODO.md`), and so are the two tubes,
# whose mouths lean back.

# rail_060 — dark stone; the opening is rail_080's.
RAIL_060_TUNNEL = TunnelParams(
    name="rail_060_tunnel", way=rail.RailCrossSection(rail.RAIL_060),
    stone=DARK_RUBBLE, ring=True, rake=True,
    face_half_w=0.312, opening_half_w=0.15,
    face_top_z=0.41, opening_top_z=0.3,
)

# rail_080 — stone arch.
RAIL_080_TUNNEL = TunnelParams(
    name="rail_080_tunnel",
    way=rail.RailCrossSection(rail.RAIL_080),
    stone=DARK_RUBBLE,
    face_half_w=0.312, opening_half_w=0.203,
    face_top_z=0.4, opening_top_z=0.387,
    crown=((0.24, 0.05),),
)

# rail_080b — rail_080 in concrete.
RAIL_080B_TUNNEL = TunnelParams(
    name="rail_080b_tunnel",
    way=rail.RailCrossSection(rail.RAIL_080B),
    stone=GREY_CONCRETE,
    face_half_w=0.312, opening_half_w=0.203,
    face_top_z=0.4, opening_top_z=0.387,
    crown=((0.24, 0.05),),
)

# rail_100 — brick, stone-ringed arch: rail_080's opening in a wider wall.
RAIL_100_TUNNEL = TunnelParams(
    name="rail_100_tunnel",
    way=rail.RailCrossSection(rail.RAIL_100),
    stone=BRICK,
    face_half_w=0.391, opening_half_w=0.203,
    face_top_z=0.4, opening_top_z=0.387,
    coping=TRIM, ring=True,
    crown=((0.27, 0.07),),
)

# rail_120 — stone arch with a grey ring.
RAIL_120_TUNNEL = TunnelParams(
    name="rail_120_tunnel",
    way=rail.RailCrossSection(rail.RAIL_120),
    stone=RUBBLE,
    face_half_w=0.391, opening_half_w=0.188,
    face_top_z=0.4, opening_top_z=0.436,
    face_out=0.53, coping=TRIM, ring=True,
    crown=((0.3, 0.06), (0.16, 0.06)),
)

# rail_120b — concrete arch, the wall wider than rail_080b's.
RAIL_120B_TUNNEL = TunnelParams(
    name="rail_120b_tunnel",
    way=rail.RailCrossSection(rail.RAIL_120B),
    stone=GREY_CONCRETE,
    face_half_w=0.414, opening_half_w=0.203,
    face_top_z=0.4, opening_top_z=0.387,
    crown=((0.27, 0.07),),
)

# rail_140 — rail_120 in brick.
RAIL_140_TUNNEL = TunnelParams(
    name="rail_140_tunnel",
    way=rail.RailCrossSection(rail.RAIL_140),
    stone=BRICK,
    face_half_w=0.391, opening_half_w=0.188,
    face_top_z=0.4, opening_top_z=0.436,
    face_out=0.53, coping=TRIM, ring=True,
    crown=((0.3, 0.06), (0.16, 0.06)),
)

# rail_160 — concrete block spanning the tile, round-topped opening.
RAIL_160_TUNNEL = TunnelParams(
    name="rail_160_tunnel",
    way=rail.RailCrossSection(rail.RAIL_160),
    stone=GREY_CONCRETE,
    face_half_w=0.492, opening_half_w=0.219,
    face_top_z=0.48, opening_top_z=0.37,
    face_out=0.44, coping_depth=0.2, porch=0.08,
)

# rail_180 — rail_160's block with a narrower, lower opening.
RAIL_180_TUNNEL = TunnelParams(
    name="rail_180_tunnel",
    way=rail.RailCrossSection(rail.RAIL_180),
    stone=CONCRETE,
    face_half_w=0.492, opening_half_w=0.172,
    face_top_z=0.477, opening_top_z=0.38,
    face_out=0.4, coping_depth=0.2, porch=0.12, wing_step=0.4,
)

# rail_200 — concrete box, a wider opening than any arch.
RAIL_200_TUNNEL = TunnelParams(
    name="rail_200_tunnel",
    way=rail.RailCrossSection(rail.RAIL_200),
    stone=GREY_CONCRETE,
    face_half_w=0.5, opening_half_w=0.27,
    face_top_z=0.53, opening_top_z=0.37,
    face_out=0.88, coping_depth=0.25, porch=0.07,
)

# rail_240 — concrete box.
# rail_280, rail_320 and rail_400 share its geometry and its pale concrete.
RAIL_240_TUNNEL = TunnelParams(
    name="rail_240_tunnel",
    way=rail.RailCrossSection(rail.RAIL_240),
    stone=CONCRETE,
    face_half_w=0.5, opening_half_w=0.24,
    face_top_z=0.48, opening_top_z=0.39,
    face_out=0.95, coping_depth=0.25, porch=0.13,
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
    way=road.RoadSurface(replace(road.HIGHWAY_130, barrier=None)),
    stone=CONCRETE,
    face_half_w=0.476, opening_half_w=0.45,
    face_top_z=0.5, opening_top_z=0.47,
    face_out=1.0, roof=TUBE_GREY, tube=True, lean=0.6,
)

# road_040 — brick wall with an arch under a road deck.
ROAD_040_TUNNEL = TunnelParams(
    name="road_040_tunnel",
    way=road.RoadSurface(road.ROAD_040),
    stone=BRICK,
    face_half_w=0.5, opening_half_w=0.359,
    face_top_z=0.422, opening_top_z=0.384,
    face_out=0.97, coping=TRIM, ring=True,
    roof=ROOF_COBBLE, parapet=vd.Parapet(BRICK), plate=True,
)

# road_050 — concrete version of road_040's wall.
ROAD_050_TUNNEL = TunnelParams(
    name="road_050_tunnel",
    way=road.RoadSurface(road.ROAD_050),
    stone=GREY_CONCRETE,
    face_half_w=0.5, opening_half_w=0.359,
    face_top_z=0.422, opening_top_z=0.384,
    face_out=0.97, roof=ROOF_COBBLE, plate=True,
    parapet=vd.Parapet(GREY_CONCRETE, share=0.16, coping=(236, 236, 234)),
    coping=(196, 197, 199), panels=True,
)

# road_090 — concrete tube, highway_130's portal narrower.
ROAD_090_TUNNEL = TunnelParams(
    name="road_090_tunnel",
    way=road.RoadSurface(road.ROAD_090),
    stone=CONCRETE,
    face_half_w=0.38, opening_half_w=0.35,
    face_top_z=0.465, opening_top_z=0.435,
    face_out=1.0, roof=TUBE_GREY, tube=True, lean=0.6,
)

# road_070 — concrete arch under stone copings.
ROAD_070_TUNNEL = TunnelParams(
    name="road_070_tunnel",
    way=road.RoadSurface(road.ROAD_070),
    stone=GREY_CONCRETE,
    face_half_w=0.44, opening_half_w=0.34,
    face_top_z=0.4, opening_top_z=0.41,
    face_out=0.13, coping=SANDSTONE, roof=ROOF_SLATE, plate=True,
    wing_step=0.1,
    crown=((0.36, 0.05), (0.26, 0.05)),
)

# highway_110 — concrete arch framed by a stone band.
HIGHWAY_110_TUNNEL = TunnelParams(
    name="highway_110_tunnel",
    way=road.RoadSurface(road.HIGHWAY_110),
    stone=GREY_CONCRETE,
    face_half_w=0.5, opening_half_w=0.42,
    face_top_z=0.47, opening_top_z=0.4,
    face_out=0.33, coping=SANDSTONE, roof=ROOF_SLATE, rake=True, plate=True,
)


# --- Surfaces ---------------------------------------------------------------
# Shaders for `Model.add_quad`, in the portal's own frame.

# Walls are painted a little lighter than their colour, and stand in the
# light of the buildings (`build_portal`).
WALL_GAIN = 1.05


def _noise(a, b):
    def cell(v):
        return (np.floor(v).astype(np.int64) + 4096).astype(np.uint32)
    return hash_noise01(cell(a), cell(b))


def _speckle(color: RGB, amount: float):
    base = np.array(color, float)

    def shader(wx, wy, sx, sy, *_):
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
PORCH = (0.05, 0.03)  # width of a porch's pilasters, height of its lintel
DARK_WITHIN = 0.8    # the daylight ends this far behind the opening
CURVE_PIECES = 24    # a multiple of 4, so a box has its corners
GROUND_REACH = 2.0   # the ground drawn past the tile, enough to hide all
LIFT = 2e-4          # keeps a surface clear of the one it lies on


def _curve(half_w: float, top: float, *, box: bool = False,
           oval: bool = False):
    """An arch from foot to foot, `(x, z)` with x rising: upright sides
    as far as half a circle on them leaves room for.  With `box`, a box
    of that size, and with `oval` half an oval.  Every curve has the same
    number of points, so any two bound a strip."""
    spring = 0.0 if oval else top / 2 if box else max(0.0, top - half_w)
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
        # pak128 lights a portal as its buildings, a tube as its ways.
        self.ambient = HexCamera.ambient if p.tube else AMBIENT
        self.level_shade = face_shade((0.0, 0.0, 1.0), self.ambient)
        self.frame = Frame((1, 0))
        self.face_y = p.face_out * ramp.edge
        self.half_w = p.face_half_w if p.tube \
            else min(0.5, p.face_half_w + WALL_T)
        # The roof of all but a tube is level, a little below the top of
        # the face.
        self.roof_z = p.face_top_z if p.tube \
            else min(p.face_top_z - 0.02, ramp.top)
        self.wall = vd.scaled(p.stone.coat(self.frame), WALL_GAIN)
        self.slab = _speckle(p.coping or shade(p.stone.colour, 1.13), 0.08)

    def outline(self, top: float):
        return _curve(self.half_w, top, box=not self.p.tube, oval=self.p.tube)

    def hung(self, shader, top: float, gain: float = WALL_GAIN):
        """The `shader` of a wall that ends `top` high, over which the snow
        hangs in winter; `gain` is that of the shader."""
        def bare(*at):
            return shader(*at)

        def winter(wx, wy, sx, sy, wz):
            rgb, keep = shader(wx, wy, sx, sy, wz)
            lies = wz > top - 0.05 * (1 + drift(wx, wy))
            rgb = rgb.copy()
            rgb[lies] = whitened(rgb[lies], light=self.level_shade / gain)
            return rgb, keep
        bare.wants_z = winter.wants_z = True
        bare.winter = winter
        return bare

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
        if not self.p.coping:
            self.block(x0, x1, y0, y1, z0, z1 + COPING_H,
                       self.hung(self.wall, z1 + COPING_H), layer)
            return
        self.block(x0, x1, y0, y1, z0, z1, self.wall, layer)
        self.block(x0 - OVERHANG, x1 + OVERHANG, y0, y1 + OVERHANG,
                   z1, z1 + COPING_H, vd.scaled(self.slab, WALL_GAIN),
                   layer)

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
        first = len(self.model.quads)
        self.p.way.paint_straight(
            self.model, StraightPath((0, e), (0, -e), (1, 0), (1, 0)))
        vd.relight(self.model, first, HexCamera.ambient, self.ambient)

    def add_wings(self) -> None:
        """Walls along the trench, stepped down with the ramp."""
        f, w = self.face_y, self.half_w
        if self.p.rake:
            self.add_rakes()
            return
        steps = round((self.ramp.edge - f) / self.p.wing_step)
        ys = np.linspace(f, self.ramp.edge, steps + 1).tolist()
        for side in (-1, 1):
            # A wall along the view hides nothing and stays behind.
            layer = "front" if side * self.near_x > 1e-6 else "back"
            x0, x1 = sorted((side * (w - WALL_T), side * w))
            for y0, y1 in zip(ys, ys[1:]):
                # From behind, a higher wall would show beside a tube.
                over = COPING_H if self.p.tube else 0.0
                self.coped(x0, x1, y0, y1, 0, self.ramp.z(y0) - over, layer)

    def add_rakes(self) -> None:
        """Walls along the trench that slope from the head wall's top to
        the ground."""
        y0, y1, w = self.face_y, self.ramp.edge, self.half_w
        z0, z1 = self.p.face_top_z, COPING_H
        for side in (-1, 1):
            layer = "front" if side * self.near_x > 1e-6 else "back"
            xs = sorted((side * (w - WALL_T), side * w))
            for x, out in zip(xs, (-1, 1)):
                self.face([(x, y0, 0), (x, y1, 0), (x, y1, z1), (x, y0, z0)],
                          (out, 0, 0), self.wall, layer)
            self.face([(xs[0], y0, z0), (xs[1], y0, z0), (xs[1], y1, z1),
                       (xs[0], y1, z1)], (0, 0, 1), self.slab, layer)
            self.face([(xs[0], y1, 0), (xs[1], y1, 0), (xs[1], y1, z1),
                       (xs[0], y1, z1)], (0, 1, 0), self.wall, layer)

    def face(self, points, out, shader, layer) -> None:
        """A flat face that looks towards `out`."""
        add_face(self.model, points, (0, 0, 0), layer, shader=shader,
                 outward=np.mean(points, axis=0) - out)

    def add_bore(self) -> None:
        """The face, the stones round its opening, the inside behind it
        and the outside, down into the ramp."""
        p = self.p

        def at(y, curve):
            return [(x, y, z) for x, z in curve]

        def mouth(curve):
            return [(x, f - p.lean * z, z) for x, z in curve]
        f, back = self.face_y, -self.ramp.edge
        inner = f - p.porch
        opening = _curve(p.opening_half_w, p.opening_top_z, oval=p.tube)
        ring = opening
        if p.ring:
            ring = _curve(p.opening_half_w + RING_W, p.opening_top_z + RING_W)
            self.strip(at(inner, ring), at(inner, opening),
                       _speckle(TRIM, 0.12), "front")
        steps = [(self.half_w, p.face_top_z)]
        for half_w, rise in p.crown:
            steps.append((half_w, steps[-1][1] + rise))
        if p.tube:
            self.strip(mouth(self.outline(p.face_top_z)), mouth(opening),
                       _speckle(p.roof, 0.06), "front")
        elif p.porch:
            rim = _curve(p.face_half_w - PORCH[0], p.face_top_z - PORCH[1],
                         box=True)
            self.strip(at(f, self.outline(p.face_top_z)), at(f, rim),
                       self.hung(self.wall, p.face_top_z), "front")
            # A side of the porch on the camera's side hides the way.
            for k, (a, b) in enumerate(zip(rim, rim[1:])):
                near = (a[0] + b[0]) * self.near_x > 1e-6
                self.strip(at(f, (a, b)), at(inner, (a, b)), self.wall,
                           "front" if near else "back")
            self.fill(inner, [(rim[-1][0], p.face_top_z - PORCH[1])], ring)
        else:
            self.fill(f, steps, ring, self.sunk(self.wall, self._spandrels)
                      if p.panels else None)
        # Beyond the daylight there is nothing to see.
        dark = max(back, inner - DARK_WITHIN)
        # Inside, the arch is as low as the roof is over its far end.
        low = min(p.opening_top_z, self.roof_z - 0.02, self.ramp.top - 0.02)
        end = _curve(p.opening_half_w, low, oval=p.tube)
        self.strip(mouth(opening) if p.tube else at(inner, opening),
                   at(dark, end),
                   vd.scaled(self.wall, 0.55), "back")
        self.strip(at(dark, end), at(dark, [(x, 0.0) for x, _ in end]),
                   _speckle((0, 0, 0), 0), "back")
        if p.tube:
            tube = self.outline(self.roof_z)
            self.strip(at(back, tube), mouth(tube),
                       self.hung(_speckle(p.roof, 0.06), 0.7 * self.roof_z,
                                 gain=1.0), "front")
            return
        w, z = self.half_w, self.roof_z
        for x in (-w, w):
            self.face([(x, back, 0), (x, f, 0), (x, f, z), (x, back, z)],
                      (x, 0, 0), self.outside(), "front")

    def fill(self, y, steps, ring, wall=None) -> None:
        """The wall at `y` round the curve `ring`, as high within each
        `half_w` as the last of `steps`, `(half_w, z)`, that reaches it."""
        xs, zs = zip(*ring)
        cuts = sorted({*xs, *(side * w for w, _ in steps for side in (-1, 1))})
        for x0, x1 in zip(cuts, cuts[1:]):
            top = [z for w, z in steps if abs(x0 + x1) / 2 < w][-1]
            inside = xs[0] < (x0 + x1) / 2 < xs[-1]
            b0, b1 = (float(np.interp(x, xs[1:-1], zs[1:-1])) if inside
                      else 0.0 for x in (x0, x1))
            self.model.add_quad(
                [(x0, y, top), (x1, y, top), (x1, y, b1), (x0, y, b0)],
                (0, 0, 0), "front", shader=self.hung(wall or self.wall, top))

    @staticmethod
    def sunk(wall, edges):
        """`wall` with panels let into it.  `edges(x, y, z)` gives, for
        each panel, how far a point lies in from each of its edges, those
        that catch the light last."""
        def shader(wx, wy, sx, sy, wz):
            rgb, keep = wall(wx, wy, sx, sy, wz)
            for dark, light in edges(wx, wy, wz):
                dark, light = (np.minimum.reduce(e) for e in (dark, light))
                rim = np.minimum(dark, light)
                rgb = np.where(((rim > 0) & (rim < 0.018))[:, None],
                               rgb * np.where(dark < light, 0.4, 1.2)[:, None],
                               rgb)
            return rgb, keep
        shader.wants_z = True
        return shader

    def _spandrels(self, x, y, z):
        """One over either haunch of the arch, along its curve."""
        p = self.p
        spring = max(0.0, p.opening_top_z - p.opening_half_w)
        arch = np.hypot(x, z - spring) - p.opening_half_w - 0.05
        out = self.half_w - 0.06 - np.abs(x)
        top = p.face_top_z - 0.07 - z
        yield (top, np.where(x < 0, out, arch), np.abs(x) - 0.17), \
            (np.where(x < 0, arch, out), z - 0.2)

    def _flanks(self, x, y, z):
        """Two in a side, one behind the other."""
        foot, top = z - self.ramp.z(y) - 0.05, self.roof_z - 0.07 - z
        back = self.face_y - y
        for near, far in ((0.06, 0.28), (0.38, 0.6)):
            yield (top, back - near), (foot, far - back)

    def outside(self):
        """The wall of the sides, masonry on a plinth along the ground
        under what stands on the roof."""
        if not self.p.parapet:
            return self.hung(self.wall, self.roof_z)
        if self.p.panels:
            return self.sunk(self.wall, self._flanks)
        if not self.p.stone.h:
            return self.wall
        foot = vd.scaled(PLINTH.coat(self.frame), WALL_GAIN)
        trim = np.array(TRIM, float) * WALL_GAIN

        def shader(wx, wy, sx, sy, wz):
            over = wz - self.ramp.z(wy)
            rgb, keep = self.wall(wx, wy, sx, sy, wz)
            low, _ = foot(wx, wy, sx, sy, wz)
            rgb = np.where((over < 0.07)[:, None], trim, rgb)
            return np.where((over < 0.045)[:, None], low, rgb), keep
        shader.wants_z = True
        return shader

    def add_plate(self) -> None:
        """The name of the tunnel, too small to read."""
        p = self.p
        top = p.face_top_z + sum(rise for _, rise in p.crown)
        z = top - 0.09
        y = self.face_y + 0.012

        def shader(wx, wy, sx, sy, wz):
            ink = (np.floor(wx / 0.016) % 3 > 0) & (np.abs(wz - z - 0.03)
                                                   < 0.016)
            return np.where(ink[:, None], np.array(INK, float),
                            np.array(PLATE, float)) * WALL_GAIN, \
                np.ones(len(wx), bool)
        shader.wants_z = True
        self.block(-0.12, 0.12, y - 0.012, y, z, z + 0.06, shader, "front")

    def add_posts(self) -> None:
        """A striped post on either side of a tube's mouth."""
        y, r = self.ramp.edge - 0.03, 0.018
        for x in (-self.half_w - 0.02, self.half_w + 0.02):
            for k in range(4):
                add_block(self.model, self.frame, x - r, x + r, y - r, y + r,
                          0.032 * k, 0.032 * (k + 1),
                          shade(STRIPES[k % 2], 1.3), "front")

    def add_deck(self) -> None:
        """What covers the roof and goes on up the ramp to the hilltop;
        the snow on it is smooth, whatever lies below."""
        w = self.half_w
        roof = _speckle(self.p.roof, 1.0 if self.p.parapet else 0.4)
        roof.winter = _speckle(ON_WAYS / self.level_shade, 0.09)
        line = [(y, max(self.roof_z, self.ramp.z(y)) + LIFT) for y in
                (-self.ramp.edge, self.ramp.y(self.roof_z), self.face_y)]
        for (y0, z0), (y1, z1) in zip(line, line[1:]):
            self.strip([(-w, y0, z0), (w, y0, z0)],
                       [(-w, y1, z1), (w, y1, z1)], roof, "front")
        if self.p.parapet:
            self.add_railings(line)

    def add_railings(self, line) -> None:
        """The parapet along the sides of the roof, which is as high as
        the `line` of `(y, z)`."""
        ys, zs = zip(*line)
        m = Model()
        self.p.parapet.build(m, _Sides(ys[0], ys[-1]), self.half_w)
        self.model.verts, first = self.model.verts + [
            (x, y, z + float(np.interp(y, ys, zs))) for x, y, z in m.verts], \
            len(self.model.verts)
        for q in m.quads:
            shader = q[7]
            if getattr(shader, "wants_z", False):
                shader = _lowered(shader, ys, zs)
            self.model.quads.append(
                (*(first + v for v in q[:4]), q[4], "front", q[6],
                 shader if q[8] == LIT else
                 shader and vd.scaled(shader, WALL_GAIN), *q[8:]))

    def add_parapet(self) -> None:
        """The head wall above the deck and the steps of its crown."""
        # Just behind the face, which is drawn already.
        y1 = self.face_y - LIFT
        z = self.roof_z
        steps = ((self.half_w, self.p.face_top_z - z), *self.p.crown)
        for (half_w, rise), (above, _) in zip(steps, (*steps[1:], (0, 0))):
            for x0, x1 in ((-half_w, -above), (above, half_w)) if above \
                    else ((-half_w, half_w),):
                self.coped(x0, x1, y1 - self.p.coping_depth, y1, self.roof_z,
                           z + rise, "front")
            z += rise

    def snowed(self) -> Model:
        """The portal under snow, none of which falls inside."""
        out = snowed(self.model, self.level_shade)
        inside = self.face_y - self.p.porch

        def sheltered(dry, snowy):
            def shader(wx, wy, sx, sy, wz):
                (a, keep), (b, _) = (
                    s(wx, wy, sx, sy, *[wz] * getattr(s, "wants_z", False))
                    for s in (dry, snowy))
                return np.where((wy < inside)[:, None], a, b), keep
            shader.wants_z = True
            return shader
        out.quads = [
            w[:7] + (sheltered(*(s[7] or _speckle(s[4], 0)
                                 for s in (q, w))),) + w[8:]
            if q[5] == "back" else w
            for q, w in zip(self.model.quads, out.quads)]
        return out

    def darken(self) -> None:
        """Let the daylight end behind the opening."""
        def darkened(shader):
            def dark(wx, wy, *rest):
                rgb, keep = shader(wx, wy, *rest)
                behind = self.face_y - self.p.porch - wy
                light = np.where(
                    behind > 1e-4,
                    np.clip(1 - 0.6 * behind / DARK_WITHIN, 0.05, 1), 1.0)
                return rgb * light[:, None], keep
            dark.wants_z = getattr(shader, "wants_z", False)
            return dark

        self.model.quads = [
            q[:7] + (darkened(q[7] or _speckle(q[4], 0)),) + q[8:]
            if q[5] == "back" else q for q in self.model.quads]

    def build(self, winter: bool) -> Model:
        self.add_ground()
        self.add_way()
        self.add_wings()
        self.add_bore()
        if not self.p.tube:
            self.add_deck()
            self.add_parapet()
        else:
            self.add_posts()
        if self.p.plate:
            self.add_plate()
        if winter:
            self.model = self.snowed()
        self.darken()
        return self.model


class _Sides:
    """The two sides of a roof from `y0` to `y1`, for a `viaduct.Part`."""

    def __init__(self, y0, y1):
        self.y0, self.y1 = y0, y1

    def sides(self, w):
        return [vd.Side(np.array([(w, self.y0), (w, self.y1)])),
                vd.Side(np.array([(-w, self.y1), (-w, self.y0)]))]


def _lowered(shader, ys, zs):
    """`shader` for a wall on the line through `ys` and `zs`."""
    def at(wx, wy, sx, sy, wz):
        return shader(wx, wy, sx, sy, wz - np.interp(wy, ys, zs))
    at.wants_z = True
    return at


def build_portal(params: TunnelParams, ramp: Ramp, rot_deg: float,
                 view, winter: bool = False) -> Model:
    """The portal turned by `rot_deg`, for the camera of `view`, under
    snow in `winter`."""
    turn = math.radians(rot_deg)
    x, y, _ = view.to_camera()
    near_x = math.cos(turn) * x + math.sin(turn) * y
    builder = _Builder(params, ramp, near_x)
    model = builder.build(winter).turned(turn, (0, 0), (0, 0))
    vd.relight(model, 0, builder.ambient, HexCamera.ambient)
    return steady(model)


# The turn that gives what pak128 drew under a key, which names the high
# edge, not the one the portal opens through at 0 degrees.
SQUARE_TURNS = {"n": 180.0, "s": 0.0, "e": 90.0, "w": -90.0}

# Hex atlas layout: one row per layer, one column per edge, in
# `hex_keys::edge_names` order so a visual diff matches column index
# against `tunnel_desc_t::slope_index`.
EDGE_ORDER = ("n", "s", "ne", "se", "sw", "nw")


class Portal:
    """One tunnel's portal, rendered through either camera."""

    def __init__(self, params: TunnelParams, out_dir: Path) -> None:
        self.params = params
        self.out_dir = out_dir

    def square_views(self) -> list[View]:
        """What `square_diff` compares: the portals pak128 drew."""
        name = self.params.name
        root = self.out_dir.relative_to(REPO)
        return [View(f"{root}/{name}.dat/{name}", build,
                     0, 1, key=f"image[{key}]", ambient=SquareCamera.ambient,
                     winter=partial(build, winter=True))
                for key, turn in SQUARE_TURNS.items()
                for build in [partial(build_portal, self.params, SQUARE, turn,
                                      SQUARE_VIEW)]]

    def render_hex(self, low_edge: str, layer: str, winter: bool
                   ) -> np.ndarray:
        """Render one portal sprite through the hex camera, oriented so
        the low edge / portal opening points along `low_edge`, under snow
        in `winter`."""
        camera = HexCamera()
        m = build_portal(self.params, HEX, HEX_EDGE_TURNS[low_edge],
                         hex_view(camera.geom), winter)
        return render_owned(m, camera, layer)

    def hex_entries(self, winter: bool = False):
        entries = []
        for layer_name, layer in (("FrontImage", "front"),
                                  ("BackImage", "back")):
            for edge in EDGE_ORDER:
                entries.append(
                    (f"{layer_name}[{edge}][{int(winter)}]",
                     lambda edge=edge, layer=layer:
                         self.render_hex(edge, layer, winter)))
        return entries


def make_tunnel(params: TunnelParams, *, out_dir: Path):
    """Wire one tunnel up for the hex bake and `square_diff`.

    Each tunnel's `scene.py` reduces to::

        from pathlib import Path
        from infrastructure.tunnel_params import RAIL_060_TUNNEL, make_tunnel

        bake_pakset, square_views = make_tunnel(
            RAIL_060_TUNNEL, out_dir=Path(__file__).resolve().parent.parent)

        if __name__ == "__main__":
            bake_pakset()

    `bake_pakset()` writes the hex atlas `<out_dir>/<name>_hex.png`
    (6 columns in `EDGE_ORDER`, row 0 = FrontImage, row 1 = BackImage),
    `<name>_hex_winter.png` under snow, and their keys in the sibling .dat.
    """
    portal = Portal(params, out_dir)

    def bake_pakset() -> None:
        lines, n = [], len(EDGE_ORDER)
        for suffix, entries in (("", portal.hex_entries()),
                                (WINTER, portal.hex_entries(winter=True))):
            stem = f"{params.name}_hex{suffix}"
            bake_atlas(out_png=out_dir / f"{stem}.png",
                       entries=entries, cols_per_row=n)
            lines += [f"{key}={stem}.{i // n}.{i % n}"
                      for i, (key, _) in enumerate(entries)]
        dat = out_dir / f"{params.name}.dat"
        name = re.search(r"^name=(\S+)", dat.read_text(), re.M | re.I)[1]
        rewrite_images(dat, {name: lines})

    return bake_pakset, portal.square_views
