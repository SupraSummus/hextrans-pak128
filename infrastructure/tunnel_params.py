"""Tunnel-portal parameters and the shared portal builder.

Counterpart of `rail_tracks/rail_params.py` and `roads/road_params.py`,
shared by the rail and road tunnels:
every tunnel is a `TunnelParams` instance,
and the two scenes give their lists of them to `bake`.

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
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np

from infrastructure.rail_tracks import rail_params as rail
from infrastructure.roads import road_params as road
from tools.threed import jobs
from tools.threed.bespoke import bake_atlas
from tools.threed.building_kit import AMBIENT, rewrite_images
from tools.threed.deck import Side
from tools.threed.hex_synth import hash_noise01
from tools.threed.old_sheets import REPO
from tools.threed.parapets import Parapet
from tools.threed.piers import sunk
from tools.threed.render import (
    GROUND, LIT, SQUARE_VIEW, HexCamera, Material, Model,
    dot, engine_z_per_step, face_shade, hex_view, quad_normal, render,
)
from tools.threed.shaders import everywhere
from tools.threed.snow import ON_WAYS, drift, snowed, whitened
from tools.threed.solids import Frame, add_block, add_face, add_post
from tools.threed.special_colours import shade
from tools.threed.square_diff import View
from tools.threed.stonework import (
    BRICK, CONCRETE, DARK_CONCRETE, DARK_RUBBLE, GREY_CONCRETE, PALE_CONCRETE,
    PLINTH, RUBBLE, TRIM, Stone)
from tools.threed.viaduct import relight, scaled
from tools.threed.way import HEX_TILE_RADIUS
from tools.threed.way_bake import WINTER
from tools.threed.way_topology import CrossSection, StraightPath, slope_face


RGB = tuple[int, int, int]


ROOF_GREY: RGB = (118, 115, 106)
TUBE_GREY: RGB = (205, 206, 210)
ROOF_COBBLE: RGB = (138, 146, 128)
ROOF_SLATE: RGB = (108, 111, 110)
SANDSTONE: RGB = (206, 198, 170)
PLATE, INK = (250, 250, 250), (130, 130, 136)
# The copings of pale concrete.
PALE = (246, 246, 244)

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
    # of their tops above the way.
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
    # pilasters under a lintel.  One that leans has its coping all round.
    porch: float = 0.0
    # The width of the pilasters and the height of the lintel.
    frame: tuple[float, float] = (0.05, 0.03)
    # How high the wing walls are at the head wall, no lower than the hill,
    # and the length of a step of one, or if they slope down instead.
    wing_top: float = 0.0
    wing_step: float = 0.24
    rake: bool = False
    roof: RGB = ROOF_GREY
    # What stands along the sides of the roof.
    parapet: Parapet | None = None
    # Whether a panel is sunk in each spandrel and two in each side.
    panels: bool = False
    # A name plate over the opening, and a fan over either haunch of it.
    plate: bool = False
    fans: bool = False
    # What the opening is lined with, if not with the wall's own stone.
    lining: Stone | None = None
    # How far the head wall leans back for its height; it stands at
    # `face_out` with its foot.
    lean: float = 0.0
    # A bare tube, half an oval, in the colour of `roof` instead of a square
    # head wall under a deck.
    tube: bool = False

    @property
    def lamps(self) -> bool:
        """A road tunnel is lit inside, a rail tunnel is not."""
        return isinstance(self.way, road.RoadSurface)

    @property
    def ambient(self) -> float:
        """pak128 lights a portal as its buildings, a tube as its ways."""
        return HexCamera.ambient if self.tube else AMBIENT


# --- Per-tunnel instances ---------------------------------------------------

# The sizes were read by laying the portals over pak128's
# (`tools/threed/square_diff.py`), good to about 0.02.  pak128 painted some
# portals in several materials, and those share their sizes here.

# rail_060 — dark stone and a narrow opening.
RAIL_060_TUNNEL = TunnelParams(
    name="rail_060_tunnel", way=rail.RailCrossSection(rail.RAIL_060),
    stone=DARK_RUBBLE, ring=True, rake=True, wing_top=0.25,
    face_half_w=0.28, opening_half_w=0.15,
    face_top_z=0.41, opening_top_z=0.33,
)

# rail_080 — stone arch.
RAIL_080_TUNNEL = TunnelParams(
    name="rail_080_tunnel",
    way=rail.RailCrossSection(rail.RAIL_080),
    stone=DARK_RUBBLE,
    face_half_w=0.28, opening_half_w=0.2,
    face_top_z=0.4, opening_top_z=0.42,
    crown=((0.24, 0.05),), wing_top=0.27,
)

# rail_080b — rail_080 in concrete.
RAIL_080B_TUNNEL = TunnelParams(
    name="rail_080b_tunnel",
    way=rail.RailCrossSection(rail.RAIL_080B),
    stone=GREY_CONCRETE,
    face_half_w=0.28, opening_half_w=0.2,
    face_top_z=0.4, opening_top_z=0.42,
    crown=((0.24, 0.05),), wing_top=0.27,
)

# rail_100 — brick, stone-ringed arch: rail_080's opening in a wider wall.
RAIL_100_TUNNEL = TunnelParams(
    name="rail_100_tunnel",
    way=rail.RailCrossSection(rail.RAIL_100),
    stone=BRICK,
    face_half_w=0.44, opening_half_w=0.2,
    face_top_z=0.4, opening_top_z=0.43,
    coping=TRIM, ring=True,
    crown=((0.27, 0.07),), wing_top=0.27,
)

# rail_120 — stone arch with a grey ring.
RAIL_120_TUNNEL = TunnelParams(
    name="rail_120_tunnel",
    way=rail.RailCrossSection(rail.RAIL_120),
    stone=RUBBLE,
    face_half_w=0.44, opening_half_w=0.26,
    face_top_z=0.4, opening_top_z=0.42,
    face_out=0.5, coping=TRIM, ring=True,
    crown=((0.3, 0.06), (0.16, 0.06)),
)

# rail_120b — concrete arch, the wall wider than rail_080b's.
RAIL_120B_TUNNEL = TunnelParams(
    name="rail_120b_tunnel",
    way=rail.RailCrossSection(rail.RAIL_120B),
    stone=GREY_CONCRETE,
    face_half_w=0.44, opening_half_w=0.2,
    face_top_z=0.4, opening_top_z=0.43,
    crown=((0.27, 0.07),), wing_top=0.27,
)

# rail_140 — rail_120 in brick.
RAIL_140_TUNNEL = TunnelParams(
    name="rail_140_tunnel",
    way=rail.RailCrossSection(rail.RAIL_140),
    stone=BRICK,
    face_half_w=0.44, opening_half_w=0.26,
    face_top_z=0.4, opening_top_z=0.42,
    face_out=0.5, coping=TRIM, ring=True,
    crown=((0.3, 0.06), (0.16, 0.06)),
)

# rail_160 — concrete block spanning the tile, round-topped opening.
RAIL_160_TUNNEL = TunnelParams(
    name="rail_160_tunnel",
    way=rail.RailCrossSection(rail.RAIL_160),
    stone=GREY_CONCRETE,
    face_half_w=0.44, opening_half_w=0.25,
    face_top_z=0.48, opening_top_z=0.4,
    face_out=0.5, coping_depth=0.25, porch=0.08,
)

# rail_180 — rail_160's block, wider and deeper.
RAIL_180_TUNNEL = TunnelParams(
    name="rail_180_tunnel",
    way=rail.RailCrossSection(rail.RAIL_180),
    stone=PALE_CONCRETE, coping=PALE,
    face_half_w=0.49, opening_half_w=0.25,
    face_top_z=0.48, opening_top_z=0.42,
    face_out=0.5, coping_depth=0.3, porch=0.12, wing_step=0.4,
)

# rail_200 — concrete box, a wider opening than any arch.
RAIL_200_TUNNEL = TunnelParams(
    name="rail_200_tunnel",
    way=rail.RailCrossSection(rail.RAIL_200),
    stone=GREY_CONCRETE,
    face_half_w=0.44, opening_half_w=0.3,
    face_top_z=0.48, opening_top_z=0.4,
    face_out=1.0, coping_depth=0.25, porch=0.07,
)

# rail_240 — concrete box.
# rail_280, rail_320 and rail_400 share its geometry and its pale concrete,
# and are aired.
RAIL_240_TUNNEL = TunnelParams(
    name="rail_240_tunnel",
    way=rail.RailCrossSection(rail.RAIL_240),
    stone=PALE_CONCRETE, coping=PALE,
    face_half_w=0.5, opening_half_w=0.33,
    face_top_z=0.48, opening_top_z=0.39,
    face_out=1.0, coping_depth=0.3, porch=0.13,
)

RAIL_280_TUNNEL = replace(
    RAIL_240_TUNNEL, name="rail_280_tunnel", fans=True,
    way=rail.RailCrossSection(rail.RAIL_280))

RAIL_320_TUNNEL = replace(
    RAIL_280_TUNNEL, name="rail_320_tunnel",
    way=rail.RailCrossSection(rail.RAIL_320))

RAIL_400_TUNNEL = replace(
    RAIL_280_TUNNEL, name="rail_400_tunnel",
    way=rail.RailCrossSection(rail.RAIL_400))

# highway_130 — concrete tube across the whole tile edge.
HIGHWAY_130_TUNNEL = TunnelParams(
    name="highway_130_tunnel",
    way=road.RoadSurface(replace(road.HIGHWAY_130, barrier=None)),
    stone=CONCRETE,
    face_half_w=0.5, opening_half_w=0.465,
    face_top_z=0.47, opening_top_z=0.44,
    face_out=1.0, roof=TUBE_GREY, tube=True, lean=0.75,
)

# road_040 — brick wall with an arch under a road deck.
ROAD_040_TUNNEL = TunnelParams(
    name="road_040_tunnel",
    way=road.RoadSurface(road.ROAD_040),
    stone=BRICK,
    face_half_w=0.5, opening_half_w=0.37,
    face_top_z=0.49, opening_top_z=0.34,
    face_out=1.0, coping=TRIM, ring=True,
    roof=ROOF_COBBLE, parapet=Parapet(BRICK), plate=True,
)

# road_050 — concrete version of road_040's wall.
ROAD_050_TUNNEL = TunnelParams(
    name="road_050_tunnel",
    way=road.RoadSurface(road.ROAD_050),
    stone=GREY_CONCRETE,
    face_half_w=0.5, opening_half_w=0.37,
    face_top_z=0.49, opening_top_z=0.34,
    face_out=1.0, roof=ROOF_COBBLE, plate=True,
    parapet=Parapet(CONCRETE, share=0.16, coping=(236, 236, 234)),
    coping=(196, 197, 199), panels=True,
)

# road_090 — concrete tube, highway_130's portal narrower.
ROAD_090_TUNNEL = TunnelParams(
    name="road_090_tunnel",
    way=road.RoadSurface(replace(road.ROAD_090.no_passing(),
                                 edge_line=0.32)),
    stone=CONCRETE,
    face_half_w=0.41, opening_half_w=0.375,
    face_top_z=0.45, opening_top_z=0.42,
    face_out=1.0, roof=TUBE_GREY, tube=True, lean=0.75,
)

# road_070 — concrete arch under stone copings.
ROAD_070_TUNNEL = TunnelParams(
    name="road_070_tunnel",
    way=road.RoadSurface(road.ROAD_070.no_passing()),
    stone=GREY_CONCRETE, lining=BRICK,
    face_half_w=0.44, opening_half_w=0.34,
    face_top_z=0.4, opening_top_z=0.34,
    coping=SANDSTONE, roof=ROOF_SLATE, plate=True,
    wing_top=0.28, wing_step=0.13,
    crown=((0.36, 0.05), (0.26, 0.05)),
)

# highway_110 — concrete arch framed by a stone band.
HIGHWAY_110_TUNNEL = TunnelParams(
    name="highway_110_tunnel",
    way=road.RoadSurface(road.HIGHWAY_110),
    stone=DARK_CONCRETE,
    face_half_w=0.5, opening_half_w=0.38,
    face_top_z=0.5, opening_top_z=0.38,
    face_out=1.0, lean=0.75, porch=0.06, frame=(0.07, 0.03),
    coping=SANDSTONE, coping_depth=0.08, roof=ROOF_SLATE, plate=True,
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
        return everywhere(base * tone[:, None])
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
DARK_WITHIN = 0.8    # the daylight ends this far behind the opening
DUSK_WITHIN = 0.4    # and most of it on the walls so far
CURVE_PIECES = 48    # a multiple of 4, so a box has its corners
GROUND_REACH = 2.0   # the ground drawn past the tile, enough to hide all
FAN_R = 0.08
LAMPS = 0.35         # the light in a road tunnel, a share of the sun's
LIFT = 2e-4          # keeps a surface clear of the one it lies on


def _curve(half_w: float, top: float, *, box: bool = False,
           oval: bool = False):
    """An arch from foot to foot, `(x, z)` with x rising: upright sides
    as far as half a circle on them leaves room for.  With `box`, a box
    of that size, and with `oval` half an oval.  Every curve has the same
    number of points, so any two bound a strip."""
    spring = 0.0 if oval else top / 2 if box else max(0.0, top - half_w)
    points = []
    for i in range(CURVE_PIECES + 1):
        c = math.cos(math.pi * i / CURVE_PIECES)
        s = math.sin(math.pi * i / CURVE_PIECES)
        r = 1 / max(abs(c), s) if box else 1.0
        points.append((-half_w * c * r, spring + (top - spring) * s * r))
    # Half an oval comes down to its feet by itself.
    return points if oval else [(-half_w, 0.0), *points, (half_w, 0.0)]


class _Builder:
    """One portal in its own frame, its low edge at +y, and the direction
    `to_camera` in it."""

    def __init__(self, params: TunnelParams, ramp: Ramp,
                 to_camera: tuple[float, float, float]) -> None:
        p = params
        self.p, self.ramp, self.to_camera = params, ramp, to_camera
        # Positive where the +x side faces the camera, 0 where neither does.
        self.near_x = to_camera[0]
        self.model = Model()
        self.level_shade = face_shade((0.0, 0.0, 1.0), p.ambient)
        self.frame = Frame((1, 0))
        self.face_y = p.face_out * ramp.edge
        self.half_w = p.face_half_w if p.tube \
            else min(0.5, p.face_half_w + WALL_T)
        # The roof of all but a tube is level, a little below the top of
        # the face.
        self.roof_z = p.face_top_z if p.tube \
            else min(p.face_top_z - 0.02, ramp.top)
        # The underside of the lintel, and from where up the wall in a porch
        # that leans stands upright, to meet the lintel.
        self.lintel = p.face_top_z - p.frame[1]
        self.upright = self.lintel - p.porch / p.lean if p.porch and p.lean \
            else math.inf
        self.wall = scaled(p.stone.coat(self.frame), WALL_GAIN)
        # The rain leaves more on what lies flat.
        self.slab = _speckle(p.coping or shade(p.stone.colour, 0.93), 0.08)
        if p.stone.coursed and not p.coping:
            # The stones of the wall itself.
            self.slab = _speckle(p.stone.colour, 0.6)

    def front(self, z: float) -> float:
        """Where the face of the head wall is at the height `z`."""
        return self.face_y - self.p.lean * z

    def recess(self, z: float) -> float:
        """Where the wall with the opening is at the height `z`."""
        return self.front(min(z, self.upright)) - self.p.porch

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
        bare.winter = winter
        return bare

    def strip(self, line_a, line_b, shader, layer, material=None) -> None:
        """The surface between two lines of as many points; it faces
        the viewer who sees both run right, `line_b` nearer or lower."""
        for a0, a1, b0, b1 in zip(line_a, line_a[1:], line_b, line_b[1:]):
            self.model.add_quad([a0, a1, b1, b0], (0, 0, 0), layer,
                                shader=shader, material=material)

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
        # On a frame that leans the coping goes on down the front.
        over = 0.0 if self.p.lean else OVERHANG
        self.block(x0 - over, x1 + over, y0, y1 + over,
                   z1, z1 + COPING_H, scaled(self.slab, WALL_GAIN),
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
        relight(self.model, first, HexCamera.ambient, self.p.ambient)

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
            for k, (y0, y1) in enumerate(zip(ys, ys[1:])):
                z = max(self.ramp.z(y0), self.p.wing_top * (1 - k / steps))
                # From behind, a higher wall would show beside a tube.
                over = COPING_H if self.p.tube else 0.0
                self.coped(x0, x1, y0, y1, 0, z - over, layer)

    def add_rakes(self) -> None:
        """Walls along the trench that slope down to the ground."""
        z0, z1 = self.p.wing_top, COPING_H
        y0, y1, w = self.front(z0), self.ramp.edge, self.half_w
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

        def face(curve):
            return [(x, self.front(z), z) for x, z in curve]

        def set_back(curve):
            return [(x, self.recess(z), z) for x, z in curve]
        back = -self.ramp.edge
        opening = _curve(p.opening_half_w, p.opening_top_z, oval=p.tube)
        ring = opening
        if p.ring:
            ring = _curve(p.opening_half_w + RING_W, p.opening_top_z + RING_W)
            self.strip(set_back(ring), set_back(opening),
                       _speckle(TRIM, 0.12), "front")
        steps = [(self.half_w, p.face_top_z)]
        for half_w, rise in p.crown:
            steps.append((half_w, steps[-1][1] + rise))
        if p.tube:
            self.strip(face(self.outline(p.face_top_z)), face(opening),
                       _speckle(p.roof, 0.06), "front")
        elif p.porch:
            rim = _curve(p.face_half_w - p.frame[0], self.lintel, box=True)
            # The coping runs down a frame that leans.
            self.strip(face(self.outline(p.face_top_z)), face(rim),
                       scaled(self.slab, WALL_GAIN) if p.lean
                       else self.hung(self.wall, p.face_top_z), "front")
            # A side of the porch on the camera's side hides the way.
            for k, (a, b) in enumerate(zip(rim, rim[1:])):
                near = (a[0] + b[0]) * self.near_x > 1e-6
                self.strip(face((a, b)), set_back((a, b)), self.wall,
                           "front" if near else "back")
            self.fill([(rim[-1][0], self.lintel)], ring)
        else:
            self.fill(steps, ring, sunk(self.wall, self._spandrels)
                      if p.panels else None)
        # Beyond the daylight there is nothing to see.
        dark = max(back, self.face_y - p.porch - DARK_WITHIN)
        # Inside, the arch is as low as the roof is over its far end.
        low = min(p.opening_top_z, self.roof_z - 0.02, self.ramp.top - 0.02)
        end = _curve(p.opening_half_w, low, oval=p.tube)
        lamps = Material(glow=LAMPS) if p.lamps else None
        wall = scaled(p.lining.coat(self.frame), WALL_GAIN) if p.lining \
            else self.wall
        self.strip(set_back(opening), at(dark, end),
                   self.reveal(wall if p.lamps else self.dusky(wall)),
                   "back", lamps)
        self.strip(at(dark, end), at(dark, [(x, 0.0) for x, _ in end]),
                   scaled(wall, 0.45) if p.lamps
                   else _speckle((0, 0, 0), 0), "back", lamps)
        if p.tube:
            # It ends where only the hill is as high.
            self.strip(at(back, self.outline(
                min(self.roof_z, self.ramp.top))),
                       face(self.outline(self.roof_z)),
                       self.hung(_speckle(p.roof, 0.06), 0.7 * self.roof_z,
                                 gain=1.0), "front")
        else:
            w, z = self.half_w, self.roof_z
            for x in (-w, w):
                self.face([(x, back, 0), (x, self.front(0), 0),
                           (x, self.front(z), z), (x, back, z)],
                          (x, 0, 0), self.outside(), "front")

    def fill(self, steps, ring, wall=None) -> None:
        """The wall with the opening, round the curve `ring`, as high within
        each `half_w` as the last of `steps`, `(half_w, z)`, that reaches it."""
        xs, zs = zip(*ring)
        cuts = sorted({*xs, *(side * w for w, _ in steps for side in (-1, 1))})
        for x0, x1 in zip(cuts, cuts[1:]):
            top = [z for w, z in steps if abs(x0 + x1) / 2 < w][-1]
            inside = xs[0] < (x0 + x1) / 2 < xs[-1]
            b0, b1 = (float(np.interp(x, xs[1:-1], zs[1:-1])) if inside
                      else 0.0 for x in (x0, x1))
            bend = min(top, self.upright)
            for a0, a1, c0, c1 in ((bend, bend, b0, b1),
                                   (top, top, bend, bend)):
                if a0 > c0 or a1 > c1:
                    self.model.add_quad(
                        [(x, self.recess(z), z) for x, z in
                         ((x0, a0), (x1, a1), (x1, c1), (x0, c0))],
                        (0, 0, 0), "front",
                        shader=self.hung(wall or self.wall, top))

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
            return sunk(self.wall, self._flanks)
        if not self.p.stone.coursed:
            return self.wall
        foot = scaled(PLINTH.coat(self.frame), WALL_GAIN)
        trim = np.array(TRIM, float) * WALL_GAIN

        def shader(wx, wy, sx, sy, wz):
            over = wz - self.ramp.z(wy)
            rgb, keep = self.wall(wx, wy, sx, sy, wz)
            low, _ = foot(wx, wy, sx, sy, wz)
            rgb = np.where((over < 0.07)[:, None], trim, rgb)
            return np.where((over < 0.045)[:, None], low, rgb), keep
        return shader

    def add_plate(self) -> None:
        """The name of the tunnel, too small to read, flat on the wall:
        a wall on the edge of the tile has no room before it."""
        p = self.p
        z = p.face_top_z + sum(rise for _, rise in p.crown) - 0.09

        def shader(wx, wy, sx, sy, wz):
            ink = (np.floor(wx / 0.015) % 4 > 1) & (np.abs(wz - z - 0.036)
                                                   < 0.02)
            return everywhere(np.where(ink[:, None], INK, PLATE) * WALL_GAIN)
        self.model.add_quad(
            [(x, self.recess(h) + LIFT, h) for x, h in (
                (-0.12, z + 0.072), (0.12, z + 0.072), (0.12, z), (-0.12, z))],
            (0, 0, 0), "front", shader=shader)

    def add_fans(self) -> None:
        """Round, black but for the hub, in a pale casing."""
        z = self.lintel - FAN_R
        for x in (-self.p.opening_half_w, self.p.opening_half_w):
            def shader(wx, wy, sx, sy, wz, x=x):
                r = np.hypot(wx - x, wz - z) / FAN_R
                rgb = np.where(((r < 0.25) | (r > 0.75))[:, None],
                               shade(self.p.stone.colour, 0.7), (25, 25, 28))
                return rgb * WALL_GAIN, r < 1
            y = self.recess(z) + 0.012
            self.model.add_quad(
                [(x + a * FAN_R, y, z + b * FAN_R) for a, b in
                 ((-1, 1), (1, 1), (1, -1), (-1, -1))],
                (0, 0, 0), "front", shader=shader)

    def add_posts(self) -> None:
        """A striped post on either side of a tube's mouth."""
        y, r = self.ramp.edge - 0.03, 0.011
        for x in (-self.half_w - 0.015, self.half_w + 0.015):
            for k in range(4):
                add_post(self.model, self.frame, x, y, r, 0.032 * k,
                         0.032 * (k + 1), STRIPES[k % 2], "front",
                         material=LIT)

    def add_deck(self) -> None:
        """What covers the roof and goes on up the ramp to the hilltop;
        the snow on it is smooth, whatever lies below."""
        w = self.half_w
        roof = _speckle(self.p.roof, 0.7 if self.p.parapet else 0.4)
        roof.winter = _speckle(ON_WAYS / self.level_shade, 0.09)
        end = self.front(self.p.face_top_z) - self.p.coping_depth \
            if self.p.porch else self.front(self.roof_z)
        line = [(y, max(self.roof_z, self.ramp.z(y)) + LIFT) for y in (
            -self.ramp.edge, self.ramp.y(self.roof_z), end)]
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
        m = m.moved(lambda p: (*p[:2], p[2] + float(np.interp(p[1], ys, zs))),
                    lambda p: (*p[:2], p[2] - np.interp(p[1], ys, zs)))
        m.quads = [q if q[8] == LIT else
                   (*q[:7], scaled(q[7], WALL_GAIN), *q[8:])
                   for q in m.quads]
        self.model.add(m, "front")

    def add_parapet(self) -> None:
        """The head wall above the deck and the steps of its crown."""
        # Just behind the face, which is drawn already.
        y1 = self.front(self.p.face_top_z) - LIFT
        z = self.roof_z
        low = self.lintel if self.p.porch else z
        steps = ((self.half_w, self.p.face_top_z - z), *self.p.crown)
        for (half_w, rise), (above, _) in zip(steps, (*steps[1:], (0, 0))):
            for x0, x1 in ((-half_w, -above), (above, half_w)) if above \
                    else ((-half_w, half_w),):
                self.coped(x0, x1, y1 - self.p.coping_depth, y1, low,
                           z + rise, "front")
            z += rise
        if self.p.porch:
            # What the lintel lies on.
            w, y0 = self.half_w, y1 - self.p.porch
            self.block(-w, w, y1 - self.p.coping_depth, y0, self.roof_z, low,
                       self.wall, "front")
            for a, b in ((-w, self.p.frame[0] - w), (w - self.p.frame[0], w)):
                self.block(a, b, y0, y1, self.roof_z, low, self.wall, "front")

    def snowed(self) -> Model:
        """The portal under snow, none of which falls inside."""
        out = snowed(self.model, self.level_shade)
        inside = self.face_y - self.p.porch

        def sheltered(dry, snowy):
            def shader(wx, wy, sx, sy, wz):
                (a, keep), (b, _) = (
                    s(wx, wy, sx, sy, wz) for s in (dry, snowy))
                return np.where((wy < inside)[:, None], a, b), keep
            return shader
        out.quads = [
            w[:7] + (sheltered(*(s[7] or _speckle(s[4], 0)
                                 for s in (q, w))),) + w[8:]
            if q[5] == "back" else w
            for q, w in zip(self.model.quads, out.quads)]
        return out

    def reveal(self, wall):
        """The `wall` of an opening, whose dressed stones are as deep as
        wide."""
        if not self.p.ring:
            return wall
        trim = _speckle(TRIM, 0.12)

        def shader(wx, wy, *rest):
            (stone, _), (rgb, keep) = (s(wx, wy, *rest) for s in (trim, wall))
            near = self.face_y - self.p.porch - wy < RING_W
            return np.where(near[:, None], stone, rgb), keep
        return shader

    def dusky(self, wall):
        """The `wall` of an opening: it loses the daylight sooner than the
        way does."""
        def shader(wx, wy, *rest):
            rgb, keep = wall(wx, wy, *rest)
            behind = self.face_y - self.p.porch - wy
            return rgb * np.clip(
                0.75 * (1 - behind / DUSK_WITHIN), 0.3, 1)[:, None], keep
        return shader

    def darken(self) -> None:
        """Let the daylight end behind the opening."""
        least = 0.8 if self.p.lamps else 0.05

        def darkened(shader):
            def dark(wx, wy, *rest):
                rgb, keep = shader(wx, wy, *rest)
                behind = self.face_y - self.p.porch - wy
                light = np.where(
                    behind > 1e-4,
                    np.clip(1 - 0.6 * behind / DARK_WITHIN, least, 1), 1.0)
                return rgb * light[:, None], keep
            return dark

        self.model.quads = [
            q[:7] + (darkened(q[7] or _speckle(q[4], 0)),) + q[8:]
            if q[5] == "back" else q for q in self.model.quads]

    def drop_hidden(self) -> None:
        """Drop what faces away: the far side would cover the inside, which
        is in the other image."""
        self.model.quads = [q for q in self.model.quads if dot(
            quad_normal([self.model.verts[i] for i in q[:4]]),
            self.to_camera) > 0]

    def of_stone(self, add) -> None:
        """What `add` adds, in the light of the portal's stone."""
        first = len(self.model.quads)
        add()
        self.p.stone.light(self.model, first)

    def build(self, winter: bool) -> Model:
        self.add_ground()
        self.add_way()
        self.of_stone(self.add_wings)
        self.of_stone(self.add_bore)
        self.drop_hidden()
        if not self.p.tube:
            self.add_deck()
            self.of_stone(self.add_parapet)
        else:
            self.add_posts()
        if self.p.plate:
            self.add_plate()
        if self.p.fans:
            self.add_fans()
        if winter:
            self.model = self.snowed()
        self.darken()
        return self.model


class _Sides:
    """The two sides of a roof from `y0` to `y1`, for a `viaduct.Part`."""

    def __init__(self, y0, y1):
        self.y0, self.y1 = y0, y1

    def sides(self, w):
        return [Side(np.array([(w, self.y0), (w, self.y1)])),
                Side(np.array([(-w, self.y1), (-w, self.y0)]))]


def build_portal(params: TunnelParams, ramp: Ramp, rot_deg: float,
                 view, winter: bool = False) -> Model:
    """The portal turned by `rot_deg`, for the camera of `view`, under
    snow in `winter`."""
    turn = math.radians(rot_deg)
    x, y, z = view.to_camera()
    c, s = math.cos(turn), math.sin(turn)
    builder = _Builder(params, ramp, (c * x + s * y, c * y - s * x, z))
    return builder.build(winter).turned(turn, (0, 0), (0, 0))


# The turn that gives what pak128 drew under a key, which names the high
# edge, not the one the portal opens through at 0 degrees.
SQUARE_TURNS = {"n": 180.0, "s": 0.0, "e": 90.0, "w": -90.0}

# The turn that brings that portal to the edge a hex key names, in the order
# of the cells, which is that of `hex_keys::edge_names`.
HEX_TURNS = {"n": 0.0, "s": 180.0, "ne": -60.0, "se": -120.0, "sw": 120.0,
             "nw": 60.0}


def square_views(tunnels, root: Path) -> list[View]:
    """What `square_diff` compares: the portals pak128 drew."""
    return [View(f"{root.relative_to(REPO)}/{p.name}.dat/{p.name}", build,
                 0, 1, key=f"image[{key}]", ambient=p.ambient,
                 winter=partial(build, winter=True))
            for p in tunnels for key, turn in SQUARE_TURNS.items()
            for build in [partial(build_portal, p, SQUARE, turn, SQUARE_VIEW)]]


def _cell(params: TunnelParams, edge: str, layer: str, winter: bool
          ) -> np.ndarray:
    camera = HexCamera(ambient=params.ambient,
                       slope=slope_face(edge.upper(), 2))
    return render(build_portal(
        params, HEX, HEX_TURNS[edge], hex_view(camera.geom), winter),
        camera, layer)


def _bake(dat: Path, params: TunnelParams) -> None:
    lines = []
    for season, suffix in enumerate(("", WINTER)):
        cells = {f"{layer.title()}Image[{edge}][{season}]":
                 _cell(params, edge, layer, season == 1)
                 for layer in ("front", "back") for edge in HEX_TURNS}
        refs = bake_atlas(dat.with_name(f"{dat.stem}_hex{suffix}.png"),
                          cells.values(), len(HEX_TURNS))
        lines += [f"{key}={ref}" for key, ref in zip(cells, refs)]
    rewrite_images(dat, {params.name: lines})


def bake(tunnels, root: Path) -> None:
    """Write `<name>_hex.png` of each of `tunnels` and, under snow,
    `<name>_hex_winter.png`, a row of fronts over one of backs, and key them
    in `<name>.dat`."""
    jobs.each(_bake, [(root / f"{p.name}.dat", p) for p in tunnels])
