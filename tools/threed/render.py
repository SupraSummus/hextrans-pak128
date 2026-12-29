"""Tiny rasterizer for AI-directed pak128 modeling.

Why this and not OpenSCAD/Blender:

- The scene file must expose lighting, projection, and camera as
  scene-level parameters so the AI agent can edit them as part of
  modeling. OpenSCAD's preview lighting is hardcoded; Blender adds a
  GB of dependencies, and neither gives the same bytes on any machine.
  A small rasterizer, its loops in `raster.c`, is enough for
  hard-surface assets (terrain, bridges, low-poly buildings, vehicles).
- The renderer outputs the per-asset 128x128 RGBA PNG that
  `models/tools/diff.py` consumes.

Model / camera split:

- `Model` holds geometry only (verts + quads).  One model represents
  the asset's 3D parts and is built once per asset.
- `SquareCamera` / `HexCamera` hold projection-specific parameters
  (z-anchor, lighting, output geometry).  Each projection has its own
  composite-time conventions in pakset land — square absorbs a
  `,0,32`-style dat shift; hex composites the cell pixels directly —
  so a single camera abstraction can't represent both without a
  pile of "this only applies if projection=…" flags.
- `render(model, camera, layer_filter=…)` dispatches on
  camera type and emits one RGBA buffer per call.  Multi-projection
  baking is a model built once + multiple `render` calls with
  different cameras.

Usage in a scene file:

    from tools.threed.render import Model, SquareCamera, HexCamera, render
    from tools.threed.solids import Frame, add_block
    m = Model()
    add_block(m, Frame((1.0, 0.0)), -0.5, 0.5, -0.2, 0.2, 0.0, 0.05,
              (130, 95, 60))
    ...
    square = render(m, SquareCamera(screen_center_y=64))
    hexed = render(m, HexCamera())

Conventions:
- World axes: +x, +y horizontal; +z up.  Square tile spans [-0.5, 0.5]
  in x,y (side length 1.0).  Hex tile is bigger in world coords: corners
  at radius `HEX_TILE_RADIUS` (= 1.0) from origin, picked so the entry-
  edge length (= R for a regular hex) matches the square tile's side
  length — so one set of asset widths reads correctly under both
  projections (`PAVEMENT_HALF_W = 0.5` fills the entry edge in either).
- Square camera: yaw 45 deg around z, pitch ~29.5 deg above horizontal
  (calibrated against the texture_lightmap flat tile bbox).
- Hex camera: flat-top, no yaw — world +x is screen-right, world +y is
  screen-up.  Anchored to the engine's `HexGeom` (`tools/threed/hex_synth.py`): the world hex of radius `HEX_TILE_RADIUS`
  maps onto the engine's W-wide × W/2-tall flat-top silhouette so a 3D
  scene shares one geometry source with the parametric ground bakers.
  That silhouette fixes its elevation at 35.26 deg (`hex_synth.HEX_ELEV`).
  A world unit is 64 px across, against pak128's 90.5.
- Sun: 60 deg above horizon from the bottom-left corner of the screen
  (pak128 standard, see devdocs/128painting.txt): south in the square
  camera's world (`SUN_DIR`), south-west in the hex camera's
  (`HEX_SUN_DIR`).
"""
from __future__ import annotations

import math
import os
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from . import raster
from .hex_synth import (
    HEIGHT_STEP_RADII, HEX_ELEV, HexGeom, face_shading, hash_noise01,
    plane_height,
)
from .render_cache import cached
from .special_colours import put_back
from .way import HEX_TILE_RADIUS

# --- Camera / projection -----------------------------------------------------
YAW = np.deg2rad(45.0)
# The engine's tile, twice as wide as high, is seen from 30 degrees.  What was
# measured on pak128's drawings was read with this, and over 260 objects the
# two score alike.
ELEV = np.deg2rad(29.5)
IMG_SIZE = 128
PIXELS_PER_UNIT = 128.0 / np.sqrt(2.0)
SCREEN_CENTER_X = IMG_SIZE / 2.0
SCREEN_CENTER_Y_GROUND = IMG_SIZE / 2.0 + 32.0  # 96: matches flat-tile bbox


def dot(a, b):
    """a·b in plain floats: np.dot hands small vectors to BLAS, whose last
    bit depends on the CPU, and a bake must give the same bytes anywhere."""
    return math.sumprod(map(float, a), map(float, b))


def cross(a, b):
    """a×b of two single vectors, many times as fast as np.cross."""
    (ax, ay, az), (bx, by, bz) = map(float, a), map(float, b)
    return np.array([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx])


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / math.hypot(*v)


# Sun: from south (-y), 60 deg above horizon. Light travels +y (north) +
# downward.
SUN_DIR = unit([
    0.0,
    float(np.cos(np.deg2rad(60.0))),
    -float(np.sin(np.deg2rad(60.0))),
])
# The hex camera has no yaw, so the sun of pak128's rule, the bottom-left
# corner of the screen, is south-west in the world.  Same height as
# `SUN_DIR`, so a flat top takes the same light.  From due south it would
# stand behind the camera, every shadow hidden behind what casts it.
# The ground is lit from the same side, lower (`hex_synth.GROUND_SUN`).
HEX_SUN_DIR = unit([
    float(np.cos(np.deg2rad(60.0)) * np.sqrt(0.5)),
    float(np.cos(np.deg2rad(60.0)) * np.sqrt(0.5)),
    -float(np.sin(np.deg2rad(60.0))),
])


class Ortho:
    """An orthographic view: the world turned by `yaw` about +z, seen
    from `elev` above the horizon, `scale` screen pixels a world unit.
    The square and the hex camera differ only in these three numbers."""

    def __init__(self, yaw: float, elev: float, scale: float):
        self.scale = scale
        self._cy, self._sy = np.cos(-yaw), np.sin(-yaw)
        a = -(np.pi / 2.0 - elev)
        self._ca, self._sa = np.cos(a), np.sin(a)

    def screen(self, p, cx, cy):
        """World points -> `(sx, sy, depth)`: world origin at screen
        `(cx, cy)`, y growing down, depth growing towards the camera."""
        p = np.asarray(p, dtype=np.float64)
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        x1 = self._cy * x - self._sy * y
        y1 = self._sy * x + self._cy * y
        y2 = self._ca * y1 - self._sa * z
        depth = self._sa * y1 + self._ca * z
        return np.stack([cx + x1 * self.scale, cy - y2 * self.scale, depth],
                        axis=-1)

    def to_camera(self) -> np.ndarray:
        """Unit vector towards the camera: the world direction that
        projects onto a single screen point."""
        return unit([self._sy * self._sa, self._cy * self._sa, self._ca])


SQUARE_VIEW = Ortho(YAW, ELEV, PIXELS_PER_UNIT)


def world_to_screen(p, screen_center_y=SCREEN_CENTER_Y_GROUND):
    return SQUARE_VIEW.screen(p, SCREEN_CENTER_X, screen_center_y)


# --- Hex projection ----------------------------------------------------------
def hex_view(geom: HexGeom) -> Ortho:
    """The hex camera: no yaw, the world hex of radius `HEX_TILE_RADIUS`
    on the engine's flat tile, `w` wide and `w / 2` tall."""
    return Ortho(0.0, HEX_ELEV, geom.w / (2.0 * HEX_TILE_RADIUS))


def engine_z_per_step(height_step: int = 1) -> float:
    """World z of `height_step` engine height steps, as high as the
    engine lifts its ground: a slope or quay built to it meets the tile
    next to it."""
    return height_step * HEIGHT_STEP_RADII * HEX_TILE_RADIUS


# The flat-top hex of the tile about its middle, in plan: `|y| <= a`, its N
# and S edges, and `√3 |x| + |y| <= b`, the others.  Half a screen pixel of
# slack lets paint that lies a little over the ground, and so higher on the
# screen, reach the lower edges of the tile.
HEX_PLAN = (math.sqrt(3.0) * HEX_TILE_RADIUS / 2.0 + 0.5 / 128.0,
            math.sqrt(3.0) * HEX_TILE_RADIUS + 1.0 / 128.0)


# How high at most what is laid on the ground is: it ends with the tile.
LAID = 0.03


def hex_plan_clip(wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
    """Which world `(x, y)` lie inside the tile's hex: what a hex image is
    cut to, so a scene's ground can't extend past the tile silhouette."""
    a, b = HEX_PLAN
    abs_y = np.abs(wy)
    return (abs_y <= a) & (math.sqrt(3.0) * np.abs(wx) + abs_y <= b)


def world_to_screen_hex(p, geom: HexGeom):
    """`hex_view` with world z=0 at the tile's middle."""
    return hex_view(geom).screen(p, geom.w / 2.0, geom.mid_y)


# --- Rasterizer --------------------------------------------------------------
def quad_normal(verts):
    """Of its two diagonals, so a triangle is a quad with any corner
    doubled."""
    n = cross(np.subtract(verts[2], verts[0]),
              np.subtract(verts[3], verts[1]))
    return unit(n) if n.any() else np.array([0.0, 0.0, 1.0])


# --- Model --------------------------------------------------------------------
def plan_turn(angle: float, pivot, to):
    """The map that turns a point by `angle` radians counterclockwise in
    plan about `pivot`, which lands on `to`, and keeps the rest of it.
    Written as a shift of the point, so the turn by 0 about `to` gives
    back the same bytes."""
    c1, s = math.cos(angle) - 1, math.sin(angle)
    sx, sy = to[0] - pivot[0], to[1] - pivot[1]

    def turn(p):
        x, y = p[0] - pivot[0], p[1] - pivot[1]
        return (p[0] + sx + (c1 * x - s * y),
                p[1] + sy + (s * x + c1 * y)) + tuple(p[2:])
    return turn


def recast(shader, change):
    """What `change` makes of a shader, and of what it turns into in
    `winter`."""
    if shader is None:
        return None
    out = change(shader)
    if hasattr(shader, "winter"):
        out.winter = out if shader.winter is shader \
            else recast(shader.winter, change)
    return out


GROUND = "ground"


class Model:
    """Append-only collection of vertices and quads.  Pure geometry —
    no camera or projection state.  One `Model` populated by an asset's
    `build_*` functions, rendered through one or more cameras.

    A quad is `(i0, i1, i2, i3, color_rgb, layer, dither_keep, shader)` with
    vertices in CCW order seen from outside (so the cross product
    `(v1-v0) x (v3-v0)` points outward).
    """

    def __init__(self):
        self.verts: list[tuple] = []
        self.quads: list[tuple] = []

    def __getstate__(self):
        # The geometry alone, without the shadow maps kept on it.
        return {"verts": self.points(), "quads": self.quads}

    def add_quad(self, points, color, layer="back", dither_keep=1.0,
                 shader=None, *, material=None, normals=None):
        """Append a quad given 4 world-space points (CCW from outside).

        `layer` tags which sheet entry the quad belongs to ("back" /
        "front" for pak128 bridge slicing). See `render(layer_filter)`.
        `GROUND` is the engine's own ground, in every entry: it hides
        what is behind it and is not drawn, nor clipped to the tile.
        `dither_keep` < 1.0 punches `hash_noise01`-driven holes through
        the quad's pixels so the rendered surface blends with whatever
        terrain texture the engine composites underneath (the pak128
        ballast convention — see cell 1.5 of `rail_060_tracks.png`).

        `shader`, when given, replaces `color`: it is called with the
        plan-view world position `(wx, wy)`, the cell pixel `(sx, sy)`
        and the world height `wz` of every covered pixel (1-D arrays)
        and returns `(rgb, keep)` — an `(n, 3)` float colour before
        lighting and a bool mask of the pixels to draw.  One call gets
        the pixels of all the quads that share the shader, so it must
        colour each by itself, and is quick only if many quads do share
        it.  Flat painted surfaces (road bands, markings) use it instead
        of one slab per band.

        `material` and `normals` (one per point, for a facet of a curved
        surface) are read by `Lighting` only; flat shading ignores them,
        but for the `glow` of a material.
        """
        base = len(self.verts)
        self.verts.extend(map(tuple, points))
        self.quads.append(
            (base, base + 1, base + 2, base + 3, color, layer, dither_keep,
             shader, material, normals)
        )

    def turned(self, angle: float, pivot, to) -> "Model":
        """This model turned by `angle` radians counterclockwise in plan
        about the plan point `pivot`, which lands on `to`.  Shaders see
        the plan position of the unturned model."""
        spin = plan_turn(angle, (0, 0), (0, 0))
        return self.moved(plan_turn(angle, pivot, to),
                          plan_turn(-angle, to, pivot), spin)

    def moved(self, there, back, spin=lambda normal: normal) -> "Model":
        """This model with its points moved by `there` and its normals by
        `spin`.  Shaders see the points where `back` takes them, those of
        the model as it was."""
        def unmoved(shader):
            def at(wx, wy, sx, sy, wz):
                x, y, z = back((wx, wy, wz))
                return shader(x, y, sx, sy, z)
            return at

        # One for each shader, not for each quad: see `add_quad`.
        seen = {shader: recast(shader, unmoved)
                for shader in {q[7] for q in self.quads}}

        out = Model()
        out.verts = [there(v) for v in self.verts]
        out.quads = [(*q[:7], seen[q[7]], q[8],
                      None if q[9] is None else [spin(n) for n in q[9]])
                     for q in self.quads]
        return out

    def scaled(self, k: float, about=(0.0, 0.0), up=0.0) -> "Model":
        """This model at `k` of its size, the plan point `about` in its
        place, `up` higher."""
        a, b = about
        return self.moved(
            lambda p: (a + k * (p[0] - a), b + k * (p[1] - b), k * p[2] + up),
            lambda p: (a + (p[0] - a) / k, b + (p[1] - b) / k,
                       (p[2] - up) / k))

    def add(self, part: "Model", layer: str | None = None) -> None:
        """A copy of `part` too, on the `layer` if it is given."""
        base = len(self.verts)
        self.verts += part.verts
        self.quads += [(*(base + i for i in q[:4]), q[4], layer or q[5],
                        *q[6:]) for q in part.quads]

    def points(self) -> np.ndarray:
        """The vertices as an array `(n, 3)`."""
        return np.array(self.verts, np.float64).reshape(-1, 3)


# --- Lighting -----------------------------------------------------------------
@dataclass(frozen=True)
class Material:
    """How a surface takes light under `Lighting`: `gloss` adds a
    highlight towards the sun, broad for a low `shine`; `reflect` mixes
    in the sky the surface mirrors, by a Fresnel term that starts at
    `F0` seen head-on and rises to 1 at grazing angles.

    `glow` is the least light the surface takes, whichever way it faces
    and flat shading too: 1 for a lamp that is lit, less for a sign
    that has to be read on its dark side.

    `sun` is the share of the light from all round that it takes from the
    sun instead: the more, the darker the sides it doesn't shine on.

    `sheen` is the streak of polished paint on a curved surface: points
    of a curve from the cosine between it and the sun to a share of its
    light."""
    gloss: float = 0.0
    shine: float = 4.0
    reflect: float = 0.0
    glow: float = 0.0
    sun: float = 0.0
    sheen: tuple = ()


F0 = 0.04
DULL = Material()
# A streak on the side towards the sun and an edge nearly black on the
# other, as on pak128's tanks and vaults.
METAL = Material(reflect=0.35, sheen=(
    (-1.0, 0.45), (-0.35, 0.58), (0.0, 0.74), (0.3, 0.93), (0.42, 1.05),
    (0.5, 1.12), (0.6, 1.0), (1.0, 1.0)))
GLASS = Material(gloss=0.3, shine=120.0, reflect=0.5)
LIT = Material(glow=1.0)


@dataclass(frozen=True)
class Lighting:
    """Per-pixel lighting for a `HexCamera`, in place of one flat shade
    per quad.  The cell is drawn `supersample` times finer and averaged
    down, edges between surfaces blending; whether a pixel is drawn at
    all is its centre sample's call, the pixel centre flat shading
    samples, so it draws the same pixels as flat shading, a silhouette
    stays hard against the key colour and the tiles of a multi-tile
    model still meet without seams.

    Shadows and ambient occlusion are read off shadow maps of the whole
    model (`_ShadowMap`), so a part casts onto the tiles round it: one
    towards the sun, and one towards each of the `SKY_DIRS` for the
    share of sky a surface sees.  Ambient light comes from a sky above
    and from the ground below, `SKY_LIGHT` and `BOUNCE_LIGHT`; a face
    out of the sun is lit by the sky only and reads cool next to a
    sunlit one.  `edges` brightens the outer edges of a solid (convex
    creases catch the light, as a bevel does) and darkens its inner
    creases and outline, so parts a pixel or two wide still read."""
    supersample: int = 3
    shadow: float = 0.6         # share of the sun a shadow takes away
    occlusion: float = 0.7      # share of the ambient a closed corner loses
    edges: float = 1.0
    # Share of the sun that becomes ambient, to make up for what shadows
    # and corners take: a building's 0.55 is 0.6 here, near pak128's walls.
    # Flat shading takes nothing, and the paints were chosen under it.
    lift: float = 1 / 9


# What a `HexCamera` lights with: per pixel in a release build of the pak,
# else nothing, one flat shade per quad, which bakes in a fraction of the
# time and is what the repository holds.
LIGHTING = Lighting() if os.environ.get("PAK_RENDER") == "fine" else None


# Light colours: what a white surface turns under each light.  Green is
# 1 in all three, so in the open a surface keeps the green, and near
# enough the grey, of flat shading whichever way it faces, and the pak's
# palette with it: models are compared with pak128 under flat shading.
SUN_LIGHT = (1.03, 1.0, 0.95)
SKY_LIGHT = (0.95, 1.0, 1.1)
BOUNCE_LIGHT = (1.06, 1.0, 0.88)
# What a mirror shows, by the height of the ray it reflects.
SKY_ZENITH = (124.0, 162.0, 214.0)
SKY_HORIZON = (236.0, 240.0, 242.0)
SKY_GROUND = (140.0, 138.0, 132.0)
SHADOW_INK = (14.0, 18.0, 34.0)  # colour of a shadow on open ground


# --- Cameras ------------------------------------------------------------------
@dataclass
class Canvas:
    """The image of a camera: `h` by `w` pixels, and `project`, from world
    points to `(x, y, depth)` on them.  It shows what lies about the plan
    point `centre` within `cut`, bounds like `HEX_PLAN`.  The cut works in
    the world, so a part lifted over the tile keeps its overshoot, and
    where `plan` puts the points.  Shaders count the rows from `above`, the
    first of the cell: those over it do not change the grain in it.  `own`
    is true at the world points that are drawn, if not all are."""
    h: int
    w: int
    project: Callable
    centre: tuple[float, float] = (0.0, 0.0)
    cut: tuple[float, float] = (math.inf, math.inf)
    plan: Callable = lambda points: points
    above: int = 0
    own: Callable | None = None


@dataclass
class SquareCamera:
    """Pak128 square dimetric camera.

    `screen_center_y` is the cell-y where world z=0 lands; the default
    `SCREEN_CENTER_Y_GROUND=96` matches a flat-tile-bbox bottom at
    cell-y=96 (the pak128 visible-centre convention).  Bridges drop
    this to absorb the typical `,0,N` dat composite shift — the dat
    adds N back at draw time, so a non-default `screen_center_y` plus
    a matching dat offset sums to the engine's per-tile anchor.
    """
    screen_center_y: float = SCREEN_CENTER_Y_GROUND
    ambient: float = 0.25
    img_size: int = IMG_SIZE
    sun_dir = SUN_DIR

    def canvas(self) -> Canvas:
        return Canvas(self.img_size, self.img_size,
                     lambda p: world_to_screen(p, self.screen_center_y))


@dataclass
class HexCamera:
    """Flat-top hex camera anchored to the engine's `HexGeom`.

    `anchor_y` is the cell-y where world z=0 lands; `None` defaults to
    `geom.mid_y` (correct for ground-level assets).
    """
    anchor_y: int | None = None
    ambient: float = 0.25
    geom: HexGeom = field(default_factory=HexGeom)
    # World (x, y) drawn at the cell centre and clipped to: the tile of
    # a multi-tile model.  `levels` stacks that many cells, each a
    # raster width higher, as the engine draws a building's heights.
    centre: tuple[float, float] = (0.0, 0.0)
    levels: int = 1
    # The middles of the other tiles of a building.  What stands or leans
    # outside of all its hexes is drawn with the tile nearest to it, so
    # that only the tiles cut each other.  Without them, as for a way that
    # goes on in the next tile, the hex cuts all.
    others: tuple | None = None
    # So many rows more over them, for what may be too high for the cell.
    above: int = 0
    # What lies below z = 0 is dug into the ground, and belongs to the
    # tile whose ground it is seen through.  Else it hangs below the
    # image's plane, like a bridge's pillar, and stays on its own tile.
    dug: bool = False
    # The slope the way of this image climbs, as `hex_synth.face_normal`'s
    # face: what climbs with it is lit as the ground there (`_as_ground`).
    slope: tuple | None = None
    # A field, for the render cache tells cameras apart by theirs.
    lighting: Lighting | None = LIGHTING
    sun_dir = HEX_SUN_DIR

    def _ground_y(self) -> float:
        """The row where the ground at `centre` lands."""
        return (self.geom.mid_y if self.anchor_y is None else self.anchor_y) \
            + (self.levels - 1) * self.geom.w + self.above

    def canvas(self) -> Canvas:
        view, geom = hex_view(self.geom), self.geom
        ray = view.to_camera()

        def project(p):
            return view.screen(p - (*self.centre, 0.0), geom.w / 2.0,
                               self._ground_y())

        def plan(p):
            return p - np.minimum(p[:, 2:], 0.0) * (ray / ray[2]) \
                if self.dug else p
        cut = {"cut": HEX_PLAN} if self.others is None else {"own": self._own}
        return Canvas(geom.h + (self.levels - 1) * geom.w + self.above,
                      geom.w, project, self.centre, plan=plan,
                      above=self.above, **cut)

    def _own(self, x, y, z):
        """What `others` leaves to this tile: what is on its hex, and what
        is over the ground, on no hex and no nearer to another."""
        def off(centre):
            return x - centre[0], y - centre[1]
        outside = z > LAID
        near = np.hypot(*off(self.centre))
        for other in self.others:
            outside &= ~hex_plan_clip(*off(other)) \
                & (near <= np.hypot(*off(other)))
        return hex_plan_clip(*off(self.centre)) | outside

    def ground_at(self, sx, sy):
        """World `(x, y)` of the ground `z = 0` at screen points."""
        r = HEX_TILE_RADIUS
        return ((sx - self.geom.w / 2.0) * (2.0 * r / self.geom.w)
                + self.centre[0],
                (self._ground_y() - sy)
                * (2.0 * r * np.sqrt(3.0) / self.geom.w) + self.centre[1])


@dataclass
class SpriteCamera:
    """The hex view of an object that moves: not cut to a tile, the
    middle of the tile at `(cx, cy)` of a cell `size` square, and always
    flat, since the engine knows player colours and lamps by their exact
    RGB (`special_colours.py`)."""
    size: int = IMG_SIZE
    cx: float = IMG_SIZE / 2
    cy: float = SCREEN_CENTER_Y_GROUND
    ambient = 0.25
    sun_dir = HEX_SUN_DIR

    def canvas(self) -> Canvas:
        return Canvas(self.size, self.size, lambda p: hex_view(
            HexGeom()).screen(p, self.cx, self.cy))


# --- Render -------------------------------------------------------------------
def face_shade(normal, ambient: float = HexCamera.ambient,
               sun=HEX_SUN_DIR):
    """Factor `render` lights a face of this normal by, flat shading;
    a shader that picks the colours the player should see divides it out."""
    return ambient + (1.0 - ambient) * max(0.0, -dot(sun, normal))


def _as_ground(camera, ambient: float, n, p):
    """The share of its light that a surface with the normals `n` at the
    points `p` gets on `camera.slope`, where the ground is shaded to show
    its relief (`hex_synth.face_shading`): all that the ground gets if it
    lies along the slope, none more or less if it is level or a wall."""
    slope = getattr(camera, "slope", None)
    if slope is None:
        return 1.0
    x, y, z = quad_normal([(x, y, engine_z_per_step(h))
                           for x, y, h in slope])
    sun = unit(camera.sun_dir)
    ours = face_shade((x, y, z), ambient, sun) \
        / face_shade((0.0, 0.0, 1.0), ambient, sun)
    ground = face_shading(slope, plane_height(slope, p[:, 0], p[:, 1]))
    climbs = np.clip((n[:, 0] * x + n[:, 1] * y) * z / (x * x + y * y),
                     0.0, np.maximum(n[:, 2], 0.0))
    return 1.0 + (ground / ours - 1.0) * climbs


def _sheen(material: Material, n, to_sun):
    """What `material.sheen` makes of the light on a curved surface at
    each of its normals `n`; its lid is as bright as any other roof."""
    k = np.interp(_dot3(n, to_sun), *zip(*material.sheen))
    lid = np.maximum(n[..., 2], 0.0)
    lid = lid * lid * lid
    return k + (1.0 - k) * lid * lid


def _is_polished(q) -> bool:
    return bool(q[9] is not None and q[8] and q[8].sheen)


# How far beside a point its shader and `plan_keep` look, in world units: a
# wall may stand in the very plane where a stripe, a course of bricks or the
# half to draw ends, and rounding would choose (see `HAIR_X` in `raster.c`).
ASIDE = 3.1e-7, 1.9e-7, 2.3e-7


class _Samples:
    """What an image shows of `quads`, whose corners are among `verts`, on
    a raster of `ss` by `ss` samples to a pixel from sample row `row0`
    down.  `at` numbers the samples that show something but the engine's
    own `GROUND`, row by row: `y` and `x` say where each is, `quad` what
    it shows, `z` how near, and `rgb` in what colour before lighting.

    The nearest quad has the first say.  If its dither, `plan_keep` or its
    shader leaves the sample out, what is behind it is asked in another
    round.  They work on output pixels, so their grain is the same at any
    `ss`."""

    def __init__(self, quads, verts, corners, canvas: Canvas, plan_keep=None,
                 ss=1, row0=0):
        h, w = canvas.h * ss - row0, canvas.w * ss
        self.world = raster.triangles(verts, corners)
        plan = raster.triangles(canvas.plan(verts), corners)
        ground = np.array([q[5] == GROUND for q in quads], bool)
        # The engine's own ground is not cut: the middle never is.
        plan[np.repeat(ground, 2), :, :2] = canvas.centre
        self.raster = raster.Raster(
            raster.triangles(canvas.project(verts) * (ss, ss, 1)
                             - (0, row0, 0), corners),
            plan, (*canvas.centre, *canvas.cut), h, w)
        paint = np.array([q[4] for q in quads], float).reshape(-1, 3)
        grain = np.array([q[6] for q in quads], np.float32)
        shaders = list(dict.fromkeys(q[7] for q in quads))
        number = dict(zip(shaders, range(len(shaders))))
        shader = np.array([number[q[7]] for q in quads], int)
        rgb = np.empty((h * w, 3))
        at = self.raster.shown()
        while len(at):
            quad = self.raster.nearest[at] // 2
            px, py = at % w // ss, (at // w + row0) // ss - canvas.above
            keep = hash_noise01(px, py) < grain[quad]
            if plan_keep is not None:
                x, y, _ = (self.raster.blend(plan, at) + ASIDE).T
                keep &= plan_keep(x, y) | ground[quad]
            rgb[at] = paint[quad]
            points = self.raster.blend(self.world, at) + ASIDE
            if canvas.own is not None:
                x, y, _ = (self.raster.blend(plan, at) + ASIDE).T
                keep &= canvas.own(x, y, points[:, 2]) | ground[quad]
            for i in np.unique(shader[quad]):
                if (draw := shaders[i]) is None:
                    continue
                on = np.flatnonzero(shader[quad] == i)
                x, y, z = points[on].T
                rgb[at[on]], drawn = draw(x, y, px[on], py[on], z)
                keep[on] &= drawn
            at = self.raster.refuse(at[~keep])
        at = self.raster.shown()
        self.at = at = at[~ground[self.raster.nearest[at] // 2]]
        self.y, self.x, self.rgb = at // w, at % w, rgb[at]
        self.quad = self.raster.nearest[at] // 2
        self.z = self.raster.depth.ravel()[at]

    def points(self) -> np.ndarray:
        """The world point each sample shows."""
        return self.raster.blend(self.world, self.at)


def _whole(quads, model: Model, canvas: Canvas, plan_keep) -> None:
    """An error if the model shows over or under the image, or beside it
    where no hex cuts it, and so would be cut off: looked for in a pixel
    more on every side."""
    verts, corners = model.points(), raster.corners(quads)
    beside = canvas.own is not None
    axes = slice(1 - beside, 2)
    at = canvas.project(verts)[corners, axes]
    if ((at < 0) | (at > (canvas.w, canvas.h)[axes])).any():
        shown = _Samples(quads, verts, corners, replace(
            canvas, h=canvas.h + 2, w=canvas.w + 2,
            project=lambda p: canvas.project(p) + (1, 1, 0)), plan_keep)
        if {0, canvas.h + 1} & {*shown.y} or \
                beside and {0, canvas.w + 1} & {*shown.x}:
            raise ValueError("the model is larger than its cell")


@cached
def render(model: Model, camera, layer_filter=None, *, plan_keep=None,
           ground=False) -> np.ndarray:
    """Render `model` through `camera`; return an `(h, w, 4)` uint8 RGBA
    buffer.  Output dimensions are set by the camera
    (`SquareCamera.img_size` square; hex `geom.w` × `geom.h`).

    `layer_filter`: if not None, only quads whose layer matches are
    drawn — used to emit one PNG per pak128 sheet entry (Back vs.
    Front).  The depth buffer still considers only included quads, so
    occlusion within the slice is correct.

    `plan_keep`: hex only, world `(x, y)` arrays -> mask of the pixels
    to draw, on top of the tile clip; cuts a model on a vertical plane.

    `ground`: the engine draws flat ground at `z = 0` where the image
    draws nothing, and lighting darkens it there with the shadow and
    occlusion the model throws, in translucent pixels; or, only where
    this function of world `(x, y)` arrays is true.

    What is painted in one of `special_colours.SPECIAL` keeps it, a player
    colour as the step of its ramp that is as bright as the light leaves
    it, and nothing else comes out in one.
    """
    quads = [q for q in model.quads
             if layer_filter is None or q[5] in (layer_filter, GROUND)]
    if isinstance(camera, HexCamera):
        _whole(quads, model, camera.canvas(), plan_keep)
    # An empty model has nothing to light, nor a shadow to throw.
    if getattr(camera, "lighting", None) is not None and model.quads:
        return _render_lit(model, quads, camera, plan_keep, ground)
    return _render_flat(model, quads, camera, plan_keep)


def _shown(rgb):
    """Lit colours as an image holds them: a paint may be brighter than
    255, since no wall takes all of the light, and what is still too
    bright once lit is dimmed, keeping its hue.  A hair more, so that the
    last bit, which differs between CPUs, takes no whole number down."""
    over = np.maximum(rgb.max(-1, keepdims=True), 255.0) / 255.0
    return (rgb / over + 1e-6).clip(0, 255).astype(np.uint8)


def _normals(verts, corners) -> np.ndarray:
    """`quad_normal` of every quad."""
    a, b, c, d = verts[corners].transpose(1, 0, 2)
    n = np.cross(c - a, d - b)
    long = np.sqrt(_dot3(n, n))[:, None]
    return np.where(long > 0, n / np.where(long > 0, long, 1.0),
                    (0.0, 0.0, 1.0))


def _render_flat(model: Model, quads, camera, plan_keep) -> np.ndarray:
    """One shade per quad, `face_shade` of its normal or its `glow`,
    times the `sheen` of a curved one."""
    canvas, sun = camera.canvas(), unit(camera.sun_dir)
    verts, corners = model.points(), raster.corners(quads)
    shown = _Samples(quads, verts, corners, canvas, plan_keep)
    normals = _normals(verts, corners)
    ambient = camera.ambient * (1.0 - np.array(
        [q[8].sun if q[8] else 0.0 for q in quads]))
    shade = ambient + (1.0 - ambient) * np.maximum(
        0.0, -_dot3(normals, sun))
    glow = np.array([q[8].glow if q[8] else 0.0 for q in quads])
    sheen = np.ones(len(quads))
    for i in np.unique(shown.quad):
        q = quads[i]
        if _is_polished(q):
            sheen[i] = _sheen(q[8], unit(np.mean(q[9], axis=0)), -sun)
    quad = shown.quad
    light = np.maximum(shade[quad] * _as_ground(
        camera, camera.ambient, normals[quad], shown.points()),
        glow[quad]) * sheen[quad]
    rgba = np.zeros((canvas.h, canvas.w, 4), dtype=np.uint8)
    rgba[shown.y, shown.x, :3] = put_back(
        _shown(shown.rgb * light[:, None]), shown.rgb)
    rgba[shown.y, shown.x, 3] = 255
    return rgba


# --- Lit render ---------------------------------------------------------------
# The shading below uses only +, -, *, /, sqrt and comparisons on arrays:
# numpy may hand pow, exp or trig on an array to a vector library picked
# by the CPU, whose last bit would change a bake's bytes between machines.
def _dot3(a, b):
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def _schlick_pow(x, n):
    """About `x ** n` for `x` in [0, 1] (Schlick's rational form)."""
    return x / (n - n * x + x)


SHADOW_CELL = 0.01   # shadow map texel, world units: the sun's
SKY_CELL = 0.025     # and the sky's, whose shadows blur wider
BLUR_TEXELS = 3      # radius a shadow edge blurs over, in texels


def _by_holes(model: Model) -> tuple[list, list]:
    """The quads of `model` that stop all light, and those of which the
    dither or the shader leaves something out, asked at 25 points of
    each."""
    quads = np.empty(len(model.quads), object)
    quads[:] = model.quads
    corner = model.points()[raster.corners(model.quads)]
    # What lies on the ground shades nothing, with holes or without.
    low = (corner[..., 2] < 0.01).all(1)
    full = low | np.array([q[6] >= 1.0 for q in model.quads], bool)
    at = (np.arange(5) + 0.5) / 5
    s, t = (a.ravel()[None, :, None] for a in np.meshgrid(at, at))
    a, b, c, d = corner.transpose(1, 0, 2)[:, :, None]
    points = (a * (1 - s) + b * s) * (1 - t) + (d * (1 - s) + c * s) * t
    by_shader = defaultdict(list)
    for i, q in enumerate(model.quads):
        if q[7] is not None and not low[i]:
            by_shader[q[7]].append(i)
    for shader, own in by_shader.items():
        p = points[own].reshape(-1, 3) + ASIDE
        sx, sy, _ = np.floor(world_to_screen_hex(p, HexGeom())
                             ).astype(int).T
        _, drawn = shader(p[:, 0], p[:, 1], sx, sy, p[:, 2])
        full[own] &= np.reshape(drawn, (-1, 25)).all(1)
    return list(quads[full]), list(quads[~full])


class _ShadowMap:
    """The model seen from the sun: over each texel of a plane facing
    it, how far towards the sun the nearest surface reaches.  Unlike
    the heightfield it keeps what hangs over open space, so an eave
    shades only the strip of wall the sun cannot reach under it.  What
    a shader leaves out, as between twigs, lets the sun through, but
    counts as solid in the coarser maps of the sky."""

    def __init__(self, model: Model, to_sun, cell: float):
        self.d = np.asarray(to_sun, np.float64)
        self.u = unit(np.cross(self.d, (0.0, 0.0, 1.0)))
        self.w = np.cross(self.u, self.d)
        verts = model.points()
        uw = self._plan(verts)
        self.origin = uw.min(0) - 0.1
        self.cell = cell
        w, h = (np.ceil((uw.max(0) + 0.1 - self.origin) / cell)
                ).astype(int) + 1
        full, holed = _by_holes(model) if cell == SHADOW_CELL \
            else (model.quads, [])
        self.near = raster.highest(raster.triangles(
            self._on_map(verts), raster.corners(full)), int(h), int(w),
            -np.inf)
        if holed:
            self.near = np.maximum(self.near, _Samples(
                holed, verts, raster.corners(holed),
                Canvas(int(h), int(w), self._on_map)).raster.depth)

    def _plan(self, p):
        return np.stack([_dot3(p, self.u), _dot3(p, self.w)], -1)

    def _on_map(self, p):
        return np.concatenate([(self._plan(p) - self.origin) / self.cell,
                               _dot3(p, self.d)[:, None]], -1)

    def lit(self, p, n, jitter, reach=np.inf):
        """1 where world points `p` (normals `n`) see the light, less
        where the model hides it: 0, or, what hides it counting less
        the further it is, `gap / reach`.  Each point looks the map up
        `jitter` aside, a point of the unit disc scaled to `BLUR_TEXELS`
        texels, so a shadow edge blurs over as many texels in any map.
        The step aside stays on the surface, which would shade itself."""
        u, w, d = np.float32([self.u, self.w, self.d])
        aside = (jitter[:, :1] * u + jitter[:, 1:] * w) \
            * (BLUR_TEXELS * self.cell)
        rise = _dot3(n, aside) / np.maximum(_dot3(n, d), 0.1)
        return raster.lit(
            self.near, np.array([self.u, self.w, self.d]), self.origin,
            self.cell, p + aside - rise[:, None] * d, n,
            np.zeros_like(jitter), reach)


def _shadow_map(model: Model, to_light, cell=SHADOW_CELL) -> _ShadowMap:
    """`model`'s shadow map towards `to_light`, kept on it while no quad
    is added, since each tile of a multi-tile model is rendered from the
    same ones."""
    cache = getattr(model, "_shadow_maps", None)
    if cache is None or cache[0] != len(model.quads):
        cache = model._shadow_maps = (len(model.quads), {})
    key = (*(float(c) for c in to_light), cell)
    if key not in cache[1]:
        cache[1][key] = _ShadowMap(model, to_light, cell)
    return cache[1][key]


def _soft_offsets(k: int) -> np.ndarray:
    """`k` points spread evenly over the unit disc, a Vogel spiral."""
    golden = math.pi * (3.0 - math.sqrt(5.0))
    return np.array([
        (math.sqrt((i + 0.5) / k) * math.cos(i * golden),
         math.sqrt((i + 0.5) / k) * math.sin(i * golden))
        for i in range(k)], np.float32)


# Directions the sky lights from, for ambient occlusion: a ring and the
# zenith.  A surface's share of sky is the cosine-weighted share of them
# its shadow maps see.
SKY_DIRS = [unit((math.cos(math.radians(az)) * math.cos(math.radians(el)),
                  math.sin(math.radians(az)) * math.cos(math.radians(el)),
                  math.sin(math.radians(el))))
            for el, azs in ((40.0, range(0, 360, 60)), (90.0, (0,)))
            for az in azs]


SKY_REACH = 0.35


def _sky_visibility(model, p, n, jitter):
    """0 in a closed corner to 1 in the open: the share of the sky
    above its surface each world point `p` (normal `n`) sees, past what
    stands within `SKY_REACH`.  The engine does not darken the ground
    of the tiles round a building, so neither may a building its own
    ground further out than that, or the edge of its tile would show.
    A surface facing down, which sees no sky, counts as open."""
    seen = np.zeros(len(p), np.float32)
    total = np.zeros(len(p), np.float32)
    for d in SKY_DIRS:
        c = np.maximum(_dot3(n, np.float32(d)), 0.0)
        seen += c * _shadow_map(model, d, SKY_CELL).lit(
            p, n, jitter, SKY_REACH)
        total += c
    return np.where(total > 1e-3, seen / np.maximum(total, 1e-3), 1.0)


def _sky(t):
    """What a mirror shows along a ray rising by `t` (its z)."""
    up = np.sqrt(np.clip(t, 0, 1))[:, None]
    down = np.clip(-1.5 * t, 0, 1)[:, None]
    horizon, zenith, ground = (np.array(c, np.float32) for c in
                               (SKY_HORIZON, SKY_ZENITH, SKY_GROUND))
    return np.where(t[:, None] >= 0, horizon + (zenith - horizon) * up,
                    horizon + (ground - horizon) * down)


def _tone(rgb, knee=208.0):
    """Roll highlights off towards white instead of clipping them."""
    over = np.maximum(rgb - knee, 0)
    return np.minimum(rgb, knee) + over / (1.0 + over / (255.0 - knee))


def _edges(y, x, pos, nrm, z, behind, outer, d):
    """Per drawn sample, `(convex, outline)`: how sharply the surface turns
    away (positive, an outer edge) or in (negative, an inner crease)
    against the samples `d` away, and the share of them that lie far
    behind it.  `behind` is the depth of what each sample shows, the
    model unclipped or else the engine's ground, so neither the cut
    where a tile's prism ends nor a surface meeting the ground of the
    next tile is an outline, while what stands above the ground is.
    Only the `outer` samples have edges."""
    convex = np.zeros(len(y), np.float32)
    outline = np.zeros(len(y), np.float32)
    # Past the border of the image is not nothing: +inf, never a gap.
    behind = np.pad(behind, d, constant_values=np.inf)
    sample = np.full(behind.shape, -1)
    sample[y + d, x + d] = np.arange(len(y))
    for dy, dx in ((0, d), (0, -d), (d, 0), (-d, 0)):
        to = y + d - dy, x + d - dx
        other = sample[to]
        both = outer & (other >= 0) & outer[other]
        turn = 1.0 - _dot3(nrm, nrm[other])
        plane = _dot3(pos[other] - pos, nrm)
        sign = np.where(plane < -0.002, 1.0, np.where(plane > 0.002, -1.0, 0))
        convex += np.where(both, turn * sign, 0.0)
        outline += behind[to] < z - 0.15
    return convex, outline / 4.0


def _render_lit(model: Model, quads, camera: HexCamera, plan_keep,
                ground) -> np.ndarray:
    """Per-pixel `camera.lighting`.  With `ground`, the open ground at
    `z = 0` is a surface of the same pass: its samples take the same
    light, and what that light lacks of the open sky's comes out as the
    alpha of a translucent `SHADOW_INK` over the engine's ground."""
    lit = camera.lighting
    ss = lit.supersample
    if ss % 2 == 0:
        raise ValueError("supersample must be odd: the centre sample "
                         "decides whether a pixel is drawn")
    canvas = camera.canvas()
    out_h, out_w = canvas.h, canvas.w
    verts, corners = model.points(), raster.corners(quads)
    # Sample rows from `r0` down only, the model's top to the bottom
    # cell's ground: the cells of a stack are mostly empty.
    r0 = int(np.clip(np.floor(canvas.project(verts)[:, 1].min()) - 1, 0,
                     out_h - camera.geom.h)) * ss
    H, W = out_h * ss - r0, out_w * ss
    shown = _Samples(quads, verts, corners, canvas, plan_keep, ss, r0)
    y, x, quad = shown.y, shown.x, shown.quad
    drawn = np.zeros((H, W), bool)
    drawn[y, x] = True
    normals = np.repeat(_normals(verts, corners)[:, None], 4, 1)
    for i, q in enumerate(quads):
        if q[9] is not None:
            normals[i] = q[9]
    n = shown.raster.blend(raster.triangles(
        normals.reshape(-1, 3), np.arange(4 * len(quads))), shown.at)
    n = (n / np.sqrt(_dot3(n, n))[:, None]).astype(np.float32)
    p = shown.points().astype(np.float32)
    base = shown.rgb.astype(np.float32)
    g, shine, reflect, glow, from_sun = np.array(
        [(m.gloss, m.shine, m.reflect, m.glow, m.sun)
         for m in (q[8] or DULL for q in quads)],
        np.float32).reshape(-1, 5)[quad].T
    to_sun = -unit(camera.sun_dir)
    sheen = np.ones(len(y), np.float32)
    for i in np.unique(quad):
        if _is_polished(quads[i]):
            on = quad == i
            sheen[on] = _sheen(quads[i][8], n[on], to_sun)

    # The samples to light: those of the model, then the open ground's.
    wx, wy = camera.ground_at((np.arange(W) + 0.5) / ss,
                              (np.arange(r0, r0 + H) + 0.5) / ss)
    count = len(y)
    if ground:
        gx, gy = np.meshgrid(wx, wy)
        bare = ~drawn & hex_plan_clip(gx - canvas.centre[0],
                                      gy - canvas.centre[1])
        if plan_keep is not None:
            bare &= plan_keep(gx, gy)
        if ground is not True:
            bare &= ground(gx, gy)
        gy, gx = np.nonzero(bare)
        y, x = np.concatenate([y, gy]), np.concatenate([x, gx])
        up = np.zeros((len(gy), 3), np.float32)
        p = np.concatenate([p, up])
        p[count:, 0], p[count:, 1] = wx[gx], wy[gy]
        up[:, 2] = 1.0
        n = np.concatenate([n, up])

    # Each sample of a pixel looks the shadow maps up at its own point of
    # the disc, the spiral turned by a hash of the pixel so neighbours do
    # not band.
    cy, cx = (y + r0) // ss, x // ss
    turn = (hash_noise01(cx.astype(np.uint32), cy.astype(np.uint32))
            * ss * ss).astype(int)
    jitter = _soft_offsets(ss * ss)[
        ((y + r0) % ss * ss + x % ss + turn) % (ss * ss)]
    open_sky = camera.ambient + (1.0 - camera.ambient) * lit.lift
    amb = np.full(len(y), open_sky)
    amb[:count] *= 1.0 - from_sun
    direct, amb = (a.astype(np.float32) for a in (1.0 - amb, amb))
    sun_rgb = np.array(SUN_LIGHT, np.float32)
    sunlit = 1.0 - lit.shadow * (1.0 - _shadow_map(model, to_sun).lit(
        p, n, jitter))
    diffuse = np.maximum(0.0, _dot3(n, to_sun.astype(np.float32)))
    sky_vis = _sky_visibility(model, p, n, jitter)
    up = (0.5 + 0.5 * n[:, 2])[:, None]
    light = (amb * (1.0 - lit.occlusion * (1.0 - sky_vis)))[:, None] \
        * (up * np.array(SKY_LIGHT, np.float32)
           + (1 - up) * np.array(BOUNCE_LIGHT, np.float32)) \
        + (direct * diffuse * sunlit)[:, None] * sun_rgb
    dark = light[count:, 1]
    y, x, cy, cx, p, n, light, sunlit, sky_vis = (a[:count] for a in (
        y, x, cy, cx, p, n, light, sunlit, sky_vis))

    # A surface: the light on its colour, the sky it mirrors as far as it
    # sees it, and the sun's highlight; then the accents of its edges.
    view = hex_view(camera.geom).to_camera()
    half = unit(to_sun + view).astype(np.float32)
    view = view.astype(np.float32)
    spec = g * _schlick_pow(np.maximum(0.0, _dot3(n, half)), shine)
    nv = np.clip(_dot3(n, view), 0, 1)
    mirror = 2.0 * nv[:, None] * n - view
    m = 1.0 - nv
    fresnel = F0 + (1.0 - F0) * (m * m) * (m * m) * m
    k = (reflect * fresnel * sky_vis)[:, None]
    base *= sheen[:, None]
    light *= np.float32(_as_ground(camera, open_sky, n, p)).reshape(-1, 1)
    shaded = base * np.maximum(light, glow[:, None]) * (1.0 - k) \
        + _sky(mirror[:, 2]) * k \
        + (255.0 * spec * sunlit)[:, None] * sun_rgb
    full = raster.highest(shown.raster.corners, H, W, -np.inf)
    # No yaw: the ground is as deep all along a row.
    ground_z = canvas.project(np.stack(
        [np.full(H, wx[0]), wy, np.zeros(H)], -1))[:, 2:]
    behind = np.where(np.isfinite(full), full, ground_z)
    # What shows only through a cut of the model is the inside of it.
    outer = behind[y, x] < shown.z + 0.01
    convex, outline = _edges(y, x, p, n, shown.z, behind, outer, ss)
    shaded *= (1.0 + lit.edges * (0.3 * np.clip(convex, 0, 1)
                                  - 0.25 * np.clip(-convex, 0, 1)
                                  - 0.18 * np.minimum(2 * outline, 1))
               )[:, None]

    # A pixel averages its drawn samples, but looks through a cut only if
    # it shows nothing else; its centre sample says whether it is drawn.
    def per_pixel(at, values):
        return np.bincount(at, values, out_h * out_w).reshape(out_h, out_w)
    out = np.zeros((out_h, out_w, 4), np.uint8)
    keep = np.zeros((out_h, out_w), bool)
    keep[r0 // ss:] = drawn[ss // 2::ss, ss // 2::ss]
    pixel = cy * out_w + cx
    counts = outer | (per_pixel(pixel, outer) == 0)[cy, cx]
    samples = per_pixel(pixel, counts)[keep]
    total = np.stack([per_pixel(pixel, c * counts)[keep]
                      for c in shaded.T], -1)
    out[keep, :3] = _tone(total / samples[:, None]).round().clip(0, 255)
    # The engine knows a lamp by the exact colour it is painted in.
    centre = (y % ss == ss // 2) & (x % ss == ss // 2)
    lamp = (glow >= 1.0) & centre
    out[cy[lamp], cx[lamp], :3] = _shown(shown.rgb[lamp])
    at = cy[centre], cx[centre]
    out[(*at, slice(3))] = put_back(out[at][:, :3], shown.rgb[centre])
    out[keep, 3] = 255

    # Open ground: the share of the open sky's light on flat ground it
    # lacks, by green, which every light carries as 1.
    if ground:
        sky_ground = open_sky + (1.0 - open_sky) * float(to_sun[2])
        alpha = per_pixel((gy + r0) // ss * out_w + gx // ss,
                          1.0 - dark / sky_ground) / (ss * ss)
        shade = ~keep & (alpha >= 1.0 / 32)
        out[shade, :3] = np.array(SHADOW_INK).astype(np.uint8)
        out[shade, 3] = (255.0 * alpha[shade]).round().clip(0, 255)
    return out
