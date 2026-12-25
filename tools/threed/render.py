"""Tiny numpy rasterizer for AI-directed pak128 modeling.

Why this and not OpenSCAD/Blender:

- The scene file must expose lighting, projection, and camera as
  scene-level parameters so the AI agent can edit them as part of
  modeling. OpenSCAD's preview lighting is hardcoded; Blender adds a
  GB of dependencies. A ~150-line numpy rasterizer is enough for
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
    m = Model()
    m.add_box((-0.5,-0.2,0), (0.5,0.2,0.05), (130,95,60))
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
from dataclasses import dataclass, field

import numpy as np

from .hex_synth import (
    HEIGHT_STEP_RADII, HEX_ELEV, HexGeom, hash_noise01
)
from .render_cache import cached
from .way import HEX_TILE_RADIUS

# --- Camera / projection -----------------------------------------------------
YAW = np.deg2rad(45.0)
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


def hex_plan_clip(wx: np.ndarray, wy: np.ndarray,
                  radius: float = HEX_TILE_RADIUS,
                  slack: float = 0.5 / 128.0) -> np.ndarray:
    """Boolean mask: which (world_x, world_y) pixels lie inside the
    flat-top hex of the given radius.

    Half-plane constraints from the 6 edges (R = radius, s = √3):
      |y| ≤ s·R/2                     (N / S edges)
      s·|x| + |y| ≤ s·R               (NE / SE / NW / SW edges)

    Used as a per-pixel clip for hex bespoke output so a 3D scene's
    ground footprint can't extend past the tile silhouette.  `slack`
    is half a screen-pixel of tolerance so corner pixels exactly on
    the silhouette aren't punched out by integer rounding.
    """
    s = math.sqrt(3.0)
    abs_x = np.abs(wx)
    abs_y = np.abs(wy)
    return (abs_y <= s * radius / 2.0 + slack) & \
           (s * abs_x + abs_y <= s * radius + 2.0 * slack)


def world_to_screen_hex(p, geom: HexGeom, anchor_y=None):
    """`hex_view` with world z=0 at cell-y `anchor_y`, by default the
    tile's `mid_y` (right for ground-level assets)."""
    base_y = geom.mid_y if anchor_y is None else anchor_y
    return hex_view(geom).screen(p, geom.w / 2.0, base_y)


# --- Rasterizer --------------------------------------------------------------
def quad_normal(verts):
    """Of its two diagonals, so a triangle is a quad with any corner
    doubled."""
    n = cross(np.subtract(verts[2], verts[0]),
              np.subtract(verts[3], verts[1]))
    return unit(n) if n.any() else np.array([0.0, 0.0, 1.0])


def _triangle_coverage(verts_screen, H, W):
    """The pixels of an `H` x `W` raster a screen triangle covers:
    `(y_min, x_min, (w0, w1, w2), inside, depth)` over its bounding box,
    with pixel centres at `+ 0.5`, or None when it covers none."""
    xs, ys, zs = verts_screen[:, 0], verts_screen[:, 1], verts_screen[:, 2]
    x_min = max(int(np.floor(xs.min())), 0)
    x_max = min(int(np.ceil(xs.max())), W - 1)
    y_min = max(int(np.floor(ys.min())), 0)
    y_max = min(int(np.ceil(ys.max())), H - 1)
    if x_max < x_min or y_max < y_min:
        return None
    x0, y0 = xs[0], ys[0]
    x1, y1 = xs[1], ys[1]
    x2, y2 = xs[2], ys[2]
    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    if abs(denom) < 1e-9:
        return None
    py = np.arange(y_min, y_max + 1, dtype=np.float32)[:, None] + 0.5
    px = np.arange(x_min, x_max + 1, dtype=np.float32)[None, :] + 0.5
    w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / denom
    w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / denom
    w2 = 1.0 - w0 - w1
    inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
    z = w0 * zs[0] + w1 * zs[1] + w2 * zs[2]
    return y_min, x_min, (w0, w1, w2), inside, z


def _fragments(zbuf, sq, wq, tri, *, ss=1, row0=0, dither_keep=1.0,
               keep_plan=None, plan=None, shader=None, zfull=None):
    """Draw triangle `tri` of a quad into `zbuf`; return the samples it
    wins, `(gy, gx, weights, world, rgb)`, or None.  `sq` and `wq` are
    the quad's corners on screen, in samples (`ss` to a pixel, from
    sample row `row0`), and in the world.  `rgb` is None for the quad's
    own colour, else its `shader`'s (see `Model.add_quad`).  The plan
    clip `keep_plan` works in the world, so a part lifted over the tile
    keeps its overshoot; `plan` are the quad's corners for it, if not
    `wq` (`_hex_frame`).  Dither and shader work on output pixels, so
    their grain is the same at any `ss`.  `zfull`, if given, takes the
    depth of every sample the triangle covers, unclipped."""
    cov = _triangle_coverage(sq[list(tri)], *zbuf.shape)
    if cov is None:
        return None
    y0, x0, (w0, w1, w2), inside, z = cov
    sl = (slice(y0, y0 + z.shape[0]), slice(x0, x0 + z.shape[1]))
    if zfull is not None:
        np.maximum(zfull[sl], np.where(inside, z, -np.inf), out=zfull[sl])
    iy, ix = np.nonzero(inside & (z > zbuf[sl]))
    if not len(iy):
        return None
    weights = tuple(w[iy, ix] for w in (w0, w1, w2))

    def at(corners):
        a, b, c = (corners[i] for i in tri)
        w0, w1, w2 = weights
        return [w0 * a[k] + w1 * b[k] + w2 * c[k] for k in range(3)]

    def only(keep):
        nonlocal iy, ix, weights, world
        iy, ix = iy[keep], ix[keep]
        weights = tuple(w[keep] for w in weights)
        world = [p[keep] for p in world]
    world = at(wq)
    if keep_plan is not None:
        only(keep_plan(*(world if plan is None else at(plan))[:2]))
        if not len(iy):
            return None
    if dither_keep < 1.0:
        # Position-deterministic punch-through, the pak128 ballast grain.
        only(hash_noise01(((ix + x0) // ss).astype(np.uint32),
                          ((iy + y0 + row0) // ss).astype(np.uint32))
             < dither_keep)
    rgb = None
    if shader is not None:
        wx, wy, wz = world
        args = (wx, wy, (ix + x0) // ss, (iy + y0 + row0) // ss)
        if getattr(shader, "wants_z", False):
            args += (wz,)
        rgb, keep = shader(*args)
        rgb = rgb[keep]
        only(keep)
    zbuf[sl][iy, ix] = z[iy, ix]
    return iy + y0, ix + x0, weights, np.stack(world, -1), rgb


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
        return {"verts": np.asarray(self.verts, dtype=np.float64),
                "quads": self.quads}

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
        plan-view world position `(wx, wy)` and the cell pixel `(sx,
        sy)` of every covered pixel (1-D arrays) and returns `(rgb,
        keep)` — an `(n, 3)` float colour before lighting and a bool
        mask of the pixels to draw.  Flat painted surfaces (road
        bands, markings) use it instead of one slab per band.  A shader
        with a true `wants_z` attribute also gets the world height `wz`
        as a fifth argument, for patterns on walls (windows).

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
        turn = plan_turn(angle, pivot, to)
        spin = plan_turn(angle, (0, 0), (0, 0))
        back = plan_turn(-angle, to, pivot)

        def unturned(shader):
            def at(wx, wy, *rest):
                return shader(*back((wx, wy)), *rest)
            at.wants_z = getattr(shader, "wants_z", False)
            return at

        out = Model()
        out.verts = [turn(v) for v in self.verts]
        out.quads = [q[:7] + (None if q[7] is None else unturned(q[7]),
                              q[8],
                              None if q[9] is None else
                              [spin(n) for n in q[9]])
                     for q in self.quads]
        return out

    def add_box(self, p0, p1, color, layer="back", dither_keep=1.0):
        """Append the 5 outward-facing quads of a box (skips the bottom).

        p0, p1 are opposite corners; p0 < p1 component-wise. `layer`
        and `dither_keep` propagate to all 5 quads.
        """
        x0, y0, z0 = p0
        x1, y1, z1 = p1
        b = len(self.verts)
        self.verts.extend([
            (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
            (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
        ])
        self.quads.extend([
            (b + 4, b + 5, b + 6, b + 7, color, layer, dither_keep, None,
             None, None),  # top
            (b + 0, b + 1, b + 5, b + 4, color, layer, dither_keep, None,
             None, None),  # south (-y)
            (b + 2, b + 3, b + 7, b + 6, color, layer, dither_keep, None,
             None, None),  # north (+y)
            (b + 1, b + 2, b + 6, b + 5, color, layer, dither_keep, None,
             None, None),  # east  (+x)
            (b + 0, b + 4, b + 7, b + 3, color, layer, dither_keep, None,
             None, None),  # west  (-x)
        ])


# --- Lighting -----------------------------------------------------------------
@dataclass(frozen=True)
class Material:
    """How a surface takes light under `Lighting`: `gloss` adds a
    highlight towards the sun, broad for a low `shine`; `reflect` mixes
    in the sky the surface mirrors, by a Fresnel term that starts at
    `f0` seen head-on and rises to 1 at grazing angles.

    `glow` is the least light the surface takes, whichever way it faces
    and flat shading too: 1 for a lamp that is lit, less for a sign
    that has to be read on its dark side.

    `sheen` stands in for the highlight in flat shading: points of a
    curve from the cosine between a curved surface and the sun to a
    share of its light."""
    gloss: float = 0.0
    shine: float = 4.0
    reflect: float = 0.0
    f0: float = 0.04
    glow: float = 0.0
    sheen: tuple = ()


# In flat shading a streak on the side towards the sun and an edge nearly
# black on the other, as on pak128's tanks and vaults.
METAL = Material(gloss=0.65, shine=8.0, reflect=0.35, f0=0.5, sheen=(
    (-1.0, 0.45), (-0.35, 0.58), (0.0, 0.74), (0.3, 0.93), (0.42, 1.05),
    (0.5, 1.12), (0.6, 1.0), (1.0, 1.0)))
GLASS = Material(gloss=0.7, shine=24.0, reflect=0.8, f0=0.15)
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


# What a `HexCamera` lights with unless told otherwise: per pixel in a
# release build of the pak, else nothing, one flat shade per quad, which
# bakes in a fraction of the time and is what the repository holds.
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
    sun_dir: tuple = tuple(SUN_DIR)
    img_size: int = IMG_SIZE


@dataclass
class HexCamera:
    """Flat-top hex camera anchored to the engine's `HexGeom`.

    `anchor_y` is the cell-y where world z=0 lands; `None` defaults to
    `geom.mid_y` (correct for ground-level assets).
    """
    anchor_y: int | None = None
    ambient: float = 0.25
    sun_dir: tuple = tuple(HEX_SUN_DIR)
    geom: HexGeom = field(default_factory=HexGeom)
    # World (x, y) drawn at the cell centre and clipped to: the tile of
    # a multi-tile model.  `levels` stacks that many cells, each a
    # raster width higher, as the engine draws a building's heights.
    centre: tuple[float, float] = (0.0, 0.0)
    levels: int = 1
    # What lies below z = 0 is dug into the ground, and belongs to the
    # tile whose ground it is seen through.  Else it hangs below the
    # image's plane, like a bridge's pillar, and stays on its own tile.
    dug: bool = False
    lighting: Lighting | None = LIGHTING


@dataclass
class SpriteCamera:
    """The hex view of an object that moves: not cut to a tile, the
    middle of the tile at `(cx, cy)` of a cell `size` square, and always
    flat, since the engine knows player colours and lamps by their exact
    RGB (`special_colours.py`)."""
    size: int = IMG_SIZE
    cx: float = IMG_SIZE / 2
    cy: float = SCREEN_CENTER_Y_GROUND
    ambient: float = 0.25
    sun_dir: tuple = tuple(HEX_SUN_DIR)


# --- Render -------------------------------------------------------------------
def face_shade(normal, ambient: float = HexCamera.ambient,
               sun=HEX_SUN_DIR):
    """Factor `render` lights a face of this normal by, flat shading;
    a shader that picks the colours the player should see divides it out."""
    return ambient + (1.0 - ambient) * max(0.0, -dot(sun, normal))


def _sheen(material: Material | None, normals, sun) -> float:
    """What `material.sheen` makes of the light on a facet of a curved
    surface; its lid is as bright as any other roof."""
    if normals is None or not (material and material.sheen):
        return 1.0
    n = unit(np.mean(normals, axis=0))
    k = np.interp(-dot(sun, n), *zip(*material.sheen))
    return float(k + (1.0 - k) * max(n[2], 0.0) ** 6)


def _hex_frame(camera: HexCamera, plan_keep=None):
    """Where a hex camera draws: output `(w, h)`, `levels` cells
    stacked; world to screen, and back from a screen point to the
    ground `z = 0` under it; the plan clip, the tile of
    `camera.centre` and `plan_keep`; and the corners of a quad to try it
    at, for a `dug` camera those it is seen through on the ground."""
    geom = camera.geom
    lift = (camera.levels - 1) * geom.w
    anchor_y = (geom.mid_y if camera.anchor_y is None
                else camera.anchor_y) + lift
    centre = np.array([*camera.centre, 0.0])
    view = hex_view(geom)

    def project(wq):
        return view.screen(wq - centre, geom.w / 2.0, anchor_y)

    def unproject(sx, sy):
        r = HEX_TILE_RADIUS
        return ((sx - geom.w / 2.0) * (2.0 * r / geom.w) + centre[0],
                (anchor_y - sy) * (2.0 * r * np.sqrt(3.0) / geom.w)
                + centre[1])

    def keep_plan(wx, wy):
        keep = hex_plan_clip(wx - centre[0], wy - centre[1])
        return keep if plan_keep is None else keep & plan_keep(wx, wy)

    ray = view.to_camera()

    def plan(wq):
        if camera.dug:
            return wq - np.minimum(wq[:, 2:], 0.0) * (ray / ray[2])
        return None
    return (geom.w, geom.h + lift), project, unproject, keep_plan, plan


@cached
def render(model: Model, camera, *, layer_filter=None, plan_keep=None,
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
    occlusion the model throws, in translucent pixels.
    """
    quads = [q for q in model.quads
             if layer_filter is None or q[5] in (layer_filter, GROUND)]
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


def _in_frame(quads, screen, w, h):
    """The quads that reach into a `w` by `h` image, the vertices being
    at `screen`: of a building of many tiles most miss any one of them."""
    if not quads:
        return quads
    corners = screen[np.array([q[:4] for q in quads])][..., :2]
    keep = ((corners.max(1) >= -1) & (corners.min(1) <= (w + 1, h + 1))).all(1)
    return [q for q, k in zip(quads, keep) if k]


def _render_flat(model: Model, quads, camera, plan_keep) -> np.ndarray:
    """One shade per quad, `face_shade` of its normal or its `glow`,
    times the `sheen` of a curved one."""
    keep_plan, plan = None, lambda wq: None
    if isinstance(camera, HexCamera):
        (out_w, out_h), project, _, keep_plan, plan = _hex_frame(
            camera, plan_keep)
    elif isinstance(camera, SquareCamera):
        out_w = out_h = camera.img_size

        def project(wq):
            return world_to_screen(wq, screen_center_y=camera.screen_center_y)
    elif isinstance(camera, SpriteCamera):
        out_w = out_h = camera.size
        view = hex_view(HexGeom())

        def project(wq):
            return view.screen(wq, camera.cx, camera.cy)
    else:
        raise TypeError(f"unknown camera type: {type(camera).__name__}")
    sun = unit(camera.sun_dir)
    # An empty model has no rows to tell the shape by.
    verts = np.asarray(model.verts, dtype=np.float64).reshape(-1, 3)
    rgba = np.zeros((out_h, out_w, 4), dtype=np.uint8)
    zbuf = np.full((out_h, out_w), -np.inf, dtype=np.float32)
    screen = project(verts)
    for *corners, color, layer, dither_keep, shader, material, nrm \
            in _in_frame(quads, screen, out_w, out_h):
        wq, sq = verts[corners], screen[corners]
        shade = max(face_shade(quad_normal(wq), camera.ambient, sun),
                    material.glow if material else 0.0)
        shade *= _sheen(material, nrm, sun)
        c = _shown(np.array(color) * shade)
        for tri in ((0, 1, 2), (0, 2, 3)):
            f = _fragments(zbuf, sq, wq, tri, dither_keep=dither_keep,
                           keep_plan=None if layer == GROUND else keep_plan,
                           plan=plan(wq), shader=shader)
            if f is None:
                continue
            gy, gx, _, _, rgb = f
            if layer == GROUND:
                rgba[gy, gx] = 0
                continue
            rgba[gy, gx, :3] = c if rgb is None else _shown(rgb * shade)
            rgba[gy, gx, 3] = 255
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


class _ShadowMap:
    """The model seen from the sun: over each texel of a plane facing
    it, how far towards the sun the nearest surface reaches.  Unlike
    the heightfield it keeps what hangs over open space, so an eave
    shades only the strip of wall the sun cannot reach under it."""

    def __init__(self, model: Model, to_sun, cell: float):
        self.d = np.asarray(to_sun, np.float64)
        self.u = unit(np.cross(self.d, (0.0, 0.0, 1.0)))
        self.w = np.cross(self.u, self.d)
        verts = np.asarray(model.verts, dtype=np.float64)
        uw = self._plan(verts)
        self.origin = uw.min(0) - 0.1
        self.cell = cell
        w, h = (np.ceil((uw.max(0) + 0.1 - self.origin) / cell)
                ).astype(int) + 1
        self.near = np.full((h, w), -np.inf, dtype=np.float32)
        plan = np.concatenate([(uw - self.origin) / cell,
                               self._depth(verts)[:, None]], -1)
        for q in model.quads:
            for tri in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
                cov = _triangle_coverage(plan[list(tri)], h, w)
                if cov is None:
                    continue
                y0, x0, _, inside, z = cov
                region = self.near[y0:y0 + z.shape[0], x0:x0 + z.shape[1]]
                np.maximum(region, np.where(inside, z, -np.inf), out=region)

    def _plan(self, p):
        return np.stack([_dot3(p, self.u), _dot3(p, self.w)], -1)

    def _depth(self, p):
        return _dot3(p, self.d)

    def lit(self, p, n, jitter, reach=np.inf):
        """1 where world points `p` (normals `n`) see the light, less
        where the model hides it: 0, or, what hides it counting less
        the further it is, `gap / reach`.  Each point looks the map up
        `jitter` aside, a point of the unit disc scaled to `BLUR_TEXELS`
        texels, so a shadow edge blurs over as many texels in any map."""
        q = p + n * 0.015
        uw = np.floor((self._plan(q) + jitter * (BLUR_TEXELS * self.cell)
                       - self.origin) / self.cell).astype(int)
        h, w = self.near.shape
        on = (uw[:, 0] >= 0) & (uw[:, 0] < w) & (uw[:, 1] >= 0) & (uw[:, 1] < h)
        near = np.full(len(q), -np.inf, np.float32)
        near[on] = self.near[uw[on, 1], uw[on, 0]]
        gap = near - self._depth(q)
        return np.where(gap > 0.01, np.clip(gap, 0, reach) / reach, 1.0
                        ).astype(np.float32)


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


def _shift(a, dy, dx, fill):
    """`a` moved by `(dy, dx)` samples, `fill` where nothing moved in."""
    out = np.full_like(a, fill)
    H, W = a.shape[:2]
    out[max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = \
        a[max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)]
    return out


def _edges(drawn, pos, nrm, zbuf, behind, d):
    """Per sample, `(convex, outline)`: how sharply the surface turns
    away (positive, an outer edge) or in (negative, an inner crease)
    against the samples `d` away, and the share of them that lie far
    behind it.  `behind` is the depth of what each sample shows, the
    model unclipped or else the engine's ground, so neither the cut
    where a tile's prism ends nor a surface meeting the ground of the
    next tile is an outline, while what stands above the ground is."""
    convex = np.zeros(drawn.shape, np.float32)
    outline = np.zeros(drawn.shape, np.float32)
    # What shows only where the tile's prism ends is inside the model.
    outer = drawn & (behind < zbuf + 0.01)
    for dy, dx in ((0, d), (0, -d), (d, 0), (-d, 0)):
        both = outer & _shift(outer, dy, dx, False)
        turn = 1.0 - _dot3(nrm, _shift(nrm, dy, dx, 0.0))
        plane = _dot3(_shift(pos, dy, dx, 0.0) - pos, nrm)
        sign = np.where(plane < -0.002, 1.0, np.where(plane > 0.002, -1.0, 0))
        convex += np.where(both, turn * sign, 0.0)
        # Past the border of the image is not nothing: +inf, never a gap.
        outline += drawn & (_shift(behind, dy, dx, np.inf) < zbuf - 0.15)
    return convex, outline / 4.0


def _render_lit(model: Model, quads, camera: HexCamera, plan_keep,
                ground: bool) -> np.ndarray:
    """Per-pixel `camera.lighting`.  With `ground`, the open ground at
    `z = 0` is a surface of the same pass: its samples take the same
    light, and what that light lacks of the open sky's comes out as the
    alpha of a translucent `SHADOW_INK` over the engine's ground."""
    lit = camera.lighting
    ss = lit.supersample
    if ss % 2 == 0:
        raise ValueError("supersample must be odd: the centre sample "
                         "decides whether a pixel is drawn")
    geom = camera.geom
    (out_w, out_h), project, unproject, keep_plan, plan = _hex_frame(
        camera, plan_keep)
    verts = np.asarray(model.verts, dtype=np.float64)
    # Sample rows from `r0` down only, the model's top to the bottom
    # cell's ground: the cells of a stack are mostly empty.
    screen = project(verts)
    r0 = int(np.clip(np.floor(screen[:, 1].min()) - 1, 0,
                     out_h - geom.h)) * ss
    H, W = out_h * ss - r0, out_w * ss
    zbuf = np.full((H, W), -np.inf, dtype=np.float32)
    zfull = np.full((H, W), -np.inf, dtype=np.float32)
    pos = np.zeros((H, W, 3), np.float32)
    nrm = np.zeros((H, W, 3), np.float32)
    base = np.zeros((H, W, 3), np.float32)
    # gloss, shine, reflect, f0, glow
    mat = np.zeros((H, W, 5), np.float32)
    ground_hit = np.zeros((H, W), bool)

    for *corners, color, layer, dither_keep, shader, material, normals \
            in _in_frame(quads, screen, out_w, out_h):
        wq, sq = verts[corners], screen[corners]
        sq[:, :2] *= ss
        sq[:, 1] -= r0
        vn = (np.tile(quad_normal(wq), (4, 1)) if normals is None
              else np.asarray(normals, dtype=np.float64))
        lit_by = material or Material()
        m = (lit_by.gloss, lit_by.shine, lit_by.reflect, lit_by.f0,
             lit_by.glow)
        for tri in ((0, 1, 2), (0, 2, 3)):
            f = _fragments(zbuf, sq, wq, tri, ss=ss, row0=r0,
                           dither_keep=dither_keep,
                           keep_plan=None if layer == GROUND else keep_plan,
                           plan=plan(wq), shader=shader, zfull=zfull)
            if f is None:
                continue
            gy, gx, (w0, w1, w2), world, rgb = f
            n = (w0[:, None] * vn[tri[0]] + w1[:, None] * vn[tri[1]]
                 + w2[:, None] * vn[tri[2]])
            pos[gy, gx] = world
            nrm[gy, gx] = n / np.sqrt(_dot3(n, n))[:, None]
            base[gy, gx] = color if rgb is None else rgb
            mat[gy, gx] = m
            ground_hit[gy, gx] = layer == GROUND

    drawn = np.isfinite(zbuf) & ~ground_hit
    gy, gx = np.mgrid[r0:r0 + H, 0:W]
    wx, wy = unproject((gx + 0.5) / ss, (gy + 0.5) / ss)
    ground_z = project(np.stack([wx, wy, np.zeros_like(wx)], -1))[..., 2]
    behind = np.where(np.isfinite(zfull), zfull, ground_z)
    open_ground = np.zeros_like(drawn)
    if ground:
        open_ground = ~drawn & keep_plan(wx, wy)
        pos[open_ground] = np.stack([wx[open_ground], wy[open_ground],
                                     np.zeros(open_ground.sum())], -1)
        nrm[open_ground] = (0.0, 0.0, 1.0)

    # Each sample of a pixel looks the shadow maps up at its own point of
    # the disc, the spiral turned by a hash of the pixel so neighbours do
    # not band.
    disc = _soft_offsets(ss * ss)
    turn = (hash_noise01((gx // ss).astype(np.uint32),
                         (gy // ss).astype(np.uint32)) * ss * ss).astype(int)
    jitter = disc[((gy % ss) * ss + gx % ss + turn) % (ss * ss)]
    to_sun = -unit(camera.sun_dir)
    amb = camera.ambient
    sun_rgb = np.array(SUN_LIGHT, np.float32)
    iy, ix = np.nonzero(drawn | open_ground)
    p, n = pos[iy, ix], nrm[iy, ix]
    sunlit = 1.0 - lit.shadow * (1.0 - _shadow_map(model, to_sun).lit(
        p, n, jitter[iy, ix]))
    diffuse = np.maximum(0.0, _dot3(n, to_sun.astype(np.float32)))
    sky_vis = _sky_visibility(model, p, n, jitter[iy, ix])
    up = (0.5 + 0.5 * n[:, 2])[:, None]
    light = (amb * (1.0 - lit.occlusion * (1.0 - sky_vis)))[:, None] \
        * (up * np.array(SKY_LIGHT, np.float32)
           + (1 - up) * np.array(BOUNCE_LIGHT, np.float32)) \
        + ((1.0 - amb) * diffuse * sunlit)[:, None] * sun_rgb
    surf = drawn[iy, ix]

    # A surface: the light on its colour, the sky it mirrors as far as it
    # sees it, and the sun's highlight; then the accents of its edges.
    sy, sx, n = iy[surf], ix[surf], n[surf]
    g, shine, reflect, f0, glow = (mat[sy, sx, k] for k in range(5))
    view = hex_view(geom).to_camera()
    half = unit(to_sun + view).astype(np.float32)
    view = view.astype(np.float32)
    spec = g * _schlick_pow(np.maximum(0.0, _dot3(n, half)), shine)
    nv = np.clip(_dot3(n, view), 0, 1)
    mirror = 2.0 * nv[:, None] * n - view
    m = 1.0 - nv
    fresnel = f0 + (1.0 - f0) * (m * m) * (m * m) * m
    k = (reflect * fresnel * sky_vis[surf])[:, None]
    shaded = np.zeros((H, W, 3), np.float32)
    shaded[sy, sx] = base[sy, sx] * np.maximum(light[surf], glow[:, None]) \
        * (1.0 - k) \
        + _sky(mirror[:, 2]) * k \
        + (255.0 * spec * sunlit[surf])[:, None] * sun_rgb
    convex, outline = _edges(drawn, pos, nrm, zbuf, behind, ss)
    shaded *= (1.0 + lit.edges * (0.3 * np.clip(convex, 0, 1)
                                  - 0.25 * np.clip(-convex, 0, 1)
                                  - 0.18 * np.minimum(2 * outline, 1))
               )[..., None]

    # A pixel averages its drawn samples; its centre sample says whether
    # it is drawn.
    out = np.zeros((out_h, out_w, 4), np.uint8)
    sub = out[r0 // ss:]
    oh = H // ss
    keep = drawn[ss // 2::ss, ss // 2::ss]
    cover = drawn.reshape(oh, ss, out_w, ss).astype(np.float32)
    total = (shaded.reshape(oh, ss, out_w, ss, 3)
             * cover[..., None]).sum((1, 3))
    count = cover.sum((1, 3))
    sub[keep, :3] = _tone(total[keep] / count[keep, None]).round().clip(0, 255)
    sub[keep, 3] = 255

    # Open ground: the share of the open sky's light on flat ground it
    # lacks, by green, which every light carries as 1.
    sky_ground = amb + (1.0 - amb) * float(to_sun[2])
    dark = np.zeros((H, W), np.float32)
    dark[iy[~surf], ix[~surf]] = 1.0 - light[~surf, 1] / sky_ground
    alpha = dark.reshape(oh, ss, out_w, ss).sum((1, 3)) / (ss * ss)
    shade = ~keep & (alpha >= 1.0 / 32)
    sub[shade, :3] = np.array(SHADOW_INK).astype(np.uint8)
    sub[shade, 3] = (255.0 * alpha[shade]).round().clip(0, 255)
    return out
