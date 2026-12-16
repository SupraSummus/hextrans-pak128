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
- `render(model, camera, layer_filter=…, out_path=…)` dispatches on
  camera type and emits one RGBA buffer per call.  Multi-projection
  baking is a model built once + multiple `render` calls with
  different cameras.

Usage in a scene file:

    from tools.threed.render import Model, SquareCamera, HexCamera, render
    m = Model()
    m.add_box((-0.5,-0.2,0), (0.5,0.2,0.05), (130,95,60))
    ...
    render(m, SquareCamera(screen_center_y=64), out_path="out.png")
    render(m, HexCamera(),                       out_path="out_hex.png")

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
  screen-up.  Anchored to the engine's `HexGeom` (`tools/threed/hex_synth.py`,
  mirroring `synth_geometry.h`): the world hex of radius `HEX_TILE_RADIUS`
  maps onto the engine's W-wide × W/2-tall flat-top silhouette so a 3D
  scene shares one geometry source with the parametric ground bakers.
- Sun: 60 deg above horizon from the bottom-left corner of the screen
  (pak128 standard, see devdocs/128painting.txt): south in the square
  camera's world (`SUN_DIR`), south-west in the hex camera's
  (`HEX_SUN_DIR`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .hex_synth import (
    DEFAULT_W, HEIGHT_STEP, HexGeom, hash_noise01, hex_height_raster_scale_y
)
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
# corner of the screen, is south-west in the world, as the engine lights
# its hex ground from (`hex_synth.LIGHT`).  Same height as `SUN_DIR`, so
# a flat top takes the same light.  From due south it would stand behind
# the camera, every shadow hidden behind what casts it.
HEX_SUN_DIR = unit([
    float(np.cos(np.deg2rad(60.0)) * np.sqrt(0.5)),
    float(np.cos(np.deg2rad(60.0)) * np.sqrt(0.5)),
    -float(np.sin(np.deg2rad(60.0))),
])


def world_to_screen(p, screen_center_y=SCREEN_CENTER_Y_GROUND):
    p = np.asarray(p, dtype=np.float64)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    cy, sy = np.cos(-YAW), np.sin(-YAW)
    x1 = cy * x - sy * y
    y1 = sy * x + cy * y
    z1 = z
    a = -(np.pi / 2.0 - ELEV)
    ca, sa = np.cos(a), np.sin(a)
    x2 = x1
    y2 = ca * y1 - sa * z1
    z2 = sa * y1 + ca * z1
    sx = SCREEN_CENTER_X + x2 * PIXELS_PER_UNIT
    sy_screen = screen_center_y - y2 * PIXELS_PER_UNIT
    return np.stack([sx, sy_screen, z2], axis=-1)


# --- Hex projection ----------------------------------------------------------
# Anchored to `HexGeom` (mirror of `synth_geometry.h`).  The world hex
# has corners at radius `HEX_TILE_RADIUS` from origin (R = 1.0 by
# default — see way.py for why).  Projection maps world (R, 0) → screen
# (W-1, mid_y) and (R/2, R·√3/2) → (3u, top_y), so x-scale =
# W/(2R) per world unit and y-scale = W/(2R·√3) per world unit (so the
# hex's y-extent ±R·√3/2 maps to screen-y ± W/4 = ±u).
#
# z-lift uses the same scale as square dimetric (PIXELS_PER_UNIT) so a
# given 3D part has a comparable on-screen height in both projections.
# The engine's terrain `lift = W/8 per height_step` is for ground-corner
# elevation in HEIGHT_STEP units; bespoke 3D scenes use the world-unit
# convention and need an absolute px/world_z scale, which we share with
# square dimetric.
HEX_Z_SCALE = PIXELS_PER_UNIT


def engine_z_per_step(height_step: int = 1, w: int = DEFAULT_W) -> float:
    """World-z value whose hex projection lifts the screen by `height_step`
    engine height steps.  A bespoke render that wants its sloped sprite
    to align with the engine's ground rendering tilts world-z by this
    amount across one height-step's worth of slope.  Engine callers
    pass `z * TILE_HEIGHT_STEP` into `hex_height_raster_scale_y` (see
    `display/viewport.cc`); we mirror that here — a height_step of 1
    is `HEIGHT_STEP` raster units, ~16 px lift at W=128.
    """
    return hex_height_raster_scale_y(height_step * HEIGHT_STEP, w) / HEX_Z_SCALE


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
    p = np.asarray(p, dtype=np.float64)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    # World hex has corners at radius `HEX_TILE_RADIUS`; map them onto
    # the engine's flat-tile screen vertices.  x scales so x=±R lands
    # at sx=0 / sx=w-1 (W / E corners); y compresses by 1/√3 so the
    # NE/SE corners at world y=±R·√3/2 land at top_y / bot_y.  z lifts
    # up the screen using the same px-per-world-unit as square dimetric
    # so deck heights project to comparable on-screen heights.
    # `anchor_y` is the cell-y where world z=0 lands; defaults to the
    # tile's mid_y (correct for ground-level assets).
    base_y = geom.mid_y if anchor_y is None else anchor_y
    sx = geom.w / 2.0 + x * (geom.w / (2.0 * HEX_TILE_RADIUS))
    sy = base_y - y * (geom.w / (2.0 * HEX_TILE_RADIUS * np.sqrt(3.0))) \
                - z * HEX_Z_SCALE
    # Depth: +y (further north in world) is further from the camera; +z
    # is closer (sits on top).  Match this to the y-ordering screen so
    # painter's-algorithm via z-buffer works for tilted quads.
    depth = -y + z * 0.001  # tiebreak toward higher z
    return np.stack([sx, sy, depth], axis=-1)


# --- Rasterizer --------------------------------------------------------------
def _quad_normal(verts):
    a = verts[1] - verts[0]
    b = verts[3] - verts[0]
    n = np.cross(a, b)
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
    py, px = np.mgrid[y_min:y_max + 1, x_min:x_max + 1].astype(np.float32) + 0.5
    w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / denom
    w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / denom
    w2 = 1.0 - w0 - w1
    inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
    z = w0 * zs[0] + w1 * zs[1] + w2 * zs[2]
    return y_min, x_min, (w0, w1, w2), inside, z


def _draw_triangle(rgba, zbuf, verts_screen, color, dither_keep=1.0,
                   world_xy=None, plan_clip=None, shader=None, shade=1.0,
                   world_z=None):
    cov = _triangle_coverage(verts_screen, *rgba.shape[:2])
    if cov is None:
        return
    y_min, x_min, (w0, w1, w2), inside, z = cov
    y_max, x_max = y_min + z.shape[0] - 1, x_min + z.shape[1] - 1
    region_z = zbuf[y_min:y_max + 1, x_min:x_max + 1]
    region_rgba = rgba[y_min:y_max + 1, x_min:x_max + 1]
    write = inside & (z > region_z)
    if dither_keep < 1.0:
        # Position-deterministic punch-through: keep only pixels whose
        # `hash_noise01(sx, sy) < dither_keep`.  Reused across square
        # and hex output so the ballast grain stays byte-stable.
        ix = np.mgrid[y_min:y_max + 1, x_min:x_max + 1][1]
        iy = np.mgrid[y_min:y_max + 1, x_min:x_max + 1][0]
        keep_mask = hash_noise01(ix.astype(np.uint32),
                                 iy.astype(np.uint32)) < dither_keep
        write = write & keep_mask
    if world_xy is not None and (plan_clip is not None or shader is not None):
        wx0, wy0 = world_xy[0]
        wx1, wy1 = world_xy[1]
        wx2, wy2 = world_xy[2]
        wx = w0 * wx0 + w1 * wx1 + w2 * wx2
        wy = w0 * wy0 + w1 * wy1 + w2 * wy2
        wants_z = getattr(shader, "wants_z", False)
        if wants_z:
            wz = (w0 * world_z[0] + w1 * world_z[1] + w2 * world_z[2])
    if plan_clip is not None and world_xy is not None:
        # Clip in world plan view, not screen — z-lifted geometry (rails
        # above ties) keeps its overshoot above the silhouette top while
        # pixels whose ground footprint lies outside the tile are dropped.
        write = write & plan_clip(wx, wy)
    if shader is not None:
        # Per-pixel colour from plan-view position (see `Model.add_quad`).
        iy, ix = np.nonzero(write)
        if wants_z:
            rgb, keep = shader(wx[iy, ix], wy[iy, ix], ix + x_min,
                               iy + y_min, wz[iy, ix])
        else:
            rgb, keep = shader(wx[iy, ix], wy[iy, ix],
                               ix + x_min, iy + y_min)
        iy, ix, rgb = iy[keep], ix[keep], rgb[keep]
        region_z[iy, ix] = z[iy, ix]
        region_rgba[iy, ix, :3] = (rgb * shade).clip(0, 255).astype(np.uint8)
        region_rgba[iy, ix, 3] = 255
        return
    region_z[write] = z[write]
    region_rgba[write, 0] = color[0]
    region_rgba[write, 1] = color[1]
    region_rgba[write, 2] = color[2]
    region_rgba[write, 3] = 255


# --- Model --------------------------------------------------------------------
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

    def add_quad(self, points, color, layer="back", dither_keep=1.0,
                 shader=None, *, material=None, normals=None):
        """Append a quad given 4 world-space points (CCW from outside).

        `layer` tags which sheet entry the quad belongs to ("back" /
        "front" for pak128 bridge slicing). See `render(layer_filter)`.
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
        surface) are read by `Lighting` only; flat shading ignores them.
        """
        base = len(self.verts)
        self.verts.extend(map(tuple, points))
        self.quads.append(
            (base, base + 1, base + 2, base + 3, color, layer, dither_keep,
             shader, material, normals)
        )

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
    highlight towards the sun, broad for a low `shine`."""
    gloss: float = 0.0
    shine: float = 4.0


METAL = Material(gloss=0.5, shine=4.0)
GLASS = Material(gloss=0.6, shine=12.0)


@dataclass(frozen=True)
class Lighting:
    """Per-pixel lighting for a `HexCamera`, in place of one flat shade
    per quad.  The cell is drawn `supersample` times finer and averaged
    down, edges between surfaces blending; whether a pixel is drawn at
    all is its centre sample's call, so a silhouette stays hard against
    the key colour and the tiles of a multi-tile model still meet
    without seams.  Shadows and ambient occlusion are read off a
    heightfield of the whole model (`_heightfield`), so a part casts
    onto the tiles round it; what hangs over open ground shades all of
    it below.

    Opt-in: a bake that leaves `HexCamera.lighting` unset keeps its
    flat shading and its bytes."""
    supersample: int = 3
    shadow: float = 0.6         # share of the sun a shadow takes away
    occlusion: float = 0.45     # darkest ambient in a corner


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
    lighting: Lighting | None = None


# --- Render -------------------------------------------------------------------
def face_shade(normal, ambient: float = HexCamera.ambient,
               sun=HEX_SUN_DIR):
    """Factor `render` lights a face of this normal by, flat shading;
    a shader that picks the colours the player should see divides it out."""
    return ambient + (1.0 - ambient) * max(0.0, -dot(sun, normal))


def render(model: Model, camera, *, layer_filter=None, plan_keep=None,
           out_path=None) -> np.ndarray:
    """Render `model` through `camera`; return an `(h, w, 4)` uint8 RGBA
    buffer and optionally save it as `out_path`.  Output dimensions are
    set by the camera (`SquareCamera.img_size` square; hex `geom.w` ×
    `geom.h`).

    `layer_filter`: if not None, only quads whose layer matches are
    drawn — used to emit one PNG per pak128 sheet entry (Back vs.
    Front).  The depth buffer still considers only included quads, so
    occlusion within the slice is correct.

    `plan_keep`: hex only, world `(x, y)` arrays -> mask of the pixels
    to draw, on top of the tile clip; cuts a model on a vertical plane.
    """
    sun = unit(camera.sun_dir)
    if getattr(camera, "lighting", None) is not None:
        rgba = _render_lit(model, camera, sun, layer_filter, plan_keep)
        if out_path is not None:
            Image.fromarray(rgba, mode="RGBA").save(out_path)
        return rgba

    if isinstance(camera, HexCamera):
        geom = camera.geom
        lift = (camera.levels - 1) * geom.w
        out_w, out_h = geom.w, geom.h + lift
        anchor_y = (geom.mid_y if camera.anchor_y is None
                    else camera.anchor_y) + lift
        centre = np.array([*camera.centre, 0.0])
        def plan_clip(wx, wy):
            keep = hex_plan_clip(wx - centre[0], wy - centre[1])
            return keep if plan_keep is None else keep & plan_keep(wx, wy)
        def project(wq):
            return world_to_screen_hex(wq - centre, geom, anchor_y=anchor_y)
    elif isinstance(camera, SquareCamera):
        out_w = out_h = camera.img_size
        plan_clip = None
        def project(wq):
            return world_to_screen(wq, screen_center_y=camera.screen_center_y)
    else:
        raise TypeError(f"unknown camera type: {type(camera).__name__}")

    verts = np.asarray(model.verts, dtype=np.float64)
    rgba = np.zeros((out_h, out_w, 4), dtype=np.uint8)
    zbuf = np.full((out_h, out_w), -np.inf, dtype=np.float32)

    for v0, v1, v2, v3, color, layer, dither_keep, shader, *_ in model.quads:
        if layer_filter is not None and layer != layer_filter:
            continue
        wq = verts[[v0, v1, v2, v3]]
        shade = face_shade(_quad_normal(wq), camera.ambient, sun)
        c = (np.array(color) * shade).clip(0, 255).astype(np.uint8)
        sq = project(wq)
        world_xy = wq[:, :2]
        for i0, i1, i2 in [(0, 1, 2), (0, 2, 3)]:
            _draw_triangle(rgba, zbuf, sq[[i0, i1, i2]], c,
                           dither_keep=dither_keep,
                           world_xy=world_xy[[i0, i1, i2]],
                           plan_clip=plan_clip,
                           shader=shader, shade=shade,
                           world_z=wq[[i0, i1, i2], 2])

    if out_path is not None:
        Image.fromarray(rgba, mode="RGBA").save(out_path)
    return rgba


# --- Lit render ---------------------------------------------------------------
HF_CELL = 0.02      # heightfield cell, world units


class _Heightfield:
    """The top of a model seen from above: the highest `z` over each
    plan cell, 0 off the model."""

    def __init__(self, model: Model):
        verts = np.asarray(model.verts, dtype=np.float64)
        lo, hi = verts[:, :2].min(0) - 0.5, verts[:, :2].max(0) + 0.5
        self.origin = lo
        w, h = (np.ceil((hi - lo) / HF_CELL)).astype(int) + 1
        self.h = np.zeros((h, w), dtype=np.float32)
        top = np.full((h, w), -np.inf, dtype=np.float32)
        plan = np.stack([(verts[:, 0] - lo[0]) / HF_CELL,
                         (verts[:, 1] - lo[1]) / HF_CELL, verts[:, 2]], -1)
        for q in model.quads:
            for tri in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
                cov = _triangle_coverage(plan[list(tri)], h, w)
                if cov is None:
                    continue
                y0, x0, _, inside, z = cov
                region = top[y0:y0 + z.shape[0], x0:x0 + z.shape[1]]
                np.maximum(region, np.where(inside, z, -np.inf), out=region)
        self.h = np.maximum(top, 0.0)
        self.top = float(self.h.max())

    def at(self, x, y):
        ix = np.clip(((x - self.origin[0]) / HF_CELL).astype(int), 0,
                     self.h.shape[1] - 1)
        iy = np.clip(((y - self.origin[1]) / HF_CELL).astype(int), 0,
                     self.h.shape[0] - 1)
        return self.h[iy, ix]


def _heightfield(model: Model) -> _Heightfield:
    """`model`'s heightfield, kept on it while no quad is added, since
    each tile of a multi-tile model is rendered from the same one."""
    cached = getattr(model, "_hf", None)
    if cached is None or cached[0] != len(model.quads):
        model._hf = (len(model.quads), _Heightfield(model))
    return model._hf[1]


def _shadowed(hf, p, n, to_sun):
    """1 where the sun is hidden from world points `p` (normals `n`):
    march from just off the surface towards the sun and stop above the
    model's top."""
    flat = math.hypot(to_sun[0], to_sun[1])
    rise = to_sun[2] / flat
    dx, dy = to_sun[0] / flat, to_sun[1] / flat
    x = p[:, 0] + n[:, 0] * 2 * HF_CELL
    y = p[:, 1] + n[:, 1] * 2 * HF_CELL
    z = p[:, 2] + np.maximum(n[:, 2], 0) * 2 * HF_CELL + 0.005
    hit = np.zeros(len(p), bool)
    steps = int(max(hf.top - p[:, 2].min(), 0) / rise / HF_CELL) + 2
    for k in range(1, steps):
        d = k * HF_CELL
        hit |= hf.at(x + dx * d, y + dy * d) > z + rise * d
    return hit.astype(np.float32)


OCCLUSION_RADII = (0.04, 0.09, 0.16)
OCCLUSION_DIRS = [(math.cos(2 * math.pi * k / 8), math.sin(2 * math.pi * k / 8))
                  for k in range(8)]


def _occlusion(hf, p, n):
    """0 in the open to 1 in a deep corner: over directions round the
    point that leave its surface, how steeply the model rises nearby."""
    x = p[:, 0] + n[:, 0] * HF_CELL
    y = p[:, 1] + n[:, 1] * HF_CELL
    total = np.zeros(len(p), np.float32)
    weight = np.zeros(len(p), np.float32)
    for cx, cy in OCCLUSION_DIRS:
        w = (cx * n[:, 0] + cy * n[:, 1] > -0.3).astype(np.float32)
        worst = np.zeros(len(p), np.float32)
        for r in OCCLUSION_RADII:
            rise = (hf.at(x + cx * r, y + cy * r) - p[:, 2]) / r
            worst = np.maximum(worst, np.clip(rise, 0, 1.5) / 1.5)
        total += w * worst
        weight += w
    return total / np.maximum(weight, 1)


def _view_dir(geom: HexGeom):
    """Unit vector towards the hex camera: the world direction that
    projects onto a single screen point."""
    y_scale = geom.w / (2.0 * HEX_TILE_RADIUS * np.sqrt(3.0))
    return unit([0.0, -HEX_Z_SCALE / y_scale, 1.0])


def _render_lit(model: Model, camera: HexCamera, sun, layer_filter,
                plan_keep) -> np.ndarray:
    lit = camera.lighting
    ss = lit.supersample
    if ss % 2 == 0:
        raise ValueError("supersample must be odd: the centre sample "
                         "decides whether a pixel is drawn")
    geom = camera.geom
    lift = (camera.levels - 1) * geom.w
    out_w, out_h = geom.w, geom.h + lift
    anchor_y = (geom.mid_y if camera.anchor_y is None
                else camera.anchor_y) + lift
    centre = np.array([*camera.centre, 0.0])
    W, H = out_w * ss, out_h * ss

    verts = np.asarray(model.verts, dtype=np.float64)
    zbuf = np.full((H, W), -np.inf, dtype=np.float32)
    pos = np.zeros((H, W, 3), np.float32)
    nrm = np.zeros((H, W, 3), np.float32)
    base = np.zeros((H, W, 3), np.float32)
    gloss = np.zeros((H, W), np.float32)
    shine = np.ones((H, W), np.float32)

    for (v0, v1, v2, v3, color, layer, dither_keep, shader, material,
         normals) in (q if len(q) == 10 else (*q, None, None)
                      for q in model.quads):
        if layer_filter is not None and layer != layer_filter:
            continue
        wq = verts[[v0, v1, v2, v3]]
        sq = world_to_screen_hex(wq - centre, geom, anchor_y=anchor_y)
        sq[:, :2] *= ss
        vn = (np.tile(_quad_normal(wq), (4, 1)) if normals is None
              else np.asarray(normals, dtype=np.float64))
        for tri in ((0, 1, 2), (0, 2, 3)):
            cov = _triangle_coverage(sq[list(tri)], H, W)
            if cov is None:
                continue
            y0, x0, (w0, w1, w2), inside, z = cov
            sl = (slice(y0, y0 + z.shape[0]), slice(x0, x0 + z.shape[1]))
            write = inside & (z > zbuf[sl])
            a, b, c = (wq[i] for i in tri)
            wx = w0 * a[0] + w1 * b[0] + w2 * c[0]
            wy = w0 * a[1] + w1 * b[1] + w2 * c[1]
            wz = w0 * a[2] + w1 * b[2] + w2 * c[2]
            write &= hex_plan_clip(wx - centre[0], wy - centre[1])
            if plan_keep is not None:
                write &= plan_keep(wx, wy)
            iy, ix = np.nonzero(write)
            # Noise and dither keep the grain of the output pixel.
            cx, cy = (ix + x0) // ss, (iy + y0) // ss
            if dither_keep < 1.0:
                keep = hash_noise01(cx.astype(np.uint32),
                                    cy.astype(np.uint32)) < dither_keep
                iy, ix, cx, cy = iy[keep], ix[keep], cx[keep], cy[keep]
            if shader is not None:
                args = (wx[iy, ix], wy[iy, ix], cx, cy)
                if getattr(shader, "wants_z", False):
                    args += (wz[iy, ix],)
                rgb, keep = shader(*args)
                iy, ix, rgb = iy[keep], ix[keep], rgb[keep]
            else:
                rgb = np.array(color, np.float32)
            gy, gx = iy + y0, ix + x0
            zbuf[gy, gx] = z[iy, ix]
            pos[gy, gx] = np.stack([wx[iy, ix], wy[iy, ix], wz[iy, ix]], -1)
            na, nb, nc = (vn[i] for i in tri)
            n = (w0[iy, ix, None] * na + w1[iy, ix, None] * nb
                 + w2[iy, ix, None] * nc)
            nrm[gy, gx] = n / np.sqrt((n * n).sum(-1, keepdims=True))
            base[gy, gx] = rgb
            gloss[gy, gx] = material.gloss if material else 0.0
            shine[gy, gx] = material.shine if material else 1.0

    drawn = np.isfinite(zbuf)
    if not drawn.any():
        return np.zeros((out_h, out_w, 4), np.uint8)
    iy, ix = np.nonzero(drawn)
    p, n = pos[iy, ix], nrm[iy, ix]
    to_sun = -np.asarray(sun, np.float64)
    hf = _heightfield(model)
    sunlit = 1.0 - lit.shadow * _shadowed(hf, p, n, to_sun)
    diffuse = np.maximum(0.0, (n * to_sun.astype(np.float32)).sum(-1))
    ambient = camera.ambient * (1.0 - lit.occlusion * _occlusion(hf, p, n))
    half = unit(to_sun + _view_dir(geom)).astype(np.float32)
    spec = np.maximum(0.0, (n * half).sum(-1)) ** shine[iy, ix]
    light = ambient + (1.0 - camera.ambient) * diffuse * sunlit
    rgb = (base[iy, ix] * light[:, None]
           + 255.0 * gloss[iy, ix, None] * spec[:, None] * sunlit[:, None])

    shaded = np.zeros((H, W, 3), np.float32)
    shaded[iy, ix] = rgb
    # Average the drawn samples of each output pixel; the centre sample
    # says whether it is drawn.
    cover = drawn.reshape(out_h, ss, out_w, ss).astype(np.float32)
    total = (shaded.reshape(out_h, ss, out_w, ss, 3)
             * cover[..., None]).sum((1, 3))
    count = cover.sum((1, 3))
    out = np.zeros((out_h, out_w, 4), np.uint8)
    keep = drawn[ss // 2::ss, ss // 2::ss]
    out[keep, :3] = (total[keep] / count[keep, None]).round().clip(0, 255)
    out[keep, 3] = 255
    return out
