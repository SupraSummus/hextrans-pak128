"""Parts for factories, on top of `building_kit`.

Each takes a `Frame` and plan coordinates in it, so a part placed in
`RHOMBUS_FRAME` lands on the rhombus and one placed in a `side_frame`
turns with that wing.  Round parts (chimneys, silos, tanks, logs) are
polygons fine enough to read round at 128 px.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np

from .building import (
    footprint, layout_frame, layout_tile, layout_turn, tile_centre)
from .building_kit import (
    add_beam, bake_tiles, edit_dat, ground, plot_corners, preview,
    rewrite_images, set_layouts, speckle_shader, wall_quad)
from .hex_synth import HexGeom, hash_noise01
from .render import plan_turn, world_to_screen_hex
from .solids import (Frame, add_block, add_face, add_frustum, add_roof,
                     add_spheroid)

BRICK = (150, 72, 52)
SOOT = (46, 42, 40)
STEEL = (120, 124, 130)
YELLOW = (220, 180, 40)
BARK = (112, 80, 54)
CUT_WOOD = (204, 168, 112)
PLANK = (186, 150, 98)


# --- Ground -------------------------------------------------------------------

def ground_shader(base, *, grain=0.16, patches=()):
    """Plain ground with per-pixel grain; `patches` are `(frame, s, p,
    radius, colour)` discs painted over it with a ragged rim."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy):
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
        rgb = base * (1 - grain / 2 + grain * n)[:, None]
        for fr, s, p, r, colour in patches:
            ls, lp = fr.local(wx, wy)
            inside = np.hypot(ls - s, lp - p) < r * (0.85 + 0.3 * n)
            rgb[inside] = np.array(colour, float) * (0.9 + 0.2 * n[inside])[:, None]
        return rgb, np.ones(len(wx), bool)

    return shader


# --- Structures ---------------------------------------------------------------

def outside_plot(fr: Frame, half_s, half_p):
    """True at the plan points outside the plot of `fenced_plot`: there
    its images leave the ground uncovered.  A point on its rim is
    covered."""
    def outside(p):
        s, q = fr.local(*p)
        return abs(s) > half_s + 1e-6 or abs(q) > half_p + 1e-6
    return outside


def fenced_plot(model, fr: Frame, half_s, half_p, shader, dims, color):
    """Ground painted by `shader` on the rectangle `|s| <= half_s`,
    `|p| <= half_p` of `fr`, a fence just inside it.  The footprint
    round it stays empty and shows the engine's own ground; the bake
    leaves out the tiles it can (`bake_tiles`)."""
    ground(model, shader, dims=dims, outline=plot_corners(fr, half_s, half_p))
    fence_round(model, plot_corners(fr, half_s, half_p, inset=0.06), color)


def fence_round(model, corners, color, **kw):
    """`fence` closing the polygon of world plan `corners`."""
    fence(model, list(zip(corners, corners[1:] + corners[:1])), color, **kw)


def fence(model, edges, color, *, h=0.07, post_every=0.18):
    """Posts and two rails along `edges` (world plan point pairs)."""
    for (ax, ay), (bx, by) in edges:
        n = max(1, round(math.dist((ax, ay), (bx, by)) / post_every))
        for k in range(n + 1):
            t = k / n
            x, y = ax + (bx - ax) * t, ay + (by - ay) * t
            add_beam(model, (x, y, 0.0), (x, y, h), 0.016, color)
        for z in (h * 0.45, h * 0.9):
            add_beam(model, (ax, ay, z), (bx, by, z), 0.01, color)


def chimney(model, fr: Frame, s, p, h, *, r0=0.07, r1=0.05, color=BRICK):
    """Tapered round stack with a dark band at the top; returns the
    world point of its mouth, where smoke leaves."""
    add_frustum(model, fr, s, p, r0, r1, 0.0, h, color, n=12,
                side_shader=speckle_shader(color))
    add_frustum(model, fr, s, p, r1 * 1.15, r1 * 1.1, h - 0.05, h, SOOT,
                n=12)
    return fr.world(s, p, h)


def cylinder(model, fr: Frame, s, p, r, z0, z1, color, *, roof="flat",
             n=16, shader=None, dome=0.5, material=None):
    """Upright tank or silo; `roof` is `flat`, `cone` or `dome`, the
    dome `dome * r` high.  The side is brick or plaster grain unless a
    `shader` or a `material` (a steel tank) says otherwise."""
    if shader is None and material is None:
        shader = speckle_shader(color)
    add_frustum(model, fr, s, p, r, r, z0, z1, color, n=n,
                side_shader=shader, material=material)
    shade = tuple(int(c * 0.9) for c in color)
    if roof == "cone":
        add_frustum(model, fr, s, p, r * 1.03, 0.0, z1, z1 + r * 0.6, shade,
                    n=n, material=material)
    elif roof == "dome":
        add_spheroid(model, fr, s, p, z1, r, shade, rise=dome, dome=True,
                     rings=4, n=n, material=material)


def legs(model, fr: Frame, s, p, r, h, color=STEEL):
    """Four legs and a ring under a raised silo."""
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        x, y = s + r * math.cos(a), p + r * math.sin(a)
        add_beam(model, fr.world(x, y, 0.0), fr.world(x, y, h), 0.03, color)
    for k in range(4):
        a0, a1 = math.pi / 4 + k * math.pi / 2, math.pi / 4 + (k + 1) * math.pi / 2
        add_beam(model, fr.world(s + r * math.cos(a0), p + r * math.sin(a0), h * 0.5),
                 fr.world(s + r * math.cos(a1), p + r * math.sin(a1), h * 0.5),
                 0.018, color)


def open_shed(model, fr: Frame, s0, s1, w, h, pal, *, pitch=0.16, posts=4):
    """Posts along both sides under a pitched roof, open all round."""
    for side in (-1, 1):
        for s in np.linspace(s0 + 0.03, s1 - 0.03, posts):
            add_block(model, fr, s - 0.018, s + 0.018, side * w - 0.018,
                      side * w + 0.018, 0.0, h, pal.trim)
        add_roof(model, fr, s0 - 0.04, s1 + 0.04, side * (w + 0.05), 0.0,
                 h - 0.02, h + pitch, 0.025, pal.roof,
                 shader=speckle_shader(pal.roof))


def sawtooth_roof(model, fr: Frame, s0, s1, p0, p1, z, pal, *, teeth=4,
                  rise=0.14, glass=(150, 180, 200)):
    """North-light roof over the block `s0..s1` x `p0..p1` at `z`: each
    tooth rises along `p` and drops back behind a glazed face."""
    pitch = (p1 - p0) / teeth
    for k in range(teeth):
        a, b = p0 + k * pitch, p0 + (k + 1) * pitch
        add_roof(model, fr, s0, s1, a, b, z, z + rise, 0.02, pal.roof,
                 shader=speckle_shader(pal.roof))
        add_face(model, [fr.world(s0, b, z), fr.world(s1, b, z),
                         fr.world(s1, b, z + rise), fr.world(s0, b, z + rise)],
                 glass, outward=fr.world((s0 + s1) / 2, a, z))
        for s in (s0, s1):
            add_face(model, [fr.world(s, a, z), fr.world(s, b, z),
                             fr.world(s, b, z + rise)], pal.wall,
                     outward=fr.world((s0 + s1) / 2, (a + b) / 2, z))


def conveyor(model, a, b, w=0.06, color=STEEL):
    """Inclined belt from world point `a` to `b`, on trestles."""
    add_beam(model, a, b, w, color)
    a, b = np.asarray(a, float), np.asarray(b, float)
    for t in (0.35, 0.7):
        top = a + (b - a) * t
        add_beam(model, (top[0], top[1], 0.0), top, 0.025, color)


def gantry(model, fr: Frame, s0, s1, w, h, color=YELLOW):
    """A crane bridge `2w` wide across `p` on legs at `s0` and `s1`."""
    for s in (s0, s1):
        for side in (-1, 1):
            add_beam(model, fr.world(s, side * w, 0.0),
                     fr.world(s, side * w, h), 0.04, color)
        add_beam(model, fr.world(s, -w, h), fr.world(s, w, h), 0.04, color)
    for side in (-0.4, 0.4):
        add_beam(model, fr.world(s0, side * w, h + 0.03),
                 fr.world(s1, side * w, h + 0.03), 0.05, color)
    add_block(model, fr, (s0 + s1) / 2 - 0.07, (s0 + s1) / 2 + 0.07,
              -0.08, 0.08, h + 0.05, h + 0.13, color)


# --- Stock --------------------------------------------------------------------

def log_pile(model, fr: Frame, s, p, length, *, rows=3, r=0.035,
             seed=0):
    """Logs along `s`, stacked in a pyramid across `p`."""
    for row in range(rows):
        count = rows - row
        z = r + row * r * 1.7
        for k in range(count):
            q = p + (k - (count - 1) / 2) * r * 2.05
            key = np.array([seed * 31 + row * 7 + k], np.uint32)
            jitter = (hash_noise01(key, key + 5)[0] - 0.5) * 0.06
            log(model, fr, s + jitter, q, z, length, r)


def log(model, fr: Frame, s, p, z, length, r, n=8, *, bark=BARK,
        end=CUT_WOOD):
    """A log (or a paper roll) along `s` centred on `(s, p, z)`, cut
    ends showing."""
    ring = [(p + r * math.cos(2 * math.pi * k / n),
             z + r * math.sin(2 * math.pi * k / n)) for k in range(n)]
    s0, s1 = s - length / 2, s + length / 2
    for (p0, z0), (p1, z1) in zip(ring, ring[1:] + ring[:1]):
        add_face(model, [fr.world(s0, p0, z0), fr.world(s1, p0, z0),
                         fr.world(s1, p1, z1), fr.world(s0, p1, z1)],
                 bark, outward=fr.world(s, p, z))
    for se, out in ((s0, s0 - 1), (s1, s1 + 1)):
        for k in range(1, n - 1, 2):
            pts = [ring[0], ring[k], ring[k + 1], ring[min(k + 2, n - 1)]]
            add_face(model, [fr.world(se, q, zz) for q, zz in pts], end,
                     outward=fr.world(se - (out - se), p, z))


def plank_stack(model, fr: Frame, s, p, length, width, h, *, layers=4,
                color=PLANK):
    """Sawn timber in layers on bearers, gaps between the layers."""
    lh = h / layers
    for k in range(layers):
        z0 = k * lh + 0.01
        add_block(model, fr, s - length / 2, s + length / 2, p - width / 2,
                  p + width / 2, z0 + lh * 0.25, z0 + lh, color,
                  side_color=tuple(int(c * 0.8) for c in color))
        for ds in (-length * 0.35, 0.0, length * 0.35):
            add_block(model, fr, s + ds - 0.01, s + ds + 0.01,
                      p - width / 2, p + width / 2, z0, z0 + lh * 0.25,
                      (90, 70, 52))


def heap(model, fr: Frame, s, p, r, h, color):
    """A loose heap (sand, coal, gravel): stacked flattened cones."""
    shader = speckle_shader(color)
    for rr, z0, z1 in ((1.0, 0.0, 0.42), (0.7, 0.36, 0.76), (0.38, 0.7, 1.0)):
        add_frustum(model, fr, s, p, r * rr, r * rr * 0.75, z0 * h, z1 * h,
                    color, n=14, top_shader=shader, side_shader=shader)


def crate_stack(model, fr: Frame, s, p, *, n=3, size=0.07,
                color=(150, 104, 58)):
    for k in range(n):
        add_block(model, fr, s - size, s + size, p - size + k * 0.02,
                  p + size + k * 0.02, k * size * 1.6, (k + 1) * size * 1.6,
                  color, side_color=tuple(int(c * 0.82) for c in color))


def windows_band(model, fr: Frame, a, b, inward, z0, z1, n, glass,
                 frame=(230, 226, 214)):
    """`n` windows evenly along the wall from `a` to `b`."""
    length = math.dist(a, b)
    d = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
    pitch = length / n
    for k in range(n):
        c = (k + 0.5) * pitch
        w = pitch * 0.3
        p0 = (a[0] + d[0] * (c - w), a[1] + d[1] * (c - w))
        p1 = (a[0] + d[0] * (c + w), a[1] + d[1] * (c + w))
        wall_quad(model, fr, p0, p1, z0 - 0.01, z1 + 0.01, 0.006, frame,
                  inward)
        wall_quad(model, fr, p0, p1, z0, z1, 0.01, glass, inward)


def lorry(model, fr: Frame, s, p, *, cab=(170, 40, 36), box=(214, 210, 200),
          length=0.36):
    """A box lorry along `s`, cab towards `+s`."""
    w = 0.07
    s0, s1 = s - length / 2, s + length / 2
    add_block(model, fr, s0, s1, p - w, p + w, 0.02, 0.04, SOOT)
    for ds in (0.06, length * 0.55, length * 0.8):
        add_block(model, fr, s0 + ds - 0.022, s0 + ds + 0.022, p - w,
                  p + w, 0.0, 0.03, SOOT)
    add_block(model, fr, s0, s1 - 0.1, p - w, p + w, 0.04, 0.17, box,
              side_color=tuple(int(c * 0.88) for c in box))
    add_block(model, fr, s1 - 0.09, s1, p - w, p + w, 0.04, 0.13, cab,
              side_color=tuple(int(c * 0.85) for c in cab))
    add_block(model, fr, s1 - 0.004, s1 + 0.002, p - w + 0.012,
              p + w - 0.012, 0.09, 0.125, (70, 86, 104))


def tractor(model, fr: Frame, s, p, colour=(190, 40, 30)):
    """A small tractor along `s`, bonnet towards `+s`."""
    for ds, r in ((-0.05, 0.045), (0.06, 0.03)):
        for dp in (-0.05, 0.05):
            add_block(model, fr, s + ds - r, s + ds + r, p + dp - 0.012,
                      p + dp + 0.012, 0.0, 2 * r, (40, 40, 40))
    add_block(model, fr, s - 0.06, s + 0.09, p - 0.035, p + 0.035, 0.03,
              0.08, colour)
    add_block(model, fr, s - 0.07, s - 0.01, p - 0.04, p + 0.04, 0.08, 0.15,
              (70, 86, 104))


def lattice_tower(model, fr: Frame, s, p, base, top, h, color, *,
                  levels=None, w=0.025):
    """Four legs leaning in from `base` to `top` half-width, braced
    across every face at each level."""
    levels = levels or max(3, round(h / 0.25))

    def corner(i, z):
        r = base + (top - base) * z / h
        return fr.world(s + (-1 if i in (0, 3) else 1) * r,
                        p + (-1 if i in (0, 1) else 1) * r, z)

    for i in range(4):
        add_beam(model, corner(i, 0), corner(i, h), w, color)
    for k in range(1, levels + 1):
        z0, z1 = h * (k - 1) / levels, h * k / levels
        for i in range(4):
            j = (i + 1) % 4
            add_beam(model, corner(i, z1), corner(j, z1), w * 0.8, color)
            add_beam(model, corner(i, z0), corner(j, z1), w * 0.6, color)


def pumpjack(model, fr: Frame, s, p, *, tilt=0.15, color=(40, 40, 44),
             head=(214, 170, 40)):
    """A beam pump along `s`, the horse head over the well at `+s`."""
    base = (96, 96, 100)
    add_block(model, fr, s - 0.22, s + 0.2, p - 0.05, p + 0.05, 0.0, 0.03,
              base)
    pivot = fr.world(s, p, 0.27)
    for side in (-1, 1):
        for ds in (-0.07, 0.05):
            add_beam(model, fr.world(s + ds, p + side * 0.045, 0.03), pivot,
                     0.022, color)
    rise = math.sin(tilt) * 0.2
    a = fr.world(s - 0.19, p, 0.27 - rise)
    b = fr.world(s + 0.19, p, 0.27 + rise)
    add_beam(model, a, b, 0.035, color)
    add_block(model, fr, s + 0.17, s + 0.23, p - 0.025, p + 0.025,
              0.17 + rise, 0.31 + rise, head)
    add_beam(model, fr.world(s + 0.23, p, 0.0), fr.world(s + 0.23, p,
                                                          0.18 + rise),
             0.01, (180, 180, 184))
    # Gearbox and the crank's counterweights at the back.
    add_block(model, fr, s - 0.2, s - 0.11, p - 0.04, p + 0.04, 0.03, 0.11,
              color)
    for side in (-1, 1):
        add_block(model, fr, s - 0.22, s - 0.12, p + side * 0.05,
                  p + side * 0.065, 0.05, 0.15, head)
        add_beam(model, fr.world(s - 0.16, p + side * 0.06, 0.1), a, 0.014,
                 color)
    add_frustum(model, fr, s + 0.23, p, 0.03, 0.03, 0.0, 0.06, base, n=8)


def palm(model, fr: Frame, s, p, h=0.7, *, lean=(0.05, 0.03),
         frond=(70, 120, 50), trunk=(126, 98, 70)):
    """A palm: a leaning trunk and a crown of drooping fronds."""
    top = fr.world(s + lean[0], p + lean[1], h)
    add_beam(model, fr.world(s, p, 0.0), top, 0.035, trunk)
    for k in range(7):
        a = 2 * math.pi * k / 7 + 0.3
        tip = (top[0] + math.cos(a) * h * 0.38,
               top[1] + math.sin(a) * h * 0.38, h * 0.82)
        mid = (top[0] + math.cos(a) * h * 0.2,
               top[1] + math.sin(a) * h * 0.2, h * 1.03)
        add_beam(model, top, mid, 0.05, frond)
        add_beam(model, mid, tip, 0.04, frond)


# --- Bake ---------------------------------------------------------------------

# A turn of the map by 60° turns every building to the layout facing the
# next side; with fewer layouts the engine would show a folded layout's
# images on the turned footprint (`building_desc_t::adjust_layout`).
LAYOUTS = 6


class Factory(NamedTuple):
    """A factory scene's entry: `build` gives the model, facing S, and
    its chimney mouth or `None`; `plot`, the `(frame, half_s, half_p)`
    of its `fenced_plot`, or `None` when its ground covers the whole
    footprint."""
    stem: str
    dims: tuple[int, int]
    build: Callable
    plot: tuple | None = None


def bake_factories(factories, root: Path) -> None:
    """Bake each of `factories`, `name: (stem, dims, build[, plot])`
    (`Factory`): the atlas `<stem>_hex.png` beside `root / <stem>.dat`
    with all six layouts, the image lines with the tile corners outside
    the plot free, the layout count and the smoke of that `.dat`."""
    for name, entry in factories.items():
        stem, dims, build, plot = Factory(*entry)
        model, mouth = build()
        dat = root / f"{stem}.dat"
        rewrite_images(dat, {name: bake_tiles(
            model, dims, dat.with_name(f"{dat.stem}_hex.png"),
            layouts=LAYOUTS,
            uncovered=outside_plot(*plot) if plot else None)})
        set_layouts(dat, {name: LAYOUTS})
        if mouth is not None:
            set_smoke(dat, smoke_lines(mouth, dims, SMOKE_LAYOUTS))


def preview_factories(factories, out: Path) -> None:
    """Each of `factories` on grass in its six layouts, `out` with its
    name added."""
    for name, entry in factories.items():
        _, dims, build, _ = Factory(*entry)
        preview([build()[0]], dims, out.with_stem(f"{out.stem}_{name}"),
                layouts=LAYOUTS)


# --- Smoke --------------------------------------------------------------------

# The pak format keeps four `SmokeTile[l]`; layout `l` takes the one of
# `l % 4` (`factory_desc_t::get_smoketile`).
SMOKE_LAYOUTS = 4

def smoke_lines(mouth, dims, layouts: int = 1) -> list[str]:
    """`SmokeTile[l]` and `SmokeOffset[l]` for smoke leaving the world
    point `mouth` of a model built for layout 0, in each of `layouts`
    layouts (`building.layout_turn`): the footprint tile under it,
    and the screen offset from that tile's centre in the engine's offset
    units (two pixels at the 128 px raster, `fabrik_t::smoke`)."""
    geom = HexGeom()
    out = []
    for lo in range(layouts):
        m = plan_turn(*layout_turn(dims, lo))(mouth)
        x, y = min(footprint(layout_frame(lo, dims)[2]),
                   key=lambda t: math.dist(
                       tile_centre(*layout_tile(lo, dims, *t)), m[:2]))
        cx, cy = tile_centre(*layout_tile(lo, dims, x, y))
        rel = np.array([m[0] - cx, m[1] - cy, m[2]])
        sx, sy, _ = world_to_screen_hex(rel, geom) - \
            world_to_screen_hex(np.zeros(3), geom)
        scale = 64 / geom.w
        out += [f"SmokeTile[{lo}]={x},{y}",
                f"SmokeOffset[{lo}]={round(sx * scale)},{round(sy * scale)}"]
    return out


SMOKE_LINE = re.compile(r"(?i)^\s*Smoke(Tile|Offset)\[\d+\]\s*=")


def set_smoke(dat: Path, lines: list[str]) -> None:
    """Replace the `SmokeTile[l]` / `SmokeOffset[l]` lines of `dat` with
    `lines`, where the first of them stood."""
    def edit(old):
        out, pending = [], list(lines)
        for line in old:
            if SMOKE_LINE.match(line):
                out += pending
                pending = []
            else:
                out.append(line)
        return out
    edit_dat(dat, edit)
