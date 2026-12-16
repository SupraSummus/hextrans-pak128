"""3D models of the pak128 oil field and refinery for the hex grid.

The oil field is `Dims=2,2`, laid out like the other factories (see
`tools.threed.building_kit`): two storage tanks on the back triangle,
beam pumps round them, a drilling derrick on the front tile, pipes
between them.  The refinery is `Dims=3,3`: the plant on a rectangle
round the centre tile (`core_frame`), crude tanks at its back and the
loading bay for road tankers at its front; the tips of the rhombus
stay outside the fence.

    python3 -m factories.hex_oil.scene
    python3 -m factories.hex_oil.scene --preview sheet.png
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from tools.threed.building_kit import (
    FRONT_S, RHOMBUS_FRAME as FRAME, Palette, add_beam, bake_tiles,
    SQRT3, core_frame, ground, preview, rewrite_images, side_frame,
    speckle_shader)
from tools.threed.factory_kit import (
    SOOT, STEEL, YELLOW, chimney, cylinder, fence, ground_shader,
    lattice_tower, log, pumpjack, set_smoke, smoke_lines, windows_band)
from tools.threed.render import METAL, Model
from tools.threed.solids import add_block, add_frustum

FACTORIES_DIR = Path(__file__).resolve().parent.parent

GRAVEL = (118, 114, 106)
OIL = (40, 38, 36)
TANK = (70, 128, 84)
PIPE = (150, 152, 156)


def oelfeld() -> tuple[Model, None]:
    model = Model()
    ground(model, ground_shader(GRAVEL, patches=[
        (FRAME, 0.4, 0.75, 0.15, OIL), (FRAME, FRONT_S, 0.0, 0.2, OIL),
        (FRAME, -0.6, -0.8, 0.12, OIL)]))
    # Two storage tanks, a dark band at the top and a ladder up the side.
    tanks = ((-0.75, 0.05, 0.45, 0.32), (0.2, -0.5, 0.34, 0.26))
    for s, p, r, h in tanks:
        cylinder(model, FRAME, s, p, r, 0.0, h, TANK, roof="dome", n=24,
                 dome=0.2)
        cylinder(model, FRAME, s, p, r * 1.01, h - 0.05, h, (52, 96, 64),
                 n=24)
        add_beam(model, FRAME.world(s + r * 0.7, p - r * 0.75, 0.0),
                 FRAME.world(s + r * 0.7, p - r * 0.75, h), 0.02, STEEL)
    # Pumps on the left tile and in front of the tanks.
    left = side_frame(1, 0.4)
    for s, p, tilt in ((0.75, -0.25, 0.2), (0.8, 0.3, -0.15)):
        pumpjack(model, left, s, p, tilt=tilt)
    pumpjack(model, FRAME, 0.55, 0.0, tilt=0.05)
    # Derrick on the front tile, its floor on a skid.
    add_block(model, FRAME, FRONT_S - 0.25, FRONT_S + 0.25, -0.05, 0.45,
              0.0, 0.05, (90, 84, 76))
    lattice_tower(model, FRAME, FRONT_S, 0.2, 0.2, 0.05, 1.3, YELLOW)
    # Pipes from the wells to the tanks, just above the ground.
    for a, b in (((0.78, 0.4), (-0.4, 0.2)), ((FRONT_S, 0.2), (0.4, -0.3)),
                 ((0.55, 0.0), (0.2, -0.2))):
        add_beam(model, FRAME.world(*a, 0.03), FRAME.world(*b, 0.03), 0.02,
                 PIPE)
    return model, None


# --- Refinery -----------------------------------------------------------------

CORE = core_frame(3)
ASPHALT = (112, 112, 110)
CONCRETE = (150, 148, 140)
SILVER = (196, 198, 200)
COLUMN = (170, 172, 176)
RED_PIPE = (170, 52, 40)
CONTROL = Palette(wall=(96, 140, 150), trim=(214, 216, 210),
                  roof=(90, 96, 100), glass=(48, 66, 90))
FURNACE = (128, 96, 80)


def column(model, s, p, r, h):
    """A distillation column: a slim tower, a walkway round it every
    0.4 up and a ladder up the camera side."""
    cylinder(model, CORE, s, p, r, 0.0, h, COLUMN, roof="dome", n=14,
             material=METAL)
    rings = int(h / 0.4)
    for k in range(1, rings + 1):
        z = h * k / (rings + 1)
        add_frustum(model, CORE, s, p, r + 0.03, r + 0.03, z - 0.008, z,
                    STEEL, n=14)
    add_beam(model, CORE.world(s + r * 0.7, p - r * 0.75, 0.0),
             CORE.world(s + r * 0.7, p - r * 0.75, h), 0.016, STEEL)


def air_cooler(model, s0, s1, p0, p1, z):
    """A bank of fan coolers on legs, the fans dark discs on top."""
    for s in (s0, s1):
        for p in (p0, p1):
            add_beam(model, CORE.world(s, p, 0.0), CORE.world(s, p, z), 0.025,
                     STEEL)
    add_block(model, CORE, s0, s1, p0, p1, z, z + 0.06, (150, 156, 160))
    n = max(1, round((s1 - s0) / 0.2))
    for k in range(n):
        s = s0 + (k + 0.5) * (s1 - s0) / n
        add_frustum(model, CORE, s, (p0 + p1) / 2, 0.07, 0.07, z + 0.06,
                    z + 0.07, (60, 62, 66), n=12)


def sphere_tank(model, s, p, r, *, color=SILVER, n=8):
    """A spherical gas holder on legs, its centre `1.3 r` up."""
    zc = 1.3 * r
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        x, y = s + r * 0.7 * math.cos(a), p + r * 0.7 * math.sin(a)
        add_beam(model, CORE.world(x, y, 0.0), CORE.world(x, y, zc), 0.03,
                 STEEL)
    for k in range(n):
        a0 = -math.pi / 2 + math.pi * k / n
        a1 = -math.pi / 2 + math.pi * (k + 1) / n
        add_frustum(model, CORE, s, p, r * math.cos(a0),
                    r * math.cos(a1), zc + r * math.sin(a0),
                    zc + r * math.sin(a1), color, n=16, material=METAL)


def pipe_rack(model, a, b, *, z=0.22, pipes=3):
    """Pipes on a row of bents from frame point `a` to `b`."""
    length = math.dist(a, b)
    d = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
    n = (-d[1], d[0])
    w = 0.05 * pipes
    bays = max(2, round(length / 0.35))
    for k in range(bays + 1):
        t = length * k / bays
        c = (a[0] + d[0] * t, a[1] + d[1] * t)
        for side in (-1, 1):
            x, y = c[0] + n[0] * side * w, c[1] + n[1] * side * w
            add_beam(model, CORE.world(x, y, 0.0), CORE.world(x, y, z), 0.02,
                     STEEL)
        add_beam(model, CORE.world(c[0] - n[0] * w, c[1] - n[1] * w, z),
                 CORE.world(c[0] + n[0] * w, c[1] + n[1] * w, z), 0.02, STEEL)
    colours = (RED_PIPE, PIPE, YELLOW, PIPE)
    for i in range(pipes):
        q = (i - (pipes - 1) / 2) * 0.07
        add_beam(model, CORE.world(a[0] + n[0] * q, a[1] + n[1] * q, z + 0.025),
                 CORE.world(b[0] + n[0] * q, b[1] + n[1] * q, z + 0.025),
                 0.03, colours[i % len(colours)])


def tanker(model, s, p, *, cab=(200, 200, 196)):
    """A road tanker along `s`, cab towards `+s`."""
    length = 0.4
    s0, s1 = s - length / 2, s + length / 2
    add_block(model, CORE, s0, s1, p - 0.065, p + 0.065, 0.0, 0.04, SOOT)
    log(model, CORE, s0 + 0.14, p, 0.11, 0.27, 0.07, n=10, bark=SILVER,
        end=SILVER)
    add_block(model, CORE, s1 - 0.11, s1, p - 0.07, p + 0.07, 0.04, 0.16,
              cab, side_color=tuple(int(c * 0.85) for c in cab))
    add_block(model, CORE, s1 - 0.004, s1 + 0.002, p - 0.055, p + 0.055,
              0.1, 0.145, (70, 86, 104))


def plot(inset=0.0):
    """The largest rectangle inside the footprint, along the core
    frame, moved `inset` into it: its corners are hex corners of the
    ring round the centre tile, so it covers the seven tiles of that
    disc; the tips of the rhombus stay empty, and the bake leaves them
    out."""
    s, p = 2.0 - inset, SQRT3 - inset
    return [CORE.world(a * s, b * p, 0.0)[:2]
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def raffinerie() -> tuple[Model, tuple]:
    model = Model()
    # Outside the fence the engine's own ground shows.
    ground(model, ground_shader(ASPHALT, patches=[
        (CORE, -1.5, -0.8, 0.7, CONCRETE), (CORE, 1.5, 0.0, 0.5, CONCRETE),
        (CORE, 0.6, -1.2, 0.5, CONCRETE),
        (CORE, -0.4, 0.3, 0.25, (60, 58, 56))]), dims=(3, 3),
        outline=plot())
    corners = plot(0.06)
    fence(model, list(zip(corners, corners[1:] + corners[:1])),
          (200, 200, 196))
    # Crude tanks along the back fence.
    for s, p, r, h in ((-1.5, -1.25, 0.38, 0.36), (-1.65, -0.4, 0.2, 0.26),
                       (-1.55, 1.25, 0.3, 0.3)):
        cylinder(model, CORE, s, p, r, 0.0, h, SILVER, roof="dome", n=24,
                 dome=0.12, material=METAL)
        cylinder(model, CORE, s, p, r * 1.01, h - 0.04, h, (150, 152, 156),
                 n=24, material=METAL)
    # Distillation: three columns at the back of the disc, the tallest
    # in the middle, the furnace that feeds them in front.
    for s, p, r, h in ((-1.2, 0.2, 0.13, 1.35), (-0.95, 0.75, 0.17, 1.7),
                       (-0.55, 1.25, 0.11, 1.1)):
        column(model, s, p, r, h)
    add_block(model, CORE, -0.45, 0.25, 0.25, 0.95, 0.0, 0.38, FURNACE,
              side_shader=speckle_shader(FURNACE))
    add_block(model, CORE, -0.48, 0.28, 0.22, 0.98, 0.38, 0.42, SOOT)
    mouth = chimney(model, CORE, -0.1, 0.6, 1.9, r0=0.09, r1=0.06,
                    color=(190, 186, 178))
    # Cracker on the left: a reactor and its regenerator on a steel
    # frame.
    add_block(model, CORE, -1.0, -0.2, -1.1, -0.3, 0.0, 0.05, CONCRETE)
    for s, p, r, h in ((-0.75, -0.55, 0.16, 0.95), (-0.4, -0.85, 0.12, 0.7)):
        cylinder(model, CORE, s, p, r, 0.05, h, COLUMN, roof="cone", n=14,
                 material=METAL)
    for s in (-0.95, -0.25):
        for p in (-1.05, -0.35):
            add_beam(model, CORE.world(s, p, 0.0), CORE.world(s, p, 0.55),
                     0.025, YELLOW)
    for z in (0.3, 0.55):
        for (s0, p0), (s1, p1) in (((-0.95, -1.05), (-0.25, -1.05)),
                                   ((-0.95, -0.35), (-0.25, -0.35)),
                                   ((-0.95, -1.05), (-0.95, -0.35)),
                                   ((-0.25, -1.05), (-0.25, -0.35))):
            add_beam(model, CORE.world(s0, p0, z), CORE.world(s1, p1, z),
                     0.02, YELLOW)
    # Gas holders on the right.
    sphere_tank(model, 0.75, 1.3, 0.28)
    sphere_tank(model, 1.45, 1.2, 0.24)
    # Pipes from the columns to the cracker and down to the loading bay,
    # coolers over them; drums and product tanks beside them.
    pipe_rack(model, (-0.1, 0.0), (-0.1, -1.6))
    pipe_rack(model, (0.0, 0.0), (1.0, 0.0))
    air_cooler(model, 0.3, 0.95, -0.22, 0.22, 0.4)
    for p in (0.5, 0.7):
        add_block(model, CORE, 0.3, 0.55, p - 0.04, p + 0.04, 0.0, 0.05,
                  CONCRETE)
        log(model, CORE, 0.42, p, 0.12, 0.36, 0.07, n=10, bark=SILVER,
            end=SILVER)
    for s, p, r in ((1.55, -1.3, 0.2), (1.6, -0.85, 0.14)):
        cylinder(model, CORE, s, p, r, 0.0, 0.3, (226, 224, 214),
                 roof="dome", n=16, dome=0.2, material=METAL)
    # Control house at the front of the disc, glass to the camera.
    s0, s1, p0, p1 = 0.35, 1.1, -1.5, -0.75
    add_block(model, CORE, s0, s1, p0, p1, 0.0, 0.3, CONTROL.wall,
              side_shader=speckle_shader(CONTROL.wall))
    add_block(model, CORE, s0 - 0.02, s1 + 0.02, p0 - 0.02, p1 + 0.02,
              0.3, 0.33, CONTROL.trim)
    windows_band(model, CORE, (s1, p0), (s1, p1), (-1, 0), 0.1, 0.24, 4,
                 CONTROL.glass)
    windows_band(model, CORE, (s0, p0), (s1, p0), (0, 1), 0.1, 0.24, 4,
                 CONTROL.glass)
    # Loading bay at the front fence: a gantry with filling arms between
    # two tankers.
    bay = 1.5
    for s in (bay - 0.35, bay + 0.35):
        add_beam(model, CORE.world(s, 0.0, 0.0), CORE.world(s, 0.0, 0.3),
                 0.04, STEEL)
    add_block(model, CORE, bay - 0.45, bay + 0.45, -0.12, 0.12, 0.3,
              0.33, (210, 60, 46))
    for side in (-1, 1):
        add_beam(model, CORE.world(bay - 0.1, side * 0.1, 0.3),
                 CORE.world(bay - 0.1, side * 0.3, 0.2), 0.02, YELLOW)
    tanker(model, bay, -0.38)
    tanker(model, bay, 0.38, cab=(40, 90, 150))
    return model, mouth


# name: (stem, dims, model, layouts).  The refinery leaves out tiles,
# so it needs layout 1 too (CLAUDE.md, "Multi-tile buildings").
FACTORIES = {
    "Oelfeld": ("oelfeld", (2, 2), oelfeld, 1),
    "Raffinerie": ("raffinerie", (3, 3), raffinerie, 2),
}


def bake_pakset() -> None:
    for name, (stem, dims, build, layouts) in FACTORIES.items():
        model, mouth = build()
        dat = FACTORIES_DIR / f"{stem}.dat"
        rewrite_images(dat, {name: bake_tiles(
            model, dims, FACTORIES_DIR / f"{stem}_hex.png", layouts=layouts)})
        if mouth is not None:
            set_smoke(dat, smoke_lines(mouth, dims, layouts))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path,
                    help="write each one on grass here instead of baking")
    a = ap.parse_args()
    if a.preview:
        for name, (_, dims, build, layouts) in FACTORIES.items():
            preview([build()[0]], dims,
                    a.preview.with_stem(f"{a.preview.stem}_{name}"),
                    layouts=layouts)
    else:
        bake_pakset()
