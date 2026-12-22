"""3D models of the pak128 oil field, refinery and oil power plant for
the hex grid.

The oil field is `Dims=2,2`, laid out like the other factories (see
`tools.threed.building_kit`): two storage tanks on the back triangle,
beam pumps round them, a drilling derrick on the front tile, pipes
between them.  The refinery is `Dims=3,3`: the plant on
the largest rectangle along the long diagonal (`PLOT`), whose corners
are hex corners of the ring round the centre tile, so it covers the
seven tiles of that disc; crude tanks at its back and the loading bay
for road tankers at its front; the tips of the rhombus stay outside
the fence, and the bake leaves them out.  A road in the next row of
hexes runs with its centre line 1.0 from the fence: closer would mean
drawing on the road's tiles.  The oil power plant stands
on the same plot: tanks at its back, the boiler house and its two
stacks in the middle, the switchyard on the right and the office and
car park at its front.

    python3 -m factories.hex_oil.scene
    python3 -m factories.hex_oil.scene --preview sheet.png
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from infrastructure.road_stops.hex_parking.scene import ERAS, car
from tools.threed.building_kit import (
    FRONT_S, RHOMBUS_FRAME as FRAME, STOREY, Palette, add_beam, SQRT3,
    centre_frame, facade, ground, side_frame)
from tools.threed.factory_kit import (
    SOOT, STEEL, YELLOW, bake_factories, chimney, cylinder, fenced_plot,
    lattice_tower, log, preview_factories, pumpjack, windows_band)
from tools.threed.render import METAL, Model
from tools.threed.shaders import ground_shader, speckle_shader
from tools.threed.solids import add_block, add_frustum, add_spheroid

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

CORE = centre_frame((3, 3))
PLOT = (2.0, SQRT3)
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


def sphere_tank(model, s, p, r, *, color=SILVER):
    """A spherical gas holder on legs, its centre `1.3 r` up."""
    zc = 1.3 * r
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        x, y = s + r * 0.7 * math.cos(a), p + r * 0.7 * math.sin(a)
        add_beam(model, CORE.world(x, y, 0.0), CORE.world(x, y, zc), 0.03,
                 STEEL)
    add_spheroid(model, CORE, s, p, zc, r, color, material=METAL)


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


def raffinerie() -> tuple[Model, tuple]:
    model = Model()
    fenced_plot(model, CORE, *PLOT, ground_shader(ASPHALT, patches=[
        (CORE, -1.5, -0.8, 0.7, CONCRETE), (CORE, 1.5, 0.0, 0.5, CONCRETE),
        (CORE, 0.6, -1.2, 0.5, CONCRETE),
        (CORE, -0.4, 0.3, 0.25, (60, 58, 56))]), (3, 3), (200, 200, 196))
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


# --- Oil power plant ----------------------------------------------------------

TANK_SILVER = (188, 192, 196)
BOILER = Palette(wall=(178, 178, 172), trim=(214, 212, 204),
                 roof=(120, 122, 126), glass=(60, 74, 96))
OFFICE = Palette(wall=(214, 196, 160), trim=(236, 230, 214),
                 roof=(110, 108, 110), glass=(60, 74, 96))
TRANSFORMER = (96, 80, 66)
STACK_RED = (186, 44, 36)
STACK_WHITE = (226, 224, 218)


def striped_stack(model, s, p, h, r0=0.11, r1=0.08, bands=6):
    """A concrete stack banded red and white over its top half, as
    aviation marking has it; returns the world point of its mouth."""
    mid = h / 2
    rm = r0 + (r1 - r0) * 0.5
    add_frustum(model, CORE, s, p, r0, rm, 0.0, mid, STACK_WHITE, n=14,
                side_shader=speckle_shader(STACK_WHITE))
    for k in range(bands):
        z0, z1 = mid + (h - mid) * k / bands, mid + (h - mid) * (k + 1) / bands
        ra = r0 + (r1 - r0) * z0 / h
        rb = r0 + (r1 - r0) * z1 / h
        add_frustum(model, CORE, s, p, ra, rb, z0, z1,
                    STACK_RED if k % 2 == 0 else STACK_WHITE, n=14)
    add_frustum(model, CORE, s, p, r1 * 1.12, r1 * 1.08, h - 0.04, h, SOOT,
                n=14)
    return CORE.world(s, p, h)


def transformer(model, s, p):
    """A transformer: a tank with cooling fins along both sides and
    three bushings on top."""
    add_block(model, CORE, s - 0.12, s + 0.12, p - 0.09, p + 0.09, 0.0, 0.2,
              TRANSFORMER, side_shader=speckle_shader(TRANSFORMER))
    for side in (-1, 1):
        for k in range(4):
            q = s - 0.09 + k * 0.06
            add_block(model, CORE, q - 0.012, q + 0.012, p + side * 0.09,
                      p + side * 0.14, 0.02, 0.17, (80, 68, 58))
    for k in (-1, 0, 1):
        add_frustum(model, CORE, s + k * 0.07, p, 0.015, 0.01, 0.2, 0.3,
                    (200, 190, 170), n=6)


def oilkraftwerk() -> tuple[Model, tuple]:
    model = Model()
    fenced_plot(model, CORE, *PLOT, ground_shader(ASPHALT, patches=[
        (CORE, -1.15, -0.95, 0.75, CONCRETE), (CORE, 0.8, 1.3, 0.55, GRAVEL),
        (CORE, 1.55, 0.2, 0.4, (96, 96, 96))]), (3, 3), (200, 200, 196))
    # Fuel oil tanks in a bund at the back left.
    add_block(model, CORE, -1.9, -0.35, -1.65, -0.2, 0.0, 0.04, CONCRETE)
    for s, p, r, h, colour in ((-1.4, -1.15, 0.3, 0.42, TANK_SILVER),
                               (-0.72, -1.2, 0.26, 0.36, TANK_SILVER),
                               (-1.5, -0.5, 0.2, 0.3, (70, 120, 180))):
        cylinder(model, CORE, s, p, r, 0.04, h, colour, roof="dome", n=24,
                 dome=0.12, material=METAL)
        add_beam(model, CORE.world(s + r * 0.7, p - r * 0.72, 0.04),
                 CORE.world(s + r * 0.7, p - r * 0.72, h), 0.016, YELLOW)
    pipe_rack(model, (-0.45, -0.75), (-0.45, 0.0), z=0.18, pipes=2)
    # Boiler house, the stacks behind it, the turbine hall in front.
    s0, s1, p0, p1 = -1.15, -0.1, -0.05, 0.85
    top = 6 * STOREY
    add_block(model, CORE, s0, s1, p0, p1, 0.0, top, BOILER.wall,
              side_shader=speckle_shader(BOILER.wall))
    add_block(model, CORE, s0 - 0.02, s1 + 0.02, p0 - 0.02, p1 + 0.02, top,
              top + 0.04, BOILER.trim)
    for k in range(1, 6):
        windows_band(model, CORE, (s0, p0), (s1, p0), (0, 1), k * STOREY - 0.12,
                     k * STOREY - 0.04, 5, BOILER.glass)
        windows_band(model, CORE, (s1, p0), (s1, p1), (-1, 0),
                     k * STOREY - 0.12, k * STOREY - 0.04, 4, BOILER.glass)
    for s in (-0.85, -0.4):
        add_block(model, CORE, s - 0.12, s + 0.12, 0.2, 0.6, top, top + 0.12,
                  (150, 152, 156))
    striped_stack(model, -1.55, 0.25, 2.3)
    mouth = striped_stack(model, -1.55, 0.95, 2.3)
    for p in (0.25, 0.95):
        add_beam(model, CORE.world(s0, p, 0.9), CORE.world(-1.55, p, 0.9),
                 0.08, (150, 150, 146))
    hs0, hs1, hp0, hp1 = -0.1, 0.85, -0.2, 0.95
    hall_top = 2.4 * STOREY
    add_block(model, CORE, hs0, hs1, hp0, hp1, 0.0, hall_top, BOILER.wall,
              side_shader=speckle_shader(BOILER.wall))
    add_block(model, CORE, hs0 - 0.02, hs1 + 0.02, hp0 - 0.02, hp1 + 0.02,
              hall_top, hall_top + 0.03, BOILER.roof)
    windows_band(model, CORE, (hs0, hp0), (hs1, hp0), (0, 1), 0.12,
                 hall_top - 0.08, 5, BOILER.glass)
    windows_band(model, CORE, (hs1, hp0), (hs1, hp1), (-1, 0), 0.12,
                 hall_top - 0.08, 5, BOILER.glass)
    # Switchyard on the right: transformers and the line gantries.
    for s in (-0.6, 0.0, 0.6):
        transformer(model, s, 1.35)
    for s in (-0.95, 0.95):
        for p in (1.15, 1.6):
            add_beam(model, CORE.world(s, p, 0.0), CORE.world(s, p, 0.55),
                     0.03, STEEL)
        add_beam(model, CORE.world(s, 1.1, 0.55), CORE.world(s, 1.65, 0.55),
                 0.03, STEEL)
    for q in (1.2, 1.375, 1.55):
        add_beam(model, CORE.world(-0.95, q, 0.5), CORE.world(0.95, q, 0.5),
                 0.008, (60, 60, 62))
    # Office and car park at the front.
    os0, os1, op0, op1 = 0.95, 1.75, -1.55, -0.65
    otop = 2 * STOREY + 0.04
    add_block(model, CORE, os0, os1, op0, op1, 0.0, otop, OFFICE.wall,
              side_shader=speckle_shader(OFFICE.wall))
    add_block(model, CORE, os0 - 0.02, os1 + 0.02, op0 - 0.02, op1 + 0.02,
              otop, otop + 0.04, OFFICE.trim)
    facade(model, CORE, (os1, op0), (os1, op1), (-1, 0), OFFICE, storeys=2,
           bays=4, door=True)
    facade(model, CORE, (os0, op0), (os1, op0), (0, 1), OFFICE, storeys=2,
           bays=4)
    for k, p in enumerate((-0.35, -0.1, 0.15, 0.4, 0.65)):
        if k == 3:
            continue
        car(model, CORE, 1.55, p, ERAS[-1].car,
            ERAS[-1].colours[k % len(ERAS[-1].colours)], "back")
    return model, mouth


# name: (stem, dims, build[, plot])
FACTORIES = {
    "Oelfeld": ("oelfeld", (2, 2), oelfeld),
    "Raffinerie": ("raffinerie", (3, 3), raffinerie, (CORE, *PLOT)),
    "oilkraftwerk": ("powerplants/oilkraftwerk", (3, 3), oilkraftwerk,
                     (CORE, *PLOT)),
}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path,
                    help="write each one on grass here instead of baking")
    a = ap.parse_args()
    if a.preview:
        preview_factories(FACTORIES, a.preview)
    else:
        bake_factories(FACTORIES, FACTORIES_DIR)
