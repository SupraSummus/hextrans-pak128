"""What stands and lies on a pak128 airfield beside its ways: the lines
of an aircraft stand, the lights at a runway's threshold and before it,
and the marks of the touchdown zone.

A building here faces where its aircraft comes from, one layout per hex
side, and is modelled in the frame of the tile at its origin:
`s` towards that side, `p` to the right of a pilot flying in.
A lamp shines that way too, so from behind only its housing shows.
The PAPI stands on the left of a runway and the wing bar on its right,
on a tile beside the runway's last one, in line with its end lights
(`THRESHOLD_S`).

The touchdown zone is a way object: it draws on the end tile of
a runway only, behind the threshold `hex_airways` paints there.

    python3 -m infrastructure.airport_ways_items.hex_airfield.scene
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from infrastructure.airport_ways_items.hex_airways.scene import (
    CONCRETE, EDGE_LINE, HALF_W)
from tools.threed.building import (
    footprint, layout_frame, layout_tile, layout_turn, tile_centre)
from tools.threed.building_kit import bake_keyed, set_layouts
from tools.threed.render import LIT, HexCamera, Model, render
from tools.threed.shaders import ground_shader
from tools.threed.signs import GREEN, RED, lamp, plate, rect
from tools.threed.solids import Frame, add_block, add_face
from tools.threed.special_colours import LAMP_RED, LAMP_WHITE, WINDOW
from tools.threed.way import HEX_ENTRIES, edge_frame
from tools.threed.way_surface import APOTHEM

AIRFIELD_DIR = Path(__file__).resolve().parent.parent

LAYOUTS = 6
SOUTH = Frame((0.0, -1.0))      # aircraft come in from there in layout 0
PAVING_Z, PAINT_Z = 0.008, 0.012
WHITE = (255, 255, 255)
HOUSING = (44, 48, 44)
ORANGE = (255, 146, 10)
YELLOW = (236, 234, 40)         # brighter than the lines of a taxiway

# The end lights of the runway on the tile diagonally ahead, half a tile
# further in along `s` and `HALF_W` short of its centre.
THRESHOLD_S = HALF_W - APOTHEM


def paint(m: Model, fr: Frame, poly, colour) -> None:
    add_face(m, [fr.world(s, p, PAINT_Z) for s, p in poly], colour,
             outward=(0.0, 0.0, -1.0))


def mark(m: Model, fr: Frame, s0, s1, p0, p1, colour=WHITE) -> None:
    paint(m, fr, [(s0, p0), (s1, p0), (s1, p1), (s0, p1)], colour)


def stroke(m: Model, fr: Frame, a, b, w, colour) -> None:
    """A painted line `w` wide from `a` to `b`, `(s, p)` points."""
    ds, dp = b[0] - a[0], b[1] - a[1]
    k = w / 2 / float(np.hypot(ds, dp))
    n = (-dp * k, ds * k)
    paint(m, fr, [(a[0] + n[0], a[1] + n[1]), (b[0] + n[0], b[1] + n[1]),
                  (b[0] - n[0], b[1] - n[1]), (a[0] - n[0], a[1] - n[1])],
          colour)


def ground_light(m: Model, fr: Frame, s, p, shown) -> None:
    """A lamp set into the paving, a pixel or two of it."""
    add_block(m, fr, s - 0.016, s, p - 0.008, p + 0.008, 0.0, 0.02, HOUSING)
    lamp(m, fr, s + 0.001, p, 0.01, 0.01, shown)


# --- Buildings, in layout 0 ---------------------------------------------------

def aircraft_stand() -> Model:
    """The clearance lines either side of an aircraft, closing in on the
    box its nose stops at."""
    m, fr = Model(), SOUTH
    w = 0.026
    mouth, neck, box, end = APOTHEM - 0.08, 0.12, -0.16, -0.36
    for side in (-1, 1):
        path = [(mouth, side * 0.4), (neck, side * 0.4), (box, side * 0.2),
                (end, side * 0.2)]
        for a, b in zip(path, path[1:]):
            stroke(m, fr, a, b, w, YELLOW)
        for s, p in path[:2]:
            stroke(m, fr, (s, p - 0.04), (s, p + 0.04), w, YELLOW)
    for s in (box, end):
        stroke(m, fr, (s, -0.24), (s, 0.24), w, YELLOW)
    return m


def wing_bar(side: int) -> Model:
    """Five green lamps carrying the runway's end lights on, on the tile
    to its `side`; the runway is on the other."""
    m, fr = Model(), SOUTH
    for k in range(5):
        p = -side * (0.36 + 0.085 * k)
        add_block(m, fr, THRESHOLD_S - 0.04, THRESHOLD_S, p - 0.016,
                  p + 0.016, 0.0, 0.065, HOUSING)
        lamp(m, fr, THRESHOLD_S + 0.001, p, 0.048, 0.02, GREEN)
    return m


def papi() -> Model:
    """Four orange boxes across the glide path, two of them seen white
    and two red on the right slope, and the left wing bar."""
    m, fr = wing_bar(-1), SOUTH
    s = -0.62
    for k in range(4):
        p = 0.05 + 0.13 * k
        add_block(m, fr, s - 0.03, s + 0.03, p - 0.04, p + 0.04, 0.0,
                  0.03, HOUSING)
        add_block(m, fr, s - 0.05, s + 0.05, p - 0.05, p + 0.05, 0.03,
                  0.09, ORANGE)
        rgb = LAMP_WHITE if k < 2 else LAMP_RED
        plate(m, fr, s + 0.051, rect(p - 0.035, p + 0.035, 0.035, 0.075),
              rgb, material=LIT)
    return m


# The approach lights start on layout 0's tile `(0, 1)` and go on to the
# paving of `(0, 0)`, a flash at each of them in turn.
FLASHES = 15
FLASH_FROM, FLASH_PITCH = 2.52, 0.155
FLASH_Z = 0.06
PAVED_S = 0.28          # where the paving starts


def approach() -> Model:
    """The bars of approach lights, and the paving before a displaced
    threshold: arrows on to it, red lights either side."""
    m, fr = Model(), SOUTH
    for k in range(FLASHES):
        s = FLASH_FROM - k * FLASH_PITCH
        add_block(m, fr, s - 0.03, s - 0.01, -0.012, 0.012, 0.0, FLASH_Z,
                  HOUSING)
        for p in (-0.08, -0.04, 0.04, 0.08):
            add_block(m, fr, s - 0.015, s, p - 0.01, p + 0.01, 0.0, 0.024,
                      WINDOW)
    add_face(m, [fr.world(s, p, PAVING_Z) for s, p in (
        (-APOTHEM, -HALF_W), (PAVED_S, -HALF_W), (PAVED_S, HALF_W),
        (-APOTHEM, HALF_W))], CONCRETE, outward=(0.0, 0.0, -1.0),
        shader=ground_shader(CONCRETE, grain=0.08))
    mark(m, fr, PAVED_S - 0.045, PAVED_S, -HALF_W, HALF_W)
    for side in (-1, 1):
        mark(m, fr, -APOTHEM, PAVED_S, side * EDGE_LINE - 0.012,
             side * EDGE_LINE + 0.012)
        for k in range(7):
            for p in (0.2, 0.25, 0.3):
                ground_light(m, fr, PAVED_S - 0.12 - k * FLASH_PITCH,
                             side * p, RED)
    for tip in (-0.28, -0.8):
        mark(m, fr, tip, tip + 0.36, -0.015, 0.015)
        for side in (-1, 1):
            paint(m, fr, [(tip, 0.0), (tip + 0.13, side * 0.11),
                          (tip + 0.18, side * 0.11), (tip + 0.05, 0.0)],
                  WHITE)
    return m


def flash(k: int) -> Model:
    m = Model()
    plate(m, SOUTH, FLASH_FROM - k * FLASH_PITCH,
          rect(-0.03, 0.03, FLASH_Z - 0.01, FLASH_Z + 0.05), LAMP_WHITE,
          material=LIT)
    return m


# `.dat` stem, the object's name, its `Dims`, and the models of its back
# image and of the phases of its front one.
BUILDINGS = (
    ("airstop_airportblg", "AirStop_AirportBlg", (1, 1), aircraft_stand(),
     ()),
    ("papi", "special_PAPI_stop", (1, 1), papi(), ()),
    ("wingbar_right", "special_wingbar-r_stop", (1, 1), wing_bar(1), ()),
    ("alsf-2-dt", "special_ALSF-2_DT_stop", (1, 2), approach(),
     tuple(flash(k) for k in range(FLASHES))),
)


def building_cells(name, dims, still, phases):
    images = [("BackImage", 0, still)] + [
        ("FrontImage", k, model) for k, model in enumerate(phases)]
    for lo in range(LAYOUTS):
        for key, phase, model in images:
            turned = model.turned(*layout_turn(dims, lo))
            for x, y in footprint(layout_frame(lo, dims)[2]):
                centre = tile_centre(*layout_tile(lo, dims, x, y))
                yield (name, f"{key}[{lo}][{y}][{x}][0][{phase}][0]",
                       render(turned, HexCamera(centre=centre)))


# --- Touchdown zone -----------------------------------------------------------

def touchdown(edges) -> Model:
    m = Model()
    if len(edges) != 1:
        return m
    fr = edge_frame(edges[0])
    for side in (-1, 1):
        mark(m, fr, 0.25, 0.42, *sorted((side * 0.13, side * 0.28)))
        mark(m, fr, 0.58, 0.82, *sorted((side * 0.18, side * 0.23)))
    for k in range(5):
        ground_light(m, fr, 0.24 + 0.14 * k, 0.05, RED)
    return m


def bake_pakset() -> None:
    for stem, name, dims, still, phases in BUILDINGS:
        dat = AIRFIELD_DIR / f"{stem}.dat"
        bake_keyed(dat, building_cells(name, dims, still, phases),
                   extra=["animation_time=50"] if phases else [])
        set_layouts(dat, LAYOUTS)
    bake_keyed(AIRFIELD_DIR / "runway_addon.dat",
               [("modern_runway-extMrkLgt", f"BackImage[{label}]",
                 render(touchdown(edges), HexCamera()))
                for label, edges in HEX_ENTRIES])


if __name__ == "__main__":
    bake_pakset()
