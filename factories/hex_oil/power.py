"""The oil power plant: tanks and mains at the left, the boiler house
under two stacks, pink offices, transformers behind a white fence and a
car park before it."""
from __future__ import annotations

from factories.hex_oil.parts import (
    ASPHALT, FR, PLOT, piping, rusted, vessel, wall_plate)
from tools.threed.building_kit import ground
from tools.threed.factory_kit import lattice_tower
from tools.threed.laid import blocks
from tools.threed.plot import lathe, limb, palings
from tools.threed.props import (
    along, leafy, lying_tank, motorcar, ring_solid, shade)
from tools.threed.render import Model
from tools.threed.shaders import speckle_shader
from tools.threed.solids import add_block, add_frustum
from tools.threed.special_colours import WINDOW
from tools.threed.textures import render_coat, weathered, yard

GRASS = (100, 120, 38)
RUBBLE = (126, 122, 100)
SKY_BLUE = (120, 206, 274)
MAUVE = (164, 152, 158)
MAIN = (250, 244, 70)       # the yellow oil mains
PALE_ROOF = (218, 216, 208)
BEIGE = (254, 226, 208)
BROWN = (178, 160, 156)
FIN = (104, 48, 56)
PICKET = (262, 262, 262)
RED = (236, 46, 46)
WHITE = (285, 285, 283)
STEEL = (226, 226, 236)


# --- The boiler house ---------------------------------------------------------

def striped_stack(model, s, p):
    """A concrete stack, banded from its gallery to the sooty head;
    returns the world point of its mouth."""
    gallery, foot, step, mouth, r = 1.55, 1.63, 0.123, 2.6, 0.103
    concrete = (214, 214, 212)
    add_frustum(model, FR, s, p, r, r, 0.0, gallery, concrete, n=18,
                side_shader=rusted(concrete, (168, 106, 20), gallery - 0.03,
                                   length=0.2, share=0.6))
    lathe(model, FR, s, p, [
        (gallery - 0.045, 0.125, (222, 222, 220)),
        (gallery, 0.144, (222, 222, 220)),
        (gallery + 0.03, 0.125, (222, 222, 220)),
        (gallery + 0.06, 0.125, WHITE)], n=18)
    # The higher the darker.
    bands = (RED, WHITE, RED, (250, 250, 248), shade(RED, 0.72),
             (160, 160, 160), shade(RED, 0.6))
    for k, colour in enumerate(bands):
        add_frustum(model, FR, s, p, r, r, foot + step * k,
                    foot + step * (k + 1), colour, n=18)
    soot = weathered((96, 96, 96), (30, 30, 30), size=0.09, share=0.7)
    add_frustum(model, FR, s, p, r, r, foot + 7 * step, mouth, (92, 92, 90),
                n=18, side_shader=soot)
    add_frustum(model, FR, s, p, 0.075, 0.075, mouth, mouth + 0.04,
                (34, 34, 34), n=12)
    for z, q in ((gallery + 0.02, 0.144), (mouth, r)):
        for a, b in ((1, 1), (-1, -1)):
            x, y = s + 0.75 * a * q, p + 0.75 * b * q
            add_block(model, FR, x - 0.014, x + 0.014, y - 0.014, y + 0.014,
                      z, z + 0.022, (255, 50, 50))
    return FR.world(s, p, mouth)


def slats(model, s, p, z, length, rows):
    """A cooler on a flat roof: slats along `s`, dark between them."""
    for k in range(rows):
        q = p + 0.125 * (k - (rows - 1) / 2)
        add_block(model, FR, s - length / 2, s + length / 2, q - 0.045, q, z,
                  z + 0.004, (128, 128, 126))
        add_block(model, FR, s - length / 2, s + length / 2, q, q + 0.045, z,
                  z + 0.03, (192, 192, 190))


def boiler_house(model):
    s0, s1, p0, p1, top = -0.35, 0.407, -0.407, 0.35, 1.13
    grey = (202, 202, 202)
    add_block(model, FR, s0, s1, p0, p1, 0.0, top, grey,
              side_shader=render_coat(FR, grey))
    add_block(model, FR, s0 + 0.02, s1 - 0.02, p0 + 0.02, p1 - 0.02, top,
              top + 0.015, PALE_ROOF, top_shader=speckle_shader(PALE_ROOF))
    for k in range(4):
        z = 0.17 + 0.29 * k
        for i in range(6):
            p = -0.31 + 0.114 * i
            wall_plate(model, "+s", s1, p, 0.055, z, z + 0.07, (12, 16, 18))
            wall_plate(model, "+s", s1, p - 0.012, 0.036, z + 0.02, z + 0.07,
                       WINDOW, 0.01)
    for p in (-0.23, 0.13):
        slats(model, 0.0, p, top + 0.015, 0.34, 3)
    limb(model, FR, [(0.2, -0.1, top), (0.2, -0.1, top + 0.13)], 0.035,
         (36, 36, 36))


# --- The tanks ----------------------------------------------------------------

def blue_tank(model, s, p, r, h):
    """A blue tank, the top of its side bare, two ladders up it."""
    lathe(model, FR, s, p, [
        (0.0, r, SKY_BLUE), (h - 0.17, r, MAUVE), (h, r, MAUVE)], n=26)
    for k, c in ((1.0, 1.0), (0.78, 1.1), (0.5, 1.0), (0.24, 1.1)):
        z = h + 0.016 * (1 - k)
        add_frustum(model, FR, s, p, r * k, r * k, z - 0.004, z + 0.004,
                    shade(MAUVE, c), n=26)
    for a in (-77, -95):
        at = along(FR, s, p, a)
        for k in range(14):
            z0, z1 = h * k / 14, h * (k + 1) / 14
            add_block(model, at, r, r + 0.012, -0.022, 0.022, z0, z1,
                      (14, 18, 52))
            add_block(model, at, r + 0.012, r + 0.014, -0.008, 0.008,
                      z0 + 0.007, z1 - 0.007, (120, 190, 240))


FLAME = 0.09, 0.11, 0.15, 0.13, 0.15, 0.11   # its height in each phase


def oil_store(model, phase):
    """The tanks at the left, the mains between them, the flare over
    them, whose flame rises and falls over the phases."""
    for k, h in enumerate((0.49, 0.6, 0.76, 0.75, 0.74)):
        vessel(model, -1.58, -1.115 + 0.388 * k, 0.152, 0.0, h,
               (190, 190, 190), hoops=0, stain=(120, 62, 58), rise=0.35)
    blue_tank(model, -1.085, -1.105, 0.288, 0.434)
    blue_tank(model, -0.85, 0.29, 0.25, 0.434)
    for s, p, h, r in ((-1.095, -0.475, 0.36, 0.1), (-1.09, -0.16, 0.37, 0.105)):
        lathe(model, FR, s, p, [
            (0.0, r, (140, 138, 138)), (h * 0.8, r, (96, 94, 96)),
            (h, r * 1.04, (92, 92, 98)), (h + 0.06, r * 0.7, (92, 92, 98)),
            (h + 0.08, 0.0, (92, 92, 98))], n=20,
              side_shader=rusted((132, 130, 130), (160, 84, 40), h,
                                 length=0.34, share=0.5))
    lying_tank(model, along(FR, -0.7, -0.42, 90), 0, 0, 0.1, 0.46, 0.1, WHITE,
               material=None)
    vessel(model, -0.99, -1.57, 0.112, 0.0, 0.11, WHITE, hoops=0,
           material=None)
    # A valve on the first blue tank, another where its pipe goes under.
    for s, p, z in ((-1.07, -1.08, 0.45), (-0.84, -0.87, 0.0)):
        add_block(model, FR, s - 0.04, s + 0.04, p - 0.04, p + 0.04, z,
                  z + 0.08, SKY_BLUE)
    # The pump house by the fence.
    s0, s1, p0, p1, h = -1.8, -1.24, -1.67, -1.46, 0.14
    concrete = (150, 150, 138)
    add_block(model, FR, s0, s1, p0, p1, 0.0, h, concrete,
              side_shader=blocks(FR, concrete),
              top_shader=speckle_shader((56, 56, 52)))
    for p in (-1.6, -1.545):
        lying_tank(model, FR, -1.5, p, h + 0.02, 0.24, 0.026, (196, 196, 196),
                   material=None)
    # The mains: up from the pumps, tank to tank, down from the blue one.
    for points in (
            ((-1.73, -1.52, h), (-1.73, -1.52, h + 0.09),
             (-1.73, -1.38, h + 0.09), (-1.73, -1.38, 0.0)),
            ((-1.3, -1.5, h), (-1.3, -1.5, h + 0.07), (-1.3, -1.36, h + 0.07),
             (-1.3, -1.36, 0.0)),
            ((-1.1, -1.05, 0.5), (-0.86, -0.83, 0.5), (-0.86, -0.83, 0.05)),
            ((-0.84, -0.83, 0.05), (-0.84, -0.66, 0.05)),
            ((-1.47, -0.39, 0.15), (-1.16, -0.39, 0.15)),
            ((-1.47, 0.0, 0.16), (-1.17, 0.0, 0.16)),
            ((-1.44, 0.36, 0.2), (-1.08, 0.36, 0.2)),
            ((-1.16, 0.06, 0.05), (-1.16, 0.3, 0.05)),
            ((-1.05, -0.1, 0.05), (-0.9, -0.1, 0.05))):
        piping(model, points, 0.036, MAIN)
    # A grey line before the tanks, from the lowest up to the last.
    piping(model, ((-1.41, -1.06, 0.33), (-1.41, -0.9, 0.48),
                   (-1.41, -0.69, 0.48), (-1.41, -0.57, 0.62),
                   (-1.41, -0.05, 0.6), (-1.41, 0.39, 0.61)), 0.022,
           (140, 146, 146))
    s, p, top = -0.9, -0.56, 1.06
    limb(model, FR, [(s, p, 0.0), (s, p, top)], 0.05, (174, 174, 186))
    lathe(model, FR, s, p, [
        (top, 0.03, (250, 60, 20)), (top + 0.03, 0.034, (255, 250, 40)),
        (top + FLAME[phase], 0.0, (255, 250, 40))], n=8)


# --- The offices --------------------------------------------------------------

def office(model):
    """The entrance on one floor, another over the rest."""
    coat = render_coat(FR, BEIGE, stain=0.08)

    def wing(s0, s1, p0, p1, z):
        add_block(model, FR, s0, s1, p0, p1, 0.0, z, BEIGE, side_shader=coat)
        for k, z0, colour in ((0.012, z - 0.02, (180, 164, 124)),
                              (-0.02, z - 0.012, PALE_ROOF)):
            add_block(model, FR, s0 - k, s1 + k, p0 - k, p1 + k, z0, z0 + 0.02,
                      colour, top_shader=speckle_shader(colour))

    def panes(side, at, centres, z, w=0.19, h=0.12):
        for c in centres:
            wall_plate(model, side, at, c, w, z, z + h, (112, 104, 124))
            for k in range(3):
                for j in range(2):
                    wall_plate(model, side, at, c + (k - 1) * 0.058, 0.044,
                               z + 0.01 + 0.055 * j, z + 0.052 + 0.055 * j,
                               (160, 156, 180), 0.01)
    end = 0.355
    wing(-0.405, end, -1.61, -1.25, 0.25)
    wing(-0.405, -0.2, -1.27, -1.09, 0.25)
    wing(-0.22, end, -1.27, -0.415, 0.54)
    slats(model, 0.07, -0.84, 0.548, 0.36, 5)
    panes("-p", -1.61, (-0.29, 0.215), 0.11)
    panes("+s", end, (-1.47,), 0.11)
    panes("-p", -1.27, (-0.087, 0.224), 0.385)
    panes("+s", end, (-1.135, -0.825, -0.515), 0.13)
    panes("+s", end, (-1.135, -0.825, -0.515), 0.385)
    for z in (0.13, 0.385):
        panes("-s", -0.22, (-0.825, -0.515), z)
    panes("-s", -0.405, (-1.35,), 0.11)
    wall_plate(model, "-p", -1.61, -0.018, 0.11, 0.0, 0.23, (20, 18, 14))
    wall_plate(model, "-p", -1.61, -0.008, 0.08, 0.0, 0.21, (82, 74, 54), 0.01)
    # A red emblem on either side of the door.
    for s, z in ((-0.135, 0.12), (0.1, 0.12)):
        for ds, dz in ((-0.02, 0.0), (0.02, 0.0), (0.0, 0.025), (-0.02, 0.05),
                       (0.02, 0.05)):
            wall_plate(model, "-p", -1.61, s + ds, 0.022, z + dz, z + dz + 0.025,
                       (212, 44, 48), 0.01)


# --- The switchyard -----------------------------------------------------------

def radiator(model, f, s0, s1, p0, p1, h):
    """A bank of brown fins, red between them."""
    add_block(model, f, s0, s1, p0, p1, 0.02, h, FIN,
              top_shader=speckle_shader(shade(BROWN, 0.8)))
    long = s1 - s0 > p1 - p0
    a, b = (s0, s1) if long else (p0, p1)
    n = round((b - a) / 0.052)
    for k in range(n):
        at = a + (b - a) * (k + 0.25) / n
        lo, hi = at, at + (b - a) * 0.4 / n
        out = 0.014
        add_block(model, f, *((lo, hi, p0 - out, p1 + out) if long else
                              (s0 - out, s1 + out, lo, hi)), 0.02, h + 0.01,
                  shade(BROWN, 0.82))


def transformer(model, s, p):
    """A brown transformer: insulators and coils on its lid, a bank of
    radiators before it, another at its right."""
    f = along(FR, s, p)
    h, dark = 0.4, (92, 74, 76)
    add_block(model, f, -0.24, 0.24, -0.17, 0.17, 0.0, h, BROWN,
              side_shader=weathered(BROWN, (74, 58, 60), size=0.08, share=0.6))
    add_block(model, f, -0.27, 0.27, -0.2, 0.2, h, h + 0.09, dark,
              top_shader=speckle_shader(BROWN))
    radiator(model, f, -0.3, -0.02, -0.36, -0.21, 0.41)
    radiator(model, f, 0.3, 0.42, -0.13, 0.1, 0.46)
    for i in range(3):
        for j in range(2):
            at = (-0.16 + 0.15 * i, -0.02 + 0.13 * j)
            for k in range(3):
                z = h + 0.09 + 0.025 * k
                add_frustum(model, f, *at, 0.05, 0.05, z, z + 0.013,
                            (84, 66, 58), n=8)
                add_frustum(model, f, *at, 0.036, 0.036, z + 0.013, z + 0.025,
                            BROWN, n=8)
    for s in (-0.16, 0.0, 0.16):
        limb(model, f, [(s, -0.15, h + 0.09), (s - 0.02, -0.21, h + 0.17)],
             0.024, (222, 220, 228))


def generator(model, s, p, *, w=0.13, colour=(196, 196, 202)):
    """A grey set in a frame, black vents on top."""
    add_block(model, FR, s - w, s + w, p - w, p + w, 0.0, 0.05,
              shade(colour, 0.7), side_shader=speckle_shader(shade(colour, .7)))
    ring_solid(model, FR, [(s + a * w * 0.9, p + b * w * 0.9) for a, b in
                           ((-1, -1), (1, -1), (1, 1), (-1, 1))], 0.05,
               [(s + a * w * 0.55, p + b * w * 0.7) for a, b in
                ((-1, -1), (1, -1), (1, 1), (-1, 1))], 0.14, colour)
    for q in (-0.045, 0.045):
        add_block(model, FR, s - w * 0.4, s + w * 0.4, p + q - 0.03,
                  p + q + 0.03, 0.14, 0.16, (50, 50, 54))


def switchyard(model):
    """Two transformers, breakers and a gantry behind them, machinery
    along the back fence."""
    for s in (-0.14, 1.16):
        transformer(model, s, 1.08)
    for s, p in ((0.1, 1.5), (0.12, 1.72), (-0.1, 1.5), (-0.1, 1.72),
                 (-0.3, 1.62)):
        vessel(model, s, p, 0.05, 0.0, 0.33, (226, 226, 226), hoops=0,
               material=None)
    for s in (-0.02, 0.5):
        lattice_tower(model, FR, s, 1.6, 0.07, 0.03, 0.42, STEEL, levels=3,
                      w=0.018)
        limb(model, FR, [(s, 1.32, 0.42), (s, 1.76, 0.42)], 0.026, STEEL)
    for p in (1.36, 1.6, 1.74):
        limb(model, FR, [(-0.4, p, 0.42), (0.62, p, 0.42)], 0.016, STEEL)
    generator(model, 1.15, 1.68)
    generator(model, 1.52, 1.62, w=0.16)
    for s, p in ((-1.7, 0.8), (-1.67, 1.3), (-1.6, 1.68), (-1.35, 1.68)):
        generator(model, s, p, w=0.12, colour=(160, 160, 160))
    teal = (190, 214, 214)
    add_block(model, FR, -1.12, -0.82, 1.45, 1.76, 0.0, 0.18, teal,
              top_shader=weathered(teal, (104, 122, 128), size=0.1))
    # Spare parts in the grass.
    for s, p in ((0.34, 1.12), (1.6, 0.86)):
        for ds, dp, r in ((0.0, 0.0, 0.06), (0.07, 0.03, 0.045),
                          (-0.06, 0.05, 0.05)):
            add_frustum(model, FR, s + ds, p + dp, r, r * 0.6, 0.0, 0.06,
                        (200, 200, 202), n=6,
                        side_shader=speckle_shader((200, 200, 202)))


def oilkraftwerk(phase):
    model = Model()
    kerb = (206, 204, 194)
    edge = 1.83
    lot = [(0.93, -1.79), (0.93, -0.6), (1.37, -0.6), (1.37, 0.42),
           (1.84, 0.42), (1.84, 0.06), (1.745, 0.04), (1.745, -0.6),
           (1.79, -0.64), (1.79, -1.79)]
    ground(model, PLOT, yard(
        FR, GRASS, grain=0.45, blotch=0.3,
        zones=[(-1.86, 0.68, -1.86, 0.35, RUBBLE),
               (-1.86, -0.4, 0.3, 1.86, RUBBLE),
               (0.93, 1.79, -1.79, -0.6, ASPHALT),
               (1.37, 1.745, -0.62, 0.42, ASPHALT),
               (1.7, 1.84, 0.06, 0.42, ASPHALT)],
        lines=[(*a, *b, 0.024, kerb) for a, b in zip(lot, lot[1:] + lot[:1])]))
    front = 0.43
    palings(model, FR, [(-edge, -edge), (front, -edge), (front, 0.67),
                        (edge, 0.67), (edge, edge), (-edge, edge)],
            0.0, 0.19, PICKET, pitch=0.0388, w=0.5, rails=(),
            closed=True)
    boiler_house(model)
    striped_stack(model, -0.945, 0.32)
    mouth = striped_stack(model, -0.95, 0.735)
    oil_store(model, phase)
    office(model)
    switchyard(model)
    # Before the fence: covered mains, a rail round the lawn, trees.
    for p in (-1.63, -1.02, -0.49, 0.08):
        lying_tank(model, along(FR, 0.565, p, 90), 0, 0, 0.06, 0.28, 0.068,
                   (222, 206, 206), material=None)
    rail = [(0.7, -1.84), (0.7, -0.49), (1.3, -0.49)]
    for (s0, p0), (s1, p1) in zip(rail, rail[1:]):
        limb(model, FR, [(s0, p0, 0.07), (s1, p1, 0.07)], 0.02,
             (184, 184, 188))
        for k in range(5):
            s, p = s0 + (s1 - s0) * k / 4, p0 + (p1 - p0) * k / 4
            limb(model, FR, [(s, p, 0.0), (s, p, 0.08)], 0.02, (164, 164, 170))
    for s, p, h, colour in ((1.13, -0.3, 0.66, (98, 110, 18)),
                            (1.23, 0.18, 0.76, (100, 114, 20)),
                            (0.84, 0.18, 0.72, (128, 100, 28))):
        leafy(model, FR, s, p, h, colour=colour)
    for s, p, colour, a, kind in (
            (1.21, -1.31, (248, 250, 252), 0, "saloon"),
            (1.17, -1.07, (240, 246, 250), 0, "saloon"),
            (1.18, -0.795, (255, 190, 46), 0, "saloon"),
            (1.57, -0.29, (34, 158, 116), 90, "old")):
        motorcar(model, FR, s, p, colour, a=a, kind=kind)
    return model, mouth
