"""HIGH_SCHOOL_2: an old school of four pale wings round a court, a gate in
the middle of each under a gable, round on two sides and pointed on the
other two."""
from __future__ import annotations

from tools.threed.building_kit import ground, plot_corners
from tools.threed.plot import box, limb, on_wall, plate
from tools.threed.props import along, plot_of, rect, vaulted
from tools.threed.render import LIT, Model
from tools.threed.solids import add_block, add_face, add_prism, ngon
from tools.threed.special_colours import LAMPS
from tools.threed.textures import roofing, sheeting, weathered, yard
from tools.threed.trees import SPINDLE, tree

DIMS = (2, 2)
PLOT = plot_of(DIMS, (120, 1.24, 1.24))
FR = PLOT[0]

WALL = (255, 246, 238)
PIER = (232, 218, 206)
EDGE = (208, 192, 178)
SLATE = (98, 106, 104)
IRON = (34, 36, 38)

# The wings run from the court to the street, their ridge in the middle.
COURT, RIDGE, STREET = 0.577, 0.906, 1.225
EAVE, TOP = 0.74, 1.02
STOREYS = (0.05, 0.315, 0.565)
PIERS = (0.3, 0.46, 0.62, 0.77, 0.92, 1.06)
WINDOWS = (0.21, 0.39, 0.53, 0.7, 0.835, 0.995)


def both(at):
    return [t * k for t in at for k in (-1, 1)]


def windows(model, f, side, wall, at, floors):
    """Tall ones, with panes that catch the light by turns."""
    w, h = 0.072, 0.148
    for z in floors:
        for t in at:
            plate(model, f, side, wall, box(t - w / 2, t + w / 2, z, z + h),
                  (142, 136, 136), off=0.006)
            for k in range(6):
                a = t + (-0.024 if k % 2 else 0.0)
                b = z + 0.014 + 0.02 * k
                plate(model, f, side, wall, box(a, a + 0.024, b, b + 0.02),
                      (232, 218, 250), off=0.01)


def facade(model, f, side, wall, piers, at):
    """Piers from the ground to the eave, a double moulding between the
    storeys."""
    half = STREET if side == "s" else COURT
    for t in piers:
        on_wall(model, f, side, wall, (t,), 0.045, 0, EAVE, PIER, 0.012)
        on_wall(model, f, side, wall, (t - 0.018,), 0.014, 0, EAVE, EDGE, 0.016)
    for z in (0.23, 0.265, 0.485, 0.52):
        on_wall(model, f, side, wall, (0.0,), 2 * half, z, z + 0.014, PIER, 0.014)
    on_wall(model, f, side, wall, (0.0,), 2 * half, 0, 0.02, EDGE, 0.018)
    windows(model, f, side, wall, at, STOREYS)


def gate(model, f):
    wood = sheeting(FR, (122, 78, 70), pitch=0.04, depth=0.3)
    plate(model, f, "s", STREET, box(-0.12, 0.12, 0, 0.06), (150, 138, 126),
          off=0.02)
    plate(model, f, "s", STREET, box(-0.105, 0.105, 0, 0.25), (122, 78, 70),
          off=0.024, shader=wood)
    plate(model, f, "s", STREET, box(-0.006, 0.006, 0, 0.25), (20, 14, 14),
          off=0.028)
    for t in (-0.15, 0.15):
        s = STREET + 0.03
        limb(model, f, [(STREET, t, 0.31), (s + 0.02, t, 0.31)], 0.02, IRON)
        add_block(model, f, s - 0.012, s + 0.012, t - 0.012, t + 0.012, 0.25,
                  0.3, LAMPS[2], material=LIT)


def round_gable(model, f, plaster):
    """An arched roof right across the wing, a clock at either end."""
    def slates(fr, colour):
        return roofing(fr, colour, course=0.028, tab=0.035)
    vaulted(model, f, COURT, STREET, -0.31, 0.31, EAVE - 0.02, 0.26, plaster,
            SLATE, z0=EAVE - 0.02, n=16, wall_colour=WALL, tiles=slates)
    for side, wall in (("s", STREET), ("back s", COURT)):
        for r, c, off in ((0.045, (150, 152, 152), 0.022),
                          (0.033, (226, 230, 230), 0.026)):
            plate(model, f, side, wall, ngon(0.0, 0.86, r, 12), c, off=off)
        plate(model, f, side, wall, box(-0.005, 0.005, 0.86, 0.885), IRON,
              off=0.03)
    limb(model, f, [(RIDGE, 0, TOP - 0.03), (RIDGE, 0, TOP + 0.24)], 0.012, IRON)


def pointed_gable(model, f, plaster):
    """A small roof across the wing between two white barge boards."""
    w, low, top = 0.15, EAVE - 0.02, 0.945
    a, b = COURT - 0.02, STREET + 0.02
    slates = roofing(f, SLATE, course=0.028, tab=0.035)
    for t in (-w, w):
        add_face(model, [f.world(a, t, low), f.world(b, t, low),
                         f.world(b, 0, top), f.world(a, 0, top)], SLATE,
                 outward=f.world(RIDGE, 0, 0), shader=slates)
    for side, wall in (("s", STREET), ("back s", COURT)):
        plate(model, f, side, wall, [(-w, low), (w, low), (0, top - 0.01)], WALL,
              off=0.016, shader=plaster)
    for s in (a, b):
        limb(model, f, [(s, -w, low), (s, 0, top), (s, w, low)], 0.022,
             (255, 246, 240))


def slope(low, s):
    """A point on the roof of a wing whose eave is at `low`."""
    return TOP + (EAVE - TOP) * (s - RIDGE) / (low - RIDGE)


def roof(model, f):
    slates = roofing(f, SLATE, course=0.028, tab=0.035)
    for low, eave in ((STREET, STREET + 0.02), (COURT, COURT - 0.02)):
        z = slope(low, eave)
        under = f.world(RIDGE, 0, 0)
        add_face(model, [f.world(eave, -eave, z), f.world(eave, eave, z),
                         f.world(RIDGE, RIDGE, TOP), f.world(RIDGE, -RIDGE, TOP)],
                 SLATE, outward=under, shader=slates)
        # A dark gutter, and the skylights just above it.
        limb(model, f, [(eave, -eave, z), (eave, eave, z)], 0.012, (84, 90, 90))
        out = 1 if low > RIDGE else -1
        for t in both((0.42, 0.71, 1.0) if out > 0 else (0.42,)):
            for w, c, lift in ((0.026, (34, 42, 58), 0.006),
                               (0.011, (84, 106, 120), 0.012)):
                a, b = (low - out * (0.06 + d * w * 1.2) for d in (-1, 1))
                add_face(model, [f.world(s, q, slope(low, s) + lift)
                                 for s, q in rect(a, b, t - w, t + w)], c,
                         outward=under)
        limb(model, f, [(eave, eave, z), (RIDGE, RIDGE, TOP)], 0.014, (76, 80, 80))
    limb(model, f, [(RIDGE, -RIDGE, TOP), (RIDGE, RIDGE, TOP)], 0.014,
         (76, 80, 80))
    for t in both((0.35, 0.72)):
        add_block(model, f, RIDGE - 0.07, RIDGE + 0.07, t - 0.025, t + 0.025,
                  TOP - 0.1, TOP + 0.06, (244, 226, 212))
        for d in (-0.035, 0.035):
            add_prism(model, f, ngon(RIDGE + d, t, 0.014, 6), TOP + 0.06,
                      TOP + 0.064, (50, 34, 30))


def high_school_2():
    model = Model()
    ground(model, yard(FR, (158, 154, 144), setts=0.07, discs=(
        (0.0, 0.0, 0.34, (94, 134, 58)),)), DIMS, plot_corners(*PLOT))
    plaster = weathered(WALL, (246, 235, 226), size=0.12, share=0.4)
    for k in range(4):
        f = along(FR, 0, 0, 90 * k)
        reach = COURT if k % 2 else STREET      # the wings meet at the corners
        add_block(model, f, COURT, STREET, -reach, reach, 0, EAVE, WALL,
                  side_shader=plaster)
        middle = () if k % 2 else (0.105,)
        facade(model, f, "s", STREET, both(middle + PIERS), both(WINDOWS))
        facade(model, f, "back s", COURT, both(middle + PIERS[:1]),
               both((0.21, 0.42)))
        windows(model, f, "s", STREET, (0.0,), STOREYS[1:])
        windows(model, f, "back s", COURT, (0.0,), STOREYS)
        gate(model, f)
        roof(model, f)
        (pointed_gable if k % 2 else round_gable)(model, f, plaster)
    for s, p, h, r in ((0.02, -0.05, 1.18, 0.14), (-0.2, 0.24, 1.02, 0.12),
                       (0.2, 0.26, 0.9, 0.1)):
        tree(model, FR, s, p, h, r, (72, 168, 26), SPINDLE, foot=0.06)
    return model
