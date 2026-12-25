"""The lorries whose bonnet, cab or load sections cannot draw, written as
the private cars are (`cars.py`).

Each is put together from a few things: wheels, a frame, a cab, a bonnet
and what carries the load.  Their numbers are read off pak128's side view
from the left, in pixels: along it from its middle, the front positive, and
up from the ground.  What is painted `load` is there only when the lorry is
loaded, in the paints of its goods (`loads.LOADS`).
`fit.py` keeps the light and the paints it finds in `specs/lorries.json`."""
from __future__ import annotations

from tools.threed.special_colours import PLAYER

from .parts import axles, box, hull
from .shapes import shape


def lorry(wide: float, *things):
    """All of the `things`, each a function of the width."""
    return lambda m: [part for thing in things for part in thing(wide)]


def on(paint, s0, s1, z0, z1, out=0.2):
    """A board or a stripe along both sides, `out` over them."""
    return lambda wide: [box(paint, s0, s1, 1, z0, z1,
                             p=(wide + out - 1) / 2)]


def ribs(paint, s0, n, step, z0, z1):
    return lambda wide: [box(paint, s0, s0 + 1, 1, z0, z1,
                             p=(wide - 0.7) / 2, row=(n, step))]


def block(paint, s0, s1, wide, z0, z1, **more):
    return lambda _: [box(paint, s0, s1, wide, z0, z1, **more)]


def solid(paint, back, front, **more):
    return lambda _: [hull(paint, back, front, **more)]


def wheels(*at, d=5):
    return lambda wide: [part for s in at
                         for part in axles(s, d, wide / 2 - 0.45)]


def lamps(tail, nose, z=3, low=3, within=1.4):
    return lambda wide: [
        box("head", nose - 0.8, nose + 0.1, 2, z, z + 1.1,
            p=wide / 2 - within),
        box("red", tail - 0.1, tail + 0.8, 1.2, low, low + 1.1,
            p=wide / 2 - within)]


# --- Its cab -----------------------------------------------------------------

def cab(s0, s1, waist, eaves, low=2.5, window=(1, 0), up=1.2):
    """A box with a windscreen in front and a window on either side that
    ends so far from the back and from the front."""
    a, b = window
    return lambda wide: [
        box("cab", s0, s1, wide - 1, low, eaves),
        box("roof", s0, s1 - 0.6, wide - 2.5, eaves - 0.5, eaves + up, r=0.3),
        box("glass", s0 + a, s1 - b, wide - 0.8, waist, eaves - 0.3),
        box("glass", s1 - 1, s1 + 0.1, wide - 2.5, waist, eaves - 0.3)]


def bonnet(s0, s1, high, low, front, lid=1, d=5):
    """From the cab to `s1`, `high` at the one and `low` at the other,
    narrower to the front, `lid` pixels of it painted as its top is, between
    mudguards over the wheels at `front`."""
    def parts(wide):
        inner, pair = wide - 2, {"p": wide / 2 - 0.9}
        return [hull("cab", (s0, inner, 2.5, high), (s1, inner - 1, 2.5, low),
                     r=0.15),
                hull("hood", (s0, inner + 0.1, high - lid, high + 0.1),
                     (s1, inner - 0.9, low - lid, low + 0.1), r=0.15),
                hull("guard", (front - d / 2 - 1, 1.8, 2, 3),
                     (front - 1, 1.8, d - 0.5, d + 0.5), **pair),
                hull("guard", (front - 1, 1.8, d - 0.5, d + 0.5),
                     (s1 - 0.3, 1.8, d - 1.5, d - 0.5), **pair),
                box("grille", s1 - 0.5, s1 + 0.1, inner - 3.5, 2.5, low - 1)]
    return parts


# --- What carries the load ---------------------------------------------------

def tank(s0, s1, low, high, r=0.6):
    """Its ends are drawn in."""
    def parts(wide):
        end, whole = (wide - 2, low + 1, high - 1), (wide, low, high)
        ring = ((s0, *end), (s0 + 1.5, *whole), (s1 - 1.5, *whole),
                (s1, *end))
        return [*(hull("tank", *pair, r=r) for pair in zip(ring, ring[1:])),
                box("crown", s0 + 1.5, s1 - 1.5, wide / 2, high - 1,
                    high + 0.1)]
    return parts


def drum(*rings):
    """A mixer's, by its cross-sections `(s, width, bottom, top)`."""
    return lambda _: [hull("drum", *pair, r=1)
                      for pair in zip(rings, rings[1:])]


def bed(s0, s1, low, high, heap=0.0):
    """Four walls round a floor, filled nearly to the rim, from where the
    load slopes up on every side, `heap` high in the middle."""
    a, b, third = s0 + 0.8, s1 - 0.8, (s1 - s0) / 3

    def parts(wide):
        inner, rim = wide - 1.6, high - 0.4
        ends = [(s, inner, rim, rim + up) for s, up in (
            (a, 0.1), (a + third, heap), (b - third, heap), (b, 0.1))]
        return [
            box("floor", s0, s1, wide - 1, low, low + 0.5),
            box("bed", s0, s1, 0.8, low, high, p=wide / 2 - 0.4),
            box("bed", s0, s0 + 0.8, wide - 0.5, low, high),
            box("bed", s1 - 0.8, s1, wide - 0.5, low, high),
            box("load", a, b, inner, low, rim),
            *(hull("load", *pair, top=0.4) for pair in zip(ends, ends[1:]))]
    return parts


def van(s0, s1, low, high):
    return lambda wide: [box("side", s0, s1, wide, low, high),
                         box("lid", s0, s1, wide - 0.2, high - 0.2,
                             high + 0.1)]


# --- The lorries there are ---------------------------------------------------

BLUE, _ = PLAYER                # from the darkest
BLACK = (0, 0, 0)


def mack(s, back=0.0):
    """An American cab, `back` longer than the least, and its bonnet, the
    windscreen at `s`."""
    return [cab(s - 6 - back, s, 8, 10.8, up=0.7, window=(1.5 + back, 0)),
            bonnet(s, s + 8, 8, 6, s + 5),
            on("step", s - 6 - back, s + 2, 1, 2.7),
            block("step", s + 7.5, s + 8.8, 11, 1, 2.6)]


MACK = {"glass": BLACK, "grille": (85, 88, 89), "hub": (132, 132, 132),
        "tyre": BLACK}
MACK_BLUE = {**MACK, "cab": BLUE[4], "hood": BLUE[5], "roof": BLUE[6],
             "guard": BLUE[3]}
MACK_RED = {**MACK, "cab": (160, 16, 16), "hood": (226, 28, 28),
            "roof": (240, 36, 32), "guard": (140, 14, 14)}


def white(*load):
    return lorry(11, wheels(-7.5, -1, 15), *load,
                 cab(5, 12, 9, 10.6, up=0.8, window=(3, 2)),
                 block("cab", 11, 12.4, 1.8, 8.5, 10.6),
                 bonnet(12, 19, 8.4, 6.6, 15),
                 on("step", 5, 13, 1.8, 3),
                 block("guard", 20, 21, 11, 1.2, 2.4),
                 block("guard", 18.5, 20.5, 1, 1.2, 2.4, p=3))


WHITE = {"cab": (150, 150, 142), "hood": (185, 185, 175),
         "roof": (187, 187, 177), "guard": (183, 183, 173), "glass": BLACK,
         "grille": (80, 80, 76), "step": (184, 184, 174),
         "hub": (150, 150, 142), "tyre": (50, 50, 48)}


def old(s, *load):
    """No cab, a windscreen and a seat behind a narrow bonnet, over a
    front axle at `s`."""
    return lorry(10, wheels(s, s - 17.5), *load,
                 block("frame", s - 22, s + 2, 6, 2, 3.5),
                 block("frame", s - 14, s - 3, 9.6, 2, 3),
                 block("seat", s - 9, s - 4.5, 7, 3, 5),
                 block("seat", s - 9.5, s - 8.5, 7, 4, 8),
                 bonnet(s - 4.3, s + 2, 6.8, 6.4, s, lid=2.5),
                 block("pane", s - 4.8, s - 4.3, 6, 6.8, 9.4),
                 block("post", s - 4.8, s - 4.3, 0.8, 5, 10.2, p=3.2))


OLD = {"cab": (124, 124, 120), "guard": (105, 105, 103),
       "pane": (150, 170, 168), "post": BLACK, "tyre": (20, 14, 10),
       "hub": (88, 58, 32), "frame": (128, 128, 124), "seat": (52, 50, 48),
       "grille": (70, 70, 68)}


def stakes(s0, n, step, high):
    return lambda wide: [box("stake", s0, s0 + 0.8, 0.8, 3.5, high,
                             p=wide / 2 + 0.1, row=(n, step))]


def tatra(back, high, n, step):
    return lorry(12, wheels(-15, -9, 9), lamps(-20.5, 14, 2.5, 4),
                 block("frame", -20.5, 12, 9.5, 1.5, 5),
                 cab(back, 5, 8.6, 11.4, window=(3, 0), up=0.9),
                 bonnet(5, 13.5, 8.6, 7.6, 9),
                 bed(-21, back - 0.3, 4.8, high, 4),
                 on("rib", -21, back - 0.3, 4.8, 5.6),
                 on("rib", -21, back - 0.3, high - 0.8, high),
                 ribs("rib", -21, n, step, 4.8, high))


TATRA = {"cab": BLUE[6], "hood": BLUE[7], "roof": BLUE[7], "guard": BLUE[5],
         "glass": (128, 128, 128), "bed": BLUE[4], "rib": BLUE[2],
         "floor": (120, 117, 128), "tyre": BLACK, "hub": (190, 190, 190),
         "grille": BLUE[3], "frame": (107, 107, 104)}

cistern = lorry(
    11, wheels(-15.5, 3), lamps(-21.5, 4.8, 5, 3),
    block("base", -22, -8, 10.6, 2, 5.4),
    block("tank", -22, -8, 10, 5.4, 9.4, r=0.35),
    on("yellow", -22, -8, 5.2, 6.2, -0.2),
    on("dark", -22, -8, 6.2, 7.2, -0.8),
    block("dome", -20, -18, 2.5, 9, 10.2, row=(3, 4)),
    ribs("mark", -18, 3, 2, 7.9, 8.8),
    cab(-8, -2, 7.6, 11.4, up=1.2, window=(2, 0.5)),
    bonnet(-2, 4.5, 6.8, 6, 3))
CISTERN = {"cab": BLUE[6], "hood": BLUE[7], "roof": BLUE[1],
           "guard": BLUE[5], "glass": (196, 192, 190),
           "grille": (200, 200, 200), "base": (100, 0, 0),
           "yellow": (224, 180, 0), "dark": (72, 72, 72),
           "dome": (40, 40, 40), "tank": (170, 168, 166), "tyre": BLACK,
           "hub": (170, 170, 170)}

farm = lorry(
    10, wheels(0, d=5), wheels(-17, d=7.5),
    lamps(-21.5, 3.5, 4, 3.5, within=3),
    block("frame", -20, 3, 4, 2.5, 5),
    solid("cab", (-12, 5.5, 3.5, 7.8), (3.5, 5, 3.5, 6.8)),
    solid("hood", (-12, 5.6, 6.4, 7.9), (3.5, 5.1, 5.4, 6.9), r=0.15),
    block("grille", 3.4, 3.7, 3.5, 4.8, 6),
    block("frame", -20.5, -12, 7, 4, 8), block("pane", -20, -12.4, 7.4, 8, 12),
    block("pipe", -20.6, -19.8, 1, 5, 12, p=3.6),
    block("pipe", -12.6, -11.8, 1, 5, 12, p=3.6),
    block("pipe", -8, -7, 1, 6, 11, p=1),
    solid("guard", (-20.5, 1.6, 5.5, 7), (-17, 1.6, 7.4, 8.4), p=4),
    solid("guard", (-17, 1.6, 7.4, 8.4), (-13, 1.6, 6, 7), p=4),
    block("roof", -21.5, -11.4, 9, 11.8, 13, r=0.2))
FARM = {"cab": BLUE[3], "hood": BLUE[5], "roof": BLUE[5], "guard": BLUE[3],
        "grille": (49, 54, 57), "frame": (45, 47, 50), "pane": (90, 96, 102),
        "pipe": (54, 63, 72), "tyre": (16, 16, 16), "hub": (160, 160, 160)}


def carrier(high, heap):
    """A small bonnet and cab before a yellow body."""
    return lorry(10, wheels(1.5, 17.5, d=4.4),
                 lamps(-7.2, 19.5, 5, 3.5, within=1),
                 block("frame", -7, 18, 7, 2, 4),
                 bed(-7, 8, 3.8, high, heap), on("rim", -7, 8, 6, 7),
                 block("cab", 8.4, 13, 9, 2.5, 7.2),
                 block("post", 8.5, 12.8, 8.4, 7.2, 10.8),
                 block("glass", 9.4, 11.8, 8.8, 7.2, 10.8),
                 block("glass", 12.5, 13.1, 7, 7.2, 10.6),
                 block("roof", 8, 13.4, 9, 10.7, 11.7, r=0.2),
                 bonnet(13, 19.6, 6, 5, 17.5, d=4.5))


CARRIER = {"roof": BLUE[5], "glass": (192, 192, 192), "post": (162, 98, 6),
           "bed": (229, 189, 1), "rim": (115, 0, 3), "floor": (115, 0, 3),
           "frame": (80, 72, 72), "grille": (114, 76, 69), "tyre": BLACK,
           "hub": (170, 170, 170)}

SHAPES = [
    shape(lorry(11, *mack(0.5), wheels(-18, -11, 5.5), lamps(-22, 9),
                block("frame", -22, -5.5, 9, 2.5, 5),
                block("plate", -16, -12, 5, 5, 5.2),
                block("step", -7, -6, 1, 5, 13, p=4)),
          "PMNV_50_Mack", **MACK_BLUE, frame=(247, 239, 239),
          plate=(120, 120, 120), step=(214, 214, 214)),
    shape(lorry(11, *mack(8, 7.5), wheels(-18, -12, 13), lamps(-22, 16.5),
                block("frame", -22, -5.5, 9, 2.5, 5),
                block("plate", -16, -12, 5, 5, 5.2),
                on("cab", -0.5, 3, 7.5, 10.5, -0.5),
                on("pipe", 0, 1.2, 3, 11.4),
                block("pipe", 15.6, 16.7, 9, 2.6, 5)),
          "PMNV-PB1970", **MACK_RED, frame=(247, 239, 239),
          plate=(120, 120, 120), step=BLUE[6], pipe=(214, 214, 214)),
    shape(lorry(11, *mack(0.5), wheels(-25, -18, 5), lamps(-28, 9),
                block("frame", -29, -5.5, 8, 1.5, 4),
                block("pipe", -7, -6, 1, 5, 12, p=4),
                block("pipe", 8, 9.2, 9, 2.6, 4.5),
                drum((-30, 5, 8.5, 12), (-26, 10, 5, 13.4),
                     (-21.5, 11, 3.8, 13.6)),
                solid("band", (-21.5, 11.1, 3.7, 13.7),
                      (-20.4, 11.1, 3.6, 13.6), r=1),
                drum((-20.4, 11, 3.7, 13.5), (-14, 10.5, 3.8, 12.4),
                     (-7, 6, 5, 9.6))),
          "PMNV_Concrete_Truck", **MACK_RED, frame=(170, 164, 164),
          step=(222, 216, 216), pipe=(214, 214, 214), drum=(226, 226, 226),
          band=BLUE[6]),
    shape(lorry(11, *mack(13.5), wheels(-17, -10, 17.5), lamps(-22, 22),
                tank(-22.5, 7, 4.6, 11.8), on("stripe", -21, 5.5, 7.4, 8.4),
                on("skirt", -21, -7, 2, 4.8, -0.6),
                block("under", -7, 7.5, 10, 1.5, 5)),
          "Fluid_Truck_2 Concrete_Truck_0 Milk_Truck_1", **MACK_BLUE,
          under=(80, 80, 76), stripe=BLUE[2], skirt=BLUE[3]),
    shape(lorry(12, wheels(-18.5, -12.5, 4), lamps(-22, 10, 2.5),
                cab(3, 10, 8, 12.4, window=(1.5, 1), up=0.8),
                on("skirt", 3, 10, 2, 4.5, -0.8),
                block("grille", 9, 10.2, 7, 4.5, 6),
                on("skirt", -22, -3, 3.5, 5.4, -1),
                block("frame", -23, 3, 9, 3, 6.2),
                block("stand", -3.5, -0.5, 5, 5, 16),
                drum((-25, 5, 10.5, 14.5), (-21, 9.5, 7.5, 15),
                     (-15, 11.5, 5.6, 14.4), (-9, 10, 5.4, 12.8),
                     (-4, 5.5, 6.5, 11)),
                block("stand", -28, -25, 5, 13.5, 15.5),
                solid("drum", (-27, 3, 6.5, 8), (-23, 3, 10, 13))),
          "Concrete_Truck_1", cab=BLUE[6], roof=BLUE[7],
          glass=(128, 128, 128), skirt=BLUE[2], grille=BLUE[3],
          frame=(128, 128, 128), stand=(210, 210, 210), tyre=BLACK,
          drum=(225, 192, 12)),
    shape(white(bed(-13, 5, 4, 9.6, 2.5), ribs("rib", -13, 4, 5.6, 4, 9.6)),
          "RVg_1064_White_Bulk RVg_1064_White_Cement", **WHITE,
          bed=(140, 140, 133), rib=(95, 94, 96), floor=(69, 68, 65)),
    shape(white(van(-13, 5, 4, 12), ribs("rib", -13, 4, 5.6, 4, 12.2)),
          "RVg_1064_White_Cooled RVg_1064_White_Goods", **WHITE),
    shape(white(tank(-12, 4.5, 4, 10.6), block("under", -12, 5, 9, 2.5, 5),
                on("under", -11, 3.5, 4.6, 6.6, -0.2),
                block("end", -12.8, -12, 10, 3, 10)),
          "RVg_1064_White_Fluid", **WHITE, under=(60, 58, 56)),
    shape(old(0, bed(-22.5, -9.5, 3, 7, 2.5), stakes(-21.5, 4, 3.6, 10)),
          "RVg-LK_Grain_Truck", **OLD, hood=(66, 96, 180),
          bed=(104, 66, 36), floor=(40, 30, 22), stake=(118, 118, 120),
          load=(212, 172, 106)),
    shape(old(5, block("floor", -20.5, -4.5, 10, 3, 5.4),
              stakes(-20, 5, 3.5, 9.4),
              block("load", -20.5, -4.8, 9.4, 5.4, 9)),
          "RVg-LK_Plank_Truck", **OLD, hood=(222, 226, 228),
          floor=(56, 54, 52), stake=(110, 112, 112), load=(126, 74, 40)),
    shape(old(0, block("floor", -22.5, -9.5, 9.4, 3, 5),
              bed(-22.5, -9.5, 4, 6.4), stakes(-13, 2, 3, 8.5),
              block("load", -18, -13.5, 6, 5, 9.6, r=0.8)),
          "RVg-LK_Steel_Truck", **OLD, hood=(188, 40, 36),
          bed=(74, 50, 32), floor=(44, 38, 34), stake=(118, 118, 120),
          load=(190, 188, 184)),
    shape(old(0, tank(-23.5, -9, 4.5, 9),
              block("floor", -22.5, -9.5, 9, 3, 4.6)),
          "RVg-LK_Cement_Truck", **OLD, hood=(190, 190, 186),
          floor=(96, 62, 36), tank=(150, 150, 146)),
    shape(old(0, solid("cover", (-22.5, 10.4, 4.5, 12),
                       (-9.8, 10.4, 4.5, 12), r=0.35),
              block("inside", -22.8, -9.5, 8, 5, 11.2),
              on("floor", -22.5, -9.6, 3, 4.8)),
          "RVg-LK_Goods_Truck", **OLD, hood=(206, 206, 202),
          floor=(112, 70, 38), inside=(20, 18, 16), cover=(226, 226, 220)),
    shape(lorry(11, wheels(-13, 7), lamps(-19.5, 11.5, 4.5),
                block("frame", -20, 8, 9, 1.5, 4),
                cab(-1.5, 3.5, 7.4, 10.4, window=(1.4, 0.6), up=1.4),
                bonnet(3.5, 11.5, 7, 6, 7),
                bed(-20.2, -2, 3.8, 7.8, 4),
                on("rim", -20.2, -2, 7.1, 7.8), on("rim", -20.2, -2, 3.8, 4.5),
                ribs("rim", -20.2, 5, 4.3, 3.8, 7.8)),
          "Bulk_Truck_4", cab=(180, 0, 0), hood=(236, 0, 0),
          roof=BLUE[6], guard=(136, 0, 0), glass=(200, 200, 200),
          grille=(60, 60, 60), bed=BLUE[6], rim=BLUE[2],
          floor=(120, 120, 120), frame=BLACK, tyre=BLACK,
          hub=(130, 130, 130)),
    shape(lorry(11, wheels(-17.5, 1), lamps(-7.6, 5, 3.6, 7, within=2.6),
                block("frame", -21, 3, 5, 1.8, 3.6),
                cab(-7.5, -3, 7.6, 10.4, up=0.9, window=(1, 0)),
                bonnet(-3, 4.4, 7.4, 6, 1),
                block("chrome", 3.6, 4.7, 9.5, 2.5, 4.6),
                on("step", -7, -3, 1.6, 2.8)),
          "mja-Zil130-128set", cab=BLUE[4], hood=BLUE[5], roof=BLUE[7],
          guard=BLUE[3], glass=(158, 147, 168), chrome=(236, 236, 240),
          frame=(50, 50, 52), step=(98, 73, 24), tyre=BLACK,
          hub=(150, 150, 150)),
    shape(cistern, "Fluid_Truck_3", **CISTERN, mark=(236, 0, 0)),
    shape(cistern, "Milk_Truck_2", **CISTERN, mark=(250, 250, 250)),
    shape(old(3.5, block("floor", -20.5, -6, 9, 2.5, 5),
              solid("fender", (-17.5, 1.6, 3.5, 4.5), (-14, 1.6, 5, 6), p=4),
              solid("fender", (-14, 1.6, 5, 6), (-10.5, 1.6, 3.5, 4.5), p=4),
              block("load_wheel", -10.5, -6, 8, 4.5, 8.5, r=0.5),
              block("load_wheel", -20.5, -16, 8, 4.5, 8.5, r=0.5),
              block("load_frame", -20.5, -6, 6, 6, 8),
              block("load_fender", -10, -6.5, 7, 8, 9.6, r=0.3),
              block("load_fender", -20, -17, 7, 8, 9.6, r=0.3),
              block("load_post", -13, -12.4, 0.8, 7, 12, p=2.6)),
          "Car_Transporter_1", **OLD, hood=(188, 40, 36),
          floor=(50, 49, 48), fender=(160, 160, 156),
          load_wheel=(52, 34, 22), load_frame=(60, 60, 58),
          load_fender=(190, 190, 186), load_post=BLACK),
    shape(lorry(11, wheels(-2.5, 16), lamps(-10.5, 20, 5, 4),
                cab(5.5, 13.5, 8, 11.4, window=(3.5, 1), up=1),
                bonnet(13.5, 20.5, 8.2, 7, 16),
                tank(-8.8, 5.5, 4, 10.4), block("under", -9, 5.5, 9.4, 3, 5),
                on("under", -8.5, 5, 4.4, 6.2, -0.2),
                block("cab", -10, -9, 10, 3, 8)),
          "RVg_Type_S_Cistern", cab=(103, 102, 106), hood=(142, 140, 145),
          roof=(144, 142, 146), guard=(110, 109, 112), glass=BLACK,
          grille=(48, 48, 45), tank=(158, 157, 155), crown=(180, 179, 176),
          under=(60, 60, 57), tyre=(48, 48, 45), hub=(150, 150, 146)),
    shape(lorry(13, wheels(-13.5, -9, 13.5, d=4.5), lamps(-22, 20.8, 2.6, 1),
                cab(10, 20.5, 6.6, 10.2, window=(4, 0.6), up=0.8),
                block("grille", 19.5, 20.7, 6, 2.4, 4.6),
                block("bumper", 19.5, 20.9, 12.4, 1, 2),
                block("frame", -22, 10, 12, 1, 2.4),
                block("floor", -22, 10, 12.4, 2.4, 3),
                on("rim", -22, 10, 2, 3), on("rim", -17, -6, 3, 5),
                block("stake", -2.5, -1.5, 1, 2, 7.5, p=6),
                block("stake", -20, -19, 1, 2, 7.5, p=6),
                block("load", -22, 9.4, 11, 3, 6.6),
                on("load_rib", -22, 9.5, 3.8, 4.8, -1.8),
                block("load_rib", -22, 9.4, 0.8, 6.4, 6.7, p=2)),
          "Steel_Truck_0", cab=BLUE[6], roof=BLUE[5], glass=(77, 77, 77),
          grille=(20, 20, 20), bumper=BLACK, frame=(80, 80, 80),
          floor=(125, 123, 120), rim=BLUE[2], stake=BLACK, tyre=BLACK,
          hub=(145, 145, 153), load=(192, 161, 151),
          load_rib=(156, 125, 115)),
    shape(lorry(11, wheels(-11, -5.5, d=4), bed(-14.5, 11, 4.4, 12.8, 3),
                block("floor", -14, 10.5, 9.6, 4.4, 8),
                on("base", 0, 11, 4.4, 8.6),
                solid("base", (-14.5, 11.2, 4.4, 5.6), (0, 11.2, 4.4, 8.6)),
                block("base", 10.5, 11.1, 11, 4.4, 8.6),
                block("base", 11, 20, 1, 3.4, 4.4)),
          "MHz_Grain_Trailer_0", bed=(218, 217, 180), base=(14, 180, 96),
          floor=(38, 130, 84), tyre=(60, 54, 54), hub=(190, 30, 34),
          load=((131, 121, 91), (143, 132, 100), (156, 144, 109),
                (129, 118, 86))),
    shape(farm, "MHz_Tractor MHz_Tractor_2", **FARM),
    shape(carrier(8.4, 3.5), "Kord_TT_bulk", **CARRIER, cab=(14, 120, 24),
          hood=(7, 155, 31), guard=(14, 83, 11)),
    shape(carrier(7, 3.5), "Kord_TT_grain", **CARRIER, cab=(126, 46, 86),
          hood=(152, 50, 101), guard=(101, 41, 71)),
    shape(tatra(-2, 10.6, 5, 4.4), "VSYS_Tatra_138", **TATRA),
    shape(tatra(-1.8, 13.4, 5, 4.4), "VSYS_Tatra_138_Grain", **TATRA),
    shape(lorry(10, wheels(-17, 0), lamps(-22.5, 3.5, 5, within=2.4),
                block("frame", -23, 2, 8, 2, 4.4),
                on("frame", -23, -10, 3.4, 4.4, -1),
                cab(-9.5, -4, 7.4, 9.6, up=0.8, window=(1.5, 0)),
                bonnet(-4, 3.5, 7.2, 6.4, 0),
                block("stand", -13, -10, 5, 4, 11.5),
                drum((-24, 8, 5.4, 12), (-22.5, 10.5, 4.6, 13),
                     (-15.5, 10.5, 4.6, 13), (-13, 7, 6, 11.6))),
          "mja-20s_concretemixer", cab=(100, 98, 92), hood=(88, 132, 172),
          roof=(96, 84, 80), guard=(76, 72, 70), glass=(214, 214, 236),
          grille=(110, 106, 104), frame=(100, 62, 38),
          stand=(140, 140, 140), drum=(170, 170, 194), tyre=(18, 14, 12),
          hub=(160, 116, 80)),
    shape(lorry(12.5, wheels(-13, 9, 16, d=4.5), lamps(-22.5, 23.5, 2.5),
                cab(13.5, 23, 6, 10.5, window=(1, 1)),
                on("cab", 17, 18.5, 5, 10, -0.6),
                solid("shield", (13.5, 10.5, 10.4, 17),
                      (22.5, 10, 10.4, 12)),
                block("brow", 21.5, 23.1, 11.4, 10.1, 10.8),
                block("grille", 22.5, 23.3, 6, 3, 5),
                van(-22.5, 12.5, 3.8, 18),
                on("stripe", -22.3, 12.3, 7.8, 11.8),
                on("sill", -22.6, 23.4, 1.5, 3.5, -1)),
          "Goods_Truck_0 Goods_Truck_1", cab=(140, 6, 6),
          shield=(214, 214, 214), brow=(234, 0, 0), roof=(214, 214, 214),
          glass=(158, 147, 168), grille=(81, 53, 49), side=BLUE[1],
          lid=BLUE[6], stripe=(190, 190, 190), sill=(94, 0, 0), tyre=BLACK),
]
