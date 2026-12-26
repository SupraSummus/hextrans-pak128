"""The wagons whose load sections cannot draw, a round vessel or beams,
written as the lorries are (`lorries.py`): wheels, a frame and what is on it.
`fit.py` keeps the light and the paints it finds in `specs/wagons.json`."""
from __future__ import annotations

from itertools import product

from tools.threed.special_colours import PLAYER

from .decks import PAINTS, cars, decks
from .parts import box, drum, vessel
from .shapes import GREY, balls, made, on, shape, shine, tank, wheels

BLUE, _ = PLAYER                # from the darkest
BLACK = (0, 0, 0)
BROWN = (92, 60, 52)
LETTERS = {"M": ("#   #", "## ##", "# # #", "#   #", "#   #"), "I": ("#",) * 5,
           "L": ("#  ",) * 4 + ("###",),
           "K": ("# #", "## ", "#  ", "## ", "# #")}


def boxed(*at, half=2.6):
    """Wheels between boxes that hang from the frame, `half` long to either
    side."""
    return [part for s in at for part in (
        box("wheel", s - 2, s + 2, 1, 0, 4, p=3.8, wheel=True),
        box("bogie", s - half, s + half, 9.4, 2.3, 4))]


def bogies(*at):
    return boxed(*(s + way * 2.4 for s in at for way in (-1, 1)))


def text(paint, word, middle, step, p, z):
    """The `word` along either side, as who looks at that side reads it."""
    out = []
    for only, (i, letter) in product((1, -1), enumerate(word)):
        at = middle - only * (i - (len(word) - 1) / 2) * step
        for up, row in enumerate(LETTERS[letter][::-1]):
            for k, dot in enumerate(row):
                s = at - only * (k - (len(row) - 1) / 2) * 1.6
                if dot == "#":
                    out.append(box(paint, s - 0.8, s + 0.8, 1, z + 1.2 * up,
                                   z + 1.2 * up + 1.2, p=p, only=only))
    return out


def small(s0, s1, *things):
    """Two axles under a frame and a drum on saddles, from `s0` to `s1`."""
    return made(11, boxed(s0 + 5, s1 - 6), box("frame", s0, s1, 11, 4, 5.8),
                box("under", s0 + 2, s1 - 2, 7, 5, 8),
                box("saddle", s0 + 0.5, s0 + 5, 9.6, 5, 8),
                box("saddle", s1 - 13, s1 - 8, 9.6, 5, 8), *things)


SMALL = {"under": (24, 14, 14), "dome": (62, 68, 70), "wheel": (20, 20, 20),
         "bogie": (48, 46, 46)}


def large(*things, frame=(-18, 25.5)):
    return made(13, bogies(-11.5, 18.5), box("frame", *frame, 9.6, 3.6, 5.2),
                *things)


LARGE = {"shine": (212, 212, 212), "wheel": BLACK, "bogie": (52, 52, 52)}



def early(*things):
    """A short flat wagon on two axles."""
    return made(11, wheels(9, 21, d=3.6), box("floor", 4, 26, 11, 2.6, 3.8),
                *things)


EARLY = {"floor": (92, 66, 26), "tyre": (12, 12, 11), "hub": (78, 78, 78)}
WOOD = [(34, 25, 8), (70, 50, 12), (112, 80, 18), (150, 112, 36)]

SHAPES = [
    shape(early(box("board", 4, 26, 11, 3.6, 5),
                box("board", 4, 5, 10, 4, 6), box("board", 25, 26, 10, 4, 6),
                *(vessel("can", 6.4, 2, 2.2, 4, 8.4, "can", row=(7, 2.9),
                         **side) for side in ({}, {"p": 3}))),
          "milk_00_bottled_milk_wagon", **EARLY, board=(62, 44, 18),
          can=[(48, 46, 44), (92, 92, 94), (150, 150, 154),
               (232, 238, 238)]),
    shape(early(box("board", 4, 26, 9, 3.6, 4.6),
                on("hoop", 4, 26, 4.4, 5.2, -0.6),
                *(vessel("barrel", s, 9.8, 8, 3.6, 9.6) for s in (10, 20)),
                *(box("hoop", s - 0.5, s + 0.5, 8.4, 3.4, 9.8, r=1)
                  for s in (10, 20))),
          "milk_01_twin_barrel_wagon", **EARLY, board=(44, 34, 20),
          hoop=(96, 98, 104), barrel=WOOD),
    shape(early(box("board", 4, 26, 9, 3.6, 4.6),
                vessel("barrel", 5.9, 3.4, 4.2, 3.8, 9.2, "can", p=2.3,
                       row=(6, 3.6)),
                on("rail", 4, 26, 3, 4.2), on("rail", 4, 26, 5.4, 6.2),
                box("rail", 4, 5, 1, 4, 8, p=4.8, row=(2, 21))),
          "fluid_00_Wood_Barrels_Wagon", **EARLY, board=(40, 37, 32),
          rail=(72, 72, 76), barrel=WOOD),
    shape(early(box("board", 4, 26, 9, 3.6, 4.6),
                on("rail", 4, 26, 4, 4.8),
                *(vessel("tank", s, 8.8, 9, 3.8, 11.6, "can")
                  for s in (9.6, 20.4))),
          "fluid_01_Iron_Tanks_Wagon", **EARLY, board=(52, 40, 26),
          rail=(76, 78, 84), tank=[(38, 42, 36), (46, 52, 44), (56, 66, 54),
                                   (68, 78, 62)]),
    shape(made(12, wheels(-15, -11, 19, 23, d=3, paints=("wheel",)),
               box("under", -18, 26, 11, 1, 3.4),
               box("sill", -18, 26, 12, 3.4, 4.4),
               box("side", -18, 26, 11, 4.4, 8),
               box("sill", -18, -17, 1, 4, 10, p=5.4, row=(2, 43)),
               balls(14, 12, 2.7, 15.3, -10, 4, 18)),
          "Cement_Carrier_Fast", under=BLACK, wheel=(76, 76, 76),
          sill=(96, 132, 167), side=(221, 221, 220),
          ball=[(139, 166, 166), (158, 180, 180), (182, 198, 198),
                (204, 215, 215), (224, 229, 231), (240, 242, 244)]),
    shape(made(12.4, wheels(-14, -9, 16, 21, d=3, paints=("wheel",)),
               box("under", -19, 26, 11.4, 1.6, 3),
               box("well", -18.5, 25.5, 11, 3, 5),
               box("red", -19.3, -18.5, 1.2, 2.4, 3.4, p=5),
               balls(15.5, 12.4, 1, 12.1, -11, 5, 19)),
          "Cement_Waggon_0", under=BLACK, wheel=(116, 116, 116),
          well=GREY[0], ball=GREY),
    shape(made(10.5, wheels(-12.5, -1, 9.5, 20.5, d=3),
               box("well", -18, 25, 10, 1.6, 5.4),
               box("well", 24, 25, 10, 4, 8), box("well", -18, -17, 10, 4, 8),
               box("end", -20, 27, 2, 2.4, 4),
               balls(8, 10.5, 2.7, 11, -12, -1, 9.6, 20.3),
               *(vessel("band", s, 8.4, 10.9, 5, 6.4)
                 for s in (-12, -1, 9.6, 20.3))),
          "Cement_Waggon_1", well=(42, 40, 38), end=(120, 112, 106),
          tyre=(62, 58, 54), hub=(108, 104, 97), band=(118, 34, 32),
          ball=[(78, 60, 56), (109, 94, 88), (137, 128, 121),
                (165, 157, 149), (194, 187, 178), (240, 237, 231)]),
    shape(small(-6, 26, tank(-4, 21.8, 8.4, 5.8, 12.8),
                box("dome", 7.4, 10.6, 3, 12.4, 14),
                box("under", 2, 4, 9.4, 5, 10),
                on("mark", 13, 20.5, 8.4, 10.4, -2.4),
                box("house", 22, 25.6, 7.4, 5, 11.8)),
          "fluid_02_CSD-502_Tank_Wagon", **SMALL, mark=(100, 110, 116),
          house=(170, 134, 4)),
    shape(small(-6, 26, tank(-5.5, 21.6, 8.4, 5.8, 12.6),
                box("dome", 8, 10, 3, 12.2, 13.8),
                box("under", 3.6, 5.4, 9.4, 5, 10),
                on("mark", -4, 3, 8.4, 10.4, -2.4),
                box("house", 22, 25.2, 7, 4.6, 11)),
          "fluid_03_CSD-556_Tank_Wagon", **SMALL, mark=(100, 110, 116),
          house=BLUE[2]),
    shape(small(-7, 26, tank(-6, 25, 8.4, 5.8, 12.8),
                box("dome", 7.4, 11.6, 3, 12.4, 13.8),
                box("under", 5.4, 7.4, 9.4, 5, 11.4),
                on("logo", -5, 3, 7.8, 11.4, -2.4),
                on("mark", -4, 2, 9, 10.4, -2.2)),
          "fluid_04_Esso_Tank_Wagon", **SMALL, logo=(94, 82, 158),
          mark=(166, 62, 62)),
    shape(large(box("under", -17, 25, 8, 4.8, 7),
                tank(-17, 25, 13, 6.4, 13.2, 0.55),
                shine(-16, 24, 13, 13.2, 6.8, 0.55),
                on("blue", -15, 0, 9.4, 11.6), on("blue", 7, 23, 9.4, 11.6),
                box("rail", -15, 23, 0.8, 12.8, 13.9, p=4.2),
                box("dome", 1.5, 5, 4, 13, 14.2),
                box("rail", -17.6, 25.6, 3, 5, 12)),
          "fluid_05_CEPSA_Tank_Wagon", **LARGE, blue=BLUE[1],
          rail=(56, 56, 56), under=(18, 14, 14)),
    shape(large(tank(-16.5, 25, 13, 6.6, 13.6, 0.55),
                shine(-15.5, 24, 13, 13.6, 7, 0.55),
                box("belly", -15.6, -4, 11, 4.6, 8),
                box("belly", 13, 24, 11, 4.6, 8),
                on("blue", -15, 23.5, 9, 10.6),
                on("logo", 12, 22, 10.8, 13, 0.4),
                on("mark", 13, 21, 11.4, 12.4, 0.6),
                box("rail", -15, 23, 0.8, 13, 14.1, p=4.2),
                box("rail", -17.2, 25.7, 3, 5, 12)),
          "fluid_07_Esso_XL_Tank_Wagon", **LARGE, blue=BLUE[1],
          logo=(94, 82, 158), mark=(166, 62, 62), rail=(56, 56, 56)),
    shape(large(tank(-16.5, 22, 13, 6.6, 13.6, 0.55),
                shine(-15.5, 21, 13, 13.6, 7, 0.55),
                drum(("nose",) * 3, 20.5, 25.6, 13.1, 6, 13.7, 0.55,
                               4),
                box("walk", 2, 7, 11, 12, 14),
                on("letters", 9, 20, 9, 11.4),
                on("logo", -9, 1.5, 9, 11.4),
                on("mark", -7, -5, 9, 11.4, 0.4),
                box("rail", -15, 21, 0.8, 13, 14.1, p=4.2),
                box("rail", 25, 26, 0.8, 4, 12, p=1.6),
                box("rail", -17.2, -16, 3, 5, 12)),
          "fluid_08_VTG_CeSa_Tank_Wagon", **LARGE, nose=BLUE[3],
          letters=(40, 74, 128), logo=(140, 136, 196), mark=(226, 96, 100),
          rail=(34, 34, 34), walk=(106, 82, 74)),
    shape(made(10, boxed(0, 20),
               box("frame", -6, 26, 10, 3.6, 4.8),
               tank(-3.5, 18.6, 9, 3.8, 12), box("cap", 0, 3, 3, 11, 13.4,
                                                   row=(3, 6.5)),
               box("house", 19, 24, 6.4, 4.4, 11.4)),
          "milk_02_old_tank_wagon", frame=BLACK, wheel=(30, 30, 30),
          bogie=BLACK,
          belly=BLUE[1], tank=BLUE[2], crown=BLUE[4], cap=BLUE[5],
          house=(170, 170, 138)),
    shape(made(11, boxed(-7, 17),
               box("frame", -15, 24.6, 9.4, 3.6, 6),
               box("frame", -11, 20, 8, 6, 8), box("frame", 0, 10, 10, 1.4,
                                                       4),
               tank(-11.4, 20.4, 8.6, 6.4, 13),
               box("end", -12.6, -11.4, 7.4, 5, 11.6),
               box("end", 20.4, 21.6, 7.4, 5, 11.6),
               on("letters", -10.5, 0.5, 8.6, 10.2, -2.2),
               on("letters", 8, 19, 8.6, 10.2, -2.2),
               box("end", 2.4, 6.6, 6, 12, 14),
               box("end", 3.4, 5, 9.2, 8, 12),
               box("cap", -7, -4, 3, 12.6, 13.6, row=(2, 21))),
          "milk_04_rvg_early_milk_waggon", wheel=(34, 30, 30),
          bogie=(40, 34, 32),
          frame=(46, 38, 34), end=(40, 34, 32), letters=(180, 92, 90),
          cap=(214, 206, 202)),
    shape(made(11, bogies(-12.5, 18.5),
               box("frame", -19, 26, 10.4, 4, 8),
               tank(-16.4, 22, 8.6, 6.4, 13),
               on("letters", -6, 13, 8.8, 10.2, -2.2),
               box("dome", -9, 2.5, 5.4, 11.4, 14.6, r=0.3),
               box("dome", -7, -2, 3.4, 14, 15.4),
               box("dome", 13, 15.5, 2.6, 12.6, 14.4)),
          "milk_05_milk_waggon_1", wheel=BLACK, bogie=(44, 44, 44),
          dome=(54, 56, 56), letters=(164, 84, 84)),
    shape(large(tank(-17.4, 24, 13, 3.4, 13.4),
                shine(-16.4, 23, 13, 13.4, 10),
                text("letters", "MILK", 3, 9.5, 6.1, 6.4),
                box("cap", 1, 5, 4, 13, 14),
                box("rail", -1, 1, 0.8, 13.4, 14.4, p=2, row=(2, 6)),
                box("rail", 1.5, 4.5, 0.6, 4, 11, p=6.5, only=1),
                box("rail", -0.5, 7, 3, 11, 12.4, p=4.6, only=1)),
          "milk_06_4_axle_milk_wagon", **LARGE, letters=BLUE[1],
          rail=(56, 54, 52), cap=(200, 200, 200)),
    shape(large(tank(-15.6, 22.4, 13, 3.8, 15),
                shine(-15, 21.8, 13, 15, 11.2),
                drum(("rim",) * 3, -17.6, -15, 13.2, 3.7, 15.1),
                drum(("rim",) * 3, 21.6, 24.6, 13.2, 3.7, 15.1),
                on("frame", -18, 25, 3, 4.6, -2),
                on("letters", -13, -7, 9.4, 11, -0.2),
                on("letters", 11, 18, 9.4, 11, -0.2),
                box("cap", 1.2, 5, 4, 14.6, 16.2),
                box("rim", 1.4, 4.8, 0.6, 5, 14, p=6.5, only=1),
                box("rim", -3.6, 10, 2.6, 13.6, 14.6, p=5.2, only=1),
                box("rim", -3.6, -2.8, 0.8, 11, 18, p=5.6, only=1),
                box("rim", 9.2, 10, 0.8, 11, 18, p=5.6, only=1),
                box("rim", -3.6, 10, 0.8, 17.2, 18, p=5.6, only=1)),
          "milk_08_bloomsburg_fair_milk_wagon", **LARGE, rim=BLUE[1],
          frame=BLUE[1], letters=BLUE[1], cap=BLUE[2]),
    shape(made(11, bogies(-13, 20), box("frame", -19, 26, 9.6, 3.4, 4.8),
               box("floor", -19, 26, 11, 4.8, 6),
               box("stake", -13, -10, 0.8, 4.6, 7.4, p=5.5, row=(2, 28)),
               box("load_gap", -18, 25, 8.6, 6, 7),
               box("load", -18, 25, 2, 6, 9),
               box("load", -18, 25, 2, 6, 9, p=3.4),
               box("load_gap", -18, 25, 1, 7, 8, p=4)),
          "Stahlwagen_0", frame=BLACK, wheel=BLACK, bogie=(44, 44, 44),
          stake=BLUE[3], load=(192, 161, 151), load_gap=(156, 125, 115)),
    shape(made(8.8, wheels(-15, -11, 18, 22, d=3, within=0.6,
                           paints=("wheel",)),
               box("under", -19, 26, 8, 0.6, 3.4),
               decks(-20, 27, 4, 10, -19, 0, 6, 25,
                     braces=((-18, 0), (25, 7))),
               cars(4, 11.5, ("load_leaf", -14), ("load_olive", -2),
                    ("load_maroon", 9), ("load_plum", 21)),
               cars(10, 11.5, ("load_orange", -14), ("load_violet", -2),
                    ("load_green", 9), ("load_purple", 21))),
          "Autotransportwagen", **PAINTS, floor=BLUE[5], under=(16, 16, 16),
          wheel=(76, 76, 76)),
]
