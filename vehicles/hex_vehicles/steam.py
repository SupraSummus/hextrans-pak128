"""The steam engines, whose boiler, chimney, domes and wheels sections cannot
draw, written as the lorries are (`lorries.py`).

An engine is a boiler in front of a cab, on a frame between its wheels, with
what stands on them; a tank or a bunker is a block beside or behind it.
`fit.py` keeps the light and the paints it finds in `specs/steam.json`."""
from __future__ import annotations

from tools.threed.special_colours import PLAYER

from .parts import box, drum, hull
from .shapes import block, made, on, shape, shine, solid

BLUE, _ = PLAYER                # from the darkest
DARK = (40, 41, 42)
SOOT = {"soot": (52, 53, 55), "gap": (22, 22, 24), "under": (26, 25, 25)}
RED = {"rim": (128, 104, 102), "wheel": (140, 16, 16), "rod": (168, 150, 146)}


def wheels(d, *at):
    """Wheels `d` high in their rims, in front of the dark under the plate."""
    return lambda wide: [part for s in at for part in (
        box("rim", s - d / 2, s + d / 2, 1, 0, d, p=wide / 2 - 0.8,
            wheel=True),
        box("wheel", s - d / 2 + 1, s + d / 2 - 1, 1, 1, d - 1,
            p=wide / 2 - 0.7, wheel=True))]


def rod(s0, s1, z=2):
    """From the first wheel it turns to the last, before their middles."""
    return on("rod", s0, s1, z, z + 0.8, 0.1)


def frame(s0, s1, z, thick=1):
    """The dark between the wheels, up to `z`, and the plate over them."""
    return lambda wide: [
        box("under", s0 + 1, s1 - 1, wide - 3.6, 0.6, z),
        box("plate", s0, s1, wide, z, z + thick)]


def boiler(s0, joint, s1, high, wide=6.6, tall=None, nose=("soot",) * 3):
    """From the cab to the smokebox, which begins at the `joint`."""
    low = high - (tall or wide)
    return lambda _: [
        *drum(("belly", "boiler", "crown"), s0, joint, wide, low, high),
        *drum(nose, joint - 2.5, s1, wide + 0.2, low, high + 0.1)]


def face(s, high, wide, tall, ring, door):
    """The front of a smokebox: its door in a ring."""
    low = high - tall
    return lambda _: [
        *drum((ring,) * 3, s - 1, s + 0.1, wide, low, high, end=0),
        *drum((door,) * 3, s - 0.5, s + 0.5, wide - 3, low + 1.5, high - 1.5,
              end=0)]


def bands(high, wide, *at, tall=None, out=0.2):
    """Rings round a boiler."""
    return lambda _: [part for s in at for part in drum(
        ("band",) * 3, s - 0.5, s + 0.5, wide + 2 * out,
        high - (tall or wide) - out, high + out, end=0)]


def upright(paint, s, wide, z0, z1):
    """A round thing that stands: a chimney or a dome."""
    less = wide / 4
    return lambda _: [box(paint, s - wide / 2, s + wide / 2, wide - 2 * less,
                          z0, z1),
                      box(paint, s - wide / 2 + less, s + wide / 2 - less,
                          wide, z0, z1)]


def cab(s0, s1, low, eaves, windows=(), roof=(0, 0), up=1.2):
    """Its `windows` from the one to the other; its `roof` goes so far over
    it at the back and at the front."""
    a, b = roof
    return lambda wide: [
        box("cab", s0, s1, wide - 1, low, eaves),
        box("gap", s0 - 0.1, s0 + 1, wide - 2.8, low + 2.5, eaves - 0.4),
        *(box("glass", *window, wide - 0.8, eaves - 3, eaves - 0.6)
          for window in windows),
        box("roof", s0 - a, s1 + b, wide, eaves, eaves + up, top=0.7)]


def lamps(s, *places):
    """Lamps in front, `(p, z)` each, white by day."""
    return lambda _: [box("lamp", s - 0.7, s + 0.2, 1.2, z, z + 1.2,
                          **({"p": p} if p else {})) for p, z in places]


SHAPES = [
    shape(made(10.4, wheels(6, -5.5, 3.5, 10.5), wheels(3.4, 21.7),
               frame(-11, 24, 6.4, thick=1.4),
               on("beam", -8, 16, 4.4, 6.2, -1.6),
               boiler(-5.5, 16, 23.6, 13.4, 7.2),
               bands(13.4, 7.2, 1.5, 6.5, 11.5),
               block("boiler", -5.5, 1, 7.6, 7, 13.6, r=0.3),
               upright("soot", 6, 4, 12.6, 15.2),
               upright("soot", 13, 3, 12.6, 14.6),
               upright("soot", 19.3, 2.6, 12.6, 16),
               block("brass", 3, 4, 1.4, 13, 14.8),
               cab(-11, -5, 5, 12.4, ((-10, -8),), (3, 0)),
               block("beam", 23.4, 25, 7.4, 2.2, 3.8),
               block("soot", 24.6, 26.6, 1.6, 3, 4.6, p=3)),
          "1-3-0_Cavallina 1-3-0_Cavallone", **SOOT, **RED, beam=(110, 10, 10),
          brass=(150, 134, 60), band=BLUE[1]),
    shape(made(12, wheels(4, -14.5, -7), wheels(5.6, -0.5, 5.5, 11.5, 18),
               wheels(4.4, 28), rod(-0.5, 18), frame(-19, 30, 5.6),
               boiler(-10, 22, 31, 14.4, 8, 7.6, ("shield",) * 3),
               face(31, 14, 7.6, 7, "plate", "soot"),
               shine(-10, 21, 8, 14.4, 7.6),
               on("pipe", -10, 21, 11.4, 12.4, -4),
               upright("crown", 3.5, 3, 13.4, 15.4),
               upright("crown", 9.5, 3, 13.4, 15.2),
               upright("crown", 16, 3, 13.4, 15.4),
               upright("soot", 26, 3, 13.4, 15.6),
               on("shield", 21, 31, 6.8, 13.4, -0.4),
               block("cylinder", 21, 25, 11, 1, 5.4),
               cab(-19, -10, 4.6, 12.6, ((-17, -12),), (2, 0)),
               block("under", 30, 33, 10, 2, 4.6)),
          "CB_ALBATROS", **SOOT, shine=(150, 154, 178),
          rim=(118, 84, 82), wheel=(136, 56, 56),
          rod=(146, 130, 124)),
    shape(made(8.6, wheels(4, 8, 14.5, 21), frame(4, 25, 3.4, 1.1),
               boiler(11, 20, 24, 9, 5),
               block("soot", 6.6, 12.6, 4.8, 4.6, 9.6),
               upright("brass", 13.6, 1.6, 8, 11),
               upright("brass", 19.5, 1.6, 8, 11),
               upright("soot", 22.5, 1.6, 8, 14),
               upright("brass", 22.5, 3.4, 14, 15.6),
               block("brass", 12, 16, 8.4, 4.6, 5.8),
               lambda _: [box("coat", 5, 7, 2, 4.6, 8.6, p=2, only=1),
                          box("skin", 5.2, 6.8, 1.6, 8.6, 10.4, p=2,
                              only=1)],
               block("beam", 25, 26, 6.4, 1.4, 4.4),
               block("brass", 3.4, 5, 6.4, 4, 5)),
          "1-1-1_Delizia_al_Limone", **SOOT, rim=(98, 100, 102),
          wheel=(44, 46, 48), brass=(208, 184, 52),
          coat=(170, 166, 166), skin=(196, 168, 140), beam=(140, 12, 20)),
    shape(made(11, wheels(4.4, -2, 4.5, 11), wheels(3.4, 19),
               frame(-18, 25, 4.6, thick=2.6),
               on("beam", -15, 13, 3.6, 4.6, -1),
               boiler(-3.5, 16, 21, 12.6, 7.6, 6.6),
               bands(12.6, 7.6, 2.5, 7.5, 11.5, tall=6.6),
               upright("brass", 0.5, 3, 12, 13.6),
               upright("soot", 4.5, 3, 12, 14),
               upright("soot", 9.8, 3.6, 12, 14),
               upright("soot", 18, 2.4, 12, 14.4),
               block("soot", 21, 24, 8, 6, 9.4),
               block("soot", -17, -13.5, 9.6, 6, 10),
               cab(-13.5, -3.5, 5, 12.2, ((-10, -5),), (0.6, 0)),
               on("brass", -12, -10.4, 1, 10, 0.2),
               block("beam", 24.6, 26, 9.6, 2, 3.4),
               lamps(25, (4, 5.4), (0, 10))),
          "1-3-1T_Sceccu", **SOOT, **RED, beam=(110, 10, 10),
          brass=(150, 120, 62), band=BLUE[1], lamp=(225, 225, 245)),
    shape(made(11, wheels(4.8, -4.5, 2, 9, 16.4), rod(-4.5, 16.4),
               frame(-7.5, 24, 4.8, 0.8),
               on("beam", 13, 24.6, 4.6, 5.5, 0.1),
               on("beam", -8, -5, 2.6, 4.8, -0.4),
               boiler(1.5, 15, 20.6, 11.6, 6.8, 6.4),
               on("tank", -7, 13.5, 5, 8.4),
               block("tank", -7, 13.5, 10.8, 4.6, 8.2),
               upright("tank", 5, 3, 11, 12.6),
               upright("tank", 11, 3, 11, 12.6),
               upright("soot", 17.5, 2.8, 10.6, 14),
               block("tank", -8.6, -6, 10, 4.6, 11),
               cab(-7, 2, 4.6, 10.8, ((-4, 0),), (0.4, 0)),
               block("soot", 20, 23, 6, 5, 6.4),
               block("beam", 24, 25.6, 10, 1.6, 4),
               lamps(25, (3.6, 4.8))),
          "1Dampflokomotive", **SOOT, **RED, beam=(124, 24, 24),
          lamp=(225, 225, 245)),
    shape(made(10, wheels(4.8, -10, -4, 2.4), wheels(3, 14), rod(-10, 6),
               frame(-17, 17, 4.8),
               boiler(-8.6, 11, 14, 10.8, 6.8, 6.4),
               shine(-8.6, 11, 6.8, 10.8, 6.4),
               upright("soot", 0.4, 2.8, 10.2, 11.8),
               upright("soot", 5, 2, 10.2, 11.4),
               upright("soot", 9.6, 3, 10.2, 13.2),
               block("cylinder", 7, 11.6, 9.8, 0.8, 4.2),
               block("cab", -18, -14, 9.4, 4.4, 10.4),
               cab(-15, -8.4, 4.6, 10.8, ((-13, -9),), (0, 0.4)),
               block("soot", 14, 17, 6, 4, 6),
               lamps(16, (3.6, 5.4), (0, 8))),
          "3Dampflokomotive", **SOOT, shine=(100, 114, 175),
          rim=(110, 112, 104),
          wheel=(52, 56, 48), rod=(126, 126, 118), lamp=(225, 225, 245)),
    shape(made(10.4, wheels(4.8, -29.5, -21.5, -13.5),
               wheels(3.4, -1.5), rod(-29.5, -9),
               frame(-43, 2, 4.2, thick=1.6),
               boiler(-34.6, -8, 1.4, 11.8, 6.8, 6.4),
               bands(11.8, 6.8, -28.5, -23, -18.5, -13.5, -8.6, tall=6.4),
               on("band", -34, -8.4, 8.2, 9.2, -3.4),
               upright("boiler", -28.4, 4.4, 11, 13.2),
               upright("soot", -28.4, 3, 13, 14.4),
               upright("band", -28.4, 1.2, 14.4, 15.8),
               upright("boiler", -18, 3.6, 11, 12.6),
               upright("soot", -18, 2.8, 12.6, 13.8),
               upright("band", -9.6, 1.4, 11, 13.2),
               upright("soot", -4.5, 3.2, 11, 14.2),
               upright("soot", -4.5, 5.6, 14.2, 16),
               upright("soot", -4.5, 4.4, 16, 17),
               block("yellow", 0.6, 2, 2, 11.8, 13.6),
               block("cylinder", -7.6, -3.4, 10.2, 1, 5),
               block("soot", -43, -34, 7, 1, 4.4),
               cab(-43, -34.4, 5.6, 12.4, ((-40, -36.6),), (1.4, 0)),
               on("post", -42.8, -40, 5.6, 9, -0.7),
               on("trim", -40, -34.6, 5.4, 7.6, -0.7),
               on("trim", -44, -34.4, 11.6, 12.4, -0.3),
               on("mark", -39.4, -36.4, 5.8, 6.8, -0.6),
               solid("beam", (1.6, 9.6, 1, 6), (6.6, 3, 0.4, 2))),
          "Ceres", **SOOT, rim=(90, 24, 24), wheel=(130, 10, 10),
          rod=(170, 170, 170), band=(156, 138, 52), glass=(34, 34, 34),
          yellow=(255, 255, 83), trim=BLUE[1], beam=(136, 20, 24),
          post=(116, 78, 34), mark=(156, 32, 36), cylinder=BLUE[2]),
    *(shape(made(12, wheels(5.2, -3, 3.4, 9.8), wheels(3.4, 17, 22, *more),
                 rod(-3, 15), frame(-18, 26, 5.6),
                 boiler(-11.5, 17.5, 25.4, high, 9, 7.4,
                        ("dull", "silver", "silver")),
                 shine(16.4, 23.8, 9.2, high + 0.1, 7.4),
                 bands(high, 9, -7, -2.6, 2, 7, 11.6, tall=7.4, out=0.05),
                 face(25.4, high - 0.8, 7.6, 5.8, "plate", "shine"),
                 *(upright("crown", s, 3, high - 1, high + 0.8)
                   for s in (-1, 9)),
                 upright("brass" if brass else "soot", 15.4, 1.6, high - 1,
                         high + 1.6),
                 upright("soot", 20.4, 2, high - 1, high + 1.4),
                 on("line", -11, 17, line, line + 1, 0.1),
                 on("line", 17, 21, line - 2, line - 1, -0.2),
                 block("walk", -11, 17, 12, line - 1, line + 1.1),
                 block("plate", 17, 25, 10.6, 4, line - 2),
                 block(cylinder, 18, 21, 11.2, 1, 5),
                 cab(-18, -11, 5.6, 12.4, ((-17, -14),), (1, 0)),
                 solid("guard", (25, 9, 0.6, 5), (27, 6, 0.6, 3)),
                 lamps(26.4, (0, high - 4.4))),
            name, **SOOT, rim=(84, 80, 78), wheel=(14, 14, 14),
            rod=(122, 119, 116), brass=(236, 206, 104),
            walk=(60, 56, 54), silver=(158, 157, 156), dull=(104, 103, 102),
            shine=(236, 236, 236), band=band, line=(200, 198, 196),
            lamp=(255, 255, 83),
            guard=BLUE[3])
      for name, high, line, brass, more, cylinder, band in (
          ("Haru_2C1_Cheetah", 14.6, 8, True, (-13,), "guard", BLUE[2]),
          ("Haru_2D1_Buffalo", 13, 7, False, (-9.4, -15), "plate", DARK))),
    shape(made(10.6, wheels(4.6, -9, 0.5, 6.5, 12.5), wheels(3.2, 18),
               rod(0.5, 14, 2.2), frame(-13, 24.6, 4, thick=0.8),
               boiler(0, 17, 23, 11.4, 7, 6.6),
               block("tank", 0, 12, 10.4, 4.8, 8.6),
               on("tank", 0, 12, 4.8, 8.8),
               on("orange", 4, 7, 6, 7, 0.2),
               *(on("dot", s, s + 1, 0.2, 1.2, 0.2) for s in (0, 6, 12, 16)),
               block("orange", 1, 3, 1.4, 11, 12.2),
               upright("tank", 4.5, 3, 11, 12.6),
               upright("tank", 11, 2.6, 11, 12.8),
               upright("soot", 19.4, 2.8, 11, 13.6),
               on("shield", 17, 22.6, 8, 11.4, -0.2),
               on("line", 17, 23, 10.4, 11.4, -0.1),
               block("cab", -13, -7, 9.6, 4.8, 9.8),
               cab(-7, 0, 4.8, 11, ((-4, -1),)),
               lamps(23, (0, 9.6))),
          "JNR_C11", **SOOT, dot=(235, 235, 235),
          rim=(46, 46, 46), wheel=(34, 34, 34),
          rod=(112, 112, 112), orange=(240, 160, 30), shield=(44, 44, 44),
          line=(104, 104, 104), lamp=(255, 255, 83)),
    shape(made(11, wheels(4.4, -10, -4, 2), wheels(4.4, 13, 19, 25),
               rod(-10, 4), rod(12, 27), frame(-18, 29, 4.4, thick=1.2),
               boiler(-6.5, 23, 28.6, 12.2, 7.2, 6.6),
               shine(-6.5, 23, 7.2, 12.2, 6.6),
               upright("boiler", 2, 3.6, 11.6, 13.6),
               upright("boiler", 15, 2.6, 11.6, 12.8),
               upright("soot", 25, 3.4, 11.6, 13.4),
               on("tank", 0, 18, 5.6, 7.4, -0.4),
               block("tank", 0, 18, 10.4, 5.6, 7.2),
               block("cylinder", 6, 9, 10.8, 0.8, 5),
               block("cylinder", 28.6, 31, 9, 1, 6.6),
               block("cab", -19, -15, 9.6, 4.4, 10),
               cab(-16, -6, 5, 11, ((-14, -11.6), (-10.6, -7.4))),
               lamps(31, (4, 3), (0, 7.4))),
          "RVg-0-4-4-0", **SOOT, shine=(98, 112, 172), rim=(96, 96, 90),
          wheel=(56, 56, 52),
          rod=(136, 136, 128), glass=(180, 190, 184),
          lamp=(225, 225, 245)),
    shape(made(11, wheels(4.6, -7, -1, 5), wheels(3.4, -13.5, 19),
               rod(-9, 11), frame(-17, 22, 4.6),
               boiler(-9.5, 12, 18, 12.2, 7.2, 6.6),
               shine(-9.5, 12, 7.2, 12.2, 6.6),
               upright("boiler", 0, 2.4, 11.6, 13.4),
               upright("boiler", 5, 3.4, 11.6, 13.4),
               upright("boiler", 10, 2.4, 11.6, 13.4),
               upright("soot", 14.6, 3.6, 11.6, 17.4),
               on("cylinder", -2, 2, 5.4, 6.8, -0.4),
               block("cylinder", 12, 16, 10.8, 0.8, 6.8),
               cab(-17, -9, 4.6, 11, ((-15, -12), (-11, -9.6)), (2.4, 0)),
               lamps(22.4, (4, 4), (4, 7.8)), lamps(18.4, (0, 9))),
          "RVg-1-4-1", **SOOT, shine=(92, 106, 165), rim=(100, 100, 94),
          wheel=(50, 50, 46),
          rod=(136, 136, 128), glass=(180, 190, 184),
          lamp=(225, 225, 245)),
    shape(made(10.6, wheels(4.4, -7, -1.8, 3.4, 8.6, 13.8),
               wheels(3.4, 25), rod(-8, 15), frame(-19, 27, 4.6),
               on("beam", -19, 18, 4.4, 5.5, 0.1),
               boiler(-10.5, 20, 28, 12.6, 7.8, 7),
               bands(12.6, 7.8, -7, -1, 1, 7, 10, 16, tall=7, out=0.1),
               on("gap", -1, 16, 7, 8.6, -2),
               *(upright("crown", s, 3, 12, 13.2) for s in (-4, 4, 13)),
               upright("soot", 23, 2.6, 12, 14),
               block("soot", 17, 22, 10.6, 1, 6.6),
               cab(-18, -10, 4.8, 11, ((-17, -15), (-14, -11.4)), (2.6, 0)),
               block("beam", 23, 28.6, 9.6, 3.6, 6.4),
               lamps(28.6, (3.8, 4), (0, 8.4))),
          "RVg-1-5-0-Goliath", **SOOT, **RED, beam=(112, 32, 28), band=DARK,
          lamp=(225, 225, 245)),
    shape(made(10.6, wheels(5.8, -10.8, -1.6, 6.4), wheels(3.4, 11.8, 18.6),
               frame(-18, 20, 5.8),
               on("beam", -18, 18, 5.7, 6.7, 0.1),
               boiler(-9.6, 11, 18.4, 12, 7.2, 6.6),
               shine(-9.6, 11, 7.2, 12, 6.6),
               upright("boiler", 2.8, 2.6, 11.4, 14.6),
               upright("boiler", 9, 3.4, 11.4, 14.4),
               upright("soot", 15, 3.6, 11.4, 15.6),
               on("cylinder", 3, 11, 6.4, 7.6, -0.8),
               block("soot", 13, 17, 10.4, 0.8, 5),
               cab(-18, -9, 5, 12, ((-16, -13.4), (-12.4, -10)), (2.4, 0)),
               block("beam", 19.6, 21, 9.6, 3, 5.4),
               lamps(20.6, (3.4, 5.6)), lamps(19, (0, 9.6))),
          "RVg-2-3-0", **SOOT, shine=(106, 120, 180), **RED,
          beam=(118, 24, 22), glass=(150, 152, 150),
          lamp=(225, 225, 245)),
    shape(made(11, wheels(5, -8, -1.6, 9), wheels(3.4, -18.6, 14.6, 23),
               rod(-6, 14), frame(-21, 25, 5),
               boiler(-12, 21, 24, 13.2, 7.8, 7),
               shine(-11, 20.4, 7.8, 13.2, 7),
               on("skirt", -5, 22, 5, 8.8, -0.6),
               upright("crown", 10, 4, 12.4, 14),
               upright("soot", 18, 2.8, 12.4, 16.2),
               block("cylinder", 16, 20, 10.8, 0.8, 5),
               block("skirt", 20, 27, 10, 3, 8),
               cab(-21, -11, 4.4, 11.4, ((-20, -17.6), (-16.4, -14))),
               lamps(26.6, (3.4, 3), (0, 7)), lamps(24.2, (0, 10))),
          "RVg-2-3-1", **SOOT, **RED, shine=(150, 192, 144),
          crown=(100, 132, 96), boiler=(84, 112, 80), belly=(56, 76, 52),
          cab=(80, 106, 78), roof=(102, 134, 98), skirt=(34, 34, 32),
          glass=(150, 158, 152), lamp=(225, 225, 245)),
    shape(made(10.8, wheels(4.4, -7, -2, 3, 8, 13), wheels(3.4, -17, 22),
               rod(-9, 14), frame(-20, 25, 4.4),
               on("beam", -20, -9, 3.4, 4.5, 0.1),
               on("beam", 14, 25, 4.3, 5.3, 0.1),
               boiler(-6.6, 16, 20.6, 12.6, 7.2, 6.8),
               shine(-6, 16, 7.2, 12.6, 6.8),
               block("tank", -6, 14.4, 10.6, 4.8, 9.6),
               *(upright("crown", s, 2.6, 12, 13.4) for s in (-3, 4, 10)),
               upright("soot", 18, 2.8, 12, 14.4),
               block("soot", 15, 19, 10.4, 0.8, 4),
               block("tank", -20, -15, 10, 4.8, 11),
               cab(-15.4, -6, 4.6, 11, ((-14, -10), (-9, -7))),
               block("beam", 24, 25.6, 10, 1.6, 4.4),
               lamps(24.8, (3.4, 4.6))),
          "RVg-2-5-1", **SOOT, shine=(104, 108, 110), **RED,
          beam=(124, 28, 28),
          lamp=(225, 225, 245)),
    shape(made(10.6, wheels(4.4, -8, -2, 4, 10), wheels(3.4, 18.6),
               rod(-8, 12), frame(-19, 22, 4.6),
               on("beam", -19, 18, 4.4, 5.5, 0.1),
               boiler(-11, 14, 20.6, 12.4, 7.6, 7),
               bands(12.4, 7.6, -7, -0.4, 2.4, 8.6, tall=7, out=0.1),
               on("gap", 0.6, 17, 7, 8.4, -2),
               *(upright("crown", s, 3, 11.8, 13.2) for s in (-3, 5.4, 12)),
               upright("soot", 17.6, 2.4, 11.8, 14),
               block("soot", 12, 17, 10, 1, 4.6),
               cab(-18, -10.6, 5, 11.2, ((-17.6, -15), (-14, -11.6)),
                   (1, 0)),
               block("soot", 20.6, 24, 9.4, 1.4, 5.6),
               lamps(24, (4, 3)), lamps(20.8, (0, 8.6))),
          "RVg_0-1-4-0", **SOOT, **RED, beam=(98, 30, 28), band=DARK,
          lamp=(225, 225, 245)),
    shape(made(11.6, wheels(4.4, -8, -2, 4, 10), wheels(3.4, 18.6, 24),
               rod(-8, 12), frame(-20, 26, 4.5),
               on("beam", -12, 24, 4.4, 5.4, 0.1),
               boiler(-11, 18, 25.4, 12.4, 7.8, 7),
               bands(12.4, 7.8, -8, -2, 0, 6, 8, 14, tall=7, out=0.1),
               on("gap", 1, 16, 7, 8.4, -2),
               *(upright("crown", s, 3, 11.8, 13.2) for s in (-5, 3, 11)),
               upright("soot", 21, 2.6, 11.8, 14),
               block("plate", -11, 24, 9.4, 4.6, 6.6),
               cab(-19, -11, 4.8, 11.2, ((-19, -17), (-15, -12)), (2, 0)),
               block("beam", 25, 26.6, 10.6, 1.6, 3.6),
               lamps(27, (4, 3.6), (0, 6.6)), lamps(25.8, (0, 10))),
          "RVg_O-2-4-0", **SOOT, **RED, beam=(98, 30, 28), band=DARK,
          lamp=(225, 225, 245)),
]
