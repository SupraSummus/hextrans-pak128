"""The buses and mail vans with a bonnet or a cab, which sections draw as a
wedge, and a mail van that is one of the private cars (`kinds.py`).
`fit.py` keeps the light and the paints it finds in `specs/buses.json`."""
from __future__ import annotations

from .kinds import saloon
from .own import cab
from .parts import box, hull
from .shapes import made, on, shape, wheels
from tools.threed.special_colours import LAMP_YELLOW, PLAYER


BLUE, _ = PLAYER                # from the darkest


def lamps(tail, nose, z=3, low=3, within=1.4):
    return lambda wide: [
        box("head", nose - 0.8, nose + 0.1, 2, z, z + 1.1,
            p=wide / 2 - within),
        box("red", tail - 0.1, tail + 0.8, 1.2, low, low + 1.1,
            p=wide / 2 - within)]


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


def body(s0, s1, waist, eaves, up=0.9, low=2.8):
    """With a row of windows from the `waist` up, a windscreen and a round
    roof."""
    return lambda wide: [
        box("side", s0, s1, wide, low, waist),
        box("post", s0, s1, wide - 0.3, waist, eaves),
        box("glass", s1 - 1, s1 + 0.5, wide - 3, waist, eaves - 0.3),
        box("roof", s0, s1, wide, eaves, eaves + 0.4),
        box("roof", s0 + 0.5, s1 - 0.3, wide - 2, eaves, eaves + up,
            r=0.3)]


def panes(s0, n, step, z0, z1, wide):
    """Windows, `wide` each, in the sides."""
    return lambda w: box("glass", s0, s0 + wide, 0.8, z0, z1, p=w / 2 - 0.4,
                         row=(n, step))


def old(s, *rear):
    """The coaches of one maker, the windscreen at `s`."""
    return [wheels(*rear, s + 2), body(-22, s, 9, 11.4),
            bonnet(s, s + 7, 8.8, 7.2, s + 2, lid=2),
            box("guard", -23, -21, 10, 2.6, 6),
            box("guard", s + 6, s + 8.6, 10, 2, 3),
            on("guard", rear[-1] + 4, s + 2, 1.8, 3, -1),
            lamps(-22, s + 7, 5, 4, 2)]


def mail(s, *rear):
    """The vans of one maker, the windscreen at `s`, the roof of the load
    in a frame."""
    back, end = -23, s - 10.6
    return made(12, wheels(*rear, s, d=4.4),
                box("frame", back, s, 10, 1.2, 2.8),
                box("side", back, end, 12, 2.6, 10),
                on("dark", back, end, 1.8, 2.8),
                on("stripe", back, end, 4.8, 6.4),
                box("dark", back - 0.1, end + 0.2, 12.4, 9.2, 10.2),
                box("lid", back + 1, end - 1, 10.4, 10, 10.4),
                box("dark", back - 0.2, back, 1, 2.8, 9.4, p=0.8),
                on("dark", end, end + 1, 2.6, 10, -0.6),
                cab(s - 9.6, s, 5.6, 9.4, window=(2.4, 0.4), low=1.8, up=1.6),
                hull("cab", (s, 10.6, 1.8, 5.2), (s + 3, 9.6, 1.8, 4)),
                hull("hood", (s, 10.7, 4.4, 5.3), (s + 3, 9.7, 3.4, 4.1)),
                box("grille", s + 2.8, s + 3.1, 5, 1.8, 3),
                lamps(back, s + 3, 2.8, 2.6, 2.4))


RED = {"side": (104, 28, 24), "roof": (140, 36, 32), "cab": (128, 32, 28),
       "hood": (146, 38, 34), "guard": (36, 34, 32), "tyre": (36, 34, 32),
       "hub": (110, 36, 26), "post": (126, 84, 78), "glass": (140, 150, 144),
       "lid": (206, 202, 190), "grille": (150, 128, 118),
       "head": (206, 202, 190)}
SNUB = {"cab": BLUE[6], "hood": BLUE[7], "roof": BLUE[5],
        "glass": (77, 77, 77), "frame": (90, 90, 90), "grille": (30, 30, 30),
        "tyre": (0, 0, 0), "hub": (145, 145, 153), "head": LAMP_YELLOW}
MAIL = {**SNUB, "side": BLUE[6], "lid": BLUE[5], "dark": BLUE[2]}
LID = {"wide": 6, "z0": 12, "z1": 12.5}

SHAPES = [
    shape(made(11, *old(-1, -16), panes(-21, 9, 2, 9, 11, 1.2),
               on("post", -9, -7, 5, 9),
               box("lid", -18, -9, **LID)), "RVg-KS_4510-33", **RED),
    shape(made(11, *old(8, -15), panes(-21, 14, 2, 9, 11, 1.2),
               on("post", 2, 4, 5, 9),
               box("lid", -18, -10, **LID)), "RVg-KS_4510-45", **RED),
    shape(made(11, *old(-5, -16), on("band", -22, -5, 7, 8.6),
               on("side", -22, -9, 8.6, 11.4)), "RVg_Post_Truck_0",
          side=(46, 76, 96), roof=(66, 104, 130), cab=(54, 88, 112),
          hood=(68, 108, 134), guard=(38, 38, 38), tyre=(38, 38, 38),
          hub=(50, 82, 104), post=(100, 112, 118), glass=(140, 150, 150),
          band=(98, 102, 104), grille=(120, 122, 122)),
    shape(made(11, wheels(-14.5, 4.5), body(-22, 1, 7, 10, 0.7),
               panes(-20, 6, 3.4, 7, 9.8, 2.6), on("band", -22, 1, 3, 4),
               bonnet(1, 7.4, 7.4, 6.6, 4.5), lamps(-22, 7.4, 2.8, 1.8)),
          "S_Kroytor_Gaz-3", glass=(87, 101, 111), post=(214, 214, 214),
          roof=(228, 228, 228), band=(170, 170, 166),
          grille=(206, 206, 206), hub=(107, 107, 107), head=LAMP_YELLOW,
          tyre=(20, 20, 20)),
    shape(made(10, wheels(-12.5, 7.5), body(-18, 5, 9.6, 13),
               panes(-17, 7, 3, 9.8, 12.6, 2.2),
               on("stripe", -18, 5, 8, 9), bonnet(5, 10.6, 8, 7, 7.5),
               box("rack", -17, -16.2, 8, 14, 14.8, row=(8, 2)),
               on("rack", -17, -1, 14.6, 15.2, -1),
               on("rack", -3, -2.2, 3, 15), on("rack", -1.4, -0.6, 3, 15),
               box("trunk", -8, -2, 7, 14.6, 15.8), lamps(-18, 10.6, 4)),
          "Praga_Bus", glass=(190, 190, 190), stripe=(142, 66, 66),
          rack=(110, 110, 110), trunk=(176, 88, 0),
          grille=(200, 200, 136)),
    shape(mail(19, -15, -10), "PMNV_Mail_Truck_1", **MAIL,
          stripe=BLUE[2]),
    shape(mail(21, -15, -10, -5), "PMNV_Mail_Truck_2", **MAIL,
          stripe=(0, 104, 214)),
    shape(saloon, "Mail_Truck_2", glass=(130, 130, 130)),
]
