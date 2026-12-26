"""Vehicles of which a part cannot be measured, while the rest looks right:
the face of a tram, a pantograph, a cab over a bonnet.  That part is
written, as in `parts.py`, on the measured body.

An end stands in the place of the first or the last section.  It is a
function of where it meets the body and where its tip is, along the vehicle,
and of the width and the height of the body, all in pixels."""
from __future__ import annotations

from typing import Callable, NamedTuple

from tools.threed.special_colours import (
    LAMP_PURPLE, LAMP_RED, LAMP_WHITE, LAMP_YELLOW,
    PLAYER)
from tools.threed.sprite_kit import Body

from . import body, wuppertal
from .parts import PIXEL, box, hull, put, text


EAVE, LEDGE = 0.02, 0.063


class Mended(NamedTuple):
    back: Callable | None = None
    front: Callable | None = None
    more: tuple = ()        # parts besides
    arms: tuple = ()        # its pantographs: `(from, to, high, kind, paint)`
    wide: dict = {}         # section -> its width above the ledge, 1 if none
    eaves: dict = {}        # section -> the paint along its roof's edges


def build(name: str, spec) -> Body:
    v = VEHICLES[name]
    secs = [{**sec} for sec in spec["sections"]]
    for i, share in v.wide.items():
        secs[i] |= {"wide": share, "step": LEDGE}
    for i, paint in v.eaves.items():
        a, b = EAVE, secs[i]["roof"][-1][1] - EAVE
        secs[i]["roof"] = [[0.0, a, paint, []],
                           *body.clipped(secs[i]["roof"], a, b),
                           [b, b + EAVE, paint, []]]
    ends = [(end, *tip) for end, tip in (
        (v.back, secs[0]["s"]), (v.front, secs[-1]["s"][::-1])) if end]
    secs = secs[bool(v.back):len(secs) - bool(v.front)]
    arms = [[a * PIXEL[0], b * PIXEL[0], z * PIXEL[2], *how]
            for a, b, z, *how in v.arms] or spec.get("arms", ())
    m = body.build({**spec, "sections": secs, "arms": arms})
    size = spec["w"] / PIXEL[1], secs[0]["h"][0] / PIXEL[2]
    for end, tip, inner in ends:
        put(m, end(inner / PIXEL[0], tip / PIXEL[0], *size))
    put(m, v.more)
    return m


# --- Ends --------------------------------------------------------------------

def face(stripes, glass, lean, *lamps, less=1.5, sill=0.4, eaves=1.4):
    """A driver's: `stripes`, each its paint and how high it goes, up to the
    windscreen, which leans back by `lean` in a frame of the last paint, a
    window on either side of it, and `lamps`, `(paint, across, up)`."""
    *low, (_, belt), (frame, _) = [*stripes]

    def parts(inner, tip, wide, high):
        way = 1 if tip > inner else -1

        def at(z, out=0.0):
            return tip - way * (lean * (z - belt) / (high - belt) - out)

        def layer(paint, a, b):
            return hull(paint, *sorted((a, b)))
        out, z = [], 0.6
        for paint, top in stripes[:-1]:
            out.append(layer(paint, (inner, wide, z, top),
                             (tip, wide - less, z, top)))
            z = top
        slim, a, b = wide - less, belt + sill, high - eaves
        return [
            *out, layer(frame, (inner, wide, belt, high),
                        (at(high), slim, belt, high)),
            layer(frame, (at(high), slim, belt, high),
                  (tip, slim, belt, belt + 0.1)),
            layer(glass, (inner, wide + 0.1, a, b),
                  (at(high), slim + 0.1, a, b)),
            layer(glass, (at(b, 0.3), slim - 1.6, a, b),
                  (at(a, 0.3), slim - 1.6, a, a + 0.1)),
            *(box(paint, *sorted((tip - way * 0.5, tip + way * 0.3)), 1.4,
                  up, up + 1.1, p=p) for paint, p, up in lamps)]
    return parts


# --- The vehicles there are --------------------------------------------------

BLUE, _ = PLAYER                # from the darkest
YELLOW, WHITE, RED = LAMP_YELLOW, LAMP_WHITE, LAMP_RED


def tatra(lamp):
    beige = (206, 196, 152)
    return face(((beige, 2.4), (BLUE[4], 5), (beige, 5.8), (beige, None)),
                (78, 78, 80), 3, (lamp, 2.8, 3))


def tours(rim, lamp):
    return face((((128, 128, 128), 4), (rim, None)), (62, 62, 62), 3,
                (lamp, 4.3, 1.4), (lamp, 4.3, 3.4), eaves=0.6)


def reims(lamp):
    return face(((BLUE[3], 2), (BLUE[4], 4), (BLUE[4], None)),
                (88, 102, 112), 6, (lamp, 1.4, 2.6), less=3)


WHITE, NAVY = (250, 250, 250), (36, 75, 103)


def lettered(word, p, ink, ground, foot, s0, s1, z0, z1, **side):
    """A word in the place of its smeared letters, over which goes a board
    of the paint of the `ground`, from `s0` to `s1` and `z0` to `z1`."""
    return Mended(more=(
        box(ground, s0, s1, 0.2, z0, z1, p=p, **side),
        text(ink, word, (s0 + s1) / 2, foot, p + 0.3, **side)))


VEHICLES = {
    **{name: Mended(*ends) for name, ends in wuppertal.ENDS.items()},
    # Pantographs too small to tell what kind they are.
    "Haru-BR182_Taurus": Mended(arms=((11, 17, 16.7, "ahead", (82, 28, 28)),)),
    "Renfe_252_Altaria": Mended(arms=(
        (11, 17, 18, "behind", (40, 41, 41)),)),
    "RVg-RHF401": Mended(arms=((-10, 2, 14.6, "diamond", (125, 127, 121)),
                               (4, 16, 18.1, "diamond", (125, 127, 121)))),
    "skoda180": Mended(arms=((-16, -9, 18.1, "diamond", (242, 0, 0)),)),
    "MTAB_Dm_Back": Mended(arms=((-12, -5, 18.8, "diamond", (89, 5, 5)),)),
    "EM400_1": Mended(arms=((-17, -8, 15.7, "diamond", (115, 9, 9)),
                            (15, 24, 15.7, "diamond", (115, 9, 9)))),
    "SMC_XT-300_Toasted_Duck": Mended(arms=(
        (14, 18, 17.5, "behind", (180, 22, 20)),
        (-13, -8, 14, "diamond", (180, 22, 20)))),
    # Faces.
    "Haru_Tatra-T3": Mended(tatra(RED), tatra(YELLOW)),
    "T_109A": Mended(front=face(
        (((150, 150, 146), 2), ((150, 40, 32), 3.6), ((186, 48, 40), None)),
        (92, 106, 106), 3.6, (WHITE, 3.4, 3), less=2)),
    "Citadis402_Tours_front": Mended(front=tours((222, 222, 222), YELLOW)),
    "Citadis402_Tours_back": Mended(tours(LAMP_PURPLE, RED)),
    "Citadis302_Reims_front": Mended(front=reims(YELLOW)),
    "Citadis302_Reims_back": Mended(reims(RED)),
    "T_110A": Mended(eaves={i: (204, 58, 34) for i in (0, 2, 3)}),
    "T_110B": Mended(eaves={1: (204, 58, 34)}),
    "Marks-Deltic": Mended(wide={1: 1}),
    # What stands on them.
    **{name: Mended(more=(box(YELLOW, s, s + 0.6, 2, 9.2, 10.2),))
       for name, s in (("JNR_C62", 23), ("JNR_D51", 21))},
    **{f"BR-373_{car}": Mended(more=(
        box((20, 24, 28), -21.5, 25.5, 1.2, 11, 11.3),
        box((10, 10, 12), 0.6, 3, 11.6, 11, 11.3),
        box((200, 200, 200), 13.6, 14.6, 11.6, 11, 11.2),
        box((200, 200, 200), -10.6, -9.6, 11.6, 11, 11.2)))
       for car in ("BackCar", "Car", "FrontCar")},
    **{f"IPE3-407.{car}": Mended(more=(
        box((225, 225, 225), -2, 6, 12.1, 5.4, 8.6),
        box((78, 78, 78), -1.2, 5.2, 12.3, 3, 8.6)))
       for car in (1, 2, 3, 6, 7, 8)},
    "LKAB_IORE_Front": lettered("LKAB", 6.5, WHITE, NAVY, 5, -40, -17,
                                4.4, 11.2),
    "LKAB_IORE_Back": lettered("IORE", 6.5, WHITE, NAVY, 5, 1, 24,
                               4.4, 11.2),
    "Renfe_252_Altaria": lettered("ALTARIA", 6, (24, 24, 24),
                                  (168, 168, 168), 3.4, -8, 15, 3.4, 7.4),
    "TGV_Post_Car_A": lettered("LA POSTE", 6, (156, 156, 158), (0, 0, 0),
                               4.4, -14, 20, 3.4, 9.6),
    "Renfe_Series_319.300_(Player_Colors)": lettered(
        "319", 6, (211, 211, 211), (22, 22, 22), 4, 3, 17, 3, 9, only=1),
    "milk_09_bordens_milk_wagon": lettered(
        "MILK", 6, (36, 75, 103), (166, 166, 166), 5, -11, 19, 4, 11),
    "Silver_City_Comet_Car": Mended(more=(
        box((118, 118, 118), -4.5, 0.5, 4, 10.8, 11.4, row=(2, 12)),)),
    "TalgoRegionalCar": Mended(more=(
        box((44, 84, 112), 9, 13.5, 3.5, 9.6, 10.3),
        box((44, 84, 112), -8.5, -4, 3.5, 9.6, 10.3))),
    "DB_ADm101": Mended(more=(
        box((66, 68, 72), -5.2, 12.2, 11.4, 9.6, 12.5),
        box((84, 100, 106), -4.4, -3.4, 11.6, 10, 12.7, row=(8, 2.1)))),
    "DB_BR103_1": Mended(more=(
        box((132, 24, 30), -7, 13, 1, 10, 10.4),
        box((104, 98, 96), -2, 8, 5, 10, 10.6),
        box((120, 22, 28), 13, 19, 1, 10, 11, p=2),
        box((120, 22, 28), 18, 19, 7, 10, 11.4))),
    "RVg-S127-Blue_Cow": Mended(more=(
        box((150, 122, 34), 22, 24.4, 6.4, 5, 9.8),)),
    "RVg_1989_container_car": Mended(more=tuple(
        box((66, 40, 22), s, s + 1, 9.5, 3, 4.15)
        for s in (-18.8, -13, -7, 0, 6, 14, 20, 26))),
    "VSYS_Post_Bus_Trailer_2": Mended(more=(
        box((178, 178, 178), 21, 24, 1, 1, 2),)),
    "Renfe_Series_314_(Player_Colors)": Mended(more=(
        box(BLUE[3], -2, 5, 11.6, 5, 11), box(BLUE[4], -2, 5, 8, 11, 11.6),
        box((142, 111, 4), -2, 5, 11.8, 5.4, 6.2),
        box((77, 77, 77), -1, 4, 11.8, 8.4, 10),
        box((77, 77, 77), -2.2, 5.2, 3, 8.6, 10.2, p=4))),
    "RVg-S033-Red_Dwarf": Mended(wide={1: 0.6}, more=(
        box((104, 49, 36), -8, -7.6, 11.6, 5, 10),)),
    "Haru-TEM2": Mended(wide={2: 1}),
}
