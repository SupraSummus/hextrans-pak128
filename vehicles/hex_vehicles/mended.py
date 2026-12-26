"""Vehicles of which a part cannot be measured, while the rest looks right:
the face of a tram, a pantograph, a cab over a bonnet.  That part is
written, as in `parts.py`, on the measured body.

An end stands in the place of the first or the last section.  It is a
function of where it meets the body and where its tip is, along the vehicle,
and of the width and the height of the body, all in pixels."""
from __future__ import annotations

from typing import Callable, NamedTuple

from tools.threed.special_colours import (
    LAMP_RED, LAMP_WHITE, LAMP_YELLOW, PLAYER)
from tools.threed.sprite_kit import Body

from . import body, wuppertal
from .parts import PIXEL, box, hull, put


EAVE = 0.02


class Mended(NamedTuple):
    back: Callable | None = None
    front: Callable | None = None
    more: tuple = ()        # parts besides
    arms: tuple = ()        # its pantographs: `(from, to, high, kind, paint)`
    wide: tuple = ()        # the sections as wide as the vehicle after all
    eaves: dict = {}        # section -> the paint along its roof's edges


def build(name: str, spec) -> Body:
    v = VEHICLES[name]
    secs = [{k: x for k, x in sec.items() if k != "wide" or i not in v.wide}
            for i, sec in enumerate(spec["sections"])]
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
    # Faces.
    "Haru_Tatra-T3": Mended(tatra(RED), tatra(YELLOW)),
    "T_109A": Mended(front=face(
        (((150, 150, 146), 2), ((150, 40, 32), 3.6), ((186, 48, 40), None)),
        (92, 106, 106), 3.6, (WHITE, 3.4, 3), less=2)),
    "Citadis402_Tours_front": Mended(front=face(
        (((128, 128, 128), 4), ((222, 222, 222), None)), (62, 62, 62), 3,
        (YELLOW, 4.3, 1.4), (YELLOW, 4.3, 3.4), eaves=0.6)),
    "Citadis302_Reims_front": Mended(front=face(
        ((BLUE[3], 2), (BLUE[4], 4), (BLUE[4], None)), (88, 102, 112), 6,
        (YELLOW, 1.4, 2.6), less=3)),
    "T_110A": Mended(eaves={i: (204, 58, 34) for i in (0, 2, 3)}),
    "T_110B": Mended(eaves={1: (204, 58, 34)}),
    "Marks-Deltic": Mended(wide=(1,)),
    # What stands on them.
    "DB_BR103_1": Mended(more=(
        box((132, 24, 30), -7, 13, 1, 10, 10.4),
        box((104, 98, 96), -2, 8, 5, 10, 10.6),
        box((120, 22, 28), 13, 19, 1, 10, 11, p=2),
        box((120, 22, 28), 18, 19, 7, 10, 11.4))),
    "RVg-S127-Blue_Cow": Mended(more=(
        box((150, 122, 34), 22, 24.4, 6.4, 5, 9.8),)),
    "Haru-TEM2": Mended(wide=(2,)),
}
