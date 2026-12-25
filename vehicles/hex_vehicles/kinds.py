"""The kinds of private car: what parts each has (`parts.py`), hung on a few
measures that `fit.py` finds for every shape.

A kind is a function from its measures to its parts.  A part names its
paint, and `STARTS` says where along the car or how high each measure is to
begin with, as a share of its length, height or width.
"""
from __future__ import annotations

from types import SimpleNamespace

ACROSS = {"wide": 1.0, "cab": 0.85}
ALONG = {"tail": 0.0, "nose": 1.0, "rear": 0.2, "front": 0.8}
# What follows what from the tail on.
ORDERS = (("tail", "back", "back_top", "door", "screen_top", "screen",
           "nose"), ("tail", "rear", "front", "nose"))
UP = {"waist": 0.6, "roof": 1.0}


def hull(paint, back, front, **more):
    return [paint, [*back], [*front], more]


def box(paint, s0, s1, wide, z0, z1, **more):
    return hull(paint, (s0, wide, z0, z1), (s1, wide, z0, z1), **more)


# --- What most have ----------------------------------------------------------

def axles(s, d, p, row=(1, 0)):
    """Wheels `d` high about `s`, one `p` from the middle on either side."""
    return [box("tyre", s - d / 2, s + d / 2, 1, 0, d, p=p, wheel=True,
                row=row),
            box("hub", s - d / 2 + 1, s + d / 2 - 1, 1, 1, d - 1, p=p + 0.1,
                wheel=True, row=row)]


def wheels(m):
    """Two axles, just proud of the sides of the body."""
    return axles(m.rear, m.wheel, m.wide / 2 - 0.35, (2, m.front - m.rear))


def running_gear(m):
    """What stands beside a narrow bonnet: mudguards, a running board
    between them, the grille, lamps that stand free, and the wheels."""
    d, inner = m.wheel, m.wide - 3
    pair = {"p": m.wide / 2 - 0.7, "row": [2, m.front - m.rear]}
    return [box("guard", m.rear, m.front, m.wide - 1, m.sill, m.sill + 0.7),
            hull("guard", (m.rear - d / 2 - 0.5, 1.8, d - 2, d - 1),
                 (m.rear, 1.8, d - 0.7, d + 0.5), **pair),
            hull("guard", (m.rear, 1.8, d - 0.7, d + 0.5),
                 (m.rear + d / 2 + 1, 1.8, m.sill, m.sill + 0.8), **pair),
            box("grille", m.nose - 1, m.nose - 0.5, inner - 1, m.sill,
                m.hood),
            box("head", m.nose - 1.5, m.nose - 0.3, 1.2, m.hood - 1,
                m.hood + 0.2, p=inner / 2 + 0.2),
            box("red", m.tail - 0.4, m.tail + 1, 1.2, m.sill + 1,
                m.sill + 2.2, p=m.wide / 2 - 1.5),
            *wheels(m)]


def lamps(m, front, back):
    """At the corners, `front` and `back` high, seen from the side too."""
    p = m.wide / 2 - 0.9
    return [box("head", m.nose - 0.8, m.nose + 0.7, 2.0, front, front + 1,
                p=p),
            box("red", m.tail - 0.7, m.tail + 0.8, 2.0, back, back + 1, p=p)]


def shell(m):
    """The body below the windows, its bonnet and its boot, both with a lid
    lighter than the sides, and the bumpers."""
    slim = m.wide - 0.2
    boot = (m.tail, slim), (m.back, m.wide)
    hood = (m.screen, m.wide), (m.nose, slim)
    return [box("body", m.back, m.screen, m.wide, m.sill, m.waist),
            *(part for (a, b), high, low in (
                (boot, m.boot, m.waist), (hood, m.waist, m.hood))
              for part in (
                  hull("body", (*a, m.sill, high), (*b, m.sill, low)),
                  hull("top", (a[0], a[1] - 1, high - 0.5, high + 0.1),
                       (b[0], b[1] - 1, low - 0.5, low + 0.1)))),
            box("trim", m.nose - 0.5, m.nose + 0.5, slim, m.sill,
                m.sill + 1),
            box("trim", m.tail - 0.5, m.tail + 0.5, slim, m.sill,
                m.sill + 1)]


def glasshouse(m):
    """The windows all round, sloping at both ends, the pillars between
    them and a roof over them."""
    low, eaves = m.waist - 0.5, m.roof - 0.8
    return [hull("glass", (m.back, m.cab, low, m.waist),
                 (m.back_top, m.cab, low, eaves)),
            box("glass", m.back_top, m.screen_top, m.cab, low, eaves),
            hull("glass", (m.screen_top, m.cab, low, eaves),
                 (m.screen, m.cab, low, m.waist)),
            box("roof", m.back_top, m.screen_top, m.cab, eaves, m.roof),
            box("body", m.door, m.door + 1, m.cab + 0.2, low, eaves)]


# --- The kinds ---------------------------------------------------------------

def saloon(m):
    """Also a hatchback, an estate and a van: their boot is short."""
    return [*shell(m), *glasshouse(m), *wheels(m),
            *lamps(m, m.hood - 1.3, m.boot - 1.5)]


def pickup(m):
    """A saloon, its cabin upright behind, with a bed instead of a boot."""
    m = SimpleNamespace(**vars(m), back_top=m.back + 0.5)
    return [*saloon(m), box("bed", m.tail + 1, m.back - 0.5, m.wide - 2,
                            m.waist, m.boot + 0.3)]


def open_car(m):
    """Seats in a dark hollow behind a windscreen."""
    return [*shell(m),
            box("inside", m.back, m.screen - 1, m.wide - 2, m.waist,
                m.waist + 0.3),
            box("seat", m.door - 0.8, m.door + 0.8, 2.5, m.waist,
                m.waist + 2, p=m.wide / 4),
            hull("glass", (m.screen - 2, m.wide - 1.5, m.waist, m.roof),
                 (m.screen, m.wide - 1.5, m.waist, m.waist + 0.5)),
            *wheels(m), *lamps(m, m.hood - 1.3, m.boot - 1.5)]


def vintage(m):
    """Before the war: an upright cabin and a narrow bonnet between
    mudguards, and a trunk behind."""
    inner = m.wide - 3
    return [box("body", m.tail + 1, m.screen, m.cab, m.sill, m.waist),
            hull("body", (m.screen, m.cab - 1, m.sill, m.waist),
                 (m.nose - 1, inner - 1, m.sill, m.hood)),
            box("glass", m.tail + 2, m.screen - 0.5, m.cab + 0.1, m.waist,
                m.roof - 1),
            box("glass", m.tail + 1.5, m.screen + 0.1, m.cab - 2, m.waist,
                m.roof - 1.2),
            box("post", m.tail + 1, m.screen, m.cab, m.waist, m.roof - 1),
            box("roof", m.tail + 0.7, m.screen + 0.5, m.cab + 0.4,
                m.roof - 1, m.roof, r=0.3),
            box("post", m.door, m.door + 1, m.cab + 0.3, m.waist, m.roof - 1),
            box("guard", m.tail, m.tail + 1, m.cab - 2, m.sill,
                m.sill + 2.5),
            *running_gear(m)]


def beetle(m):
    """Mudguards too, but a cabin that is round at the back, as the body."""
    low = m.sill + 1
    return [hull("body", (m.tail, m.cab - 2, low, low + 2),
                 (m.back_top, m.cab, m.sill, m.roof - 0.3), r=0.5),
            box("body", m.back_top, m.screen_top, m.cab, m.sill, m.waist),
            box("roof", m.back_top - 1, m.screen_top + 0.5, m.cab + 0.1,
                m.waist, m.roof, r=0.3),
            hull("body", (m.screen_top, m.cab, m.sill, m.roof),
                 (m.screen, m.cab, m.sill, m.waist), r=0.3),
            hull("body", (m.screen, m.cab - 1, m.sill, m.waist),
                 (m.nose - 1, m.wide - 4, m.sill, m.hood), r=0.3),
            box("glass", m.back_top - 1, m.screen_top + 0.5, m.cab + 0.3,
                m.waist, m.roof - 1.3),
            box("body", m.door, m.door + 1, m.cab + 0.5, m.waist, m.roof - 1),
            hull("glass", (m.screen_top + 0.5, m.cab - 2, m.waist,
                           m.roof - 0.2),
                 (m.screen + 0.4, m.cab - 2, m.waist, m.waist + 0.3)),
            *running_gear(m)]


# Along the car, up, and the height of a wheel in pixels.
STARTS = {
    saloon: ({**ALONG, "back": 0.08, "back_top": 0.22, "door": 0.45,
              "screen_top": 0.55, "screen": 0.72},
             {**UP, "hood": 0.5, "boot": 0.55}, 4.0),
    pickup: ({**ALONG, "back": 0.45, "door": 0.6,
              "screen_top": 0.62, "screen": 0.72},
             {**UP, "hood": 0.5, "boot": 0.5}, 4.0),
    open_car: ({**ALONG, "back": 0.2, "door": 0.4, "screen": 0.65},
               {**UP, "hood": 0.5, "boot": 0.55}, 4.0),
    vintage: ({**ALONG, "door": 0.35, "screen": 0.6}, {**UP, "hood": 0.6},
              5.0),
    beetle: ({**ALONG, "back_top": 0.3, "door": 0.45, "screen_top": 0.55,
              "screen": 0.65}, {**UP, "hood": 0.55}, 5.0),
}
