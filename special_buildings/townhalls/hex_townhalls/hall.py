"""The five red-brick town halls, `01_CITY` .. `05_CITY`: what each has of
the parts in `parts.py`, on its ground."""
from __future__ import annotations

from functools import partial

from tools.threed.drawn import area, band, drawn
from tools.threed.props import rect
from tools.threed.render import Model
from tools.threed.special_colours import WINDOW_GREY
from tools.threed.textures import yard
from tools.threed.trees import SPINDLE, tree

from .parts import (
    E, EAVE, FR, GLASS, PLOT, SOME, TALL_EAVE, chimney, corner_roof, end_gable,
    fountain, gallery, gateway, portal, ridge_along_p, ridge_along_s,
    side_steps, tower, windows, wing)

COBBLE, KERB = (136, 140, 120), (232, 230, 190)
TOPIARY, YEW = (62, 112, 48), (84, 92, 46)
CLIPPED = ((0.0, 0.8), (0.1, 1.0), (0.3, 0.98), (0.55, 0.8), (0.78, 0.55),
           (0.93, 0.28), (1.0, 0.04))


def cobbles(model, beds, kerbs=()):
    """The plot in cobbles, open to the engine's ground in the `beds`."""
    setts = yard(FR, COBBLE, setts=0.035, grain=0.75)
    whole = area(rect(-E, E, -E, E))
    holes = [area(b) for b in beds]

    def paved(s, p):
        on = whole(s, p)
        for hole in holes:
            on &= ~hole(s, p)
        return on
    drawn(model, PLOT, (paved, setts),
          *((band(k, 0.03), yard(FR, KERB)) for k in kerbs))


def topiary(model, s, p, h=0.7, r=0.155, colour=TOPIARY):
    tree(model, FR, s, p, h, r, colour, CLIPPED, foot=0.03, evergreen=True,
         dense=True, bark=(130, 96, 58))


# --- One wing, or two under a tower -------------------------------------------

def small_hall(phase=0, *, eave=EAVE, towered=False) -> Model:
    model = Model()
    s1, p1, i = 0.1, 0.567, 0.95
    cobbles(model, (
        [(i, -i), (i, i), (0.47, i), (0.47, 0.48), (0.47, -i)],
        [(0.11, -i), (0.11, i), (-i, i), (-i, -i)]))
    s0, p0 = s1 - 0.58, p1 - 1.153
    wing(model, s0, s1, p0, p1, eave)
    if towered:
        back = s1 - 0.79
        wing(model, back, s1 - 0.1, p1 - 0.58, p1, eave)
        corner_roof(model, (s0, s1, p0), (p1 - 0.58, p1, back), eave)
        end_gable(model, "back s", back, p1 - 0.29, 0.29, eave)
        tower(model, s1, p1)
        windows(model, "back p", p1, (s1 - 0.46, s1 - 0.69), eave)
        windows(model, "back s", back, (p1 - 0.16, p1 - 0.42), eave)
        windows(model, "back s", s0, (p0 + 0.14, p0 + 0.42), eave)
    else:
        ridge_along_p(model, s0, s1, p0, p1, eave)
        end_gable(model, "back p", p1, (s0 + s1) / 2, 0.29, eave)
        windows(model, "s", s1, (p1 - 0.177,), eave)
        windows(model, "back p", p1, (s1 - 0.17, s1 - 0.4), eave)
        windows(model, "back s", s0, [p0 + 0.14 + 0.218 * k
                                      for k in range(5)], eave)
    end_gable(model, "p", p0, (s0 + s1) / 2, 0.29, eave)
    windows(model, "s", s1, (p1 - 1.02,), eave)
    windows(model, "p", p0, (s1 - 0.17, s1 - 0.4), eave)
    portal(model, s1, p1, eave)
    fountain(model, 0.655, -0.083, phase)
    # The third stood where the taller ones have their side wing.
    for s, p in ((0.747, -0.707), (0.79, 0.705), (-0.58, 0.78))[:3 - towered]:
        topiary(model, s, p)
    return model


# --- Round a court ------------------------------------------------------------

def large_hall(*, closed=False) -> Model:
    """Wings along the front and the right side with a stub behind; when
    `closed`, all round a court, which the gateway leads to.  pak128
    lit the windows of that one alone."""
    model = Model()
    glass, attic = (SOME, WINDOW_GREY) if closed else (GLASS, GLASS)
    glazing = partial(windows, glass=glass)
    gable = partial(end_gable, glass=attic)
    s1, p1, eave, wide = 0.75, 0.963, TALL_EAVE, 0.64
    p0, back, lawn = -0.83, -1.06, p1 + 0.07
    beds = [[(s1, p1 - 0.1), (s1, lawn), (back, lawn), (back, p1 - 0.1)]]
    kerbs = [[(s1, lawn), (back, lawn)]]
    if not closed:
        beds.append([(0.98, -1.05), (0.98, -0.54), (0.6, -0.54), (0.6, -0.9),
                     (back, -0.9), (back, -1.05)])
        kerbs.append([(back, -1.05), (0.98, -1.05), (0.98, -0.54),
                      (s1, -0.54)])
    cobbles(model, beds, kerbs)

    # The front wing, over the gateway if there is one.
    s0, gate = s1 - wide, (-0.626, -0.316)
    if closed:
        wing(model, s0, s1, p0, gate[0], eave)
        wing(model, s0, s1, gate[1], p1, eave)
        gateway(model, s0, s1, *gate, eave)
        side_steps(model, s1, gate[0] - 0.09)
    else:
        wing(model, s0, s1, p0, p1, eave)
    wing(model, back, s0, p1 - wide, p1, eave)
    corner_roof(model, (s0, s1, p0), (p1 - wide, p1, back), eave)
    at = [p1 - 0.998 - 0.2326 * k for k in range(4)]
    for k, p in enumerate(at):
        over_gate = closed and k == 2
        glazing(model, "s", s1, (p,), eave, low=not over_gate,
                cellar=not over_gate and not (closed and k == 3))
    glazing(model, "p", p0, (s1 - 0.18, s1 - 0.46), eave)
    gable(model, "p", p0, (s0 + s1) / 2, wide / 2, eave)

    side = [s1 - 0.504 - 0.2326 * k for k in range(6)]
    glazing(model, "back p", p1, side, eave, third=False, cellar=False)
    glazing(model, "back p", p1, [s for k, s in enumerate(side) if k != 4],
            0.0, low=False)
    glazing(model, "back s", back, (p1 - 0.18, p1 - 0.46), eave)
    gable(model, "back s", back, p1 - wide / 2, wide / 2, eave)
    gallery(model, p1, back + 0.02, s1 - 0.38)
    tower(model, s1, p1, lift=0.18, glass=glass)
    portal(model, s1, p1, eave, glass=glass, attic=attic)

    # The rear wing, and the one that closes the court on the left.
    r0, r1 = -0.86, -0.3
    left = p0 if closed else 0.13
    wing(model, r0, r1, left, p1 - wide, eave)
    ridge_along_p(model, r0, r1, left + wide / 2 * closed, p1 - wide / 2, eave)
    glazing(model, "back s", r0, [left + 0.14 + 0.2326 * k
                                  for k in range(5 if closed else 1)], eave)
    if closed:
        wing(model, r0, s0, p0, p0 + wide, eave)
        ridge_along_s(model, r0, (s0 + s1) / 2, p0, p0 + wide, eave)
        gable(model, "back s", r0, p0 + wide / 2, wide / 2, eave)
        glazing(model, "p", p0, [s0 - 0.12 - 0.2326 * k for k in range(4)],
                eave)
        for s, p, z in ((0.6, -0.33, 1.65), (-0.16, -0.43, 1.78),
                        (0.025, 0.8, 1.74), (-0.69, 0.8, 1.71)):
            chimney(model, s, p, z - 0.3, z)
        for s, p in ((1.115, 0.185), (0.77, -0.97)):
            tree(model, FR, s, p, 0.33, 0.045, (56, 140, 34), SPINDLE,
                 foot=0.12, evergreen=True, bark=(140, 130, 60))
    else:
        gable(model, "p", left, (r0 + r1) / 2, (r1 - r0) / 2, eave)
        glazing(model, "p", left, ((r0 + r1) / 2,), eave)
        glazing(model, "p", p1 - wide, (s0 - 0.2, r0 - 0.1), eave)
        glazing(model, "s", r1, (left + 0.1,), eave)
        glazing(model, "back s", s0, [p0 + 0.14 + 0.2326 * k
                                      for k in range(5)], eave)
        for s, p in ((0.87, -0.87), (0.89, -0.62)):
            topiary(model, s, p, 0.57, 0.115, YEW)
    return model
