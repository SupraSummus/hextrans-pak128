"""The passenger dock: two stuccoed houses at the water, three tin huts
behind them."""
from __future__ import annotations

from tools.threed.plot import Look, on_wall, sashes
from tools.threed.props import along, lifted, shade, vaulted
from tools.threed.solids import Frame, add_block
from tools.threed.textures import render_coat, roofing, sheeting, tin

from .quay import IRON, Shore, quay

WALL, ROOF = (214, 190, 138), (222, 112, 88)
TIN, RUST = (140, 138, 130), (124, 70, 50)
PANE = (120, 126, 118)
EAVE = 0.235


def dock(model, fr: Frame, shore: Shore, look: Look):
    quay(model, fr, shore, look, (150, 138, 134), setts=0.05, blotch=0.14)

    def on_quay(m):
        for sign in (-1, 1):
            house(m, fr, sign, look)
        for k in range(3):
            hut(m, fr, -0.39 + 0.38 * k, look)
    lifted(model, shore.step, on_quay)


def house(model, fr: Frame, sign, look: Look):
    """The house on the side `sign`, its blind gable outwards."""
    s0, s1 = sorted((sign * 0.19, sign * 0.59))
    p0, p1 = -0.575, -0.035
    vaulted(model, fr, s0, s1, p0, p1, EAVE, 0.07, render_coat(fr, WALL),
            WALL, wall_colour=WALL, n=8)
    vaulted(model, fr, s0 - 0.03, s1 + 0.03, p0 - 0.035, p1 + 0.035,
            EAVE - 0.005, 0.085, None, look.roof(ROOF), z0=EAVE, n=8,
            wall_colour=shade(ROOF, 0.6),
            tiles=lambda f, c: roofing(f, c, course=0.04, tab=0.05, vary=0.2))
    mid = (s0 + s1) / 2
    kw = dict(cols=2, rows=1, glass=PANE, frame=(196, 192, 170))
    sashes(model, fr, "p", p0, (mid - 0.12, mid + 0.12), 0.085, 0.09, 0.09,
           **kw)
    inner, wall = ("back s", s0) if sign > 0 else ("s", s1)
    sashes(model, fr, inner, wall, (-0.47, -0.34), 0.075, 0.09, 0.09, **kw)
    on_wall(model, fr, inner, wall, (-0.19, -0.11), 0.05, 0.02, 0.17,
            (196, 192, 170))
    on_wall(model, fr, inner, wall, (-0.11,), 0.055, 0.0, 0.17, (40, 34, 30),
            0.01)
    sashes(model, fr, "back p", p1, (mid - 0.1, mid + 0.1), 0.075, 0.09, 0.09,
           **kw)
    s = sign * 0.49
    add_block(model, fr, s - 0.055, s + 0.055, -0.335, -0.265, EAVE, 0.39,
              look.roof((96, 108, 110)), side_color=(62, 72, 74))
    for k in range(2):
        z = 0.335 + 0.025 * k
        add_block(model, fr, s - 0.058, s + 0.058, -0.338, -0.262, z, z + 0.008,
                  IRON)


def hut(model, fr: Frame, s, look: Look):
    """A corrugated hut open to the water, `s` its middle."""
    f = along(fr, s, 0.32, 90)
    half, a, eave = 0.25, 0.145, 0.165
    coat = sheeting(fr, (204, 204, 208), pitch=0.085, depth=0.55)
    vaulted(model, f, -half, half, -a, a, eave, 0.06, coat, TIN,
            wall_colour=(206, 206, 210), n=8)
    vaulted(model, f, -half - 0.01, half + 0.01, -a - 0.012, a + 0.012, eave - 0.003,
            0.07, None, look.roof(TIN), z0=eave - 0.003, n=8,
            wall_colour=shade(TIN, 0.6),
            tiles=lambda g, c: tin(g, c, look.roof(RUST), pitch=0.05,
                                   share=0.62))
    on_wall(model, f, "s", half, (0.0,), 2 * a, 0.0, eave, (214, 214, 218))
    on_wall(model, f, "back s", -half, (0.0,), a * 1.4, 0.0, 0.15,
            (44, 38, 36))
    on_wall(model, f, "back s", -half, (-0.05,), 0.06, 0.0, 0.13,
            (150, 82, 48), 0.01)
