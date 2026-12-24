"""The goods dock: a wide tin shed and a red crane at the quay's edge.

pak128 turned the crane differently in its views; its jib points here as
in those with the water on the E and the W."""
from __future__ import annotations

from tools.threed.plot import Look, limb, on_wall
from tools.threed.props import container, lifted, shade, vaulted
from tools.threed.render import LIT
from tools.threed.solids import Frame, add_block
from tools.threed.textures import seams, sheeting

from .quay import LAMP, Shore, lamp, quay, slewing_crane

WALL, ROOF = (176, 172, 156), (124, 134, 130)
RED, BAY = (186, 72, 68), (196, 104, 26)
S0, S1, P0, P1, EAVE = -0.55, 0.46, -0.39, 0.57, 0.355


def dock(model, fr: Frame, shore: Shore, look: Look):
    quay(model, fr, shore, look, (120, 112, 126), blotch=0.12)
    lifted(model, shore.step, lambda m: on_quay(m, fr, look))


def on_quay(model, fr: Frame, look: Look):
    shed(model, fr, look)
    slewing_crane(model, fr, 0.29, -0.56, 0.36, 1.0, RED, (-0.56, -0.53, 1.6),
                  mast=(74, 76, 88))
    container(model, fr, -0.14, -0.5, (226, 152, 14), length=0.38, w=0.075,
              h=0.17)
    for s, p, h in ((0.12, -0.5, 0.1), (0.17, -0.55, 0.07), (0.43, -0.5, 0.11),
                    (0.5, -0.56, 0.08), (-0.42, -0.5, 0.09),
                    (-0.5, -0.55, 0.13), (0.55, -0.25, 0.06)):
        add_block(model, fr, s - 0.045, s + 0.045, p - 0.04, p + 0.04, 0.0, h,
                  look.roof((196, 202, 182)), side_color=(150, 156, 134))
    for s in (-0.46, 0.4):
        lamp(model, fr, s, P0 - 0.05, h=0.2)
        limb(model, fr, [(s + 0.05, P0 - 0.03, 0.0), (s + 0.05, P0 - 0.03,
                                                      0.15)], 0.036, BAY)


def shed(model, fr: Frame, look: Look):
    coat = sheeting(fr, WALL, pitch=0.075, depth=0.12)
    vaulted(model, fr, S0, S1, P0, P1, EAVE, 0.085, coat, look.roof(ROOF),
            wall_colour=WALL, n=8)
    roof = look.roof(ROOF)
    vaulted(model, fr, S0 - 0.03, S1 + 0.03, P0 - 0.03, P1 + 0.03, EAVE + 0.008,
            0.09, None, roof, z0=EAVE + 0.008, n=8, wall_colour=shade(ROOF, 0.7),
            tiles=lambda f, c: seams(f, c, pitch=0.05))
    for i in range(4):              # vents, in rows down the roof
        for j in range(4):
            s, p = -0.42 + 0.25 * i, -0.22 + 0.2 * j + 0.02
            t = abs(p - (P0 + P1) / 2) / ((P1 - P0) / 2)
            z = EAVE + 0.02 + 0.09 * (1 - t * t) ** 0.5
            add_block(model, fr, s - 0.015, s + 0.015, p - 0.015, p + 0.015,
                      z - 0.02, z + 0.006, (72, 78, 80))
    for side, wall, inside in (("s", S1, BAY), ("back s", S0, (92, 52, 30))):
        on_wall(model, fr, side, wall, (0.08,), 0.24, 0.0, 0.235,
                shade(WALL, 0.6))
        on_wall(model, fr, side, wall, (0.08,), 0.2, 0.0, 0.215, inside, 0.01)
        ds = 0.02 if side == "s" else -0.02
        add_block(model, fr, *sorted((wall, wall + ds)), 0.06, 0.1, 0.25, 0.27,
                  LAMP, material=LIT)
    for side, wall, mid, w in (("p", P0, (S0 + S1) / 2, S1 - S0),
                               ("back p", P1, (S0 + S1) / 2, S1 - S0),
                               ("s", S1, 0.33, 0.46), ("s", S1, -0.21, 0.32),
                               ("back s", S0, 0.33, 0.46),
                               ("back s", S0, -0.21, 0.32)):
        on_wall(model, fr, side, wall, (mid,), w, 0.0, 0.02, (150, 58, 62))
    on_wall(model, fr, "p", P0, (-0.27, -0.21, 0.13, 0.19), 0.035, 0.15, 0.24,
            (214, 206, 206))
