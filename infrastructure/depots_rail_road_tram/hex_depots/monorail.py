"""The monorail depot: a corrugated hall under a butterfly roof whose
outer edges stand on a row of windows; striped gates."""
from __future__ import annotations

import numpy as np

from tools.threed.plot import on_wall, plate
from tools.threed.shaders import everywhere
from tools.threed.solids import Frame, add_block, add_face
from tools.threed.textures import cloud, render_coat, sheeting

from .shell import BACK, EXIT, LEFT, RIGHT, panel, side, vent, wall

SHEET, BASE = (188, 175, 183), (172, 172, 172)
TRIM = (182, 192, 196)
PURPLE = (82, 77, 114)
FRAME, PANES = (44, 42, 38), (262, 268, 266)
DARK = (62, 58, 62)
H = 0.61                        # half its plan
EAVE, VALLEY, EDGE = 0.655, 0.85, 0.98
IN = 0.54                       # the outer edges of the roof
GATE = 0.27, 0.6


def hazard(f: Frame, sign):
    """Yellow and black bands that climb towards the middle."""
    def shader(wx, wy, sx, sy, wz):
        t = (f.local(wx, wy)[0] * sign * 2.3 - wz) / 0.27
        rgb = np.where((t % 1.0 < 0.55)[:, None], (320, 286, 20),
                       (52, 54, 50)).astype(float)
        return everywhere(rgb)
    return shader


def painted(fr: Frame):
    base = np.array(PURPLE, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        k = 0.86 + 0.26 * cloud(s * 0.6, p, 0.12)
        return everywhere(base * k[:, None])
    return shader


def chequer(fr: Frame):
    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        odd = (np.floor(s / 0.028) + np.floor(p / 0.028)) % 2 == 0
        return everywhere(np.where(odd[:, None], (176, 170, 176),
                                   (118, 112, 120)).astype(float))
    return shader


def depot(model, fr: Frame):
    coat, foot = sheeting(fr, SHEET, pitch=0.078, depth=0.3), \
        render_coat(fr, BASE)
    top = [(-H, EAVE), (0.0, VALLEY), (H, EAVE)]
    half, head = GATE
    for which in (EXIT, RIGHT, BACK, LEFT):
        f = side(fr, which)
        gable = which in (EXIT, BACK)
        door = [(-half, head), (half, head)] if which == EXIT else None
        wall(model, f, -H, H, -H, top if gable else EAVE, SHEET,
             top_shader=coat, inside=DARK, door=door)
        # The concrete foot, inside and out.
        at = ((-H - 0.002, -0.53), (0.53, H + 0.002)) if door else \
            ((-H - 0.002, H + 0.002),)
        for a, b in at:
            add_block(model, f, a, b, -H - 0.002, -H + 0.05, 0.0, 0.1, BASE,
                      side_shader=foot)
        for (a, y0), (b, y1) in zip(top, top[1:]) if gable else (
                ((-H, EAVE), (H, EAVE)),):
            panel(model, f, [(a, y0 - 0.008), (b, y1 - 0.008),
                             (b, y1 + 0.01), (a, y0 + 0.01)], -H - 0.012,
                  TRIM, t=0.03)
        if door:
            for sign in (-1, 1):
                a, b = sorted((sign * half, sign * 0.53))
                panel(model, f, [(a, 0.0), (b, 0.0), (b, head + 0.015),
                                 (a, head + 0.015)], -H - 0.02,
                      (214, 160, 10), t=0.06, inside=(190, 140, 10),
                      top_shader=hazard(f, sign))
        if not gable:
            along_p = 1 if which == RIGHT else -1
            on_wall(model, f, "p", -H, (-0.43 * along_p,), 0.13, 0.0, 0.19,
                    (54, 56, 54), 0.012)
            on_wall(model, f, "p", -H, (0.15 * along_p,), 0.09, 0.42, 0.56,
                    (54, 56, 54))
            lights(model, f)

    # The roof: two wings that rise from the valley to the windows.
    add_face(model, [fr.world(s, p, VALLEY + 0.004) for s, p in
                     ((-0.05, -H), (0.05, -H), (0.05, H), (-0.05, H))],
             (150, 144, 150), outward=fr.world(0, 0, 0), shader=chequer(fr))
    for sign in (-1, 1):
        for dz, colour, shader in ((0.0, DARK, None),
                                   (0.02, PURPLE, painted(fr))):
            q = [fr.world(sign * s, p, z + dz) for s, p, z in
                 ((0.05, -IN, VALLEY), (IN + 0.02, -IN, EDGE),
                  (IN + 0.02, IN, EDGE), (0.05, IN, VALLEY))]
            add_face(model, q, colour, outward=fr.world(0, 0, 0),
                     shader=shader)
        for end in (-1, 1):
            f = side(fr, EXIT if end < 0 else BACK)
            tip = -sign * end
            low = EAVE + (VALLEY - EAVE) * (1 - IN / H)
            panel(model, f, [(tip * 0.05, VALLEY - 0.02), (tip * IN, low),
                             (tip * IN, EDGE - 0.01),
                             (tip * 0.05, VALLEY)], -IN, SHEET,
                  ends=(-IN, IN),
                  top_shader=coat, inside=DARK)
        for p in (-0.36, 0.39):
            vent(model, fr, sign * 0.3, p, VALLEY + 0.02 + (EDGE - VALLEY)
                 * 0.25 / (IN - 0.03), r=0.06, h=0.045)
    # The slopes of the hall below, seen between wall and windows.
    for sign in (-1, 1):
        add_face(model, [fr.world(sign * s, p, z) for s, p, z in
                         ((0.0, -H, VALLEY), (H, -H, EAVE), (H, H, EAVE),
                          (0.0, H, VALLEY))], (150, 144, 150),
                 outward=fr.world(0, 0, 0), shader=chequer(fr))


def lights(model, f: Frame):
    """The row of windows under the outer edge of the roof."""
    z0, z1 = EAVE + (VALLEY - EAVE) * (1 - IN / H), EDGE - 0.01
    panel(model, f, [(-IN, z0), (IN, z0), (IN, z1), (-IN, z1)], -IN, FRAME,
          ends=(-IN, IN))
    for k in range(6):
        t = -IN + 2 * IN * (k + 0.5) / 6
        plate(model, f, "p", -IN, [(t - 0.056, z0 + 0.04), (t + 0.056,
                                                          z0 + 0.04),
                                   (t + 0.056, z1 - 0.045),
                                   (t - 0.056, z1 - 0.045)], PANES)
        plate(model, f, "p", -IN, [(t + 0.02, z0 + 0.04), (t + 0.056,
                                                          z0 + 0.04),
                                   (t + 0.056, z1 - 0.045),
                                   (t + 0.02, z1 - 0.045)], (160, 164, 162),
              off=0.008)
