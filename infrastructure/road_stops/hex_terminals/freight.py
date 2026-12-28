"""The loading bay: a stained concrete yard inside a fence of the owner's
pales, a gatehouse and two raised barriers at the exit.

A lorry drives up to the edge of the tile, so on a hex the yard and its
fence go round the tile."""
from __future__ import annotations

import math

import numpy as np

from tools.threed.plot import edges, on_wall, shrunk
from tools.threed.props import along
from tools.threed.shaders import everywhere, pixel_noise
from tools.threed.solids import Frame, add_block, add_post, add_prism
from tools.threed.special_colours import LAMP_WHITE, PLAYER
from tools.threed.textures import cloud

OWNER, BROWN = PLAYER[0], (107, 74, 82)
SLATE, IRON = (112, 112, 112), (70, 70, 72)
H, T = 0.17, 0.012      # the fence
GATE = -0.345           # the left end of the opening in it
HUT = 0.18              # the gatehouse fills the right end


def concrete(fr: Frame):
    """Poured in bands towards the exit and dirty along them."""
    base = np.array((152, 150, 150), float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        k = 0.86 + 0.16 * cloud(s, p, 0.2) + 0.1 * pixel_noise(sx, sy)
        k -= 0.3 * np.clip(cloud(s * 3.2, p * 0.7, 0.3, 4) - 0.62, 0, 0.4) / 0.4
        rgb = base * k[:, None]
        rust = np.clip(cloud(s, p, 0.12, 7) - 0.7, 0, 0.3)[:, None]
        return everywhere(rgb + rust * np.array((40, 6, -20), float))
    return shader


def pales(fr: Frame):
    """Boards of the owner's colour and brown ones in turn."""
    blue, brown = np.array(OWNER[6], float), np.array(BROWN, float)

    def shader(wx, wy, sx, sy, wz):
        t = fr.local(wx, wy)[0] / 0.0388
        own = (t % 1.0 < 0.5) | (wz > H - 0.012)
        return everywhere(np.where((own & (wz > 0.012))[:, None], blue, brown))
    return shader


def loading_bay(floor, house, roof, fr: Frame, ring):
    grey = (152, 150, 150)
    add_prism(floor, fr, ring, 0.0, 0.004, grey, top_shader=concrete(fr))
    line = shrunk(ring, 0.01)
    (left, front), (right, _) = line[:2]
    for a, b in [((left, front), (GATE, front)), *list(edges(line))[1:]]:
        # A stretch of fence, its outer face on the line.
        f = along(fr, *a, math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])))
        add_block(house, f, 0.0, math.dist(a, b), 0.0, T, 0.0, H, OWNER[6],
                  side_shader=pales(f))
    gatehouse(house, fr, right - HUT, right, front)
    for s in (GATE, right - HUT - 0.02):
        barrier(house, fr, s, front + 0.02)


def gatehouse(model, fr: Frame, s0, s1, p0):
    p1, top = p0 + 0.15, 0.205
    add_block(model, fr, s0, s1, p0, p1, 0.0, top, OWNER[6])
    add_block(model, fr, s0 - 0.008, s1 + 0.004, p0 - 0.004, p1 + 0.008, top,
              top + 0.014, SLATE, side_color=OWNER[6])
    mid = (s0 + s1) / 2, (p0 + p1) / 2
    on_wall(model, fr, "p", p0, (mid[0],), 0.13, 0.09, 0.185, LAMP_WHITE)
    on_wall(model, fr, "back s", s0, (mid[1],), 0.1, 0.09, 0.185, LAMP_WHITE)
    on_wall(model, fr, "back s", s0, (mid[1],), 0.07, 0.075, 0.09, IRON, 0.012)
    on_wall(model, fr, "back p", p1, (mid[0] - 0.01,), 0.075, 0.0, 0.17, BROWN)
    on_wall(model, fr, "back p", p1, (mid[0] - 0.01,), 0.03, 0.105, 0.135,
            LAMP_WHITE, 0.012)


def barrier(model, fr: Frame, s, p):
    """A red and white pole, raised, between two short posts."""
    for ds in (-0.014, 0.014):
        add_block(model, fr, s + ds - 0.007, s + ds + 0.007, p - 0.01,
                  p + 0.01, 0.0, 0.08, BROWN)
    for k in range(8):
        add_post(model, fr, s, p, 0.007, 0.05 + 0.044 * k,
                 0.05 + 0.044 * (k + 1),
                 (244, 244, 244) if k % 2 else (206, 16, 16))
