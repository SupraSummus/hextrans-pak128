"""The post dock: a long tin hall across the land side, an office on
stilts with a balcony before it."""
from __future__ import annotations

from tools.threed.plot import Look, guard, limb, on_wall
from tools.threed.props import along, lifted, shade, vaulted
from tools.threed.solids import Frame, add_block
from tools.threed.textures import seams, sheeting

from .quay import IRON, Shore, quay

WALL, OFFICE = (172, 170, 154), (108, 112, 122)
ROOF, PANE = (124, 134, 130), (214, 214, 206)
BAY = (196, 122, 24)


def dock(model, fr: Frame, shore: Shore, look: Look):
    quay(model, fr, shore, look, (164, 154, 144), setts=0.09, blotch=0.1)

    def on_quay(m):
        hall(m, fr, look)
        office(m, fr, look)
    lifted(model, shore.step, on_quay)


def tin_roof(model, f: Frame, a, b, c, d, eave, rise, look: Look):
    vaulted(model, f, a, b, c, d, eave, rise, None, look.roof(ROOF), z0=eave,
            n=8, wall_colour=shade(ROOF, 0.55),
            tiles=lambda g, col: seams(g, col, pitch=0.05))


def hall(model, fr: Frame, look: Look):
    s0, s1, p0, p1, eave = -0.58, 0.575, -0.02, 0.575, 0.36
    coat = sheeting(fr, WALL, pitch=0.08, depth=0.1)
    vaulted(model, fr, s0, s1, p0, p1, eave, 0.055, coat, ROOF,
            wall_colour=WALL, n=8)
    tin_roof(model, fr, s0 - 0.02, s1 + 0.02, p0 - 0.03, p1 + 0.03, eave,
             0.066, look)
    for p, z in ((0.1, 0.415), (0.28, 0.427), (0.46, 0.415)):   # vents
        for k in range(5):
            s = 0.08 + 0.11 * k
            for q in (s, s - 0.6) if p > 0.2 else (s,):
                add_block(model, fr, q - 0.014, q + 0.014, p - 0.014,
                          p + 0.014, z - 0.03, z + 0.006, (72, 78, 80))
    for side, wall in (("s", s1), ("back s", s0)):
        on_wall(model, fr, side, wall, (0.47,), 0.14, 0.03, 0.27,
                shade(BAY, 0.6))
        on_wall(model, fr, side, wall, (0.47,), 0.12, 0.03, 0.26, BAY, 0.01)
        for p in (0.08, 0.3):
            on_wall(model, fr, side, wall, (p,), 0.055, 0.17, 0.27,
                    (170, 108, 90))
            on_wall(model, fr, side, wall, (p,), 0.043, 0.175, 0.265, PANE,
                    0.01)
    on_wall(model, fr, "p", p0, (0.5,), 0.065, 0.0, 0.17, BAY)
    on_wall(model, fr, "p", p0, (0.42,), 0.04, 0.08, 0.17, PANE)
    on_wall(model, fr, "p", p0, (-0.05,), 0.6, 0.0, 0.24, (64, 58, 66))
    on_wall(model, fr, "p", p0, (-0.22,), 0.22, 0.0, 0.2, shade(BAY, 0.75),
            0.01)


def office(model, fr: Frame, look: Look):
    """The office, its floor `z` up, under a roof that runs into the
    hall's."""
    s0, s1, p0, p1, z, eave = -0.32, 0.22, -0.33, 0.24, 0.22, 0.445
    add_block(model, fr, s0, s1, p0, p1, z, eave, OFFICE,
              side_shader=sheeting(fr, OFFICE, pitch=0.05, depth=0.06))
    f = along(fr, (s0 + s1) / 2, 0.0, 90)
    half = (s1 - s0) / 2
    vaulted(model, f, p0, p1, -half, half, eave, 0.05, None, OFFICE,
            z0=eave, n=8, wall_colour=OFFICE)
    tin_roof(model, f, p0 - 0.02, p1, -half - 0.035, half + 0.035, eave, 0.062,
             look)
    on_wall(model, fr, "p", p0, (-0.24, -0.09), 0.09, z + 0.1, z + 0.18, PANE)
    on_wall(model, fr, "p", p0, (-0.24, -0.09), 0.012, z + 0.1, z + 0.18,
            OFFICE, 0.01)
    on_wall(model, fr, "p", p0, (0.07, 0.115), 0.03, z + 0.03, z + 0.17, PANE)
    on_wall(model, fr, "p", p0, (0.17,), 0.055, z, z + 0.17, (44, 34, 30))
    for side, wall in (("s", s1), ("back s", s0)):
        on_wall(model, fr, side, wall, (-0.18,), 0.09, z + 0.09, z + 0.18,
                PANE)
        on_wall(model, fr, side, wall, (-0.18,), 0.012, z + 0.09, z + 0.18,
                OFFICE, 0.01)
    add_block(model, fr, -0.1, -0.02, -0.065, 0.025, eave, 0.57,
              look.roof((112, 116, 94)), side_color=(84, 88, 68))
    for k in range(3):
        c = 0.5 + 0.025 * k
        add_block(model, fr, -0.103, -0.017, -0.068, 0.028, c, c + 0.008, IRON)
    # The balcony on two posts, a stair down along its edge.
    q0 = -0.52
    add_block(model, fr, s0, s1, q0, p0, z - 0.025, z,
              look.roof((176, 160, 148)), side_color=(120, 92, 84))
    guard(model, fr, [(s0 + 0.01, p0), (s0 + 0.01, q0), (s1 - 0.01, q0),
                      (s1 - 0.01, p0)], z, 0.075, (136, 116, 116), step=0.1,
          closed=False)
    for s in (s0 + 0.02, s1 - 0.02):
        limb(model, fr, [(s, q0 + 0.02, 0.0), (s, q0 + 0.02, z - 0.02)], 0.03,
             IRON)
    for p in (q0 - 0.075, q0 - 0.01):
        limb(model, fr, [(0.2, p, z), (-0.22, p, 0.0)], 0.018, (126, 82, 76))
        limb(model, fr, [(0.2, p, z + 0.07), (-0.22, p, 0.07)], 0.011,
             (136, 116, 116))
    for k in range(9):
        t = (k + 0.5) / 9
        add_block(model, fr, 0.2 - 0.42 * t - 0.022, 0.2 - 0.42 * t + 0.022,
                  q0 - 0.075, q0 - 0.01, z * (1 - t) - 0.006, z * (1 - t),
                  look.roof((168, 152, 144)))
