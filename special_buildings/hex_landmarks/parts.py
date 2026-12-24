"""Trees of a light and a dark side, and where a pixel of the original lies
on the plot."""
from __future__ import annotations

import numpy as np

from tools.threed.hex_synth import hash_noise01
from tools.threed.plot import Look, lathe, limb
from tools.threed.render import HEX_SUN_DIR, unit
from tools.threed.solids import Frame

# Leaves in the sun and in the shade.
CYPRESS = ((124, 220, 10), (4, 84, 2))
HOLLY = ((36, 150, 26), (4, 76, 14))


def plan(x, y, z=0.0):
    """The point `(s, p)` of the plot that lies `x` px right of the middle
    of the tile in pak128's drawing and `y` px above it, `z` above the
    ground."""
    a, b = x / 51.6, (63.5 * z - y) / 25.4
    return (a + b) / 2, (a - b) / 2


def sided(centre, light, dark, *, grain=0.4, tall=1):
    """Clipped twigs round the plan point `centre`, `light` towards the sun
    and `dark` away from it, each pixel, or stroke `tall` pixels long, up
    to the share `grain` off."""
    light, dark = np.array(light, float), np.array(dark, float)
    x0, y0 = centre
    sun = unit(-np.array(HEX_SUN_DIR[:2], float))

    def shader(wx, wy, sx, sy):
        dx, dy = wx - x0, wy - y0
        t = (dx * sun[0] + dy * sun[1]) / np.maximum(np.hypot(dx, dy), 1e-6)
        n = hash_noise01(sx.astype(np.uint32), (sy // tall).astype(np.uint32))
        t = np.clip(0.32 + 0.45 * t + grain * (n - 0.5), 0, 1)[:, None]
        rgb = (dark + (light - dark) * t) * (1 + grain * (n - 0.5))[:, None]
        return rgb, np.ones(len(wx), bool)
    shader.winter = shader      # pak128 has no snow on them
    return shader


def twigs(centre):
    """What the winter leaves of a crown of leaves that fall."""
    bark = sided(centre, (96, 72, 54), (28, 24, 22), tall=3)

    def shader(wx, wy, sx, sy):
        n = hash_noise01((sx + 5).astype(np.uint32),
                         (sy // 2 + 9).astype(np.uint32))
        return bark(wx, wy, sx, sy)[0], n > 0.35
    return shader


def clipped(model, fr: Frame, s, p, r, h, look: Look, colours, outline, *,
            z=0.0, n=14, sheds=False, **kw):
    """A tree cut to `outline`, `(height, radius)` in shares of `h` and
    `r`, of two `colours`, bare in winter if it `sheds`; `kw` goes to
    `sided`."""
    centre = fr.world(s, p, 0)[:2]
    leaves = sided(centre, *colours, **kw)
    if sheds:
        leaves.winter = twigs(centre)
    lathe(model, fr, s, p,
          [(z + a * h, r * b, colours[0]) for a, b in outline],
          n=n, side_shader=leaves)


def flame(model, fr: Frame, s, p, r, h, look: Look, colours=CYPRESS, z=0.0):
    """A cypress like a flame, on a short trunk."""
    limb(model, fr, [(s, p, z), (s, p, z + 0.14 * h)], 0.034, (104, 62, 32))
    clipped(model, fr, s, p, r, 0.9 * h, look, colours, (
        (0.0, 0.3), (0.05, 0.72), (0.18, 0.98), (0.34, 1.0), (0.54, 0.8),
        (0.74, 0.5), (0.9, 0.22), (1.0, 0.03)), z=z + 0.1 * h, grain=0.4,
        tall=3, sheds=True)
