"""Ground drawn only where a sight brings it along: the engine's shows
between the trails, the paths and the beds."""
from __future__ import annotations

from functools import partial

import numpy as np

from tools.threed.props import plot_ground
from tools.threed.textures import cloud, roofing

# The roofs of these originals are nearly smooth.
fine_tiles = partial(roofing, course=0.03, tab=0.05, vary=0.08)


def band(points, w, *, closed=False):
    """Within `w / 2` of the line through plan `points`."""
    ends = list(zip(points, points[1:] + points[:1] if closed else points[1:]))

    def inside(s, p):
        on = np.zeros(len(s), bool)
        for (a, b), (c, d) in ends:
            n = (c - a) ** 2 + (d - b) ** 2
            t = np.clip(((s - a) * (c - a) + (p - b) * (d - b)) / n, 0, 1)
            on |= ((s - a - t * (c - a)) ** 2 + (p - b - t * (d - b)) ** 2
                   < (w / 2) ** 2)
        return on
    return inside


def area(points, *, ragged=0.0):
    """Inside the polygon of plan `points`, its rim `ragged` by so much."""
    ends = list(zip(points, points[1:] + points[:1]))

    def inside(s, p):
        if ragged:
            s, p = (s + ragged * (2 * cloud(s, p, 0.07, 3) - 1),
                    p + ragged * (2 * cloud(s, p, 0.07, 4) - 1))
        on = np.zeros(len(s), bool)
        for (a, b), (c, d) in ends:
            if b != d:
                on ^= ((b > p) != (d > p)) \
                    & (s < a + (c - a) * (p - b) / (d - b))
        return on
    return inside


def drawn(model, plot, dims, *layers, swept=False):
    """The ground of a `plot` (`props.plot_of`) in `layers` of
    `(where, coat)`, the later over the earlier: `where` is a `band` or an
    `area` and `coat` the shader that paints it.  A `swept` ground is not
    whitened in winter: its layers show the snow themselves."""
    fr = plot[0]

    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        rgb, keep = np.zeros((len(s), 3)), np.zeros(len(s), bool)
        for where, coat in layers:
            on = where(s, p)
            rgb[on] = coat(wx, wy, sx, sy)[0][on]
            keep |= on
        return rgb, keep
    if swept:
        shader.winter = shader
    plot_ground(model, plot, dims, shader)
