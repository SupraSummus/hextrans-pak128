"""Shaders the scenes share (see `render.Model.add_quad`).

Apart from the kits, so that an edit to a kit does not render every
model again (`render_cache.py`): import nothing here that changes often.
"""
from __future__ import annotations

import math

import numpy as np

from .frame import Frame
from .hex_synth import hash_noise01


def speckle_shader(base):
    """Brick or plaster grain: per-pixel noise, a few darker and
    lighter flecks."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy):
        n = hash_noise01(sx.astype(np.uint32) // 2, sy.astype(np.uint32))
        k = np.where(n < 0.12, 0.84, np.where(n > 0.93, 1.1,
                                              0.96 + 0.06 * n))
        return base * k[:, None], np.ones(len(wx), bool)

    return shader


def course_shader(fr: Frame, base, pitch=0.045):
    """Slate or tile courses parallel to a ridge along the frame's `s`."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy):
        d = np.abs(fr.local(wx, wy)[1]) / pitch
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
        k = 0.95 + 0.08 * n
        k = np.where(d % 1.0 < 0.22, 0.84, k)
        return base * k[:, None], np.ones(len(wx), bool)

    return shader


def ground_shader(base, *, grain=0.16, patches=()):
    """Plain ground with per-pixel grain; `patches` are `(frame, s, p,
    radius, colour)` discs painted over it with a ragged rim."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy):
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
        rgb = base * (1 - grain / 2 + grain * n)[:, None]
        for fr, s, p, r, colour in patches:
            ls, lp = fr.local(wx, wy)
            inside = np.hypot(ls - s, lp - p) < r * (0.85 + 0.3 * n)
            rgb[inside] = np.array(colour, float) * (0.9 + 0.2 * n[inside])[:, None]
        return rgb, np.ones(len(wx), bool)

    return shader


def plaster(wall):
    """A wall.  Its colour may go over 255, since no wall gets all of the
    light: a white one could not look white otherwise."""
    wall = np.array(wall, float)

    def shader(wx, wy, sx, sy):
        n = hash_noise01(sx.astype(np.uint32) // 2, sy.astype(np.uint32))
        return (wall * np.where(n < 0.12, 0.88, 0.96 + 0.06 * n)[:, None],
                np.ones(len(wx), bool))

    return shader


def grid_shader(fr: Frame, a, b, wall, grids: list[dict], panels):
    """Wall colour, along the wall from `a` to `b` (frame `(s, p)`), with
    `grids` of windows, and over them `panels`, `(from, to, low, high,
    colour)`.  There is a window where one of the `cols`, `(from, to)`,
    of a grid crosses one of its `rows`, of `glass`, in a `frame` and with
    `shutters` over a fifth of its width on either side if they have a
    colour.  Instead of these, `panes`, `(from, to, colour)`, give each
    stripe of the windows its own.  In a grid of `bars` all of the `cols`
    and `rows` have that colour, and the wall between them is the glass."""
    plain = plaster(wall)
    ax, ay = fr.world(*a, 0)[:2]
    bx, by = fr.world(*b, 0)[:2]
    length = math.dist((ax, ay), (bx, by))
    ux, uy = (bx - ax) / length, (by - ay) / length

    def within(v, spans):
        """How far inside one of the spans."""
        return np.max([np.minimum(v - c, d - v) for c, d in spans]
                      or [np.full(len(v), -1.0)], 0)

    def shader(wx, wy, sx, sy, wz):
        t = (wx - ax) * ux + (wy - ay) * uy
        n = hash_noise01(sx.astype(np.uint32) // 2, sy.astype(np.uint32))
        rgb, keep = plain(wx, wy, sx, sy)
        for g in grids:
            up = within(wz, g["rows"])
            if "bars" in g:
                rgb[(up > 0) | (within(t, g["cols"]) > 0)] = g["bars"]
                continue
            for c, d, colour in g.get("panes", ()):
                pane = (up > 0) & (t > c) & (t < d)
                rgb[pane] = np.multiply(colour, 0.95 + 0.12 * n[pane, None])
            if "panes" in g:
                continue
            for c, d in g["cols"]:
                inside = np.minimum(up, np.minimum(t - c, d - t))
                pane = inside > 0
                rgb[pane] = np.multiply(g["glass"],
                                        0.9 + 0.25 * n[pane, None])
                if "shutters" in g:
                    at = np.abs((t - c) / (d - c) - 0.5)
                    rgb[pane & (at > 0.3)] = g["shutters"]
                if "frame" in g:
                    rgb[pane & (inside < 0.018)] = g["frame"]
        for c, d, low, high, colour in panels:
            on = (t > c) & (t < d) & (wz > low) & (wz < high)
            rgb[on] = np.multiply(colour, 0.95 + 0.1 * n[on, None])
        return rgb, keep

    shader.wants_z = True
    return shader
