"""Painted surfaces for buildings and yards, richer than the plain grain
of `shaders.py`: masonry, sheeting, glass, foliage, lettering.

A wall's pattern runs along `s + p` of the building's frame: on a wall
along either axis one of them is constant, so one shader serves all four
walls, and a pattern turns its corner without a seam.
"""
from __future__ import annotations

import math

import numpy as np

from .frame import Frame
from .panes import panes
from .shaders import cell_noise, everywhere, pixel_noise
from .snow import SNOW
from .special_colours import grained


def gleam(turn):
    """The light and dark of a steel tank at the angle `turn` round it, in
    which the sky shows as streaks, one to each side of the hex."""
    k = np.cos(6 * turn)
    return 0.95 + 0.3 * k * abs(k)


def cloud(x, y, size, seed=0):
    """Smooth noise in 0..1 with blotches about `size` across."""
    x, y = x / size + seed * 17.3, y / size + seed * 9.1
    fx, fy = x - np.floor(x), y - np.floor(y)
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a = cell_noise(x, y) * (1 - fx) + cell_noise(x + 1, y) * fx
    b = cell_noise(x, y + 1) * (1 - fx) + cell_noise(x + 1, y + 1) * fx
    return a * (1 - fy) + b * fy


def lay(rgb, colour, k):
    """`colour` over `rgb` by the share `k`, 0 to 1."""
    k = np.clip(k, 0, 1)[:, None]
    return rgb * (1 - k) + np.array(colour, float) * k


def thawed(shader, bare):
    """Ground that in winter shows through the snow by the share
    `bare(wx, wy, sx, sy, wz)` of each pixel."""
    def winter(wx, wy, sx, sy, wz):
        rgb, keep = shader(wx, wy, sx, sy, wz)
        k = np.asarray(bare(wx, wy, sx, sy, wz), float)[:, None]
        white = SNOW * (0.97 + 0.06 * cloud(wx, wy, 0.09))[:, None]
        return rgb * k + white * (1 - k), keep
    shader.winter = winter
    return shader


def streaked(fr: Frame, wall, dark, *, length=0.35, h=0.024, share=0.45):
    """`wall`, a shader, under soot of colour `dark` in level streaks
    `length` long and `h` high."""
    dark = np.array(dark, float)

    def shader(wx, wy, sx, sy, wz):
        rgb, keep = wall(wx, wy, sx, sy, wz)
        s, p = fr.local(wx, wy)
        n = cloud((s + p) / length, wz / h, 1.0)
        m = np.clip((n - 1 + share) * 2.4, 0, 0.8)[:, None]
        return rgb * (1 - m) + dark * m, keep
    return shader


def render_coat(fr: Frame, base, *, stain=0.12):
    """Plaster or concrete, darker in streaks and towards the ground."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        k = 1 - stain * cloud(s + p, wz * 0.25, 0.09)
        k *= 0.96 + 0.07 * pixel_noise(sx, sy)
        k = np.where(wz < 0.05, k * 0.88, k)
        return everywhere(base * k[:, None])
    return shader


def sheeting(fr: Frame, base, *, pitch=0.05, depth=0.16, rust=None):
    """Corrugated sheet or boards on a wall, ribs upright; `rust` a
    colour that eats into it from below."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        t = (s + p) / pitch
        k = 1 - depth * (t % 1.0 < 0.36)
        k = k * (0.95 + 0.08 * cell_noise(t, t * 0 + 3))
        rgb = base * k[:, None]
        if rust is not None:
            n = cloud(s + p, wz * 0.5, 0.1) + 0.5 * cloud(s + p, wz, 0.04)
            m = np.clip((n - 0.62) * 1.6, 0, 0.75)[:, None]
            rgb = rgb * (1 - m) + np.array(rust, float) * k[:, None] * m
        return everywhere(rgb)
    return shader


def seams(fr: Frame, base, *, pitch=0.09, across=False):
    """Sheet roof with standing seams running down from a ridge along
    `s` (along the ridge when `across`)."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        t = (p if across else s) / pitch
        k = np.where(t % 1.0 < 0.2, 0.8, np.where(t % 1.0 < 0.4, 1.07, 0.98))
        k = k * (0.92 + 0.14 * cloud(s, p, 0.25))
        return everywhere(base * k[:, None])
    return shader


def curtain(fr: Frame, glass, mullion, *, t=0.1, z=0.11, z0=0.0, bar=0.17,
            sky=0.25):
    """A glazed wall in panes `t` by `z`, each with its own share of
    `sky`, between bars that take `bar` of the pitch."""
    mullion = np.array(mullion, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        a, b = (s + p) / t, (wz - z0) / z
        k = 1 - sky / 2 + sky * cell_noise(a, b + 7) + 0.18 * (b % 1.0)
        rgb = grained(panes(glass, a, b), k)
        rgb[(a % 1.0 < bar) | (b % 1.0 < bar)] = mullion
        return everywhere(rgb)
    return shader


def windows(fr: Frame, wall, glass, frame, *, t=0.2, z=0.22, z0=0.0, w=0.5,
            h=0.55, sill=0.28, top=9.0, vary=0.3):
    """A wall, itself a shader or a colour, with a window in every `t`
    by `z` bay above `z0` and below `top`; `w` and `h` are the window's
    shares of the bay, `sill` where it starts."""
    frame = np.array(frame, float)
    if not callable(wall):
        wall = render_coat(fr, wall)

    def shader(wx, wy, sx, sy, wz):
        rgb, keep = wall(wx, wy, sx, sy, wz)
        s, p = fr.local(wx, wy)
        a, b = (s + p) / t, (wz - z0) / z
        da, fb = np.abs(a % 1.0 - 0.5) * 2, b % 1.0
        ok = (wz > z0) & (wz < top)
        ea, eb = 0.02 / t * 2, 0.014 / z
        rim = ok & (da < w + ea) & (fb > sill - eb) & (fb < sill + h + eb)
        pane = ok & (da < w) & (fb > sill) & (fb < sill + h)
        rgb[rim] = frame
        k = 1 - vary / 2 + vary * cell_noise(a, b + 11) \
            + 0.25 * np.clip((fb - sill) / h, 0, 1)
        rgb[pane] = grained(panes(glass, a[pane], b[pane]), k[pane])
        return rgb, keep
    return shader


def weathered(base, stain, *, size=0.12, share=0.45):
    """Steel or rock of colour `base`, blotched with `stain`."""
    base, stain = np.array(base, float), np.array(stain, float)

    def shader(wx, wy, sx, sy, wz):
        n = 0.65 * cloud(wx + wz * 0.6, wy - wz * 0.8, size) \
            + 0.35 * cloud(wx - wz, wy + wz, size * 0.4, 3)
        m = np.clip((n - 1 + share) * 3, 0, 1)[:, None]
        k = 0.94 + 0.12 * pixel_noise(sx, sy)
        return everywhere((base * (1 - m) + stain * m) * k[:, None])
    return shader


def coal(wx, wy, sx, sy, wz):
    """Black lumps, a few of them glinting."""
    n = pixel_noise(sx, sy)
    b = cloud(wx, wy, 0.1, 2)
    rgb = np.outer(54 + 50 * b, (1.0, 1.0, 1.04))
    rgb[n > 0.975] = 170
    rgb[n < 0.12] *= 0.45
    return everywhere(rgb)


def tufts(x, y, z):
    """Smooth noise in 0..1 in space, with blotches about 1 across, and
    how fast it falls upwards."""
    k = np.floor(z)
    f = z - k
    low = cloud(x + 57 * k, y + 113 * k, 1)
    high = cloud(x + 57 * (k + 1), y + 113 * (k + 1), 1)
    return (low + (high - low) * f * f * (3 - 2 * f),
            (low - high) * 6 * f * (1 - f))


def foliage(base, size=0.045, centre=(0.0, 0.0), tone=1.0, gaps=0.0, layer=0,
            *, snow=False, hang=1.0, relief=1.0):
    """Leaves in tufts `size` across, light on top and dark below, with
    `snow` on them; about the share `gaps` of them is missing.  The tufts
    are laid out from the plan point `centre`, another way in each
    `layer`, `hang` times as tall as wide; the more `relief`, the lighter
    and darker they are."""
    base, (x0, y0) = np.array(base, float), centre
    if snow:        # The leaves look nearly grey beside it.
        base = base.mean() + (base - base.mean()) / 3

    def shader(wx, wy, sx, sy, wz):
        x = (wx - x0) / size + 7.3 * x0
        y = (wy - y0) / size + 5.1 * y0
        z = wz / (size * hang) + 9 * layer
        t, up = tufts(x, y, z)
        g = pixel_noise(sx, sy + 31 * layer)
        light = tone + relief * (0.7 * up + 0.5 * (g - 0.5))
        rgb = base * light[:, None]
        if snow:
            white = up + 0.25 * (g - 0.5) > 0.03
            rgb[white] = SNOW * (0.95 + 0.2 * g[white])[:, None]
        return np.maximum(rgb, 0), 0.75 * t + 0.25 * g >= gaps
    if not snow:
        shader.winter = foliage(base, size, centre, tone, gaps, layer,
                                snow=True, hang=hang, relief=relief)
    return shader


def clipped(base, size=0.045):
    """The leaves of a hedge, which carries the snow like a wall."""
    leaves = foliage(base, size)
    del leaves.winter
    return leaves


def _from_line(s, p, line):
    """How far `(s, p)` lies from `line`, `(s0, p0, s1, p1, ...)`."""
    s0, p0, s1, p1 = line[:4]
    ds, dp = s1 - s0, p1 - p0
    t = np.clip(((s - s0) * ds + (p - p0) * dp)
                / max(ds * ds + dp * dp, 1e-9), 0, 1)
    return np.hypot(s - s0 - t * ds, p - p0 - t * dp)


def trail(points, width, share=0.7, *, gauge=None):
    """What `yard` keeps clear of snow, by `share`, along the plan
    `points`: a path, or with a `gauge` the tracks of two wheels."""
    sides = (0.0,) if gauge is None else (-gauge / 2, gauge / 2)
    out = []
    for (s0, p0), (s1, p1) in zip(points, points[1:]):
        k = math.hypot(s1 - s0, p1 - p0)
        out += [(s0 - q * (p1 - p0) / k, p0 + q * (s1 - s0) / k,
                 s1 - q * (p1 - p0) / k, p1 + q * (s1 - s0) / k, width, share)
                for q in sides]
    return out


def yard(fr: Frame, base, *, zones=(), discs=(), lines=(), blotch=0.16,
         grain=0.12, laid=None, swept=()):
    """Ground of colour `base`, `laid` with `slabs` or `stones` of
    `laid.py`, painted over with `zones` `(s0, s1, p0, p1, colour)`,
    `discs` `(s, p, r, colour)` with a ragged rim and `lines`
    `(s0, p0, s1, p1, width, colour)`.  A colour may be a shader, such as
    another yard.  In winter it shows along each `trail` of `swept`."""
    base = np.array(base, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        n = pixel_noise(sx, sy)
        c = cloud(s, p, 0.4)
        k = 1 - blotch / 2 + blotch * c - grain / 2 + grain * n
        rgb = grained(base, k * laid(s, p) if laid else k)

        def paint(m, colour):
            rgb[m] = colour(wx[m], wy[m], sx[m], sy[m], wz[m])[0] \
                if callable(colour) else grained(colour, k[m])
        for s0, s1, p0, p1, colour in zones:
            paint((s > s0) & (s < s1) & (p > p0) & (p < p1), colour)
        rag = 0.84 + 0.32 * cloud(s, p, 0.16, 2)
        for cs, cp, r, colour in discs:
            paint(np.hypot(s - cs, p - cp) < r * rag, colour)
        for line in lines:
            paint(_from_line(s, p, line) < line[4] / 2, line[5])
        return everywhere(rgb)

    def bare(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        rag = 0.7 + 0.6 * cloud(s, p, 0.05, 3)
        clear = np.max([share * (_from_line(s, p, line) < line[4] / 2 * rag)
                        for way in swept for *line, share in way], axis=0)
        return np.minimum(clear * rag, 1)
    return thawed(shader, bare) if swept else shader


def gravelled(plot, rim, drives, *, stone=(124, 124, 100),
              tarmac=(90, 93, 94)):
    """Pebbles, tufts among them, as far as a ragged `rim` of grass along
    the edges of the plot `(frame, half_s, half_p)`, and `drives` of
    asphalt, `(s0, s1, p0, p1)`."""
    fr, half_s, half_p = plot
    grass = yard(fr, (104, 126, 50), blotch=0.4, grain=0.3)
    asphalt = yard(fr, tarmac, blotch=0.36, grain=0.1)
    stones = np.array(stone, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        rgb, keep = grass(wx, wy, sx, sy, wz)
        n = pixel_noise(sx, sy)
        edge = np.minimum(half_s - np.abs(s), half_p - np.abs(p))
        bare = (edge > rim * (0.45 + 1.1 * cloud(s, p, 0.13))) \
            & (cloud(s, p, 0.17, 2) + 0.2 * n < 0.94)
        rgb[bare] = (stones * (0.5 + n)[:, None])[bare]
        paved = np.zeros(len(wx), bool)
        for s0, s1, p0, p1 in drives:
            paved |= (s > s0) & (s < s1) & (p > p0) & (p < p1)
        rgb[paved] = asphalt(wx, wy, sx, sy, wz)[0][paved]
        return rgb, keep
    return shader


def water(fr: Frame, base):
    base = np.array(base, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        k = 0.82 + 0.3 * cloud(s, p * 2.2, 0.3) + 0.06 * pixel_noise(sx, sy)
        k = np.where(cloud(s * 0.6, p * 3, 0.06, 1) > 0.86, k * 1.25, k)
        return everywhere(base * k[:, None])
    return shader


# A 5x7 face, one row of bits per string character: what a sign of a few
# letters needs at one pixel to a dot.
FONT = {
    "A": "6999F99", "B": "E99E99E", "C": "7888887", "D": "E99999E",
    "E": "F88E88F", "F": "F88E888", "G": "788B997", "H": "999F999",
    "I": "4444444", "J": "1111996", "K": "99ACA99", "L": "888888F",
    "M": "9FF9999", "N": "9DDBB99", "O": "6999996", "P": "E99E888",
    "Q": "6999BA5", "R": "E99EA99", "S": "788611E", "T": "E444444",
    "U": "9999996", "V": "AAAAA44", "W": "9999FF9", "X": "9966699",
    "Y": "AAA4444", "Z": "F12488F", "0": "6999996", "1": "4C4444E",
    "2": "691248F", "3": "E11611E", "4": "99F1111", "5": "F88E11E",
    "6": "688E996", "7": "F112444", "8": "6996996", "9": "6997116",
    "&": "4AA4AA5", "-": "0006000", ".": "0000004", "!": "4444404",
    " ": "0000000",
    "a": "0061797", "e": "0069F87", "f": "34E4444", "i": "4044444",
    "l": "4444444", "m": "00AF999", "n": "00E9999", "o": "0069996",
    "s": "007861E", "t": "44E4443", "u": "0099997", "w": "0099BF6",
}
# The same letters six dots wide with uprights of two, a row in two octal
# digits.
BOLD = {
    "A": "36636377636363", "B": "76636376636376", "C": "36636060606336",
    "D": "76636363636376", "E": "77606076606077", "F": "77606076606060",
    "G": "36636067636337", "H": "63636377636363", "I": "14141414141414",
    "J": "03030303036336", "K": "63636674666363", "L": "60606060606077",
    "M": "63777777636363", "N": "63737377676763", "O": "36636363636336",
    "P": "76636376606060", "Q": "36636363676335", "R": "76636376666363",
    "S": "36636036036336", "T": "77141414141414", "U": "63636363636336",
    "V": "63636363363614", "W": "63636377777763", "X": "63633614366363",
    "Y": "63633614141414", "Z": "77030614306077", "0": "36636363636336",
    "1": "14341414141436", "2": "36630316306077", "3": "36630316036336",
    "4": "07173363770303", "5": "77607603036336", "6": "36636076636336",
    "7": "77030606141414", "8": "36636336636336", "9": "36636337036336",
    "&": "34666634676235", "-": "00000036000000", ".": "00000000001414",
    "!": "14141414140014", " ": "00000000000000",
    "a": "00003603376337", "e": "00003663776036", "f": "16307430303030",
    "i": "14001414141414", "l": "14141414141414", "n": "00007663636363",
    "t": "30307430303016", "w": "00006363777736",
    "\N{WRENCH}": "50703014070507", "\N{HAMMER}": "37771414141414",
}


def lettering(fr: Frame, text, ink, board, *, along, start, z0, dot,
              tall=1.05):
    """`text` in dots `dot` across on a board: the first letter's left
    edge at `start` of the frame axis `along` (`"s"` or `"p"`), reading
    towards larger values when `dot` counts up, its foot at `z0`.  With
    a negative `start` step (`dot < 0`) it reads the other way.
    `board` None paints the letters only.  A row is `tall` times as high
    as a dot is wide.  Large letters are bold, as large in narrower dots;
    in smaller ones the gaps would close where the wall is seen askew."""
    bold = abs(dot) >= 0.023
    font, base, digits, wide = (BOLD, 8, 2, 6) if bold else (FONT, 16, 1, 4)
    rows = [[int(font[c][r * digits:(r + 1) * digits], base) for c in text]
            for r in range(7)]
    bits = np.array([[bool(v << 1 >> (wide - k) & 1) for v in row
                      for k in range(wide + 1)] for row in rows])
    step = dot * (5 / (wide + 1))
    ink = np.array(ink, float)
    back = None if board is None else np.array(board, float)

    def shader(wx, wy, sx, sy, wz):
        t = fr.local(wx, wy)[0 if along == "s" else 1]
        c = np.floor((t - start) / step).astype(int)
        r = 6 - np.floor((wz - z0) / abs(dot) / tall).astype(int)
        ok = (c >= 0) & (c < bits.shape[1]) & (r >= 0) & (r < 7)
        on = np.zeros(len(wx), bool)
        on[ok] = bits[r[ok], c[ok]]
        rgb = np.zeros((len(wx), 3)) if back is None \
            else np.repeat(back[None], len(wx), 0)
        rgb[on] = ink
        return rgb, on if back is None else np.ones(len(wx), bool)
    return shader


def mesh(colour, *, step=2):
    """Wire netting: every `step`-th diagonal of pixels, the rest open."""
    colour = np.array(colour, float)

    def shader(wx, wy, sx, sy, wz):
        keep = ((sx + sy) % (2 * step) == 0) | ((sx - sy) % (2 * step) == 0)
        return np.repeat(colour[None], len(wx), 0), keep
    return shader


def chequered(fr: Frame, one, other, *, pitch=0.03, upright=True):
    """Squares of two colours by turns, on what stands `upright` too; on a
    slope they are counted on the plan alone."""
    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        k = sum(np.floor(q / pitch)
                for q in ((s, p, wz) if upright else (s, p))) % 2 == 0
        return everywhere(np.where(k[:, None], one, other).astype(float))
    return shader


def flowers(leaf, *blooms, share=0.4):
    """A planted bed: leaves with blooms of each colour among them.  The more
    is planted, the more of it stands out of the snow."""
    leaf, blooms = np.array(leaf, float), np.array(blooms, float)

    def shader(wx, wy, sx, sy, wz):
        n = pixel_noise(sx, sy)
        m = pixel_noise(sx, sy, 1)
        rgb = leaf * (0.75 + 0.4 * m)[:, None]
        on = n < share
        k = np.minimum((m * len(blooms)).astype(int), len(blooms) - 1)
        rgb[on] = blooms[k[on]] * (0.86 + 0.2 * n[on] / share)[:, None]
        return everywhere(rgb)

    return thawed(shader,
                  lambda wx, wy, sx, sy, wz: pixel_noise(sx + 7, sy)
                  < 0.15 * share)


def stalks(leaf, *blooms):
    """The blooms that stand over the leaves of a bed; gone in winter."""
    leaf, blooms = np.array(leaf, float), np.array(blooms, float)

    def shader(wx, wy, sx, sy, wz):
        n, m = pixel_noise(sx, sy, 2), pixel_noise(sx, sy, 1)
        k = np.minimum((m * len(blooms)).astype(int), len(blooms) - 1)
        rgb = np.where((n < 0.3)[:, None], blooms[k], 0.9 * leaf)
        return rgb, n < 0.5
    shader.winter = None
    return shader


def glazing(fr: Frame, glass, bar, *, s=0.12, p=0.12, w=0.16):
    """A glass roof: panes `s` by `p` between glazing bars."""
    bar = np.array(bar, float)

    def shader(wx, wy, sx, sy, wz):
        a, b = fr.local(wx, wy)
        k = 0.86 + 0.3 * cell_noise(a / s, b / p)
        rgb = grained(panes(glass, a / s, b / p), k)
        rgb[((a / s) % 1.0 < w) | ((b / p) % 1.0 < w)] = bar
        return everywhere(rgb)
    return shader


def timbered(fr: Frame, plaster, beam, *, t=0.13, z=0.22, z0=0.0, w=0.17):
    """Plaster between posts, rails and a brace in every other bay."""
    plaster, beam = np.array(plaster, float), np.array(beam, float)

    def shader(wx, wy, sx, sy, wz):
        s, p = fr.local(wx, wy)
        a, b = (s + p) / t, (wz - z0) / z
        fa, fb = a % 1.0, b % 1.0
        rgb = plaster * (0.94 + 0.1 * pixel_noise(sx, sy))[:, None]
        brace = (np.floor(a) % 2 == 0) & (np.abs(fa - fb) < w * 0.7)
        rgb[(fa < w) | (fb < w * 0.8) | brace] = beam
        return everywhere(rgb)
    return shader


def stripes(fr: Frame, a, b, *, pitch=0.12, along="s"):
    """Two colours in bands: mown grass, an awning."""
    a, b = np.array(a, float), np.array(b, float)

    def shader(wx, wy, sx, sy, wz):
        t = fr.local(wx, wy)[0 if along == "s" else 1] / pitch
        rgb = np.where((np.floor(t) % 2 == 0)[:, None], a, b)
        return everywhere(rgb * (0.92 + 0.14 * pixel_noise(sx, sy))[:, None])
    return shader


def tin(fr: Frame, base, rust, *, pitch=0.1, share=0.2, across=False,
        narrow=2.2):
    """`seams` with `rust` coming through in runs along them, `narrow`
    times as long as they are wide."""
    sheet = seams(fr, base, pitch=pitch, across=across)
    rust = np.array(rust, float)

    def shader(wx, wy, sx, sy, wz):
        rgb, keep = sheet(wx, wy, sx, sy, wz)
        s, p = fr.local(wx, wy)[::-1 if across else 1]
        m = np.clip(4 * (cloud(s * narrow, p, 0.2, 5) - 1 + share), 0, 0.7)
        return rgb * (1 - m[:, None]) + rust * m[:, None], keep
    return shader
