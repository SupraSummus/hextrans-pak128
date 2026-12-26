"""The `bodies` of a city building (`city.py`), walls, windows and roof.

All lengths are in pixels of pak128's drawing: `a` runs to the right of one
looking at the front, `b` to the front and `h` up, 64 to the tile.  The
pixel `(x, y)` of its cell shows

    x = 64 + a - b,    y = 96 + (a + b) / 2 - h

so a width measured in pixels across is the length of a wall.  Colours are
those of the spec's `paint`, by name.

    outline   the plan, `(a0, a1, b0, b1)` as of a box, its walls 0 to 3 the
              front, the right, the back and the left; or convex, `(a, b)`
              of each corner, against the clock from the left of wall 0
    round     or `(a, b, r)`, a drum: a turret under a cone
    on        true for a body on top of the one before, from where its heights
              count
    foot, top     the heights of the walls, or instead of `top`
    storeys   `(floor of the first, height, number)`: a `z` of a string
              such as "+6" is over each of the floors
    wall      the colour, by default `wall`; `bands` `(z, height, colour)`
              over it, `posts` `(width, colour)` at the ends of each wall
    timber    the frame of a half-timbered wall, from `low` up: posts and
              rails `pitch` apart, `w` thick, a brace in each `brace`th field
    brick     `(colour, share, stain)`: that many bricks are burnt darker,
              and the wall is stained, by 0.27 unless it says how much
    shade     of the walls to the right and left, which pak128 often drew
              darker than its light explains
    open      the walls that are not there, since another body goes on
    courses   `(z, height, out, colour)`: ledges all round
    rail      `(height, colour)`: a balustrade round the top, but where it
              is open
    parapet   `(height, colour)`: a wall there, with a coping of that colour
    balconies `at` the wall of each number as the windows are, their floor at
              `z` or each of a list, `size` the width and the height of the
              rail, `out` how deep, `floor` and `rail` their colours
    windows   `at` the wall of each number, from its left end, at the
              height `z` or each of a list, `size`; `rim` and `hood` are
              painted round and over the glass, `shutters` `(width, colour)`
              beside it, `glass` its colour if that is not the paint `glass`,
              and null where one looks through, under an arcade; `lit` is
              the share of them lit by night, if not all; a later one is
              painted over an earlier
    depth     of a window, how far its glass lies behind the wall, 0 by
              default: 1 for a sash in its reveal, 5 for a loggia.  `jamb`
              and `sill` are the colours beside and under it if not the
              wall's.  The glass is a wall in its turn, with `windows` of
              its own, `at` and `z` from its left end and its foot
    roof      `line`, `(in, up)` from the eaves, on all walls but the
              `gables`, flat over its end; `clips`, `(gable, h)`, hip one
              from `h` over the eaves on; `eaves` how far it stands out,
              `trim` and `verge` the colours of its hips and gables,
              `sheets` for corrugated iron instead of slates, `rafters`
              `(pitch, width, colour)` for the bare timbers over something
              of that colour, or over nothing if it is null,
              and `dormers`, that stand `on` a wall, `at` places along it, `in`
              from the eaves, `w` wide and `h` high, their own gable `pitch`
              steep, or a row of `panes` under one slope
    boxes     beside or instead: `(da, db, h0, h1, colour, places)`, how
              long and deep, from where up to where, and `(a0, b0)` of each,
              on every floor where the heights are such strings
    sheltered     true for a body that no snow reaches, under a roof
"""
from __future__ import annotations

import math

import numpy as np

from .building_kit import add_beam
from .hex_synth import hash_noise01
from .plot import PLOT
from .render import ELEV, PIXELS_PER_UNIT
from .snow import sweep
from .special_colours import grained
from .solids import Frame, add_block, add_face
from .textures import cloud, felt, roofing

PX = 2 * PLOT / 64
UP = float(2 * PLOT / (PIXELS_PER_UNIT * np.cos(ELEV)))
RIM = 1.0
# The centre of a pixel often falls on the edge of a window: on one side it
# is in and on the other out, whatever the last bit says.
TIE = 0.01


def add_bodies(model, fr: Frame, spec: dict) -> None:
    turn = spec.get("turn", 0)
    a, b = spec.get("at", (0, 0))
    u = [fr.u, fr.v, (-fr.u[0], -fr.u[1]), (-fr.v[0], -fr.v[1])][turn]
    fr = Frame(u, fr.world(b * PX, a * PX, 0)[:2])
    top = 0.0
    for k, body in enumerate(spec["bodies"]):
        # Of two walls in one plane the first is seen.
        n = len(model.quads)
        base = top if body.get("on") else 0.0
        one = Body(model, fr, spec["paint"], body, spec.get("storeys"),
                   0.002 * k, base)
        one.draw()
        top = base + one.top
        if body.get("sheltered"):
            sweep(model, n)


class Wall:
    """The one from `c` to `d`, seen from outside: `d` is on the right."""

    def __init__(self, c, d):
        self.c, self.d = c, d
        self.length = math.dist(c, d)
        self.along = [(q - p) / self.length for p, q in zip(c, d)]
        # Inward, the outline running with the clock as `(a, b)`.
        self.inn = self.along[1], -self.along[0]

    def point(self, u, inn=0.0):
        return tuple(p + u * v + inn * n
                     for p, v, n in zip(self.c, self.along, self.inn))

    def depth(self, q):
        return sum((x - p) * n for x, p, n in zip(q, self.c, self.inn))

    def moved(self, out):
        return Wall(*(self.point(u, -out) for u in (0, self.length)))


def corners(outline) -> list[tuple[float, float]]:
    if isinstance(outline[0], list):
        return [tuple(q) for q in outline]
    a0, a1, b0, b1 = outline
    return [(a0, b1), (a1, b1), (a1, b0), (a0, b0)]


def walls_of(outline) -> list[Wall]:
    return [Wall(c, d) for c, d in zip(outline, outline[1:] + outline[:1])]


def drum(a, b, r, n=12) -> list[tuple[float, float]]:
    """A round plan, its walls outside a circle."""
    r /= math.cos(math.pi / n)
    return [(a + r * math.sin(t), b + r * math.cos(t)) for t in (
        2 * math.pi * (k + 0.5) / n for k in range(n))]


def grown(outline, out: float):
    """The convex `outline` with every side `out` further out."""
    some = walls_of(outline)
    ring = []
    for w, v in zip(some[-1:] + some[:-1], some):
        # Where the two sides that meet here do now.
        (a, b), (c, d) = w.inn, v.inn
        det = a * d - b * c
        if abs(det) < 1e-9:
            # They run straight on.
            ring.append(v.point(0, -out))
            continue
        ring.append((v.c[0] - out * (d - b) / det,
                     v.c[1] - out * (a - c) / det))
    return ring


def slates(fr: Frame, colour):
    """Small ones, whose courses hardly show from afar."""
    colour = np.array(colour, float)

    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
        k = 0.88 + 0.1 * n + 0.1 * cloud(s, p, 0.3)
        k[np.abs(p) / 0.04 % 1 > 0.7] *= 0.93
        return grained(colour, k), np.ones(len(s), bool)
    return shader


def sheets(fr: Frame, colour):
    """Corrugated iron, some lengths of it rustier or newer."""
    colour = np.array(colour, float)

    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        length = np.floor(s / (6 * PX) + 99).astype(np.uint32)
        k = 0.82 + 0.3 * hash_noise01(length, length // 5)
        k[s / (2 * PX) % 1 > 0.5] *= 0.9
        rust = 0.1 * hash_noise01(length + 7, length // 3) - 0.05
        return colour * (k[:, None] + rust[:, None] * (1, 0, -1)), \
            np.ones(len(s), bool)
    return shader


def rafters(fr: Frame, colour, pitch, width, under):
    """Timbers down the slope with a batten across them here and there."""
    colour = np.array(colour, float)

    def shader(wx, wy, sx, sy):
        s, p = fr.local(wx, wy)
        on = (s / PX % pitch < width) | (np.abs(p) / PX % 6 < 0.8)
        n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
        rgb = np.where(on[:, None], colour, colour if under is None else under)
        return rgb * (0.88 + 0.24 * n)[:, None], on | (under is not None)
    return shader


def cut(poly, depth):
    """The part of the convex `poly` where the linear `depth` is positive."""
    kept = []
    for q, r in zip(poly, poly[1:] + poly[:1]):
        m, n = round(depth(q), 9), round(depth(r), 9)
        if m >= 0:
            kept.append(q)
        if m * n < 0:
            kept.append(tuple(x + (y - x) * m / (m - n) for x, y in zip(q, r)))
    return kept


def framed(u, h, length, pitch, w=1.2, low=0.0, brace=0, colour=None):
    """Where the timbers of a wall `length` long are."""
    across, up = pitch
    n = max(1, round((length - w) / across))
    x, y = (u - w / 2) / (length - w) * n, (h - low) / up
    col, row = np.floor(x), np.floor(y)
    fx, fy = x - col, y - row
    wx, wy = w * n / (length - w), w / up
    on = (np.minimum(fx, 1 - fx) < wx / 2) | (fy < wy)
    if brace:
        # The two ends of a wall lean against each other.
        lean = np.where(x < n / 2, fx, 1 - fx)
        on |= ((col + 2 * row) % brace == 0) & (
            np.abs(lean - fy) < 0.6 * (wx + wy))
    return on & (h > low)


def dormer(model, rf: Frame, d: dict, side: int, at, line, z, wall, glass,
           colour) -> None:
    """One of `d`, `at` along the axis of `rf`, on its `side`; it runs back
    into the slope `line`, `(out, up)` from the eaves at `z`."""
    k = UP / PX
    half, up, n = PX * d["w"] / 2, UP * d["h"], d.get("panes", 0)
    front = line[0][0] - PX * d["in"]
    qs, hs = zip(*line[::-1])
    foot = z + float(np.interp(front, qs, hs))
    ridge = min(foot + up + (5 * PX if n else d.get("pitch", 0.8) * k * half),
                z + line[-1][1])
    eave = min(foot + up, ridge - 0.01)
    # Where the slope is as high as the ridge.
    back = float(np.interp(ridge - z, hs[::-1], qs[::-1]))

    def pt(a, q, h):
        return rf.world(at + a, side * q, h)
    inside, low = pt(0, (front + back) / 2, foot), foot - 0.01

    def face(ring, paint, shader=None):
        add_face(model, [pt(*q) for q in ring], paint, outward=inside,
                 shader=shader)
    wide, out = half + 0.012, front + 0.015
    if n:
        face([(-wide, out, eave), (wide, out, eave), (wide, back, ridge),
              (-wide, back, ridge)], colour, roofing(rf, colour))
    for s in (-1, 1):
        face([(0, front, low), (s * half, front, low), (s * half, front, eave),
              (0, front, eave if n else ridge)], wall)
        face([(s * half, front, low), (s * half, back, low),
              (s * half, back, ridge if n else eave),
              (s * half, front, eave)], wall)
        if not n:
            face([(s * wide, out, eave - 0.01), (s * wide, back, eave - 0.01),
                  (0, back, ridge), (0, out, ridge)], colour,
                 roofing(Frame(rf.v, rf.world(at, 0, 0)[:2]), colour))
    part = half / max(n, 1)
    pane = (0.3 if n else 0.55) * part
    for i in range(max(n, 1)):
        a = (2 * i + 1) * part - half
        face([(a + u, front + 0.004, h) for u, h in (
            (-pane, foot + 0.2 * up), (pane, foot + 0.2 * up),
            (pane, eave - 0.05 * up), (-pane, eave - 0.05 * up))], glass)


class Body:
    def __init__(self, model, fr: Frame, paint: dict, body: dict,
                 storeys: int | None, inset: float, base: float):
        self.model, self.fr, self.paint = model, fr, paint
        self.base = base
        self.body, self.inset = {"wall": "wall"} | body, inset
        self.floors = [0.0]
        self.top = body.get("top", 0.0)
        if "storeys" in body:
            first, high, n = body["storeys"]
            n = storeys or n
            self.floors = [first + k * high for k in range(n)]
            self.top = first + n * high

    def at(self, q, h):
        return self.fr.world(q[1] * PX, q[0] * PX, self.up(h))

    def up(self, h):
        """The height `h` of the body in the model."""
        return (self.base + h) * UP

    def heights(self, z, foot=0) -> list[float]:
        """Of a `z` as the spec gives it: a number is from the `foot`,
        a string from each floor, or with a "^" from the top up."""
        if isinstance(z, list):
            return [h for one in z for h in self.heights(one, foot)]
        if isinstance(z, str) and z[0] == "^":
            return [self.top + float(z[1:])]
        if isinstance(z, str):
            return [f + float(z) for f in self.floors]
        return [foot + z]

    def face(self, ring, colour, inside, shader=None):
        """Any convex face, `inside` a point behind it."""
        ring = [self.at(q, h) for q, h in ring]
        for i in range(1, len(ring) - 1, 2):
            add_face(self.model, [ring[0], *ring[i:i + 3]], colour,
                     outward=self.at(*inside), shader=shader)

    def draw(self) -> None:
        body, paint = self.body, self.paint
        for da, db, h0, h1, colour, places in body.get("boxes", ()):
            for low, high in zip(self.heights(h0), self.heights(h1)):
                if not (da > 0 and db > 0 and low < high):
                    raise ValueError(f"no such box: {da, db, low, high}")
                for a, b in places:
                    add_block(self.model, self.fr, b * PX, (b + db) * PX,
                              a * PX, (a + da) * PX, self.up(low),
                              self.up(high), paint[colour])
        if "round" in body:
            outline = drum(*body["round"])
        elif "outline" in body:
            outline = corners(body["outline"])
        else:
            return
        outline = grown(outline, -self.inset)
        foot = body.get("foot", 0.0)
        self.middle = tuple(sum(v) / len(outline) for v in zip(*outline))
        for i, w in enumerate(walls_of(outline)):
            if i in body.get("open", ()) or foot == self.top:
                continue    # there is only a roof
            self.face([(w.c, foot), (w.d, foot), (w.d, self.top),
                       (w.c, self.top)], paint[body["wall"]],
                      (self.middle, foot), self.wall(i, w))
            self.recesses(w, self.windows(i), 0, body["wall"])
        for z, h, out, colour in body.get("courses", ()):
            for low in self.heights(z):
                self.prism(grown(outline, out), low, low + h, paint[colour])
        for g in body.get("balconies", ()):
            self.balconies(outline, g)
        if "rail" in body:
            self.rail(outline, *body["rail"])
        if "parapet" in body:
            self.parapet(outline, *body["parapet"])
        roof = body.get("roof")
        if roof:
            self.roof(outline, roof)
        else:
            top = paint[body.get("deck", body["wall"])]
            self.prism(outline, foot, self.top, paint[body["wall"]],
                       sides=False, top=top)

    def prism(self, ring, h0, h1, colour, sides=True, top=None):
        top = top or colour
        if sides:
            for w in walls_of(ring):
                self.face([(w.c, h0), (w.d, h0), (w.d, h1), (w.c, h1)],
                          colour, (self.middle, h0))
        self.face([(q, h0) for q in ring], colour, (self.middle, h0 + 9))
        self.face([(q, h1) for q in ring], top, (self.middle, h1 - 9),
                  felt(self.fr, top) if top is not colour else None)

    def parapet(self, outline, high, colour):
        # Behind the wall of a body that goes on above.
        outline, top = grown(outline, -0.05), self.top + high
        inner = grown(outline, -RIM)
        for i, (w, v) in enumerate(zip(walls_of(outline), walls_of(inner))):
            if i in self.body.get("open", ()):
                continue
            ring = [w.c, w.d, v.d, v.c]
            for h0, h1, c in ((self.top, top - RIM, self.body["wall"]),
                              (top - RIM, top, colour)):
                for q, r, behind in ((w.c, w.d, v.c), (v.c, v.d, w.c)):
                    self.face([(q, h0), (r, h0), (r, h1), (q, h1)],
                              self.paint[c], (behind, h0))
            self.face([(q, top) for q in ring], self.paint[colour],
                      (w.c, self.top))

    def balconies(self, outline, g):
        (w, high), out = g["size"], g["out"]
        floor, rail = self.paint[g["floor"]], self.paint[g["rail"]]
        for i, wall in enumerate(walls_of(outline)):
            for u in g["at"].get(str(i), ()):
                a, b = u - w / 2, u + w / 2
                for h in self.heights(g["z"]):
                    # The floor, then the front and the two ends of the rail.
                    for u0, u1, d0, d1, low, top, colour in (
                            (a, b, 0, out, h - 1.5, h, floor),
                            (a, b, out - 1, out, h, h + high, rail),
                            (a, a + 1, 0, out, h, h + high, rail),
                            (b - 1, b, 0, out, h, h + high, rail)):
                        self.prism([wall.point(u, -d) for u, d in (
                            (u0, d1), (u1, d1), (u1, d0), (u0, d0))],
                            low, top, colour)

    def rail(self, outline, high, colour):
        colour, local = np.array(self.paint[colour], float), self.fr.local
        for i, w in enumerate(walls_of(outline)):
            if i in self.body.get("open", ()):
                continue

            def shader(wx, wy, sx, sy, wz, w=w):
                b, a = local(wx, wy)
                u = (a / PX - w.c[0]) * w.along[0] \
                    + (b / PX - w.c[1]) * w.along[1]
                h = wz / UP - self.base - self.top
                return np.tile(colour, (len(u), 1)), \
                    (u / 2.6 % 1 < 0.55) | (h > high - 2) | (h < 1)
            shader.wants_z = True
            ring = [(w.c, self.top), (w.d, self.top), (w.d, self.top + high),
                    (w.c, self.top + high)]
            # Seen from both sides.
            for q in (self.middle, w.point(w.length / 2, -9)):
                self.face(ring, colour, (q, self.top), shader)

    def windows(self, i: int) -> list[dict]:
        return [g | {"at": g["at"][str(i)]}
                for g in self.body.get("windows", ()) if str(i) in g["at"]]

    def wall(self, i: int, wall: Wall):
        """The shader of the wall `i`."""
        body, paint = self.body, self.paint
        some = [(0, 99, low, low + h, paint[c], False)
                for z, h, c in body.get("bands", ())
                for low in self.heights(z)]
        if "posts" in body:
            w, c = body["posts"]
            some += [(u, u + w, 0, 999, paint[c], False)
                     for u in (0, wall.length - w)]
        return self.painted(wall, body["wall"], some, self.windows(i), 0, i)

    def painted(self, wall: Wall, base, some, windows, foot, i=None):
        """The shader of a wall in the colour `base` under `some` patches,
        `(from, to, low, high, colour, arched)`, and its `windows`; that of
        the body itself, `i`, is also of brick or timber."""
        some = [*some, *(part for g in windows for where in self.places(g, foot)
                         for part in self.window(g, *where))]
        some = [(*q[:4], q[4] and np.array(q[4], float), q[5]) for q in some]
        paint, body = self.paint, self.body if i is not None else {}
        frame, brick = body.get("timber"), body.get("brick")
        base, local = np.array(paint[base], float), self.fr.local
        (a0, b0), (da, db) = wall.c, wall.along
        shade = self.shade(wall)

        def shader(wx, wy, sx, sy, wz):
            b, a = local(wx, wy)
            u = (a / PX - a0) * da + (b / PX - b0) * db
            h = wz / UP - self.base
            rgb, solid = np.tile(base, (len(u), 1)), np.ones(len(u), bool)
            if brick:
                row = np.floor(h / 1.6)
                burnt = hash_noise01(
                    (u / 0.9 + row % 2 / 2 + 99).astype(np.uint32),
                    (row + 7 * i).astype(np.uint32))
                dirt = brick[2] if len(brick) > 2 else 0.27
                rgb *= (1.0 + dirt * (cloud(u + 40 * i, h, 14.0) - 0.74)
                        )[:, None]
                rgb[burnt < brick[1]] = paint[brick[0]]
            if frame:
                rgb[framed(u, h, wall.length, **frame)] = paint[
                    frame["colour"]]
            for u0, u1, low, high, colour, arch in some:
                m = (u > u0) & (u < u1) & (h > low) & (h < high)
                if arch:
                    r = (u1 - u0) / 2
                    m &= np.hypot(u - u0 - r, np.maximum(
                        h - high + r, 0)) < r
                solid[m] = colour is not None
                if colour is not None:
                    rgb[m] = colour
            n = hash_noise01(sx.astype(np.uint32), sy.astype(np.uint32))
            return grained(rgb, shade * (0.94 + 0.12 * n)), solid
        shader.wants_z = True
        return shader

    def shade(self, wall: Wall) -> float:
        da, db = wall.along
        return self.body.get("shade", 1) if abs(db) > abs(da) else 1

    def places(self, g: dict, foot):
        """`(from, to, low, high)` of the windows `g` of a wall that stands
        on `foot`."""
        w, h = g["size"]
        return [(u - w / 2 - TIE, u + w / 2 - TIE, low - TIE, low + h - TIE)
                for low in self.heights(g["z"], foot) for u in g["at"]]

    def window(self, g: dict, u0, u1, low, high):
        """`(from, to, low, high, colour, arched)` of its parts in the
        plane of the wall."""
        paint, arch = self.paint, g.get("arch", False)
        parts = []
        if "hood" in g:
            h, c = g["hood"]
            parts += [(u0 - 2, u1 + 2, high + RIM, high + RIM + h, paint[c],
                       False)]
        if "shutters" in g:
            w, c = g["shutters"]
            out = u0 - RIM - w, u1 + RIM + w
            parts += [(*out, low - RIM, high + RIM, paint[c], False)]
        if "rim" in g:
            parts += [(u0 - RIM, u1 + RIM, low - RIM, high + RIM,
                       paint[g["rim"]], arch)]
        if g.get("depth"):
            return [*parts, (u0, u1, low, high, None, arch)]
        return [*parts, (u0, u1, low, high, self.glass(g, u0, low), arch),
                *self.bars(g, u0, u1, low, high)]

    def glass(self, g: dict, u, low):
        """The colour of one window; if it is not in the share of them that
        is `lit`, one that no grain makes that of a lit one."""
        glass = g.get("glass", "glass")
        colour = glass and self.paint[glass]
        dark = "lit" in g and hash_noise01(
            *(np.array([int(v)]) for v in (u, low)))[0] >= g["lit"]
        return (*colour[:2], colour[2] - 4) if dark else colour

    def bars(self, g: dict, u0, u1, low, high):
        """A transom, and as many posts as there are `leaves` but one."""
        if "bar" not in g:
            return []
        c, n = self.paint[g["bar"]], g.get("leaves", 1)
        up = low + 0.65 * (high - low)
        return [(u0, u1, up, up + 1, c, False)] + [
            (u - 0.6, u + 0.6, low, high, c, False)
            for u in (u0 + (u1 - u0) * k / n for k in range(1, n))]

    def recesses(self, wall: Wall, windows, foot, jamb) -> None:
        """What is seen through the deep ones of the `windows`: the jambs,
        and the pane, which is a wall in its turn."""
        for g in windows:
            if not g.get("depth"):
                continue
            side, glass = g.get("jamb", jamb), g.get("glass", "glass")
            sill = g.get("sill", side)
            for u0, u1, low, high in self.places(g, foot):
                pane = Wall(*(wall.point(u, g["depth"]) for u in (u0, u1)))
                c, d = wall.point(u0), wall.point(u1)
                for e, q, out in ((c, pane.c, u0 - 9), (d, pane.d, u1 + 9)):
                    self.face([(e, low), (q, low), (q, high), (e, high)],
                              [self.shade(Wall(e, q)) * v
                               for v in self.paint[side]],
                              (wall.point(out), low))
                # One on the ground lies on the floor of the body.
                for h, inside, floor in ((low + 2 * TIE, low - 9, sill),
                                         (high, high + 9, side)):
                    self.face([(q, h) for q in (c, d, pane.d, pane.c)],
                              self.paint[floor], (c, inside))
                if glass is None:
                    continue
                mine = g.get("windows", ())
                self.face([(pane.c, low), (pane.d, low), (pane.d, high),
                           (pane.c, high)], self.paint[glass],
                          (pane.point(0, 9), low),
                          self.painted(pane, glass, self.bars(
                              g, 0, u1 - u0, low, high), mine, low))
                self.recesses(pane, mine, low, glass)

    def roof(self, outline, roof: dict) -> None:
        colour = self.paint[roof["colour"]]
        ring = grown(outline, roof.get("eaves", 0))
        sides = walls_of(ring)
        gables = roof.get("gables", ())
        slopes = [w for i, w in enumerate(sides) if i not in gables]
        line = [(d, self.top + up) for d, up in roof["line"]]
        ds, hs = zip(*line)
        # A hip over a gable is the slope of a wall further out.
        slopes += [sides[i].moved(float(np.interp(self.top + up, hs, ds)))
                   for i, up in roof.get("clips", ())]
        low = self.middle, self.top - 9

        def high(q):
            return float(np.interp(min(w.depth(q) for w in slopes), ds, hs))
        for w in slopes:
            along = Frame([y - x for x, y in zip(
                self.at(w.c, 0), self.at(w.d, 0))][:2], self.at(w.c, 0)[:2])
            if "rafters" in roof:
                pitch, width, under = roof["rafters"]
                tiles = rafters(along, colour, pitch, width,
                                under and self.paint[under])
            else:
                tiles = (sheets if roof.get("sheets") else slates)(along,
                                                                   colour)
            mine = ring
            for v in slopes:
                if v is not w:
                    mine = cut(mine, lambda q, v=v: v.depth(q) - w.depth(q))
            for (d0, h0), (d1, h1) in zip(line, line[1:]):
                part = cut(cut(mine, lambda q: w.depth(q) - d0),
                           lambda q: d1 - w.depth(q))
                if len(part) > 2:
                    self.face([(q, h0 + (h1 - h0) * (w.depth(q) - d0)
                                / (d1 - d0)) for q in part], colour, low,
                              tiles)
        flat = ring
        for w in slopes:
            flat = cut(flat, lambda q, w=w: w.depth(q) - ds[-1])
        if len(flat) > 2:
            self.face([(q, hs[-1]) for q in flat], colour, low,
                      felt(self.fr, colour))
        for i in gables:
            w = sides[i]
            us = {0.0, w.length}
            # It bends where the slopes meet or bend themselves.
            for v in slopes:
                d0, d1 = v.depth(w.c), v.depth(w.d)
                us |= {w.length * (d - d0) / (d1 - d0) for d in ds
                       if min(d0, d1) < d < max(d0, d1)}
                for x in slopes:
                    e0, e1 = d0 - x.depth(w.c), d1 - x.depth(w.d)
                    if e0 * e1 < -1e-9:
                        us.add(w.length * e0 / (e0 - e1))
            wall = Wall(*(outline + outline[:1])[i:i + 2])
            k = wall.length / w.length
            us = sorted(us)
            for u, v in zip(us, us[1:]):
                if v - u < 1e-6:    # one bend, computed twice
                    continue
                self.face([(wall.point(u * k), self.top),
                           (wall.point(v * k), self.top),
                           (wall.point(v * k), high(w.point(v))),
                           (wall.point(u * k), high(w.point(u)))],
                          self.paint[self.body["wall"]], low,
                          self.wall(i, wall))
                if "verge" in roof:
                    add_beam(self.model, *(self.at(wall.point(x * k), high(
                        w.point(x))) for x in (u, v)), 1.5 * PX,
                        self.paint[roof["verge"]])
        if "trim" in roof:
            self.edges(ring, line, roof)
        for d in roof.get("dormers", ()):
            self.dormers(sides[d["on"]], line, d, colour)

    def edges(self, ring, line, roof) -> None:
        """Lead on the hips of a mansard."""
        for (d0, h0), (d1, h1) in zip(line, line[1:]):
            for q, r in zip(grown(ring, -d0), grown(ring, -d1)):
                add_beam(self.model, self.at(q, h0), self.at(r, h1), 1.2 * PX,
                         self.paint[roof["trim"]])

    def dormers(self, wall: Wall, line, d: dict, colour) -> None:
        deep = line[-1][0]
        o, e, out = (self.at(q, 0)[:2] for q in (
            wall.point(0, deep), wall.point(1, deep), wall.point(0)))
        rf = Frame([y - x for x, y in zip(o, e)], o)
        side = 1 if rf.local(*out)[1] > 0 else -1
        slope = [((deep - x) * PX, (h - self.top) * UP) for x, h in line]
        for u in d["at"]:
            dormer(self.model, rf, d, side, u * PX, slope, self.up(self.top),
                   self.paint[d["wall"]], self.paint[d.get("glass", "glass")],
                   colour)
