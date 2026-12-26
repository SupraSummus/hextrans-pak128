"""The model of a block of flats.

pak128 put its 504 blocks together from one kit: five plans, under a flat
or a gabled roof, with rails or closed parapets on the balconies, a storey
higher every six levels, in a dozen colours.  A spec says which of these:

    kind      "terraces": wings that end a storey lower, with a terrace on
              each; "oriels": the same over the ground floor only;
              "boxes": galleries all along, half of every second storey
              closed; "loggias": galleries between two end walls; "piers":
              two piers in front and a balcony between them, one behind
              and a balcony on either side
    turned    what is on the right stands on the left, and with "piers"
              what is behind stands in front
    storeys   those over the ground floor
    roof      "flat" or "gable"
    closed    the balconies have parapets instead of rails
    top       where on the roof the stair head or the row of pipes stands:
              its end, -1 or 1, and with a gable its slope, 1 in front
    paint     the colour of each part

All lengths here are pixels of pak128's drawing: `b` runs from the middle of
the tile to the front and `a` to the left of one looking out, 64 to the tile,
and `h` up, 15 to a storey.  Each plan is its own back, turned by half round
`MIDDLE`, but for the piers.
"""
from __future__ import annotations

import numpy as np

from tools.threed.building_kit import APRON
from tools.threed.city import TILE
from tools.threed.frame import Frame
from tools.threed.hex_synth import hash_noise01
from tools.threed.plot import PLOT
from tools.threed.snow import under_snow
from tools.threed.render import (
    ELEV, HEX_SUN_DIR, PIXELS_PER_UNIT, Model, dot)
from tools.threed.solids import add_block, add_face
from tools.threed.textures import cloud, cobbles

PARTS = ("wall", "accent", "plinth", "glass", "shaded", "frame", "lattice",
         "floor", "rail", "rim", "edge", "roof", "slab_roof", "hut", "pipe",
         "ground")
GREY = 120, 120, 120     # what no view shows
PX = TILE / 64
UP = float(TILE / (PIXELS_PER_UNIT * np.cos(ELEV)))
STOREY = 15
FIRST = 22          # the floor over the ground floor
MIDDLE = 8          # of the building
RISE = 0.55         # of the gable
DEEP = 1            # how far the glass stands back from the wall
PARAPET, RAIL = 6, 5    # high
RIM = 5             # of a flat roof, over the last ceiling, and
LOW = 3.5           # the roof itself
HUT = 20, 11, 8     # the middle of the stair head, and its top

# Double windows and doors, from the left; a single one, and where they are
# over the floor.
WIDE, NARROW = 11, 6
SILL, HEAD = 4.5, 10.5


def windows(*lefts, floors, wide=WIDE, sill=SILL):
    """`(from, to, low, high)`: the frames of an opening at each `lefts` on
    each of the `floors`."""
    return [(u, u + wide, f + sill - (1 if sill else 0), f + HEAD + 1)
            for u in lefts for f in floors]


def leaves(frame):
    """The glass of the one or two leaves in a frame."""
    u0, u1, low, high = frame
    low += 1 if (high - low) < HEAD else 0
    n = 2 if u1 - u0 > NARROW else 1
    step = (u1 - u0 - 1) / n
    return [(u0 + 1 + k * step, u0 + (k + 1) * step, low, high - 1)
            for k in range(n)]


def within(u, h, some):
    out = np.zeros(len(u), bool)
    for u0, u1, low, high in some:
        out |= (u > u0) & (u < u1) & (h > low) & (h < high)
    return out


class Side:
    """A building as seen from its front, or `turned` from its back."""

    def __init__(self, model: Model, fr: Frame, paint: dict, *, back=False,
                 mirror=False, plain=False, edge="accent"):
        # `edge` is the part that closed balconies are painted like.
        self.edge = edge
        self.model, self.paint, self.plain = model, paint, plain
        self.m = -1 if mirror else 1
        self.fr = Frame((-fr.u[0], -fr.u[1]),
                        fr.world(2 * MIDDLE * PX, 0, 0)[:2]) if back else fr

    def at(self, a, b, h):
        return self.fr.world(b * PX, self.m * a * PX, h * UP)

    def glass(self, end: int):
        """The paint of the glass on the front or that `end`: where the sun
        falls on it, it mirrors the sky."""
        out = np.subtract(self.at(end, not end, 0), self.at(0, 0, 0))
        return self.paint["glass" if dot(out, HEX_SUN_DIR) < -0.25 * PX
                          else "shaded"]

    def shader(self, end: int, colour, zones=(), holes=None, glass=None):
        """`colour` with `zones`, `(rectangles, colour)`, over it; `holes`
        are left out, or with `glass` all but them is in the dark."""
        local, m, plain = self.fr.local, self.m, self.plain
        colour = np.array(colour, float)

        def shader(wx, wy, sx, sy, wz):
            s, p = local(wx, wy)
            u, h = (s if end else m * p) / PX, wz / UP
            rgb = np.tile(colour, (len(u), 1))
            if not plain:
                rgb *= (0.91 + 0.14 * cloud(u + 7 * end, h, 6.0)
                        + 0.04 * hash_noise01(sx.astype(np.uint32),
                                              sy.astype(np.uint32)))[:, None]
            for some, other in zones:
                rgb[within(u, h, some)] = other
            if holes is None:
                return rgb, np.ones(len(u), bool)
            hole = within(u, h, holes)
            if glass is None:
                return rgb, ~hole
            rgb[:] = 0
            rgb[hole] = glass
            return rgb, np.ones(len(u), bool)
        shader.wants_z = True
        return shader

    def wall(self, end: int, at, u0, u1, h0, h1, colour, frames=(), zones=()):
        """A wall that faces the front at `b = at`, from `a = u0` to `u1`, or
        with `end` that side at `a = at`, `u` being `b`.  The glass in its
        `frames` stands back, so that the reveals show where the camera sees
        them.  `h1` may be two heights, one for each end."""
        tops = h1 if isinstance(h1, tuple) else (h1, h1)
        paint = self.paint
        holes = [q for f in frames for q in leaves(f)] or None
        zones = [*zones, (frames, paint["frame"])]

        def face(at, colour, shader):
            def pt(u, h):
                return self.at(at, u, h) if end else self.at(u, at, h)
            inside = (self.at(at - 9 * end, (u0 + u1) / 2, h0) if end
                      else self.at((u0 + u1) / 2, at - 9, h0))
            add_face(self.model, [pt(u0, h0), pt(u1, h0), pt(u1, tops[1]),
                                  pt(u0, tops[0])], colour,
                     outward=inside, shader=shader)
        face(at, paint[colour], self.shader(end, paint[colour], zones, holes))
        if holes:
            face(at - DEEP * (end or 1), (0, 0, 0), self.shader(
                end, (0, 0, 0), (), holes, self.glass(end)))

    def box(self, a0, a1, b0, b1, h0, h1, colour, top=None):
        a0, a1 = sorted((self.m * a0, self.m * a1))
        add_block(self.model, self.fr, b0 * PX, b1 * PX, a0 * PX, a1 * PX,
                  h0 * UP, h1 * UP, self.paint[top or colour],
                  side_color=self.paint[colour])

    def rim(self, a0, a1, b0, b1, h, da, db):
        """The parapet on a flat roof at `h`, bright along the outer half,
        towards `(da, db)`."""
        self.box(a0, a1, b0, b1, h, h + RIM, "wall", "rim")
        a, b = (a0 + a1) / 2, (b0 + b1) / 2
        self.box(a if da > 0 else a0, a if da < 0 else a1,
                 b if db > 0 else b0, b if db < 0 else b1,
                 h + RIM, h + RIM + 0.1, "wall", "edge")

    def level(self, a0, a1, b0, b1, h, colour, shader=None):
        """A floor or a flat roof."""
        add_face(self.model, [self.at(a, b, h) for a, b in (
            (a0, b0), (a1, b0), (a1, b1), (a0, b1))], self.paint[colour],
            outward=self.at(a0, b0, h - 9), shader=shader)

    def rail(self, end: int, at, u0, u1, h, closed: bool, top=None):
        """In front of a balcony or round a terrace whose floor is at `h`;
        a parapet has its `top` in the colour of another part."""
        if closed:
            t = 1.5 * (end or 1)
            self.box(*((at - t, at, u0, u1) if end else (u0, u1, at - t, at)),
                     h - 1, h + PARAPET, self.edge, top)
            return
        local, m, plain = self.fr.local, self.m, self.plain
        colour = np.array(self.paint["rail"], float)

        def shader(wx, wy, sx, sy, wz):
            s, p = local(wx, wy)
            u, up = (s if end else m * p) / PX, wz / UP - h
            return np.tile(colour, (len(u), 1)), \
                (u / 2.5 % 1 < 0.45) | (up > RAIL - 0.9)
        shader.wants_z = True

        def pt(u, h):
            return self.at(at, u, h) if end else self.at(u, at, h)
        # Seen from both sides, so lit from its own.
        inside = (self.at(at - 9 * end, u0, h) if end
                  else self.at(u0, at - 9, h))
        add_face(self.model, [pt(u0, h), pt(u1, h), pt(u1, h + RAIL),
                              pt(u0, h + RAIL)], self.paint["rail"],
                 outward=inside, shader=shader)

    def balcony(self, a0, a1, b0, b1, h, closed, ends=(-1, 1)):
        self.box(a0, a1, b0, b1, h - 1.5, h, self.edge, "floor")
        self.rail(0, b1, a0, a1, h, closed, "floor")
        for end in ends:
            self.rail(end, (a0, a1)[end > 0], b0, b1, h, closed, "floor")


def slope(b):
    """How far under the ridge the gable is at `b`."""
    return RISE * abs(b - MIDDLE)


def body(side: Side, parts, eave, gable: bool):
    """The top of a building of `parts`, `(a0, a1, back, front)`, side by
    side: a flat roof with a rim, or one gable over them all."""
    paint = side.paint
    if not gable:
        for a0, a1, b0, b1 in parts:
            side.level(a0, a1, b0, b1, eave + LOW, "roof",
                       None if side.plain else tiled(side, paint["roof"]))
        for a0, a1, b0, b1 in parts:
            side.rim(a0, a1, b1 - 2, b1, eave, 0, 1)
            side.rim(a0, a1, b0, b0 + 2, eave, 0, -1)
        parts = sorted(parts)
        ends = [(parts[0][0], *parts[0][2:], 1),
                (parts[-1][1], *parts[-1][2:], -1)]
        for (_, a, b0, b1), (_, _, c0, c1) in zip(parts, parts[1:]):
            for lo, hi in ((b0, c0), (b1, c1)):
                if lo != hi:
                    # On the side of the part that ends here.
                    on = 1 if (hi > lo) == (hi == c1) else -1
                    ends.append((a, min(lo, hi) - 2 * (hi == c1),
                                 max(lo, hi) + 2 * (hi == c0), on))
        for a, b0, b1, on in ends:
            side.rim(*sorted((a, a + 2 * on)), b0, b1, eave, -on, 0)
        return
    ridge = eave + slope(24)
    for k, (a0, a1, b0, b1) in enumerate(sorted(parts)):
        a0, a1 = a0 - 3 * (k == 0), a1 + 3 * (k == len(parts) - 1)
        for b in (b0 - 3, b1 + 3):
            low = ridge - slope(b)
            shader = None if side.plain else ribbed(side, paint["roof"])
            for dz in (0.0, 1.5):
                add_face(side.model, [
                    side.at(a0, b, low + dz), side.at(a1, b, low + dz),
                    side.at(a1, MIDDLE, ridge + dz),
                    side.at(a0, MIDDLE, ridge + dz)], paint["roof"],
                    outward=side.at((a0 + a1) / 2, MIDDLE, 0), shader=shader)
            # Its edge.
            for a, out in ((a0, a0 + 9), (a1, a1 - 9)):
                add_face(side.model, [
                    side.at(a, b, low), side.at(a, MIDDLE, ridge),
                    side.at(a, MIDDLE, ridge + 1.5), side.at(a, b, low + 1.5)],
                    paint["roof"], outward=side.at(out, b, low))
            add_face(side.model, [
                side.at(a0, b, low), side.at(a1, b, low),
                side.at(a1, b, low + 1.5), side.at(a0, b, low + 1.5)],
                paint["roof"], outward=side.at(a0, MIDDLE, low))


def tiled(side: Side, colour):
    """Slabs on a flat roof."""
    colour, local = np.array(colour, float), side.fr.local

    def shader(wx, wy, sx, sy):
        s, p = local(wx, wy)
        row = np.floor(s / PX / 3)
        u = p / PX / 5 + 0.5 * (row % 2)
        k = np.where((s / PX / 3 % 1 < 0.3) | (u % 1 < 0.2), 0.86, 1.05)
        return colour * k[:, None], np.ones(len(s), bool)
    return shader


def ribbed(side: Side, colour):
    """Sheets of tin, stained, their ribs down the slope."""
    colour, local = np.array(colour, float), side.fr.local

    def shader(wx, wy, sx, sy):
        s, p = local(wx, wy)
        k = np.where(p / PX / 6 % 1 < 0.4, 0.94, 1.03) \
            * (0.88 + 0.24 * cloud(4 * p, s, 0.5))
        return colour * k[:, None], np.ones(len(s), bool)
    return shader


# --- The plans ----------------------------------------------------------------

def terraces(model, fr, spec, plain):
    top = FIRST + STOREY * spec["storeys"]
    gable, closed = spec["roof"] == "gable", spec["closed"]
    paint = spec["paint"]
    floors = [FIRST + STOREY * k for k in range(spec["storeys"])]
    last = floors[-1]
    foot = FIRST - 1.5 if spec["kind"] == "oriels" else 0
    plinth = ([(-99, 99, 0, FIRST)], paint["plinth"])
    for back in (False, True):
        side = Side(model, fr, paint, back=back, mirror=spec["turned"],
                    plain=plain)
        # The entrance and the windows of the part in front.
        high = (top + slope(24) - slope(16)) if gable else top
        side.wall(0, 24, -8, 32, 0, top, "wall", [
            (-6, 5, 0, FIRST - 5),
            *windows(-6, 15, floors=floors[:-1], sill=0),
            *windows(-6, 15, floors=[last])], [plinth])
        side.wall(0, 16, -32, -8, last, high, "wall",
                  windows(-26, floors=[last], sill=0))
        side.wall(-1, -8, 16, 24, last, (high, top), "wall")
        # The wing and its terrace.
        side.wall(0, 32, -32, -8, foot, last, "accent", windows(-26, floors=[
            f - STOREY for f in floors if f - STOREY > foot]))
        side.wall(1, -8, 24, 32, foot, last, "accent")
        side.wall(-1, -32, 16, 32, foot, last, "accent")
        if foot:
            side.wall(0, 24, -32, -8, 0, foot, "wall", (), [plinth])
            side.wall(-1, -32, 16, 24, 0, foot, "wall", (), [plinth])
        side.level(-32, -8, 16, 32, last, "floor",
                   None if plain else tiled(side, paint["floor"]))
        side.rail(0, 32, -32, -8, last, closed)
        side.rail(-1, -32, 16, 32, last, closed)
        side.rail(1, -8, 24, 32, last, closed)
        for f in floors[:-1]:
            side.balcony(-8, 32, 24, 32, f, closed, ends=(1,))
    side = Side(model, fr, paint, mirror=spec["turned"], plain=plain)
    for end in (-1, 1):
        lo, hi = (0, 24) if end > 0 else (-8, 16)
        end_wall(side, end, lo, hi, top, gable,
                 [plinth, *stairs_zones(side, end, top)])
    body(side, [(-32, -8, -8, 16), (-8, 8, -8, 24), (8, 32, 0, 24)], top,
         gable)


def stairs_zones(side: Side, end, top):
    """The glass bricks of the stairs, in each end wall."""
    lo, hi = MIDDLE - 5, MIDDLE + 5
    return [([(lo, hi, 7, top - 1)], side.paint["lattice"]),
            ([(u, u + w, h, h + 2) for h in np.arange(9.6, top - 1, 3)
              for u, w in ((lo + 0.8, 2.2), (MIDDLE - 1, 2), (hi - 3, 2.2))],
             side.glass(end))]


def end_wall(side: Side, end, b0, b1, top, gable, zones, frames=()):
    """One of the two, up to the gable."""
    side.wall(end, 32 * end, b0, b1, 0, top, "wall", frames, zones)
    if gable:
        for u0, u1 in ((b0, MIDDLE), (MIDDLE, b1)):
            side.wall(end, 32 * end, u0, u1, top, tuple(
                top + slope(24) - slope(u) for u in (u0, u1)), "wall")


def galleries(model, fr, spec, plain):
    """Both "boxes" and "loggias"."""
    top = FIRST + STOREY * spec["storeys"]
    gable, closed = spec["roof"] == "gable", spec["closed"]
    paint = spec["paint"]
    floors = [FIRST + STOREY * k for k in range(spec["storeys"])]
    plinth = ([(-99, 99, 0, FIRST)], paint["plinth"])
    for back in (False, True):
        side = Side(model, fr, paint, back=back, plain=plain)
        side.wall(0, 24, -32, 32, 0, top, "wall", [
            (-6, 5, 0, FIRST - 5),
            *windows(-26, -6, 15, floors=floors, sill=0)], [plinth])
        end_wall(side, 1, -8, 24, top, gable,
                 [plinth, *stairs_zones(side, 1, top)])
        for k, f in enumerate(floors, spec["turned"]):
            last = f == floors[-1]
            if spec["kind"] == "loggias":
                a = 32 if last else 30
                side.balcony(-a, a, 24, 32, f, closed,
                             ends=(-1, 1) if last else ())
                continue
            if last:
                side.balcony(-32, 32, 24, 32, f, True)
                continue
            a0, a1 = ((8, 32), (-32, -8))[k % 2]
            side.balcony(*((-32, 8), (-8, 32))[k % 2], 24, 32, f, True,
                         ends=((-1,), (1,))[k % 2])
            side.wall(0, 32, a0, a1, f - 1.5, f + STOREY, "accent",
                      windows((15, -26)[k % 2], floors=[f]))
            for end, a in ((-1, a0), (1, a1)):
                side.wall(end, a, 24, 32, f - 1.5, f + STOREY, "accent")
        if spec["kind"] == "loggias":
            for a0, a1 in ((-32, -30), (30, 32)):
                side.box(a0, a1, 24, 32, FIRST - 2, floors[-1], "accent")
    body(Side(model, fr, paint, plain=plain), [(-32, 32, -8, 24)], top, gable)


def piers(model, fr, spec, plain):
    top = FIRST + STOREY * spec["storeys"]
    gable, closed = spec["roof"] == "gable", spec["closed"]
    paint = spec["paint"]
    floors = [FIRST + STOREY * k for k in range(spec["storeys"])]
    porch = FIRST - 2
    high = top + RIM if gable else top
    one, two = (Side(model, fr, paint, back=back, plain=plain, edge="wall")
                for back in (not spec["turned"], spec["turned"]))
    single = dict(floors=floors, wide=NARROW)

    def pier(side, a0, a1, lefts):
        side.wall(0, 32, a0, a1, porch, high, "wall", windows(*lefts, **single))
        for end, a in ((-1, a0), (1, a1)):
            if abs(a) < 32:
                side.wall(end, a, 16, 32, porch, high, "wall")
        # On two walls over the ground floor.
        for a in (a0, a1 - 2):
            side.box(a, a + 2, 22, 32, 0, porch, "wall")
    # One pier before the entrance, balconies round the corners beside it.
    side = one
    side.wall(0, 22, -30, 30, porch, top, "accent", windows(
        -26, 20, sill=0, **single))
    side.wall(0, 22, -12, 12, 0, porch, "accent", [(-6, 5, 0, porch - 3)])
    for a0, a1 in ((-30, -12), (12, 30)):
        side.wall(0, 24, a0, a1, 0, porch, "accent",
                  [(u, u + WIDE, 11, 18) for u in (-25, 14)])
        side.level(a0, a1, 22, 24, porch, "wall")
        side.box(*((30, 32) if a0 > 0 else (-32, -30)), 20, 24, 0, top, "wall")
    pier(side, -12, 12, (-8, 2))
    for f in floors:
        side.balcony(-34, -12, 22, 30, f, closed, ends=(-1,))
        side.balcony(12, 34, 22, 30, f, closed, ends=(1,))
    # Two, with the entrance between them.
    side = two
    side.wall(0, 22, -10, 10, 0, top, "accent", [
        (-6, 5, 0, porch - 3), *windows(-3, sill=0, **single)])
    for a0, a1, lefts in ((-32, -10, (-30, -20)), (10, 32, (14, 24))):
        pier(side, a0, a1, lefts)
        side.wall(0, 23, a0, a1, 0, porch, "accent")
    for f in floors:
        side.balcony(-10, 10, 22, 30, f, closed, ends=())
    frames = windows(6, 14, **single)
    for end in (-1, 1):
        end_wall(two, end, -8, 24, top, gable, [], frames)
        two.wall(end, 32 * end, 24, 32, porch - 20, high, "wall")
        if high > top:
            two.wall(end, 32 * end, 12, 24, top, high, "wall")
    plain_top = Side(model, fr, paint, plain=plain)
    if gable:
        # Over a pier the slope ends at the slab that covers it.
        parts, cuts = [], (-32, -12, -10, 10, 12, 32)
        for a0, a1 in zip(cuts, cuts[1:]):
            middle = abs(a0 + a1) / 2
            ends = [12 if middle < 12 else 22, 12 if middle > 10 else 22]
            back, front = ends[::-1] if spec["turned"] else ends
            parts.append((a0, a1, 2 * MIDDLE - back, front))
        body(plain_top, parts, top, True)
        for side, spans in ((one, [(-12, 12)]), (two, [(-32, -10), (10, 32)])):
            for a0, a1 in spans:
                side.level(a0 - 1, a1 + 1, 12, 33, high, "slab_roof")
        return
    for side, spans in ((one, [(-12, 12)]), (two, [(-32, -10), (10, 32)])):
        for a0, a1 in spans:
            side.level(a0, a1, 22, 32, top + LOW, "roof",
                       None if plain else tiled(side, paint["roof"]))
            side.rim(a0, a1, 30, 32, top, 0, 1)
            for a, on in ((a0, 1), (a1, -1)):
                side.rim(*sorted((a, a + 2 * on)), 20, 32, top, -on, 0)
        gaps = [(-32, -10), (10, 32)] if side is one else [(-12, 12)]
        for a0, a1 in gaps:
            side.rim(a0, a1, 20, 22, top, 0, 1)
    for a, on in ((-32, -1), (30, 1)):
        plain_top.rim(a, a + 2, -8, 24, top, on, 0)
    plain_top.level(-32, 32, -6, 22, top + LOW, "roof",
                    None if plain else tiled(side, paint["roof"]))


PLANS = {"terraces": terraces, "oriels": terraces,
         "boxes": galleries, "loggias": galleries, "piers": piers}


def on_top(side: Side, spec):
    """The stair head on a flat roof, or the pipes on a gable."""
    top = FIRST + STOREY * spec["storeys"]
    end = spec["top"][0]
    if spec["roof"] == "gable":
        # Pipes of one height, whose feet are down the slope.
        ridge = top + slope(24)
        for k in (8, 12, 16):
            a, b = 30 * end, MIDDLE + k * spec["top"][1]
            side.box(a - 1, a + 1, b - 1, b + 1, ridge - slope(b) - 1,
                     ridge + 3, "pipe")
            if spec["kind"] != "piers":
                side.box(a - 1.2, a + 1.2, b - 1.2, b + 1.2, ridge + 4.5,
                         ridge + 6, "soot")
        return
    a, b, high = HUT
    a *= end
    side.box(a - 5, a + 5, b - 5, b + 5, top + LOW, top + high, "wall", "hut")
    side.wall(1, a + 5.1, b - 1, b + 1, top + LOW, top + high - 1, "soot")


def flats(spec: dict, fr: Frame, snow: bool = False,
          plain: bool = False) -> Model:
    """The block `spec`; `plain` without any texture."""
    model = Model()
    paint = dict.fromkeys(PARTS, GREY) | spec["paint"] | {"soot": (30, 30, 32)}
    ground = paint["ground"]
    spec = spec | {"paint": paint}
    PLANS[spec["kind"]](model, fr, spec, plain)
    on_top(Side(model, fr, paint, plain=plain), spec)
    setts = None if plain else cobbles(fr, ground, PX)
    for edge, layer in ((PLOT, "back"), (1.0, APRON)):
        add_block(model, fr, -edge, edge, -edge, edge, 0.0, 0.004, ground,
                  layer, top_shader=setts)
    return under_snow(model) if snow else model
