"""What keeps the traffic on a deck, a `Part` each of a `Viaduct`:
parapets, rails, walls and fences."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .deck import RAILING, _run, beam, strip
from .frame import Frame
from .render import LIT
from .shaders import everywhere
from .solids import add_block, add_face
from .special_colours import OWNER
from .stonework import RGB, TRIM, Stone


# Cast iron and its ornaments, as dark as pak128 has them on either side of
# a way.
IRON = OWNER[0], OWNER[2]


@dataclass(frozen=True)
class Parapet:
    """Pillars of `post` stone, the `share` of every `pitch`, under a
    `coping`, and iron `panels` between them under a rail,
    on a kerb if it has a colour for one; at a dead end a plain wall."""
    post: Stone
    iron: tuple[RGB, RGB] = IRON
    rail: RGB = RAILING
    coping: RGB = TRIM
    share: float = 0.38
    height: float = 0.115
    pitch: float = 0.25
    half: float = 0.02
    kerb: RGB | None = None

    def build(self, model, plan, half_w):
        for side in plan.sides(half_w - self.half):
            if side.length < 0.1:
                continue
            if self.kerb:
                strip(model, side, 0.0, 0.02, self.kerb, layer=None,
                      thick=2.5 * self.half)
            if side.end:
                self._post(model, side, 0.0, 1.0)
                continue
            ts = side.nodes(self.pitch)
            r = 0.5 * self.share * (ts[1] - ts[0])
            for t in ts:
                self._post(model, side, max(t - r, 0.0), min(t + r, 1.0))
            for t0, t1 in zip(ts, ts[1:]):
                self._panel(model, side, t0 + r, t1 - r)

    def _post(self, model, side, t0, t1):
        fr = _run(side, t0, t1)
        a, b = t0 * side.length, t1 * side.length
        layer, h, top = side.layer((t0 + t1) / 2), self.half, self.height
        add_block(model, fr, a, b, -h, h, 0.0, top, self.post.colour, layer,
                  side_shader=self.post.coat(fr))
        add_block(model, fr, a, b, -h - 0.006, h + 0.006, top, top + 0.015,
                  self.coping, layer)

    def _panel(self, model, side, t0, t1):
        fr = _run(side, t0, t1)
        a, b = t0 * side.length, t1 * side.length
        lo, hi = 0.012, self.height
        layer = side.layer((t0 + t1) / 2)
        add_face(model, [fr.world(a, 0, lo), fr.world(b, 0, lo),
                         fr.world(b, 0, hi), fr.world(a, 0, hi)], self.iron[0],
                 layer, shader=ironwork(self.iron), material=LIT,
                 outward=np.array(fr.world(a, 1.0, 0.0)))
        beam(model, fr.world(a, 0, hi), fr.world(b, 0, hi), 0.008, self.rail,
             layer)


# The pattern of cast iron: a dark bar, then one with holes and lighter
# ornaments.
PATTERN = np.array([[1, 1, 1, 1], [1, 2, 0, 2], [1, 0, 2, 0], [1, 2, 1, 2]])


def ironwork(colours):
    table = np.array((colours[0], *colours), float)

    def shader(wx, wy, sx, sy, wz):
        kind = PATTERN[(sy + sx // 4) % 4, sx % 4]
        return table[kind], kind > 0
    return shader


@dataclass(frozen=True)
class Rail:
    """A steel railing or guard rail: bars at the heights `bars` on a
    post every `pitch`, on a kerb.  `end` colours a dead end's, taken
    in turn."""
    colour: RGB
    post: RGB
    bars: tuple[float, ...] = (0.05, 0.095)
    pitch: float = 0.145
    half: float = 0.009
    kerb: RGB | None = None
    kerb_size: tuple[float, float] = (0.04, 0.03)
    end: tuple[RGB, RGB] | None = None

    def build(self, model, plan, half_w):
        for side in plan.sides(half_w if self.kerb else half_w - 0.015):
            self.stand(model, side)

    def _posts(self, model, side, top):
        """One in the middle of every `pitch`."""
        ts = side.nodes(self.pitch)
        for t0, t1 in zip(ts, ts[1:]):
            m = side.point((t0 + t1) / 2)
            foot = self.kerb_size[1] if self.kerb else 0.0
            beam(model, (*m, foot), (*m, top), self.half * 0.9, self.post,
                 side.layer((t0 + t1) / 2))

    def stand(self, model, side):
        if side.length < 0.1:
            return
        if self.kerb:
            strip(model, side, 0.0, self.kerb_size[1], self.kerb,
                  thick=self.kerb_size[0], layer=None)
        stripes = self.end if side.end else None
        if not stripes:
            ts = side.nodes(self.pitch)
            for t0, t1 in zip(ts, ts[1:]):
                a, b = side.point(t0), side.point(t1)
                for z in self.bars:
                    beam(model, (*a, z), (*b, z), self.half, self.colour,
                         side.layer((t0 + t1) / 2))
            self._posts(model, side, self.bars[-1])
            return
        ts = side.nodes(0.08)
        for k, (t0, t1) in enumerate(zip(ts, ts[1:])):
            layer = side.layer((t0 + t1) / 2)
            a, b = side.point(t0), side.point(t1)
            for z in self.bars:
                beam(model, (*a, z), (*b, z), self.half, stripes[k % 2], layer)
            if k % 3 == 1:
                m = (a + b) / 2
                beam(model, (*m, 0.0), (*m, self.bars[-1]),
                     self.half * 0.9, self.post, layer)


@dataclass(frozen=True)
class GuardRail(Rail):
    """A guard rail of sheet steel, so many `ridges` between the heights
    `sheet`, before its posts: they stand on the side away from the way,
    so the sheet hides those beyond the way but for their feet.  A dead
    end has `bars` in the colours of `end`."""
    sheet: tuple[float, float] = (0.028, 0.08)
    ridges: int = 2

    def stand(self, model, side):
        if side.end:
            super().stand(model, side)
            return
        if side.length < 0.1:
            return
        self._posts(model, side, self.sheet[1] - 0.015)
        self._sheet(model, side)

    def _sheet(self, model, side):
        (lo, hi), ridges = self.sheet, self.ridges
        table = np.array((OWNER[2], OWNER[4]), float)

        def shader(wx, wy, sx, sy, wz):
            k = np.floor((wz - lo) / (hi - lo) * 2 * ridges).astype(int)
            return everywhere(table[k % 2])
        nodes = side.nodes(0.09) if side.curved else [0.0, 1.0]
        for t0, t1 in zip(nodes, nodes[1:]):
            fr = _run(side, t0, t1)
            a, b, p = t0 * side.length, t1 * side.length, 1.5 * self.half
            add_face(model, [fr.world(a, p, lo), fr.world(b, p, lo),
                             fr.world(b, p, hi), fr.world(a, p, hi)],
                     table[1], side.layer((t0 + t1) / 2), shader=shader,
                     material=LIT)
            add_face(model, [fr.world(a, p, hi), fr.world(b, p, hi),
                             fr.world(b, p + 0.02, hi),
                             fr.world(a, p + 0.02, hi)],
                     table[1], side.layer((t0 + t1) / 2), material=LIT)


@dataclass(frozen=True)
class Wall:
    """A solid wall on the deck's edge down to `foot`.  On the far side
    the pairs of `far` take turns, the first of each over the second, in
    paint as bright as pak128 shows it.  The rail `end` closes a dead end."""
    top: float
    colour: RGB
    foot: float = 0.0
    thick: float = 0.03
    far: tuple[tuple[RGB, RGB], ...] | None = None
    joint: float = 0.29
    end: Rail | None = None

    def build(self, model, plan, half_w):
        for side in plan.sides(half_w):
            if self.end and side.end:
                self.end.stand(model, side)
                continue
            if side.length < 0.08:
                continue
            far = self.far and side.layer(0.5) == "back"
            colours = self.far if far else ((self.colour, self.colour),)
            strip(model, side, self.foot, self.top, self.colour,
                  shader=lambda fr: panelled(fr, colours, self.joint,
                                            0.55 * self.top),
                  thick=self.thick, layer=None,
                  material=LIT if far else None)


def panelled(fr: Frame, colours, joint, split):
    """Wall panels `joint` long, in the pairs of `colours` taken in turn,
    the first over the height `split`, and a dark joint between them."""
    table = np.array(colours, float)

    def shader(wx, wy, sx, sy, wz):
        s, _ = fr.local(wx, wy)
        n = np.floor(s / joint + 1e-6).astype(int)
        rgb = table[n % len(table), (wz < split).astype(int)]
        dark = (s / joint) % 1.0 < 0.07
        return everywhere(np.where(dark[:, None], rgb * 0.9, rgb))
    return shader


@dataclass(frozen=True)
class Fence:
    """A timber fence along the edges of the deck: posts every `pitch`, from
    `foot`, down the side of the deck, to a light rail at `top` over a dark
    one, both on two struts from each post."""
    top: float
    colour: RGB
    rail: RGB
    foot: float
    pitch: float = 0.125
    half: float = 0.011

    def build(self, model, plan, half_w):
        h, top = self.half, self.top
        for side in plan.sides(half_w + h):
            ts, layer = side.nodes(self.pitch), side.layer(0.5)

            def bar(t0, z0, t1, z1, half, colour):
                beam(model, (*side.point(t0), z0), (*side.point(t1), z1),
                     half, colour, layer)
            for t in ts:
                bar(t, self.foot, t, top, h, self.colour)
            for t0, t1 in zip(ts, ts[1:]):
                for a, b in ((t0, t1), (t1, t0)):
                    bar(a, 0.35 * top, a + 0.35 * (b - a), 0.6 * top, 0.6 * h,
                        self.colour)
                    bar(a, 0.6 * top, a + 0.5 * (b - a), 0.9 * top, 0.6 * h,
                        self.colour)
                for z, colour in ((0.65 * top, self.colour),
                                  (top, self.rail)):
                    bar(t0, z - 0.0075, t1, z - 0.0075, 0.0095, colour)


# The trestles of rail_060 and road_030.
TIMBER = (102, 86, 54)


def timber_fence(depth: float) -> Fence:
    """The fence along a deck of `Logs`."""
    return Fence(0.115, (84, 62, 26), (128, 102, 50), foot=-depth)
