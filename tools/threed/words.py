"""Buildings described by their parts, in the words one would use of them.
`built` draws one from its tables, those of a `.toml` or of a scene's own.

    [RES_01_05]
    paints = {wall = [130, 155, 170], roof = [50, 45, 40], red = [155, 45, 45]}
    path = {at = [[-24, 21], [8, 22]], wide = 7, deep = 20}
    house = {at = [-17, -7], wide = 24, deep = 31, high = 21}
    house.windows = {front = [18], sides = 2, wide = 4, low = 8, high = 15}
    house.roof = {kind = "gable", along = "deep", high = 8}
    house_red = {like = "house", at = [17, -8], paint = "red"}

What a table is says its name up to a "_", if that is one of `KINDS`, or its
`kind`; any other is a body with walls and a roof.  Lengths are pixels of
pak128's drawing, 64 to the tile, and `at` is `[right, front]` of the middle
of the plot, a side or corner of it such as "back left", or a list of those;
`ground` is that of the whole plot, and an area lies over the one before;
`foot` is how high up it stands, or a list of such heights.
`side` is one of `SIDES`.

A body is `wide` along the front, `deep` and `high`, or it has `storeys`,
each `storey` high, over a `plinth`; it stands on the ground, or `on` another.
What is on it are its `FITTINGS`, a later one over an earlier.  Those in rows
say for each side, for its "faces", its "sides" or "all" its walls, how many
there are, evenly spread, or a list of their places from its left end; `low`
and `high` are counted from each of the `floors`: "ground", "lower" (all but
the top one), "upper" (all but the ground one), "top" or, if not said, all.

Paints are the names in `paints`, those of `PAINTS`, or `[r, g, b]`, as they
look in full sun.  `like` takes over all that is not said, table by
table, for a building, a part or a fitting; `false` drops one.

A part and a fitting are functions and their words the arguments, so that a
word they do not know is refused.
"""
from __future__ import annotations

from functools import partial
from itertools import product

import numpy as np

from . import city_things
from .bodies import BLOSSOM, ROWS, SIDES, bodies, each_body, stem
from .building_kit import APRON, WHITEST
from .laid import (
    PX, UP, blocks, boards, bricks, cobbles, flags, gravel, smooth)
from .panes import SomeLit, nearest, unlit
from .plot import BLOOMS, COBBLE, PLOT, wall_sign
from .props import (
    along, fir, motorcar, palm, text_width, tractor as farm_tractor)
from .render import LIT, Model
from .sights import parasol
from .snow import SNOW, drift, kept_clear
from .solids import Frame, add_block
from .special_colours import (
    GREYS, LAMP_GREEN, LAMP_RED, LAMP_WHITE, LAMP_YELLOW, SPECIAL, WINDOW,
    WINDOW_BLUE, WINDOW_GREY, WINDOW_LILAC)
from .textures import (
    clipped, flowers, sheeting, stalks, thawed, water, yard)
from .trees import (
    FAN, SKIRTS, cypress, forked, thuja, tree)

HALF = 32               # of the plot
MOST = 0.6              # of the windows of pak128's houses are lit at night
PAINTS = {
    "wall": (215, 212, 205), "roof": (120, 100, 90),
    "glass": WINDOW, "lilac": WINDOW_LILAC, "grey": WINDOW_GREY,
    "blue_glass": WINDOW_BLUE,
    "lamp": LAMP_YELLOW, "lamp_red": LAMP_RED, "lamp_green": LAMP_GREEN,
    "lamp_white": LAMP_WHITE,
    "white": (240, 240, 240), "black": (25, 25, 28),
    "iron": (45, 48, 52), "wood": (150, 100, 60), "soot": (60, 42, 38),
    "felt": (70, 70, 72), "stone": (175, 170, 165),
    "cobbles": COBBLE, "asphalt": (90, 94, 94),
    "grass": (105, 125, 60), "flowerbed": (110, 160, 50),
    "earth": (95, 75, 60), "sand": (200, 168, 125),
    "water": (65, 145, 185), "slabs": (170, 170, 165),
    "rust": (150, 92, 70), "enamel": (22, 85, 125),
    # Of what grows.
    "herbs": (60, 140, 40), "red_bloom": (225, 45, 30),
    "yellow_bloom": (245, 215, 50), "sky_bloom": (165, 205, 235),
    "leaves": (66, 98, 26), "needles": (55, 95, 36), "hedge": (50, 100, 40),
    "beech": (75, 149, 35), "lime": (104, 144, 46), "yew": (23, 112, 21),
    "acacia": (30, 84, 14), "cypress": (78, 142, 50), "thuja": (75, 112, 50),
    "oak": (101, 126, 20), "willow": (142, 172, 20), "birch": (133, 168, 102),
    "spruce": (65, 127, 72), "autumn": (180, 88, 30),
    "larch": (125, 108, 20),
    "copper": (55, 42, 32), "plum": (90, 25, 60), "palm": (58, 112, 62)}


class Plot:
    """The square a building stands on, in a model, and its `paints`."""

    def __init__(self, model, fr: Frame, paints: dict, parts: dict, lit):
        self.model, self.fr, self.paints, self.lit = model, fr, paints, lit
        self.parts = parts
        self.bodies = []
        self.layer = self.shrink = 0

    def colour(self, name) -> tuple:
        while isinstance(name, str):
            name = (PAINTS | self.paints)[name]
        return tuple(name)

    def glass(self, name, lit=None):
        """What to paint for a pane, a share of which is `lit`.  If nothing
        is said, what is painted "glass", or in a colour that shines, is lit
        like the windows of the whole building; if nothing is said of them
        either, `MOST` in such a colour are.  A pane in any other paint is
        dark."""
        shine = nearest(self.colour(name))
        shines = shine == self.colour(name)
        if lit is None:
            lit = self.lit if shines or name == "glass" else 0
        if lit is None:
            lit = MOST if shines else 0
        return SomeLit(lit, unlit(self.paint(name, wall=True)), shine)

    def paint(self, name, wall=False):
        """What to paint for it, on a `wall` or on what lies flatter.  In
        the colour of a window only what is said to be "glass" shines at
        night."""
        name, glass = self.colour(name), name == "glass"
        if name in SPECIAL and name not in GREYS:
            return name if glass else unlit(name)
        r, g, b = (int(v * WHITEST / 255) if wall else v for v in name)
        # The grain of a pure grey would hit that of a lit window.
        return r, g, max(0, b - 2) if r == g == b else b

    def laid(self, how):
        """The shader of what lies flat, one of the `DECKS`."""
        return DECKS[how]

    def spots(self, at, wide=0, deep=0):
        """`[right, front]` of each `at`, of something so `wide` and `deep`
        that keeps a little off the edges of the plot."""
        if isinstance(at, str):
            a, b = HALF - 2 - wide / 2, HALF - 2 - deep / 2
            words = at.split()
            return [[a * (("right" in words) - ("left" in words)),
                     b * (("front" in words) - ("back" in words))]]
        if isinstance(at[0], (int, float)):
            return [at]
        return [q for one in at for q in self.spots(one, wide, deep)]

    def boxes(self, at, wide, deep):
        """`[a0, a1, b0, b1]` of what is so large, at each `at`."""
        for a, b in self.spots(at, wide, deep):
            yield [a - wide / 2, a + wide / 2, b - deep / 2, b + deep / 2]

    def foot(self, foot=0, on=None):
        """How high up something stands."""
        under = each_body(self, **words(self.parts[on]))[0].top if on else 0
        return under + foot

    def plan(self, a0, a1, b0, b1):
        """As `solids.add_block` takes it."""
        return b0 * PX, b1 * PX, a0 * PX, a1 * PX

    def block(self, a0, a1, b0, b1, z0, z1, paint, **how):
        add_block(self.model, self.fr, *self.plan(a0, a1, b0, b1), z0 * UP,
                  z1 * UP, self.paint(paint, wall=True), **how)


# --- On the ground -----------------------------------------------------------

ICE = 176, 192, 200


def flowery(fr: Frame, colour):
    """Grass with a flower here and there."""
    return flowers(colour, *BLOOMS, share=0.07)


def frozen(fr: Frame, colour):
    """Water, under ice in winter, on which the wind leaves some snow."""
    shader = water(fr, colour)

    def ice(wx, wy, sx, sy, wz):
        rgb, keep = shader(wx, wy, sx, sy, wz)
        rgb = 0.35 * rgb + 0.65 * np.array(ICE)
        rgb[drift(2 * wx, 2 * wy) > 0.1] = SNOW
        return rgb, keep
    shader.winter = ice
    return shader


def ploughed(fr: Frame, colour):
    """Earth that no snow stays on."""
    return thawed(yard(fr, colour), lambda wx, *_: np.ones(len(wx)))


cobbled = "cobbles", cobbles, True
paved = "asphalt", yard, True
grassy = "grass", partial(yard, grain=0.35), False
bare = "earth", yard, False
GROUND = {          # its paint, how it looks, and whether it is paving
    "cobbles": cobbled, "path": cobbled, "asphalt": paved, "yard": paved,
    "slabs": ("slabs", yard, True), "grass": grassy, "lawn": grassy,
    "flowerbed": ("flowerbed", flowery, False),
    "earth": bare, "field": ("earth", ploughed, False), "bed": bare,
    "sand": ("sand", yard, False),
    "pool": ("water", frozen, False)}
# How the flat top of a body looks.
DECKS = {"gravel": gravel, "flags": flags, "smooth": smooth,
         **{kind: look for kind, (_, look, _) in GROUND.items()}}


def area(plot: Plot, kind, *, at=(0, 0), wide=63, deep=63, paint=None,
         kerb=None):
    """Ground of its own `paint`, over what is under it, with a `kerb` of
    another round it."""
    if kerb:
        area(plot, "slabs", at=plot.spots(at, wide, deep), wide=wide + 2,
             deep=deep + 2, paint=kerb)
    for box in plot.boxes(at, wide, deep):
        plot.layer += 1
        lay(plot, kind, plot.plan(*box), paint)


def lay(plot: Plot, kind, plan, paint=None, layer="back"):
    """Ground of that `kind`, over what is under it."""
    usual, look, _ = GROUND[kind]
    paint = plot.paint(paint or usual)
    add_block(plot.model, plot.fr, *plan, 0.0, 0.01 + 4e-4 * plot.layer,
              paint, layer, top_shader=look(plot.fr, paint))


def whole(plot: Plot, kind):
    """The ground of the whole plot.  Paving goes on to the edges of the hex,
    where the neighbours' goes on; a garden or a field ends where the
    original's does."""
    if GROUND[kind][2]:
        plot.layer += 1
        lay(plot, kind, (-PLOT, PLOT, -PLOT, PLOT))
        lay(plot, kind, (-1.0, 1.0, -1.0, 1.0), layer=APRON)
    else:
        area(plot, kind)


# What a wall or a crate is `laid` of.
WALLING = {"bricks": bricks, "stones": blocks, "boards": boards,
           "planks": partial(sheeting, pitch=3 * PX)}


def edges(plot: Plot, thick, *, at=(0, 0), wide=63, deep=63, sides=SIDES,
          gate=(None, 0)):
    """`[a0, a1, b0, b1]` of what runs, so `thick`, along each of the `sides`
    of an area, with a `gate` in one of them, `[side, place]`."""
    for (a, b), side in product(plot.spots(at, wide, deep), sides):
        across = side in ("front", "back")
        out = (deep if across else wide) / 2 - thick / 2
        mid = (b if across else a) + out * (1 if side in ("front", "right")
                                            else -1)
        half, on = (wide / 2, a) if across else (deep / 2, b)
        for u0, u1 in [(-half, half)] if side != gate[0] else [
                (-half, gate[1] - 4), (gate[1] + 4, half)]:
            along, over = (on + u0, on + u1), (mid - thick / 2,
                                               mid + thick / 2)
            yield [*along, *over] if across else [*over, *along]


def hedge(plot: Plot, kind, *, high, paint="hedge", **where):
    """Round an area (`edges`)."""
    for box in edges(plot, 3, **where):
        clip(plot, box, high, paint)


def wall(plot: Plot, kind, *, high, paint="white", laid=None, **where):
    """Round an area (`edges`), maybe `laid` of something."""
    paint = plot.paint(paint)
    for box in edges(plot, 1, **where):
        add_block(plot.model, plot.fr, *plot.plan(*box), 0.0, high * UP, paint,
                  side_shader=laid and WALLING[laid](plot.fr, paint))


APART = 0.045 / PX      # palings, if not said


def fence(plot: Plot, kind, *, high, paint="white", apart=APART, **where):
    """Palings, so far `apart`, round an area (`edges`)."""
    for a0, a1, b0, b1 in edges(plot, 1, **where):
        # From the middle of one corner post to that of the next.
        palings(plot, kind, at=[a0 + 0.5, b0 + 0.5],
                ends=[[a1 - 0.5, b1 - 0.5]], high=high, paint=paint,
                apart=apart)


def clip(plot: Plot, box, high, paint):
    """A hedge."""
    paint = plot.paint(paint)
    leaves = clipped(paint, 0.05)
    add_block(plot.model, plot.fr, *plot.plan(*box), 0.0, high * UP, paint,
              side_shader=leaves, top_shader=leaves)


def palings(plot: Plot, kind, *, at, ends, paint="wood", apart=APART, **k):
    """A straight fence from each `at` to its place among the `ends`."""
    for one, end in zip(plot.spots(at), plot.spots(ends)):
        thing(plot, "fence", at=one, ends=[end], paint=paint,
              apart=apart, **k)


def struts(plot: Plot, kind, *, at, ends, **k):
    """A straight bar from each `at` to its place among the `ends`."""
    for one, end in zip(plot.spots(at), plot.spots(ends)):
        thing(plot, "piping", at=one, ends=[end], **k)


closed = partial(tree, foot=0.1, evergreen=True)
loose = partial(tree, foot=0.1, airy=True)      # the sky between its leaves
# How wide for their height, their leaves, and how they grow.
TREES = {"tree": (0.6, "leaves", forked),
         "acacia": (0.7, "acacia", partial(loose, outline=FAN, foot=0.4)),
         "bare": (0.6, "leaves", partial(tree, foot=0.35, bare=True)),
         "bush": (0.8, "leaves", closed),
         "fir": (0.4, "needles", fir),
         "larch": (0.4, "larch", partial(loose, outline=SKIRTS)),
         "pine": (0.35, "needles", partial(loose, foot=0.45, evergreen=True,
                                           bark=(190, 92, 40))),
         "cypress": (0.25, "cypress", cypress),
         "thuja": (0.34, "thuja", thuja),
         "birch": (0.35, "birch", loose),
         "palm": (0.6, "palm", palm)}


def trees(plot: Plot, kind, *, at, high, wide=None, paint=None, **foot):
    share, leaves, grow = TREES[kind]
    wide = wide or share * high
    for a, b in plot.spots(at, wide, wide):
        grow(plot.model, plot.fr, b * PX, a * PX, high * UP, wide / 2 * PX,
             plot.paint(paint or leaves), z=plot.foot(**foot) * UP)


TURNS = {"front": 0, "right": 90, "back": 180, "left": 270}


def turn(facing) -> float:
    """Of what is `facing` a side, or so many degrees from the front."""
    return TURNS.get(facing, facing)


def cars(plot: Plot, kind, *, at, paint=None, paints=(), facing="front",
         type="saloon", top=None, foot=0, long=21):
    """One at each `at`, so `long`, their bonnets to the side they are
    `facing`, in the `paints` by turns, their roofs maybe in the paint
    `top`."""
    paints = paints or [paint]
    for i, (a, b) in enumerate(plot.spots(at, 12, 12)):
        car = Model()
        motorcar(car, plot.fr, b * PX, a * PX,
                 plot.paint(paints[i % len(paints)]), a=turn(facing),
                 kind=type, hood=top and plot.paint(top))
        plot.model.add(car.scaled(
            long / 21, plot.fr.world(b * PX, a * PX, 0.0)[:2], foot * UP))


def tractor(plot: Plot, kind, *, at, paint, cab=None, facing="front",
            long=20):
    """One at each `at`, so `long`, maybe with a `cab`, its roof in that
    paint."""
    for a, b in plot.spots(at):
        one = Model()
        farm_tractor(one, plot.fr, b * PX, a * PX, plot.paint(paint),
                     plot.paint("rust"), a=turn(facing),
                     cab=cab and plot.paint(cab))
        plot.model.add(one.scaled(
            long / 20, plot.fr.world(b * PX, a * PX, 0.0)[:2]))


# --- Things ------------------------------------------------------------------

# Snow lies on them.
SNOWY = {"tank", "table", "awning", "stone_table", "boulder", "bench",
         "bridge", "silo", "turned", "fan", "ball", "dome", "water_tower",
         "walk"}
# What the words of a thing measure; the others are taken as they are.
UNITS = {**dict.fromkeys(("high", "rise", "floor", "hook"), UP),
         **dict.fromkeys(("wide", "deep", "long", "apart", "jib", "back",
                          "head", "bonnet"), PX)}
PAINTED = {"paint", "stain", "cap", "legs", "post", "water", "cab", "load",
           "hair", "rail", "top", "seam", "star", "belt",
           "stripe"}


def told(plot: Plot, word, v):
    """What `word = v` in a description means to one of `city_things`."""
    if word in UNITS:
        return v * UNITS[word]
    if word in PAINTED:
        return plot.paint(v)
    if word == "paints":
        return [plot.paint(p) for p in v]
    if word == "facing":
        return turn(v)
    if word == "ends":      # the other places it goes to
        return [(b * PX, a * PX, *(z * UP for z in up)) for a, b, *up in v]
    if word == "profile":
        return [(wide * PX, high * UP) for wide, high in v]
    return v


def thing(plot: Plot, kind, *, at, foot=0, on=None, **k):
    """One of `city_things` at each `at`."""
    draw = city_things.KINDS[kind]
    if kind not in SNOWY:
        draw = kept_clear(draw)
    how = {word: told(plot, word, v) for word, v in k.items()}
    for a, b in plot.spots(at):
        draw(plot.model, plot.fr, (b * PX, a * PX), plot.foot(foot, on) * UP,
             **how)


def parasols(plot: Plot, kind, *, at, paints, **foot):
    """Striped in the two `paints`, each over a table."""
    for a, b in plot.spots(at):
        shade = Model()
        parasol(shade, plot.fr, b * PX, a * PX,
                [plot.paint(p) for p in paints], r=6.5 * PX, h=8 * UP)
        plot.model.add(shade.scaled(1.0, up=plot.foot(**foot) * UP))


def lamps(plot: Plot, kind, *, at, high=15, shade=None):
    """In the street, `high`, some under a wide enamelled `shade`."""
    for a, b in plot.spots(at):
        for r, z0, z1, paint in ((0.25, 0, high, "iron"),
                                 (0.75, high, high + 2, "lamp"),
                                 (1.5 if shade else 1, high + 2, high + 3,
                                  shade or "iron")):
            plot.block(a - r, a + r, b - r, b + r, z0, z1, paint)


# Of the thin parts, in pixels of pak128, which are a quarter larger than
# those of the hexes: a thinner one would fall between them.
THICK = {"thin": 0.85, "usual": 1, "stout": 2}


def block(plot: Plot, kind, *, at, wide=None, deep=None, high=None,
          thick="usual", paint="stone", laid=None, **foot):
    """A post, a beam, a slab, from `foot` up, maybe `laid` like a wall.  It
    is as deep as `wide`, unless it is a beam or a panel, which are long;
    any other length not said is its thickness, one of `THICK`.  A post that
    says neither is round, as thick from every side."""
    thick, z = THICK[thick], plot.foot(**foot)
    if kind == "post" and not (wide or deep):
        return thing(plot, kind, at=at, foot=z, wide=thick, high=high,
                     paint=paint)
    square = wide if kind not in ("beam", "panel") else None
    wide, deep, high = wide or thick, deep or square or thick, high or thick
    look = laid and WALLING[laid](plot.fr, plot.paint(paint, wall=True))
    for box in plot.boxes(at, wide, deep):
        plot.block(*box, z, z + high, paint, side_shader=look,
                   top_shader=look)


def shrub(plot: Plot, kind, *, at, wide, deep, high, paint="hedge"):
    """Clipped to a block."""
    for box in plot.boxes(at, wide, deep):
        clip(plot, box, high, paint)


def planted(plot: Plot, kind, *, at, wide, deep, high=4, paint="herbs",
            blooms=BLOSSOM, **foot):
    """Flowers, `high`, their `blooms` in several paints among the leaves, some
    on stalks over them."""
    paints, z = [*map(plot.paint, (paint, *blooms))], plot.foot(**foot)
    for look in flowers(*paints), stalks(*paints):
        for box in plot.boxes(at, wide, deep):
            plot.block(*box, z, z + high / 2, paint, side_shader=look,
                       top_shader=look)
        z += high / 2


WALLS = {"front": "s", "back": "back s", "right": "back p", "left": "p"}


def sign(plot: Plot, kind, *, at, side, text, low, high, wide, paint,
         board=None, down=False, lit=False, askew=0):
    """The `text`, on a wall that faces a `side`, turned so many degrees
    `askew`, or on a `board`, its middle `at` and its foot `low`; or written
    `down`.  A `lit` one is as bright on a wall in the shade."""
    s, p, low, high = at[1] * PX, at[0] * PX, low * UP, high * UP
    fr = plot.fr
    if askew:
        fr, s, p = along(fr, s, p, askew), 0, 0
    wall, mid = (s, p) if side in ROWS["faces"] else (p, s)
    if down:
        # The widest letter fills the board, and all of them its height.
        lines, high = list(text), high / len(text)
        dot = wide * PX / (max(text_width(c, 1.0) for c in lines) + 2)
        tall = (high / dot - 1.4) / 7
    else:
        # Letters a third taller than drawn still read as the same word.
        lines, tall = [text], 1.05
        dot = min(1.3 * high / 7.35, wide * PX / text_width(text, 1.0))
    for i, line in enumerate(reversed(lines)):
        wall_sign(plot.model, fr, line, WALLS[side], wall, mid,
                  low + high * i, dot=dot, ink=plot.paint(paint),
                  board=board and plot.paint(board), off=0.012, pad=1,
                  tall=tall, material=LIT if lit else None)


# --- Of bodies ---------------------------------------------------------------

def porch(plot: Plot, kind, *, at, wide, deep, high, low=0, posts=3,
          paint="wood", floor=None, deck=None, **roof):
    """A roof `high` up on posts, two at the back and `posts` in front, over a
    floor at `low` with a rail round it."""
    for a0, a1, b0, b1 in plot.boxes(at, wide, deep):
        front = [(a0 + 1 + (wide - 2) * i / (posts - 1), b1 - 1)
                 for i in range(posts)]
        for p, q in [*front, (a0 + 1, b0 + 1), (a1 - 1, b0 + 1)]:
            plot.block(p - 0.8, p + 0.8, q - 0.8, q + 0.8, 0, high, paint)
        if low:
            plot.block(a0, a1, b0, b1, 0, low, floor or paint)
            for span in ((a0, a1, b1 - 1.5, b1 - 0.5), (a0, a0 + 1, b0, b1),
                         (a1 - 1, a1, b0, b1)):
                plot.block(*span, low + 4, low + 5, paint)
        bodies(plot, kind, at=[(a0 + a1) / 2, (b0 + b1) / 2],
               wide=wide, deep=deep, foot=high,
               high=1.5, paint=paint, deck=deck or paint, **roof)


def steps(plot: Plot, kind, *, at, wide, deep, high, side="back",
          paint="slabs"):
    """Up to `high`, towards the `side` behind them."""
    n = max(1, round(high / 1.7))
    edge = {"back": 3, "front": 2, "left": 1, "right": 0}[side]
    for box in plot.boxes(at, wide, deep):
        for i in range(n):
            step, long = list(box), (wide if edge < 2 else deep) * i / n
            step[edge] += long if edge % 2 == 0 else -long
            plot.block(*step, 0, high * (i + 1) / n, paint)


KINDS = {**dict.fromkeys(city_things.KINDS, thing),
         **dict.fromkeys(GROUND, area), **dict.fromkeys(TREES, trees),
         **dict.fromkeys(("block", "post", "beam", "slab", "panel", "step"),
                         block),
         "shrub": shrub, "flowers": planted, "sign": sign, "palings": palings,
         "struts": struts, "fence": fence, "hedge": hedge, "wall": wall,
         "cars": cars, "car": cars, "tractor": tractor, "parasols": parasols,
         "lamps": lamps, "porch": porch, "steps": steps}


def words(k: dict) -> dict:
    """What is said of a part, but for its kind."""
    return {word: v for word, v in k.items() if word != "kind"}


def feet(k):
    """The part once for each `foot` it stands at."""
    foot = k.get("foot")
    return [k | {"foot": z} for z in foot] if isinstance(foot, list) else [k]


def built(model, fr: Frame, *, facing="front", ground=None, paints={},
          lit=None, **parts) -> None:
    """All `parts` of a building on the plot of `fr`, its front on the side
    it is `facing`, the "front" at `+s`.  At night a share of its windows is
    `lit` (`Plot.glass`)."""
    u = [fr.u, fr.v, (-fr.u[0], -fr.u[1]), (-fr.v[0], -fr.v[1])]
    plot = Plot(model, Frame(u[SIDES.index(facing)], fr.origin), paints, parts,
                lit)
    some = [(k.get("kind", stem(name, KINDS)), words(one))
            for name, k in parts.items() for one in feet(k)]
    plot.bodies = [body for kind, k in some if kind not in KINDS
                   for body in each_body(plot, **k)]
    if ground:
        whole(plot, ground)
    # What lies on the ground, then what stands on it.
    for kind, k in sorted(some, key=lambda part: part[0] not in GROUND):
        KINDS.get(kind, bodies)(plot, kind, **k)
