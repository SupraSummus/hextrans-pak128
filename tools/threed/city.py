"""City buildings for the hex grid, one tile each, and their bake.

pak128 has well over a thousand city buildings, each a hand-drawn square
sprite.  The `specs.json` beside a scene says of each what a person would:
what it stands on, of which bodies it is made, how many windows are in a row
and what stands around.  `measured` builds the model of one.  Of a spec

    grounds   what is laid under it, a later one under an earlier: the `plan`
              `(s0, s1, p0, p1)`, `colour`, `z`, and `laid` with one of
              `GROUNDS`, by default cobbles if it is grey, else grass or
              soil.  `fence` `(h, colour)` goes round it, `hedge` makes it one
              of that height, and `bare` keeps the winter off
    bodies    the buildings, drawn in the colours of `paint` and with as many
              `storeys` as the spec says (`city_bodies.py`); the name of
              another spec instead for those of that one, or
              `[name, n, ...]` for its first `n` and more, `at` another
              place and at a quarter `turn`
    things    cranes, statues, tanks (`city_things.py`)
    trees, cars, signs     `signs` with the words of the original
    views     the layouts of the original it is compared with

Lengths but those of bodies are in sides of the square tile, `s` counted from
its middle to the front, that layout 0 has to the S, and `p` to the right of
one looking at it.

A city building turns to face its road on any of the six hex sides:
`stadt_t::orient_city_building` uses layouts 0..5 of an 8-layout
building as S, SE, N, NW, NE, SW (`ribi_t::layout_to_ribi`).  The
bake renders those six and points layouts 6 and 7 at 0 and 1.
Season 1, where the `.dat` has one, is winter: snow on the roofs and
the ground.
"""
from __future__ import annotations

import argparse
import functools
import re
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image

from . import city_specs, jobs
from .bespoke import bake_atlas
from .building import composite, ground_cell, render_tiles
from .building_kit import AMBIENT, APRON, FACES, rewrite_images
from .city_bodies import add_bodies
from .city_things import thing
from .hex_synth import HexGeom
from .plot import PLOT, wall_sign
from .props import motorcar, text_width
from .render import Model
from .shaders import plaster
from .special_colours import SHOWN
from .square_diff import View
from .solids import Frame, add_block
from .snow import SNOW, drift, kept_clear, sweep, under_snow
from .textures import clipped, cobbles, water, yard
from .trees import BARK, BROAD, SKIRTS, SPINDLE, forked, tree
from .way import edge_frame


TILE = 2 * PLOT     # what a side of pak128's square tile becomes
FENCE = 0.018       # how thick one is, and
HEDGE = 0.05        # a hedge
ICE = 176, 192, 200
SNOWY = (           # things snow lies on
    "tank", "table", "awning", "statue", "boulder", "bench", "bridge", "silo",
    "water_tower")
RED_BARK = (190, 92, 40)     # of a pine


def leafy(rgb) -> bool:
    """Green, and not the yellow of paint."""
    r, g, b = rgb
    return g > 0.9 * r and b < 0.75 * g and r < 205


def paved(rgb) -> bool:
    """And not grass, earth, sand or water."""
    return not leafy(rgb) and max(rgb) < 1.3 * min(rgb)


def pool(fr: Frame, colour):
    """Water, under ice in winter, on which the wind leaves some snow."""
    shader = water(fr, colour)

    def ice(wx, wy, sx, sy):
        rgb, keep = shader(wx, wy, sx, sy)
        rgb = 0.35 * rgb + 0.65 * np.array(ICE)
        rgb[drift(2 * wx, 2 * wy) > 0.1] = SNOW
        return rgb, keep
    shader.winter = ice
    return shader


GROUNDS = {         # how it looks, and whether it is paving
    "cobbles": (partial(cobbles, pixel=TILE / 64), True),
    "asphalt": (yard, True),
    "dirt": (yard, False),
    "grass": (partial(yard, grain=0.35), False),
    "water": (pool, False)}


def lay(model, fr: Frame, plan, z, colour, laid=None, closed=False):
    """Ground of `colour`, `laid` with one of the `GROUNDS` or with what its
    colour says.  Paving that fills the plot goes on to the edges of the
    hex, where the neighbours' goes on, unless a fence has it `closed`; a
    garden or a field ends where the original's does."""
    look, paving = GROUNDS[laid or ("cobbles" if paved(colour) else "grass")]
    plans = [(plan, "back")]
    if paving and not closed and \
            min(plan[1], -plan[0], plan[3], -plan[2]) > 0.93 * PLOT:
        plans = [((-e, e, -e, e), layer) for e, layer in (
            (PLOT, "back"), (1.0, APRON))]
    for plan, layer in plans:
        add_block(model, fr, *plan, 0.0, z, colour, layer,
                  top_shader=look(fr, colour))


def measured(spec: dict, fr: Frame, snow: bool = False) -> Model:
    """The building of a `spec`."""
    model = Model()
    for i, g in enumerate(spec.get("grounds", ())):
        # Where two overlap, the first is seen.
        n = len(model.quads)
        s0, s1, p0, p1 = plan = [TILE * v + d * i for v, d in zip(
            g["plan"], (4e-4, -4e-4, 4e-4, -4e-4))]
        if "hedge" in g:
            _hedge(model, fr, plan, TILE * g["hedge"] - 4e-4 * i, g["colour"])
            continue
        if "fence" in g:
            _fence(model, fr, plan, **g["fence"])
        if "colour" in g:
            lay(model, fr, plan, max(TILE * g.get("z", 0), 0.012) - 4e-4 * i,
                g["colour"], g.get("laid"), closed="fence" in g)
        if "bare" in g:
            sweep(model, n)
    if "bodies" in spec:
        add_bodies(model, fr, spec)
    for t in spec["trees"]:
        _tree(model, fr, t)
    for c in spec.get("cars", ()):
        _car(model, fr, c)
    for t in spec.get("signs", ()):
        _sign(model, fr, t)
    bare = any("bare" in g for g in spec.get("grounds", ()))
    for t in spec.get("things", ()):
        if snow and t["kind"] == "crop" and not bare:
            continue
        (thing if t["kind"] in SNOWY else kept_clear(thing))(
            model, fr, t, TILE)
    return under_snow(model) if snow else model


# The frames of a building that faces the square roads.
SQUARE = [Frame(u) for u in ((0, -1), (1, 0), (0, 1), (-1, 0))]


def square_view(path: str, spec: dict, view: int, build=measured,
                ambient=AMBIENT) -> View:
    """The model over the original's layout `view`, a quarter turn
    from the one before."""
    return View(path, partial(build, spec, SQUARE[view]), 0.0, TILE, view,
                ambient=ambient)


def _add(model, part: Model, up=0.0):
    """`part` in the model, raised by `up`."""
    base = len(model.verts)
    model.verts.extend((x, y, z + up) for x, y, z in part.verts)
    model.quads.extend((*(base + i for i in q[:4]), *q[4:])
                       for q in part.quads)


def _scaled(centre, k):
    """Bigger by `k` about `centre`, there and back (`Model.moved`)."""
    def by(k):
        return lambda v: tuple(c + k * (x - c) for c, x in zip(centre, v))
    return by(k), by(1 / k)


def _car(model, fr: Frame, c: dict):
    """A parked car; `turn` is where its bonnet points, 0 to the front
    and 90 to `p`.  One that pak128 drew larger has a `size`."""
    car, at = Model(), [TILE * v for v in c["at"]]
    motorcar(car, fr, *at, c["colour"],
             a=c["turn"], kind=c.get("kind", "saloon"), hood=c.get("hood"))
    if "size" in c:
        car = car.moved(*_scaled(fr.world(*at, 0.0), c["size"]))
    _add(model, car, TILE * c.get("z", 0.0))


WALLS = {"S": "s", "N": "back s", "E": "back p", "W": "p"}


def _sign(model, fr: Frame, t: dict):
    """The words of the original on a wall or, with `board`, on a board;
    `down` writes them from the top down, `post` stands them on one."""
    s, p, z, w, h = (TILE * t[k] for k in ("s", "p", "z", "w", "h"))
    side, text, board = t["side"], t["text"], t.get("board")
    wall, at = (s, p) if side in "SN" else (p, s)
    if t.get("post"):
        add_block(model, fr, s - 0.045, s - 0.015, p - 0.015, p + 0.015,
                  0.0, z, (120, 120, 124))
    if t.get("down"):
        lines, h = list(text), h / len(text)
        dot = min(h / 8.5, w / 4)
    else:
        # Letters a third taller than drawn still read as the same word.
        lines, dot = [text], min(1.3 * h / 7.35, w / text_width(text, 1.0))
    for k, line in enumerate(lines):
        wall_sign(model, fr, line, WALLS[side], wall, at,
                  z + h * (len(lines) - 1 - k), dot=dot, ink=t["ink"],
                  board=board, off=0.012, pad=1)


def _hedge(model, fr: Frame, plan, z, colour):
    leaves = clipped(colour, 0.05)
    add_block(model, fr, *plan, 0.0, z, colour, side_shader=leaves,
              top_shader=leaves)


def _fence(model, fr: Frame, plan, h, colour, pitch=None, rails=None):
    """Round a yard: a wall, a hedge if it is green, or with a `pitch` posts
    that far apart and two rails, or wires of a colour of their own."""
    s0, s1, p0, p1 = plan
    h *= TILE
    green = leafy(colour)
    w = TILE * (HEDGE if green else FENCE)
    for strip in ((s0, s0 + w, p0, p1), (s1 - w, s1, p0, p1),
                  (s0, s1, p0, p0 + w), (s0, s1, p1 - w, p1)):
        if pitch:
            _picket(model, fr, strip, h, colour, pitch * TILE, rails)
        elif green:
            _hedge(model, fr, strip, h, colour)
        else:
            add_block(model, fr, *strip, 0.0, h, colour,
                      side_shader=plaster(colour))


def _picket(model, fr: Frame, strip, z, colour, pitch, rails):
    s0, s1, p0, p1 = strip
    # A square post, so that one sees through from any side.
    slim = max(0.0, min(s1 - s0, p1 - p0) - 0.3 * pitch) / 2
    s0, s1, p0, p1 = strip = s0 + slim, s1 - slim, p0 + slim, p1 - slim
    for k in (0.45, 0.85):
        add_block(model, fr, *strip, k * z - 0.008, k * z + 0.008,
                  rails or colour)
    n = max(1, round(max(s1 - s0, p1 - p0) / pitch))
    w = min(s1 - s0, p1 - p0) / 2
    for i in range(n + 1):
        s, p = s0 + w + (s1 - s0 - 2 * w) * i / n, \
            p0 + w + (p1 - p0 - 2 * w) * i / n
        add_block(model, fr, s - w, s + w, p - w, p + w, 0.0, z, colour)


def _tree(model, fr: Frame, t: dict):
    s, p, r, h = (TILE * v for v in (*t["at"], t["r"], t["h"]))
    pine, green = t["kind"] == "pine", t["kind"] != "tree"
    z = TILE * t.get("z", 0.0)
    if not green:       # a broad tree stands on its trunk, a bush does not
        forked(model, fr, s, p, h, r, t["colour"], z=z)
        return
    shape = {"fir": SKIRTS, "cypress": SPINDLE}.get(t["kind"], BROAD)
    tree(model, fr, s, p, h, r, t["colour"], shape, z=z,
         foot=0.45 if pine else 0.1, evergreen=True, airy=pine,
         bark=RED_BARK if pine else BARK)


# --- Bake ---------------------------------------------------------------------

def layout_face(layout: int) -> int:
    """The face a layout shows: 0..5 their own, 6 and 7 those of 0, 1."""
    return layout if layout < 6 else layout - 6


def bake_city(models: list[list[Model]], out_png: Path, layouts: int,
              ambient=AMBIENT) -> list[str]:
    """Write the atlas of a one-tile city building, `models[season][face]`
    over the six faces, a column per face and a row per season and
    height; return the `.dat` image lines for `layouts` layouts."""
    stacks = [[render_tiles(m, (1, 1), ambient=ambient, exact=SHOWN)[(0, 0)]
               for m in row]
              for row in models]
    heights = max(len(s) for row in stacks for s in row)
    blank = np.zeros_like(stacks[0][0][0])
    cells = {(season, z, face): s[z] if z < len(s) else blank
             for season, row in enumerate(stacks) for z in range(heights)
             for face, s in enumerate(row)}
    refs = dict(zip(cells, bake_atlas(out_png, cells.values(), len(FACES),
                                      palette=True)))
    return [f"BackImage[{layout}][0][0][{z}][0][{season}]="
            + refs[season, z, layout_face(layout)]
            for season, row in enumerate(stacks) for layout in range(layouts)
            for z in range(len(row[layout_face(layout)]))]


def city_buildings(dat: Path) -> list[dict[str, str]]:
    """The `key=value` fields of each building in `dat` (keys
    lower-case), with `seasons`: how many its images have."""
    out = []
    text = dat.read_text(errors="replace")
    for block in re.split(r"(?im)^\s*obj\s*=", text)[1:]:
        if not block.strip().lower().startswith("building"):
            continue
        f = {}
        for line in block.splitlines():
            m = re.match(r"^\s*([A-Za-z_]+)\s*=\s*(.*?)\s*$", line)
            if m:
                f.setdefault(m.group(1).lower(), m.group(2))
        keys = re.findall(r"(?im)^\s*backimage((?:\[\d+\])+)", block)
        f["seasons"] = str(1 + max((int(re.findall(r"\d+", k)[5])
                                     for k in keys if k.count("[") >= 6),
                                    default=0))
        out.append(f)
    return out


class Family:
    """The buildings of some folders of `cityhouses`, and the `specs` that
    say what each looks like, for `build` to make a model of; if not given,
    the `specs.json` beside their scene.  `ambient` is the light on a wall
    in the shade."""

    def __init__(self, scene: str, *folders: str, build=measured,
                 specs=None, ambient=AMBIENT):
        self.builder = build    # of a spec, a frame and the season
        self.ambient = ambient
        self.home = Path(scene).resolve().parent
        self.folders = [self.home.parent / f for f in folders]
        if specs:
            self.specs = specs

    def build(self, *args, **kw) -> Model:
        return self.builder(*args, **kw)

    @functools.cached_property
    def specs(self) -> dict[str, dict]:
        specs = city_specs.read(self.home / "specs.json")
        for spec in specs.values():
            # The same house in other colours, turned or higher, or as many
            # of its bodies as the number behind its name says.
            some = spec.get("bodies", ())
            if isinstance(some, str):
                spec["bodies"] = specs[some]["bodies"]
            elif some and isinstance(some[0], str):
                spec["bodies"] = specs[some[0]]["bodies"][:some[1]] + some[2:]
        return specs

    def buildings(self) -> list[tuple[Path, dict[str, str]]]:
        """Each building's `.dat` and its fields."""
        return [(dat, f) for folder in self.folders
                for dat in sorted(folder.glob("*.dat"))
                for f in city_buildings(dat)]

    def square_view(self, path: str, spec: dict, view: int) -> View:
        return square_view(path, spec, view, self.build, self.ambient)

    def square_views(self):
        """What `tools.threed.square_diff` compares: the views each spec
        was read from."""
        for dat, f in self.buildings():
            path = dat.relative_to(self.home.parents[1]) / f["name"]
            spec = self.specs[f["name"]]
            for view in spec["views"]:
                yield self.square_view(str(path), spec, view)

    def bake_one(self, dat: Path, f: dict[str, str]) -> None:
        models = [[self.build(self.specs[f["name"]], edge_frame(face), snow)
                   for face in FACES] for snow in range(int(f["seasons"]))]
        png = dat.with_name(f"{dat.stem}_hex.png")
        rewrite_images(dat, {f["name"]: bake_city(
            models, png, 8, self.ambient)})

    def preview(self, out: Path, count: int, start: int, snow: bool) -> None:
        """`count` buildings from `start`, each facing a different side."""
        grass = ground_cell(HexGeom())
        cells = [composite(render_tiles(
                     self.build(self.specs[f["name"]], edge_frame(FACES[k % 6]),
                                snow), (1, 1), ambient=self.ambient), grass)
                 for k, (_, f) in enumerate(
                     self.buildings()[start:start + count])]
        w = max(c.width for c in cells)
        h = max(c.height for c in cells)
        cols = 8
        sheet = Image.new("RGBA", (w * cols, h * -(-len(cells) // cols)))
        for k, c in enumerate(cells):
            sheet.alpha_composite(c, ((k % cols) * w,
                                      (k // cols) * h + h - c.height))
        sheet.save(out)

    def main(self) -> None:
        ap = argparse.ArgumentParser()
        ap.add_argument("--preview", type=Path,
                        help="write --count buildings from --start, each "
                             "facing a side, here instead of baking")
        ap.add_argument("--count", type=int, default=24)
        ap.add_argument("--start", type=int, default=0)
        ap.add_argument("--snow", action="store_true")
        a = ap.parse_args()
        if a.preview:
            self.preview(a.preview, a.count, a.start, a.snow)
            return
        jobs.each(self.bake_one, self.buildings())
        print(f"baked {len(self.buildings())} buildings")
