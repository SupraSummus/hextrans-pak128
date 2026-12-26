"""City buildings for the hex grid, one tile each, and their bake.

pak128 has well over a thousand city buildings, each a hand-drawn
square sprite.  `cityhouses/measure.py` reads a description of each off
its original, and a `Family` of them bakes in one pass: `measured`
builds the model of one.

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
import math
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
from .city_roofs import pitched
from .city_things import thing
from .hex_synth import HexGeom
from .plot import PLOT, wall_sign
from .props import motorcar, text_width
from .render import Model
from .shaders import grid_shader, plaster
from .square_diff import View
from .solids import Frame, add_block, add_face, add_frustum
from .snow import kept_clear, sweep, under_snow
from .textures import clipped, cobbles, felt, yard
from .trees import BARK, BROAD, SKIRTS, SPINDLE, forked, tree
from .way import edge_frame


# --- Measured buildings ---------------------------------------------------------

TILE = 2 * PLOT     # what a side of pak128's square tile becomes
LOW = 0.04          # a lower block is ground, not a building
SUNK = 0.03         # a roof behind a parapet, and the parapet's width
FENCE = 0.018       # how thick one is, and
HEDGE = 0.05        # a hedge
SNOWY = (           # things snow lies on
    "tank", "table", "awning", "statue", "boulder", "bench", "bridge", "silo",
    "water_tower")
RED_BARK = (190, 92, 40)     # of a pine
BEND = 0.05         # how near its ends a drum of a turned body bends


def leafy(rgb) -> bool:
    """Green, and not the yellow of paint."""
    r, g, b = rgb
    return g > 0.9 * r and b < 0.75 * g and r < 205


def paved(rgb) -> bool:
    """And not grass, earth, sand or water."""
    return not leafy(rgb) and max(rgb) < 1.3 * min(rgb)


GROUNDS = {         # how it looks, and whether it is paving
    "cobbles": (partial(cobbles, pixel=TILE / 64), True),
    "asphalt": (yard, True),
    "dirt": (yard, False),
    "grass": (partial(yard, grain=0.35), False)}


def lay(model, fr: Frame, plan, z, colour, laid=None, closed=False):
    """Ground of `colour`, `laid` with one of the `GROUNDS` or with what its
    colour says.  Paving that fills the plot goes on to the edges of the
    hex, where the neighbours' goes on, unless a fence has it `closed`; a
    garden or a field ends where the original's does."""
    look, paving = GROUNDS[laid or ("cobbles" if paved(colour) else "grass")]
    plans = [(plan, "back")]
    if paving and not closed and \
            min(plan[1], -plan[0], plan[3], -plan[2]) > 0.9 * PLOT:
        plans = [((-e, e, -e, e), layer) for e, layer in (
            (PLOT, "back"), (1.0, APRON))]
    for plan, layer in plans:
        add_block(model, fr, *plan, 0.0, z, colour, layer,
                  top_shader=look(fr, colour))


def hedge(block) -> bool:
    return "roof" not in block and "foot" not in block \
        and block["z"] < 0.4 and leafy(block["top"])


def _bare(b: dict) -> bool:
    """Whether no snow lies on the block: a `bare` one, steep glass or the
    open mouth of a cooling tower, a chimney or a pole."""
    w = b["plan"][1] - b["plan"][0]
    pole = b.get("roof") == "round" and w < 0.16 \
        and b["z"] - b.get("foot", 0.0) > 4 * w
    return pole or "bare" in b


def measured(spec: dict, fr: Frame, snow: bool = False) -> Model:
    """The building `spec` describes, as `cityhouses/measure.py` read it
    off the original."""
    model = Model()
    drums = {id(b): stack for stack in turned_bodies(spec["blocks"])
             for b in stack}
    for i, b in enumerate(spec["blocks"]):
        if id(b) in drums:
            if drums[id(b)][0] is b:
                _turned(model, fr, drums[id(b)])
            continue
        # Where two share a wall or a top, the first is seen.
        s0, s1, p0, p1 = (TILE * v + d * i for v, d in zip(
            b["plan"], (4e-4, -4e-4, 4e-4, -4e-4)))
        z = max(TILE * b["z"], 0.012) - 4e-4 * i
        fence = b.get("roof") == "fence"
        if fence:
            _fence(model, fr, b, (s0, s1, p0, p1), z)
            z = 0.012 - 4e-4 * i
            if b["top"] is None:    # the engine's own ground
                continue
        if fence or b["z"] <= LOW and "roof" not in b:
            lay(model, fr, (s0, s1, p0, p1), z, b["top"], b.get("laid"),
                closed=fence)
        else:
            beside = [_edges(o) for o in spec["blocks"] if o is not b
                      and o["z"] > b["z"] - SUNK]
            n = len(model.quads)
            _block(model, fr, b, (s0, s1, p0, p1), z, beside)
            if _bare(b):
                sweep(model, n)
    if "bodies" in spec:
        add_bodies(model, fr, spec)
    for t in spec["trees"]:
        _tree(model, fr, t)
    for c in spec.get("cars", ()):
        _car(model, fr, c)
    for t in spec.get("signs", ()):
        _sign(model, fr, t)
    for t in spec.get("things", ()):
        if snow and t["kind"] == "crop":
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


def _edges(b: dict) -> tuple[float, ...]:
    return tuple(TILE * v for v in b["plan"])


def _block(model, fr: Frame, b: dict, plan, z, beside):
    """A box and its roof; `beside` are the plans of the blocks as high."""
    s0, s1, p0, p1 = plan
    roof, wall = b.get("roof", "flat"), b["wall"]
    foot = TILE * b.get("foot", 0.0)
    colour = b["top"]
    if roof == "round":
        middle, r = ((s0 + s1) / 2, (p0 + p1) / 2), (s1 - s0) / 2
        add_frustum(model, fr, *middle, r, r, foot, z, wall, n=16,
                    side_shader=plaster(wall),
                    top_shader=felt(fr, colour))
        return
    if roof == "balcony":
        storey, w = TILE * b["rise"], 0.02
        floor = tuple(0.55 * c for c in wall)
        # No rail against the wall, which is on its long side to the middle.
        rails = {"S": (s1 - w, s1, p0, p1), "N": (s0, s0 + w, p0, p1),
                 "E": (s0, s1, p1 - w, p1), "W": (s0, s1, p0, p0 + w)}
        rails.pop(("N" if s0 + s1 > 0 else "S") if p1 - p0 > s1 - s0
                  else "W" if p0 + p1 > 0 else "E")
        while z > storey:
            low = z - 0.45 * storey
            add_block(model, fr, *plan, low, low + w, floor, side_color=wall)
            for rail in rails.values():
                add_block(model, fr, *rail, low + w, z, wall)
            z -= storey
        return
    if "deck" in b:
        foot = TILE * b["deck"][0]
        _decks(model, fr, b, plan, foot, z)
        if foot < 0.1:
            return
        z = foot
        b = {k: v for k, v in b.items() if k != "parapet"}
        foot = TILE * b.get("foot", 0.0)
    leaves = hedge(b) and clipped(b["top"], 0.05)
    corners = {"S": ((s1, p0), (s1, p1)), "E": ((s1, p1), (s0, p1)),
               "N": ((s0, p1), (s0, p0)), "W": ((s0, p0), (s1, p0))}
    if "parapet" in b:
        z -= TILE * SUNK
        for side in corners:
            _parapet(model, fr, side, plan, z, b, beside)
    inside = fr.world((s0 + s1) / 2, (p0 + p1) / 2, z / 2)
    for side, (c, d) in corners.items():
        add_face(model, [fr.world(*c, foot), fr.world(*d, foot),
                         fr.world(*d, z), fr.world(*c, z)], wall, outward=inside,
                 shader=leaves or _wall(fr, c, d, b, side))
    if roof == "flat":
        add_face(model, [fr.world(*c, z) for c, _ in corners.values()],
                 colour, outward=inside,
                 shader=leaves or felt(fr, colour))
        return
    pitched(model, fr, b, plan, z, z + TILE * b["rise"], wall, colour, TILE)


def _decks(model, fr: Frame, b: dict, plan, foot, top):
    """The open storeys of a parking house from `foot` up to its roof at
    `top`, as high as `deck` says: floors with a parapet, on columns."""
    s0, s1, p0, p1 = plan
    storey, w, wall = TILE * b["deck"][1], 0.035, b["wall"]
    n = round((top - foot) / storey)
    edges = ((s1 - w, s1, p0, p1), (s0, s0 + w, p0, p1),
             (s0, s1, p1 - w, p1), (s0, s1, p0, p0 + w))
    for k in range(n + 1):
        z = foot + k * storey
        add_block(model, fr, *plan, max(z - 0.03, 0.0), z + 4e-3, b["top"],
                  side_color=wall, top_shader=felt(fr, b["top"]))
        for edge in edges:
            add_block(model, fr, *edge, max(z - 0.03, 0.0), z + 0.24 * storey,
                      wall, side_shader=plaster(wall))
    spots = {(s, p) for i in range(4) for s, p in (
        (s0 + (s1 - s0) * i / 3, p0), (s0 + (s1 - s0) * i / 3, p1),
        (s0, p0 + (p1 - p0) * i / 3), (s1, p0 + (p1 - p0) * i / 3))}
    for s, p in sorted(spots):
        s, p = min(max(s, s0 + w), s1 - w), min(max(p, p0 + w), p1 - w)
        add_block(model, fr, s - w, s + w, p - w, p + w, foot, top, wall)


def turned_bodies(blocks: list[dict]) -> list[list[dict]]:
    """Each pile of three and more drums on one axis, from the ground up:
    a ball, a balloon, a cooling tower."""
    piles = []
    for b in sorted((b for b in blocks if b.get("roof") == "round"),
                    key=lambda b: b["z"]):
        for pile in piles:
            a = pile[-1]
            if abs(b.get("foot", 0.0) - a["z"]) < 0.02 and all(
                    abs(sum(b["plan"][k:k + 2]) - sum(a["plan"][k:k + 2]))
                    < 0.08 for k in (0, 2)):
                pile.append(b)
                break
        else:
            piles.append([b])
    return [p for p in piles if len(p) > 2]


def _turned(model, fr: Frame, drums: list[dict]):
    """A body of revolution through the drums: each is as wide as it says
    at its middle, a tall one between its ends."""
    s, p = (TILE * sum(drums[0]["plan"][k:k + 2]) / 2 for k in (0, 2))
    ring = []
    for b in drums:
        low, high = b.get("foot", 0.0), b["z"]
        r = (b["plan"][1] - b["plan"][0]) / 2
        inset = min(BEND, (high - low) / 2)
        ring += [(low + inset, r), (high - inset, r)]

    def end(z, near, next_):
        # A ball is rounder at its ends than straight on.
        (z0, r0), (z1, r1) = near, next_
        slope = (r0 ** 2 - r1 ** 2) / (z0 - z1)
        return z, math.sqrt(max(0.0, min(r0 ** 2, r0 ** 2 + slope * (z - z0))))
    ring = [end(drums[0].get("foot", 0.0), ring[1], ring[2]), *ring,
            end(drums[-1]["z"], ring[-2], ring[-3])]

    def r_at(z):
        return float(np.interp(z, *zip(*ring)))
    for k, b in enumerate(drums):
        low, high = b.get("foot", 0.0), b["z"]
        cuts = [low, *(z for z, _ in ring if low + 1e-3 < z < high - 1e-3),
                high]
        for z0, z1 in zip(cuts, cuts[1:]):
            if z1 - z0 < 2e-3:
                continue
            r0, r1 = r_at(z0), r_at(z1)
            add_frustum(model, fr, s, p, TILE * r0, TILE * r1, TILE * z0,
                        TILE * z1, b["wall"], n=20,
                        side_shader=plaster(b["wall"]),
                        top_shader=felt(fr, b["top"]))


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


def _fence(model, fr: Frame, b: dict, plan, z):
    """What stands round a yard: a hedge if it is green."""
    s0, s1, p0, p1 = plan
    green = leafy(b["wall"])
    w = TILE * (HEDGE if green else FENCE)
    shader = clipped(b["wall"], 0.05) if green \
        else plaster(b["wall"])
    for strip in ((s0, s0 + w, p0, p1), (s1 - w, s1, p0, p1),
                  (s0, s1, p0, p0 + w), (s0, s1, p1 - w, p1)):
        if "picket" in b:
            _picket(model, fr, strip, z, b["wall"], **b["picket"])
            continue
        add_block(model, fr, *strip, 0.0, z, b["wall"], side_shader=shader,
                  top_shader=shader if green else None)


def _picket(model, fr: Frame, strip, z, colour, pitch, rails=None):
    """A fence one sees through: two rails, or wires of a colour of their
    own, and a post every `pitch`."""
    s0, s1, p0, p1 = strip
    # A square post, so that one sees through from any side.
    slim = max(0.0, min(s1 - s0, p1 - p0) - 0.3 * pitch * TILE) / 2
    s0, s1, p0, p1 = strip = s0 + slim, s1 - slim, p0 + slim, p1 - slim
    for k in (0.45, 0.85):
        add_block(model, fr, *strip, k * z - 0.008, k * z + 0.008,
                  rails or colour)
    n = max(1, round(max(s1 - s0, p1 - p0) / TILE / pitch))
    w = min(s1 - s0, p1 - p0) / 2
    for i in range(n + 1):
        s, p = s0 + w + (s1 - s0 - 2 * w) * i / n, \
            p0 + w + (p1 - p0 - 2 * w) * i / n
        add_block(model, fr, s - w, s + w, p - w, p + w, 0.0, z, colour)


def _parapet(model, fr: Frame, side: str, plan, z, b: dict, beside):
    """The strip round a flat roof at `z` on one side, but not where the
    roof goes on in a block of `beside`."""
    s0, s1, p0, p1 = plan
    w = TILE * SUNK
    s0, s1 = {"S": (s1 - w, s1), "N": (s0, s0 + w)}.get(side, (s0, s1))
    p0, p1 = {"E": (p1 - w, p1), "W": (p0, p0 + w)}.get(side, (p0, p1))
    along_p = side in "SN"
    free = [(p0, p1) if along_p else (s0, s1)]
    for a0, a1, b0, b1 in beside:
        if not along_p:
            a0, a1, b0, b1, at = b0, b1, a0, a1, (p0 + p1) / 2
        else:
            at = (s0 + s1) / 2
        if a0 < at < a1:
            free = [q for c, d in free
                    for q in ((c, min(d, b0 + w)), (max(c, b1 - w), d))
                    if q[1] - q[0] > 0.01]
    for c, d in free:
        strip = (s0, s1, c, d) if along_p else (c, d, p0, p1)
        add_block(model, fr, *strip, z, z + w, b["parapet"],
                  side_color=b["wall"])


def _wall(fr: Frame, c, d, b: dict, side: str):
    grids, panels = (b.get(k, {}).get(side, ()) for k in ("windows", "panels"))
    if not grids and not panels:
        return plaster(b["wall"])
    return grid_shader(fr, c, d, b["wall"], [
        {k: [(TILE * v, TILE * w, *c) for v, w, *c in g[k]]
         if k in ("cols", "rows", "panes") else g[k] for k in g}
        for g in grids], [
        (*(TILE * v for v in p[:4]), p[4]) for p in panels])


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
    stacks = [[render_tiles(m, (1, 1), ambient=ambient)[(0, 0)]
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
    """The buildings of some folders of `cityhouses`, and the `specs.json`
    beside their scene that says what each looks like, for `build` to
    make a model of.  `ambient` is the light on a wall in the shade."""

    def __init__(self, scene: str, *folders: str, build=measured,
                 ambient=AMBIENT):
        self.builder = build    # of a spec, a frame and the season
        self.ambient = ambient
        self.home = Path(scene).resolve().parent
        self.folders = [self.home.parent / f for f in folders]

    def build(self, *args, **kw) -> Model:
        return self.builder(*args, **kw)

    @functools.cached_property
    def specs(self) -> dict[str, dict]:
        specs = city_specs.read(self.home / "specs.json")
        for spec in specs.values():
            # The same house in other colours, turned or higher.
            if isinstance(spec.get("bodies"), str):
                spec["bodies"] = specs[spec["bodies"]]["bodies"]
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
