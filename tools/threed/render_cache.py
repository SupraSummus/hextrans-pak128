"""Images kept by what they are drawn from.

`cached` keeps what a function draws under a hash of the function and
its arguments: data by its value, code by its definition and all the
definitions that one names, through the modules of the repo.  A module
named as a whole (`from . import textures`) counts whole, and a string
that names a `.c` file next to the module (`"raster.c"`) counts as what is
in the file.  The renderer and a shader are both code, a closure also the
values it captured.  So a bake runs every scene script, which is quick,
and rasterizes only the models that changed.

Nothing checks that code depends on nothing else.  A shader must not
read a file, or a global that changes as the scene runs, but capture the
value.  A module must fill its globals by assignment: `TABLE[k] = v` is
seen, `TABLE.update(...)` is not.

The images are in `.render_cache/` at the repo root, safe to delete at
any time; a full bake (`tools/bake_all.py`) leaves only those it used.
With `PAK_REDRAW=true` in the environment a bake draws the kept images
too, the vertices `shaken`, and fails at one that comes out different; CI
does so once a day.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import io
import os
import pickle
import platform
import random
import sys
from collections import defaultdict
from functools import cache, wraps
from importlib.util import resolve_name
from pathlib import Path
from types import CodeType, FunctionType

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / ".render_cache"
DEFINITIONS = ast.FunctionDef, ast.ClassDef
REDRAW = os.environ.get("PAK_REDRAW") == "true"


def _sets(stmt: ast.stmt) -> set[str]:
    """The names a statement of a module defines, or changes a part of."""
    if isinstance(stmt, DEFINITIONS):
        return {stmt.name}
    names = set()
    for n in ast.walk(stmt):
        if isinstance(n, DEFINITIONS):
            names.add(n.name)
        elif isinstance(n, ast.alias):
            names.add(n.asname or n.name.partition(".")[0])
        elif isinstance(getattr(n, "ctx", None), ast.Store):
            while isinstance(n, (ast.Attribute, ast.Subscript)):
                n = n.value
            if isinstance(n, ast.Name):
                names.add(n.id)
    return names


@cache
def _module(name: str):
    """The directory and the package of a module of the repo, its
    statements, an import of several names split up, and by name those
    that set it; or None."""
    base = REPO_ROOT.joinpath(*name.split("."))
    path, package = base / "__init__.py", name
    if not path.is_file():
        path, package = base.with_suffix(".py"), name.rpartition(".")[0]
    if not path.is_file():
        return None
    stmts = []
    for stmt in ast.parse(path.read_bytes()).body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            stmts += [type(stmt)(**{**vars(stmt), "names": [a]})
                      for a in stmt.names]
        else:
            stmts.append(stmt)
    by_name = defaultdict(list)
    for i, stmt in enumerate(stmts):
        for n in _sets(stmt):
            by_name[n].append(i)
    return path.parent, package, stmts, by_name


def _find(module: str, name: str | None) -> list[tuple[str, int]]:
    """The statements that define `name` in `module`, all of them if it
    is None or itself a module; none if they are not the repo's."""
    if name and _module(f"{module}.{name}"):
        module, name = f"{module}.{name}", None
    if not (found := _module(module)):
        return []
    _, _, stmts, by_name = found
    return [(module, i) for i in
            (range(len(stmts)) if name is None else by_name.get(name, ()))]


@cache
def _read(module: str, i: int) -> tuple[str, list[tuple[str, int]]]:
    """A statement without its layout and comments, with the C sources
    it names, and the statements that define what it names."""
    here, package, stmts, _ = _module(module)
    text, named = [ast.dump(stmts[i])], set()
    for n in ast.walk(stmts[i]):
        if isinstance(n, ast.Name):
            named.add((module, n.id))
        elif isinstance(n, ast.Import):
            named.update((a.name, None) for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            origin = resolve_name("." * n.level + (n.module or ""), package)
            named.update((origin, a.name) for a in n.names)
        elif (isinstance(n, ast.Constant) and isinstance(n.value, str)
                and n.value.endswith(".c") and (here / n.value).is_file()):
            text.append(hashlib.sha256((here / n.value).read_bytes())
                        .hexdigest())
    return "\n".join(text), [at for n in named for at in _find(*n)]


@cache
def _source(*start: tuple[str, int]) -> str:
    """Hash of these statements and of all they lead to."""
    seen, todo = set(), list(start)
    while todo:
        if (at := todo.pop()) not in seen:
            seen.add(at)
            todo += _read(*at)[1]
    h = hashlib.sha256()
    for module, i in sorted(seen):
        h.update(f"\n{module}\n{_read(module, i)[0]}".encode())
    return h.hexdigest()


@cache
def _definition(code: CodeType, module: str) -> tuple:
    """What a function of `module` runs, without what it captured.  One
    tuple for all functions of the same code, so pickle writes it once:
    a model holds a shader for every quad, of a few definitions."""
    i, top = next((i, s) for i, s in enumerate(_module(module)[2])
                  if s.end_lineno >= code.co_firstlineno)
    # Its place in the definition tells lambdas apart.
    where = tuple((a and a - top.lineno, b and b - top.lineno, c, d)
                  for a, b, c, d in code.co_positions())
    return _source((module, i)), where


class _Describer(pickle.Pickler):
    """Pickles data as ever, and the repo's code, which pickle knows by
    name only, by its definition."""

    def reducer_override(self, x):
        if not isinstance(x, (FunctionType, type)):
            return NotImplemented
        # Not `x.__module__`: that of a wrapper is the wrapped function's.
        # The spec knows the name of a script run with -m, `__main__`.
        spec = (x.__globals__.get("__spec__") if isinstance(x, FunctionType)
                else sys.modules[x.__module__].__spec__)
        if not spec or not _module(spec.name):
            return NotImplemented       # numpy's, say: its version counts
        if isinstance(x, type):
            start = _find(spec.name, x.__qualname__.partition(".")[0])
            if not start:
                raise TypeError(f"no definition of {x} in {spec.name}")
            return tuple, ((_source(*start), x.__qualname__),)
        captured = [c.cell_contents for c in x.__closure__ or ()]
        # The last item, the state, may lead back to the function itself.
        return tuple, (_definition(x.__code__, spec.name),), (
            captured, x.__defaults__, x.__kwdefaults__, vars(x))


def _key(*what) -> str:
    out = io.BytesIO()
    _Describer(out, protocol=5).dump(
        (platform.python_version(), np.__version__, what))
    return hashlib.sha256(out.getbuffer()).hexdigest()


def shaken(what):
    """A model as another CPU may compute it, off in the last digits."""
    if not hasattr(what, "verts"):
        return what
    what, off = copy.copy(what), random.Random(1)
    what.verts = [tuple(c + off.uniform(-1e-13, 1e-13) for c in v)
                  for v in what.verts]
    return what


def cached(draw):
    """`draw`, a function that returns an RGBA image, drawing each image
    once."""
    @wraps(draw)
    def lookup(*args, **kwargs) -> np.ndarray:
        key = _key(draw, args, kwargs)
        path = CACHE_DIR / key[:2] / f"{key}.png"
        if path.exists():
            path.touch()        # in use: see `prune`
            with Image.open(path) as im:
                kept = np.array(im)
            if REDRAW and not np.array_equal(
                    draw(*map(shaken, args), **kwargs), kept):
                raise RuntimeError(f"{path} is out of date: what it shows "
                                   "depends on something its key leaves out, "
                                   "or on the last digits of the vertices")
            return kept
        rgba = draw(*args, **kwargs)
        # Bakers run side by side: a reader finds a whole file or none.
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{os.getpid()}")
        Image.fromarray(rgba).save(part, format="PNG", compress_level=1)
        part.replace(path)
        return rgba
    return lookup


def prune(since: float) -> None:
    """Delete the images not used after the time `since`."""
    for path in CACHE_DIR.glob("*/*"):
        if path.stat().st_mtime < since:
            path.unlink()
