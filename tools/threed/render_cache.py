"""Images kept by what they are drawn from.

`cached` keeps what a function draws under a hash of the function and
its arguments, by one rule: data counts by its value, code by the source
of its module and of all the repo's modules that one imports.  The
renderer and a shader are both code, a closure also the values it
captured.  So a bake runs every scene script, which is quick, and
rasterizes only the models that changed.

Nothing checks that code depends on nothing else: a shader must not read
a file, or a global that changes as the scene runs, but capture the value.

The images are in `.render_cache/` at the repo root, safe to delete at
any time; a full bake (`tools/bake_all.py`) leaves only those it used.
`PAK_REDRAW=true` in the environment draws every image again, wrong key
or not, as CI does on `main`.
"""
from __future__ import annotations

import hashlib
import io
import os
import pickle
import platform
import sys
from functools import cache, wraps
from modulefinder import ModuleFinder
from pathlib import Path
from types import FunctionType

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / ".render_cache"
REDRAW = os.environ.get("PAK_REDRAW") == "true"


@cache
def _source(module: str) -> str:
    """Hash of the source of `module` and the repo's modules it imports."""
    finder = ModuleFinder(path=[str(REPO_ROOT)])
    finder.import_hook(module)
    h = hashlib.sha256()
    for name, m in sorted(finder.modules.items()):
        if m.__file__:      # None for what is built into Python
            h.update(f"\n{name}\n".encode() + Path(m.__file__).read_bytes())
    return h.hexdigest()


class _Describer(pickle.Pickler):
    """Pickles data as ever, and the repo's code, which pickle knows by
    name only, by its source."""

    def reducer_override(self, x):
        if not isinstance(x, (FunctionType, type)):
            return NotImplemented
        module = sys.modules[x.__module__]
        file = getattr(module, "__file__", None) or "/"
        if not Path(file).is_relative_to(REPO_ROOT):
            return NotImplemented       # numpy's, say: its version counts
        # The spec knows the name of a script run with -m, `__main__`.
        source = _source(module.__spec__.name)
        if isinstance(x, type):
            return tuple, ((source, x.__qualname__),)
        where = tuple(x.__code__.co_positions())    # tells lambdas apart
        captured = [c.cell_contents for c in x.__closure__ or ()]
        # The last item, the state, may lead back to the function itself.
        return tuple, ((source, where),), (
            captured, x.__defaults__, x.__kwdefaults__, vars(x))


def _key(*what) -> str:
    out = io.BytesIO()
    _Describer(out, protocol=5).dump(
        (platform.python_version(), np.__version__, what))
    return hashlib.sha256(out.getbuffer()).hexdigest()


def cached(draw):
    """`draw`, a function that returns an RGBA image, drawing each image
    once."""
    @wraps(draw)
    def lookup(*args, **kwargs) -> np.ndarray:
        key = _key(draw, args, kwargs)
        path = CACHE_DIR / key[:2] / f"{key}.png"
        if path.exists() and not REDRAW:
            path.touch()        # in use: see `prune`
            with Image.open(path) as im:
                return np.array(im)
        rgba = draw(*args, **kwargs)
        # Bakers run side by side: a reader finds a whole file or none.
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{os.getpid()}")
        Image.fromarray(rgba).save(part, format="PNG")
        part.replace(path)
        return rgba
    return lookup


def prune(since: float) -> None:
    """Delete the images not used after the time `since`."""
    for path in CACHE_DIR.glob("*/*"):
        if path.stat().st_mtime < since:
            path.unlink()
