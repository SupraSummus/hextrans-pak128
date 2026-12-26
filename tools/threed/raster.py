"""The loops of the renderer over triangles and samples, in C.

An image has a few thousand pixels, but a model thousands of triangles,
most of a few pixels: a numpy call for each costs far more than what it
computes.  So `raster.c` takes all of them at once.  It is compiled when
first needed, by `cc` or what `CC` names, into `.render_cache/`.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shlex
import subprocess
from functools import cache
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_name("raster.c").read_bytes()
# No fused multiply-add and nothing of this CPU: the same bytes anywhere.
FLAGS = ("-std=c11", "-O2", "-ffp-contract=off", "-fPIC", "-shared")
BUILT = Path(__file__).resolve().parents[2] / ".render_cache"


INT, DOUBLE = ctypes.c_int, ctypes.c_double
BYTES, INTS, LONGS, FLOATS, DOUBLES = (
    np.ctypeslib.ndpointer(t, flags="C") for t in
    (np.uint8, np.int32, np.int64, np.float32, np.float64))
# The parameters of the functions of `raster.c`.
FUNCTIONS = {
    "highest": (DOUBLES, INT, FLOATS, INT, INT),
    "nearest": (DOUBLES, DOUBLES, INT, DOUBLES, INT, INT, BYTES, INTS, INTS,
                FLOATS, INTS),
    "blend": (DOUBLES, INTS, INT, LONGS, INT, DOUBLES, DOUBLES),
    "lit": (FLOATS, INT, INT, DOUBLES, DOUBLES, DOUBLE, FLOATS, FLOATS,
            FLOATS, DOUBLE, INT, FLOATS)}


@cache
def _library() -> ctypes.CDLL:
    what = hashlib.sha256(repr((SOURCE, FLAGS, platform.platform())).encode())
    path = BUILT / f"raster-{what.hexdigest()[:16]}.so"
    if not path.exists():
        BUILT.mkdir(exist_ok=True)
        # Bakers run side by side: a reader finds a whole file or none.
        part = path.with_suffix(f".{os.getpid()}")
        cc = shlex.split(os.environ.get("CC", "cc"))
        try:
            subprocess.run([*cc, *FLAGS, "-x", "c", "-", "-o", part, "-lm"],
                           input=SOURCE, check=True)
        except FileNotFoundError:
            raise RuntimeError("the renderer needs a C compiler: install "
                               "gcc or clang, or name one in CC") from None
        part.replace(path)
    library = ctypes.CDLL(str(path))
    for name, parameters in FUNCTIONS.items():
        getattr(library, name).argtypes = parameters
        getattr(library, name).restype = None
    return library


def corners(quads) -> np.ndarray:
    """The numbers of the vertices of a model's `quads`, `(n, 4)`."""
    return np.array([q[:4] for q in quads], np.int64).reshape(-1, 4)


def triangles(points, corners) -> np.ndarray:
    """What `points`, `(m, 3)`, hold for the corners of the two triangles
    of each of `n` quads, `(2 n, 3, 3)`; the C functions take these."""
    return points[corners.reshape(-1, 4)[:, (0, 1, 2, 0, 2, 3)]
                  ].reshape(-1, 3, 3)


def highest(corners, h: int, w: int, nothing: float) -> np.ndarray:
    """How high triangles with these `corners`, `(x, y, z)` in cells, reach
    over the middle of each cell; `nothing` where there are none."""
    top = np.full((h, w), nothing, np.float32)
    _library().highest(corners, len(corners), top, h, w)
    return top


class Raster:
    """What `h` by `w` samples, numbered row by row, show of triangles with
    these `corners`, `(x, y, depth)` in samples: the number of the `nearest`
    or -1, and its `depth`.  `plan` and `cut` are those of `raster.c`.

    Whether a shader draws a sample is known only once it is asked, so
    the caller asks for what is `shown`, then has the raster `refuse` some,
    until nothing is refused."""

    def __init__(self, corners, plan, cut, h: int, w: int):
        self.corners, self.plan, self.cut = corners, plan, np.array(cut, float)
        self.depth = np.empty((h, w), np.float32)
        self.nearest = np.empty(h * w, np.int32)
        self.first = np.full(h * w, -1, np.int32)
        self.refused = np.empty((0, 2), np.int32)
        self._draw(np.ones(h * w, np.uint8))

    def _draw(self, todo):
        _library().nearest(
            self.corners, self.plan, len(self.corners), self.cut,
            *self.depth.shape, todo, self.first, self.refused, self.depth,
            self.nearest)

    def shown(self) -> np.ndarray:
        """The samples that show a triangle."""
        return np.flatnonzero(self.nearest >= 0)

    def blend(self, values, at) -> np.ndarray:
        """`(n, 3)`: what `values`, given at the corners of all triangles,
        are at the samples `at`."""
        out = np.empty((len(at), 3))
        _library().blend(self.corners, self.nearest, self.depth.shape[1],
                         at, len(at), values, out)
        return out

    def refuse(self, at) -> np.ndarray:
        """Have the samples `at` show what is behind what they show, and
        return those that still show something."""
        n = len(self.refused)
        self.refused = np.concatenate([self.refused, np.stack(
            [self.nearest[at], self.first[at]], -1)])
        self.first[at] = np.arange(n, n + len(at))
        todo = np.zeros(len(self.nearest), np.uint8)
        todo[at] = 1
        self._draw(todo)
        return at[self.nearest[at] >= 0]


def lit(near, axes, origin, cell: float, p, n, aside, reach: float
        ) -> np.ndarray:
    """`render._ShadowMap.lit`, each point looked up `aside`."""
    out = np.empty(len(p), np.float32)
    _library().lit(near, *near.shape, axes, origin, cell, p, n, aside,
                   reach, len(p), out)
    return out
