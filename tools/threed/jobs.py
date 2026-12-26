"""The objects of a scene, baked side by side.

Who runs a scene says how many go at once: by itself as many as there are
CPUs, under `tools.bake_all`, which runs the scenes side by side, one.
"""
from __future__ import annotations

import fcntl
import os
from concurrent.futures import ProcessPoolExecutor

AT_ONCE = "PAK_JOBS"    # in the environment


def each(bake, calls) -> None:
    """`bake(dat, *rest)` for each `(dat, *rest)` of `calls`, in other
    processes, so all of it must pickle: a `partial`, not a function made
    in another."""
    at_once = int(os.environ.get(AT_ONCE) or os.cpu_count())
    with ProcessPoolExecutor(at_once) as pool:
        for job in [pool.submit(_alone, bake, *call) for call in calls]:
            job.result()


def _alone(bake, dat, *rest) -> None:
    """The objects of one `.dat` wait for each other, those of another
    scene too: each bake rewrites the whole file."""
    with open(dat) as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        bake(dat, *rest)
