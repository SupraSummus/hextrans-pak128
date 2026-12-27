"""Descriptions of things by the parts one would name: `.toml`, a table a
thing, with a table in it for a part.

`like` takes over all that is not said from another table, table by table,
or from a list of them, each over those before it, and `false` drops a part.
"""
from __future__ import annotations

import tomllib
from functools import lru_cache, reduce
from pathlib import Path


def merged(base, own):
    """`own` over `base`, table by table; what `base` dropped comes last if it
    is said again."""
    base = {k: v for k, v in base.items() if v is not False or k not in own}
    return base | {k: merged(base[k], v) if isinstance(v, dict)
                   and isinstance(base.get(k), dict) else v
                   for k, v in own.items()}


@lru_cache(None)
def written(folder: Path) -> dict[str, dict]:
    """Name -> what is written of it, of all in the `folder`."""
    return {name: spec for path in sorted(folder.glob("*.toml"))
            for name, spec in tomllib.loads(path.read_text()).items()}


def whole(name: str, some: dict, own_only=()) -> dict:
    """All that is said of `name`, but for what its parts are `like`."""
    own = dict(some[name])
    likes = own.pop("like", [])
    bases = [whole(n, some, own_only)
             for n in (likes if isinstance(likes, list) else [likes])]
    return merged({k: v for k, v in reduce(merged, bases, {}).items()
                   if k not in own_only}, own)


def described(name: str, some: dict, own_only=()) -> dict:
    """The whole table `name` of `some`, but for the keys that stand for one
    thing alone.  Its parts are `like` one another as this one has them."""
    own = whole(name, some, own_only)
    return {k: described(k, own) if isinstance(v, dict) else v
            for k, v in own.items() if v is not False}
