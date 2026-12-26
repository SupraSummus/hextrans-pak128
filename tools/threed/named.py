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
    """`own` over `base`, table by table; what is false is left out."""
    whole = base | {k: merged(base[k], v) if isinstance(v, dict)
                    and isinstance(base.get(k), dict) else v
                    for k, v in own.items()}
    return {k: v for k, v in whole.items() if v is not False}


@lru_cache(None)
def written(folder: Path) -> dict[str, dict]:
    """Name -> what is written of it, of all in the `folder`."""
    return {name: spec for path in sorted(folder.glob("*.toml"))
            for name, spec in tomllib.loads(path.read_text()).items()}


def described(name: str, some: dict, own_only=()) -> dict:
    """The whole table `name` of `some`, what it is `like` included, and so
    its parts, but for the keys that stand for one thing alone."""
    own = some[name]
    if "like" in own:
        bases = own["like"] if isinstance(own["like"], list) else [own["like"]]
        base = reduce(merged, (described(n, some, own_only) for n in bases))
        own = merged({k: v for k, v in base.items() if k not in own_only},
                     own)
    return {k: described(k, own) if isinstance(v, dict) and "like" in v
            else v for k, v in own.items() if k != "like"}
