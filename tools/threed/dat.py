"""Reading and rewriting the pakset's `.dat` files."""
from __future__ import annotations

import re
from pathlib import Path

# Where an object starts, one commented out as well.
OBJ_LINE = re.compile(r"^\s*#?\s*obj\s*=", re.I)


def edit_dat(dat: Path, edit) -> None:
    """Rewrite `dat` through `edit`, a function of its list of lines,
    keeping the file's line ends and its bytes that are not UTF-8."""
    raw = dat.read_bytes()
    nl = "\r\n" if b"\r\n" in raw else "\n"
    lines = edit(raw.decode(errors="surrogateescape").splitlines())
    dat.write_bytes((nl.join(lines) + nl).encode(errors="surrogateescape"))
