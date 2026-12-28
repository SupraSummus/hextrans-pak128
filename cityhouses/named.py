"""City buildings from `specs/*.toml`, a table a building, in the words of
`tools/threed/words.py`."""
from __future__ import annotations

from pathlib import Path

from tools.threed import city, named
from tools.threed.render import Model
from tools.threed.snow import under_snow
from tools.threed.solids import Frame
from tools.threed.words import built

SPECS = Path(__file__).with_name("specs")


def described(name) -> dict:
    spec = named.described(name, named.written(SPECS))
    return spec | {"views": range(spec.get("views", 1))}


def measured(spec: dict, fr: Frame, snow: bool = False) -> Model:
    """The model of a building `described`."""
    return building(fr, snow, **spec)


def building(fr: Frame, snow, *, views, **spec) -> Model:
    model = Model()
    built(model, fr, snow, **spec)
    return under_snow(model) if snow else model


def family(scene: str, *folders: str) -> city.Family:
    """The buildings of some folders of `cityhouses`, as `specs` say."""
    return city.Family(scene, *folders, build=measured, specs={
        name: described(name) for name in named.written(SPECS)})
