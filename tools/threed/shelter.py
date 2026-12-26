"""A roof over a way: which of its two images each part of a stop or a
through depot goes to.

A model has three parts: the `floor`, always under a vehicle, the
`roof`, always over it, and the `house`, whose half towards the camera
is over it, as in the depots.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from PIL import Image

from .building import fade, tile_centre
from .livery import owned
from .render import Model, render


def append(model: Model, part: Model, layer: str) -> None:
    """Add a copy of `part` to `model`, all of it on `layer`."""
    base = len(model.verts)
    model.verts.extend(part.verts)
    model.quads.extend((*(i + base for i in q[:4]), q[4], layer, *q[6:])
                       for q in part.quads)


def joined(**parts: Model) -> Model:
    """One model of the `floor`, `house` and `roof`, each on the layer of
    its name."""
    out = Model()
    for layer, part in parts.items():
        append(out, part, layer)
    return out


def _over(*images) -> np.ndarray:
    under = Image.fromarray(images[0])
    for im in images[1:]:
        under.alpha_composite(Image.fromarray(im))
    return np.array(under)


def _draw(model: Model, camera, ground) -> dict[str, np.ndarray]:
    def part(layer, **kw):
        return render(model, camera, layer_filter=layer, **kw)
    return {"back": _over(part("floor", ground=ground),
                          part("house", plan_keep=lambda wx, wy: wy >= 0)),
            "front": _over(part("house", plan_keep=lambda wx, wy: wy < 0),
                           part("roof"))}


def layers(model: Model, camera) -> dict[str, np.ndarray]:
    """Back and front image of a `joined` model, the owner's colours in
    it exact."""
    def draw(camera):
        out = _draw(model, camera, ground=True)
        fade(out["back"], camera)
        return out
    return owned(draw, camera)


def wide_layers(model: Model, camera, ground) -> dict[str, np.ndarray]:
    """`layers` that are not cut to the tile, but drawn on over the
    corners of those round it, as far as the cell goes; with the shadow
    on the `ground` (see `render`)."""
    def draw(camera):
        out = _draw(model, camera, ground=ground)
        cx, cy = camera.centre
        for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, -1), (-1, 1)):
            x, y = tile_centre(dx, dy)
            beside = _draw(model, replace(camera, centre=(cx + x, cy + y)),
                           ground=ground)
            right, down = round(x * 64), round(-y * 64 / 3 ** 0.5)
            for layer, im in beside.items():
                im = _shifted(im, right, down)
                out[layer] = _over(*((im, out[layer]) if y > 0 else
                                     (out[layer], im)))
        return out
    return owned(draw, camera)


def _shifted(im, right, down) -> np.ndarray:
    out = Image.new("RGBA", im.shape[1::-1])
    out.paste(Image.fromarray(im), (right, down))
    return np.array(out)
