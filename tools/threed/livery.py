"""The owner's colours and the lamps on a model, exact in any light.

The engine finds them by their RGB (`special_colours.py`), which shading
changes.  So a model is painted in them as in any others, and the image
gets them back: a player colour as the step of its ramp that is as
bright as the light left it, a lamp as it was painted.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .render import render
from .special_colours import GREYS, PLAYER, SPECIAL, lit

OWNER = frozenset(PLAYER[0]) | frozenset(PLAYER[1])


def _number(rgb) -> np.ndarray:
    """Colours `(..., 3)` as whole numbers, quick to compare."""
    return np.asarray(rgb, int) @ (1 << 16, 1 << 8, 1)


def owned(draw, camera, colours=SPECIAL.difference(GREYS)) -> dict[str, np.ndarray]:
    """The images of `draw(camera)`, by layer, with the special `colours`
    of the model put back.  A grey is seldom meant to shine at night, but
    the grain of concrete hits one now and then."""
    images = draw(camera)
    # Full light from all sides shows the paint.
    flat = {"lighting": None} if hasattr(camera, "lighting") else {}
    paint = draw(replace(camera, ambient=1.0, **flat))
    for layer, im in images.items():
        bare = np.where((paint[layer][..., 3] == 255) & (im[..., 3] == 255),
                        _number(paint[layer][..., :3]), -1)
        for colour in colours:
            at = bare == _number(colour)
            for bright in np.unique(im[at][:, :3].sum(-1)):
                here = at & (im[..., :3].sum(-1) == bright)
                im[here, :3] = lit(colour, int(bright) / sum(colour))
    return images


def render_owned(model, camera, layer_filter=None, lamps=(),
                 ground=False) -> np.ndarray:
    """`render` with the owner's colours exact, as on the steel of the
    ways, and the `lamps` named.  A grey there that happens to be a
    lamp's stays a grey."""

    def draw(camera):
        return {None: render(model, camera, layer_filter=layer_filter,
                             ground=ground)}
    return owned(draw, camera, OWNER.union(lamps))[None]
