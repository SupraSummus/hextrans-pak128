"""The old pickup that stands at the circus and at the rugby pitch."""
from __future__ import annotations

from tools.threed.plot import limb, loft
from tools.threed.props import rect, ring_solid, wheels
from tools.threed.solids import add_block


def pickup(model, f, colour, sides):
    """Centred on the frame `f`, the bonnet towards its `s`: round wings,
    slatted bed."""
    w = 0.075
    add_block(model, f, -0.24, 0.0, -w, w, 0.045, 0.12, sides)
    add_block(model, f, -0.22, -0.02, -w + 0.02, w - 0.02, 0.12, 0.122,
              (40, 70, 70))
    for q in (-w, w):
        limb(model, f, [(-0.24, q, 0.145), (0.0, q, 0.145)], 0.014,
             (210, 120, 60))
        for x in (-0.15, 0.16):
            loft(model, f, ((0.03, x, q, 0.055, 0.025), (0.07, x, q, 0.045, 0.022),
                            (0.09, x, q, 0.02, 0.012)), colour, n=8)
    ring_solid(model, f, rect(-0.02, 0.1, -w, w), 0.045,
               rect(-0.02, 0.1, -w, w), 0.13, colour)
    ring_solid(model, f, rect(-0.02, 0.1, -w, w), 0.13,
               rect(0.0, 0.07, -w + 0.015, w - 0.015), 0.19, colour,
               side_color=(30, 60, 60))
    ring_solid(model, f, rect(0.1, 0.25, -0.05, 0.05), 0.045,
               rect(0.1, 0.23, -0.035, 0.035), 0.125, colour)
    for q in (-0.05, 0.05):
        add_block(model, f, 0.235, 0.255, q - 0.012, q + 0.012, 0.06, 0.085,
                  (255, 220, 60))
    wheels(model, f, (-0.15, 0.16), w, 0.035)
