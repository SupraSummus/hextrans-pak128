"""Where a pixel of the original lies on the plot."""


def plan(x, y, z=0.0):
    """The point `(s, p)` of the plot that lies `x` px right of the middle
    of the tile in pak128's drawing and `y` px above it, `z` above the
    ground."""
    a, b = x / 51.6, (63.5 * z - y) / 25.4
    return (a + b) / 2, (a - b) / 2
