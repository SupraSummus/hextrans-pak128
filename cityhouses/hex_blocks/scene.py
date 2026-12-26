"""The pak128 apartment blocks (`cityhouses/res/blocks`) for the hex grid.

504 blocks of flats, one `.dat` each: `flats.toml` says which.  pak128 drew each from four
sides, and in layouts 4 to 7 a corner building, which is left out.

    python3 -m cityhouses.hex_blocks.scene
    python3 -m cityhouses.hex_blocks.scene --preview out.png [--count 24]
"""
from tools.threed.city import Family

from .flats import flats
from .liveries import blocks

# The walls in the shade are lighter than those of pak128's other houses.
FAMILY = Family(__file__, "res/blocks", build=flats, specs=blocks(),
                ambient=0.6)
buildings, square_views = FAMILY.buildings, FAMILY.square_views
square_view = FAMILY.square_view

if __name__ == "__main__":
    FAMILY.main()
