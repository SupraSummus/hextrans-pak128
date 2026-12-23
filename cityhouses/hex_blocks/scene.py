"""The pak128 apartment blocks (`cityhouses/res/blocks`) for the hex grid.

504 blocks of flats, one `.dat` each, in twelve colour schemes of six
plans, a storey higher every six levels.  pak128 drew each from four
sides, and in layouts 4 to 7 a corner building, which is left out.

    python3 -m cityhouses.measure hex_blocks --paint
    python3 -m cityhouses.hex_blocks.scene
    python3 -m cityhouses.hex_blocks.scene --preview out.png [--count 24]
"""
from tools.threed.city import Family

FAMILY = Family(__file__, "res/blocks")
buildings, square_views = FAMILY.buildings, FAMILY.square_views
ALIKE = True        # for `measure`: many blocks of each plan

if __name__ == "__main__":
    FAMILY.main()
