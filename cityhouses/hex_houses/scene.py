"""The pak128 houses (`cityhouses/res`, `res/no-winter`, `res/pioneer`)
for the hex grid.

352 residential buildings, one `.dat` each, from cottages to towers, with
some gardens, parks and pools among them.

    python3 -m cityhouses.measure hex_houses
    python3 -m cityhouses.hex_houses.scene
    python3 -m cityhouses.hex_houses.scene --preview out.png [--count 24]
"""
from tools.threed.city import Family

FAMILY = Family(__file__, "res", "res/no-winter", "res/pioneer")
buildings, square_views = FAMILY.buildings, FAMILY.square_views

if __name__ == "__main__":
    FAMILY.main()
