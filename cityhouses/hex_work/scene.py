"""The pak128 commercial and industrial city buildings for the hex grid.

`cityhouses/com` (173) and `cityhouses/ind` (158), one `.dat` each:
shops, offices, workshops and works.  pak128 drew one side of each.

    python3 -m cityhouses.measure hex_work
    python3 -m cityhouses.hex_work.scene
    python3 -m cityhouses.hex_work.scene --preview out.png [--count 24]
"""
from tools.threed.city import Family

FAMILY = Family(__file__, "com", "com/no-winter", "ind",
                "ind/no-winter")
buildings, square_views = FAMILY.buildings, FAMILY.square_views

if __name__ == "__main__":
    FAMILY.main()
