"""Vessels too small or too close together to be read off a sheet, on the
flat wagons that carry them: cans, barrels and upright tanks."""
from __future__ import annotations

from tools.threed.sprite_kit import Body

from . import body

WHEELS, FRAME = (0.23, 0.77), (92, 66, 26)

WHITE = [(48, 46, 44), (92, 92, 94), (150, 150, 154), (232, 238, 238)]
WOOD = [(34, 25, 8), (70, 50, 12), (112, 80, 18), (150, 112, 36)]
IRON = [(38, 42, 36), (46, 52, 44), (56, 66, 54), (68, 78, 62)]
PLANKS = (44, 34, 20)

# Name -> how many along and across, their length, width, foot and top,
# their shades from the dark, whether they stand upright, the floor.
RACKS = {
    "milk_00_bottled_milk_wagon": (7, 3, 0.021, 0.021, 0.046, 0.090, WHITE,
                                   True, PLANKS),
    "milk_01_twin_barrel_wagon": (2, 1, 0.112, 0.090, 0.040, 0.112, WOOD,
                                  False, PLANKS),
    "fluid_00_Wood_Barrels_Wagon": (6, 2, 0.036, 0.046, 0.046, 0.098, WOOD,
                                    True, (40, 37, 32)),
    "fluid_01_Iron_Tanks_Wagon": (2, 1, 0.086, 0.094, 0.050, 0.138, IRON,
                                  True, (52, 40, 26)),
}


def build(name: str, spec) -> Body:
    along, across, long, wide, foot, top, paint, upright, floor = RACKS[name]
    s0, s1 = spec["sections"][0]["s"][0], spec["sections"][-1]["s"][1]
    room, side = (s1 - s0) * 0.92 / along, (spec["w"] - 0.012) / across
    middle = (s0 + s1) / 2
    wagon = {"s": [s0, s1], "h": [foot + 0.008, foot + 0.008],
             "side": [[0.0, 0.030, None, []], [0.030, foot, FRAME, []]],
             "roof": [[0.0, 1.0, floor, []]]}
    wagon["front"] = wagon["back"] = wagon["side"]
    wheels = [[s0 + share * (s1 - s0), 0.022, (12, 12, 11), (78, 78, 78)]
              for share in WHEELS]
    return body.build({
        **spec, "sections": [wagon], "wheels": wheels,
        "vats": [[middle + (i - (along - 1) / 2) * room,
                  (j - (across - 1) / 2) * side, long, wide, foot, top,
                  [paint[0], *paint], upright]
                 for i in range(along) for j in range(across)]})
