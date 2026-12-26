"""The states a vehicle is drawn in, empty and with each of its goods, and
the paints of those goods on what is written by hand: shades that pak128
drew them in on `TS_Mack_Bulk_Trailer_0`, `Bulk_Truck_4` and
`VSYS_Tatra_138_Grain`, from the shadows between the lumps to the few
bright ones."""
from __future__ import annotations

SOIL = ((40, 38, 24), (62, 31, 31), (62, 62, 31), (72, 36, 36), (83, 42, 42),
        (83, 83, 42), (96, 48, 48), (96, 96, 48), (72, 72, 72), (132, 83, 42),
        (152, 96, 48), (200, 152, 48))
LOADS = {
    "kohle": ((42, 42, 42), (56, 56, 56), (65, 65, 65), (75, 75, 75),
              (90, 90, 90), (119, 119, 119)),
    "eisenerz": ((114, 63, 27), (131, 73, 31), (151, 84, 36), (165, 90, 42),
                 (178, 97, 42)),
    "stone": ((75, 75, 75), (96, 96, 96), (110, 110, 110), (127, 127, 127),
              (139, 139, 139), (160, 160, 160), (194, 194, 194)),
    "sand": ((120, 96, 14), (132, 104, 14), (152, 120, 16), (160, 136, 48),
             (168, 152, 72), (184, 160, 88), (200, 184, 128)),
    "fertilizer": SOIL,
    "waste": SOIL,
    "milk": ((255, 0, 255),),       # pak128 has no art for it in the open
    "grain": ((140, 140, 50), (165, 165, 30), (178, 178, 40), (183, 183, 90),
              (198, 198, 97), (208, 208, 110)),
    "bretter": ((255, 177, 100), (255, 206, 157), (255, 151, 47),
                (255, 228, 202)),
    "holz": ((178, 119, 59), (193, 131, 70), (130, 87, 43), (153, 102, 51)),
    "cement": ((131, 116, 91), (142, 125, 98), (150, 135, 105)),
}


def freights(keys) -> list[str]:
    """The prefixes of an object's image keys, one per state it is drawn
    in: empty, then each freight."""
    many = [f"freightimage[{i}]" for i in range(127)
            if any(k.startswith(f"freightimage[{i}][") for k in keys)]
    return ["emptyimage"] + (many or (["freightimage"] if any(
        k.startswith("freightimage[") for k in keys) else []))


def loaded(keys, spec) -> dict[str, dict]:
    """Every state of an object whose parts are written: those painted
    `load` are there, in the paints of its goods, when it carries some."""
    empty, *full = freights(keys)
    goods = {key: keys.get(key.replace("image", "imagetype"),
                           keys.get("freight", "")).lower() for key in full}
    return {empty: spec} | {key: spec | {"loaded": True, "paints": {
        "load": LOADS.get(name)} | spec["paints"]}
        for key, name in goods.items()}
