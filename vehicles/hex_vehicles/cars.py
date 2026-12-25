"""Every private car: its kind (`kinds.py`) or a list of its own (`own.py`),
the cars that have that shape, what else it has, and the paints that cannot
be told from the drawing.  `fit.py` finds the numbers and the other paints,
and keeps them in `specs/citycars.json` under the first of the names."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Callable, NamedTuple

from . import own
from .kinds import beetle, box, hull, open_car, pickup, saloon, vintage

WINDOW = (87, 101, 111)         # lit at night
YELLOW = (255, 255, 83)
WHITE = (222, 222, 226)
ORANGE = (196, 80, 14)


class Shape(NamedTuple):
    kind: Callable
    names: list[str]
    extra: Callable
    known: dict

    def spec(self, measures, paints) -> dict:
        """What `parts.build` takes."""
        m = SimpleNamespace(**measures)
        return {"light": [[m.side_away, m.side_facing],
                          [m.end_away, m.end_facing]],
                "parts": [*self.kind(m), *self.extra(m)], "paints": paints}


def nothing(m) -> list:
    return []


def shape(kind, names: str, extra=nothing, **known) -> Shape:
    return Shape(kind, names.split(), extra, known)


# --- What one car has besides ------------------------------------------------

def sign(m):
    return [box("sign", m.door, m.door + 1.5, 3, m.roof, m.roof + 0.8)]


def sills(m):
    return [box("sill", m.tail, m.nose, m.wide + 0.2, m.sill - 0.5,
                m.sill + 1)]


def off_road(m):
    """A spare wheel behind."""
    return [*sills(m),
            box("tyre", m.tail - 1.5, m.tail, 4.5, m.sill + 1, m.sill + 5.5,
                r=1)]


def lettering(m):
    """Boards instead of the rear windows."""
    top = m.roof - 1
    return [box("blue", m.tail + 2, m.door, m.cab + 0.4, top - 1.3, top),
            box("green", m.tail + 2, m.door, m.cab + 0.4, m.waist, top - 1.3)]


def rails(m):
    """Two gaps along the sides of the bed."""
    return [box("gap", m.tail + 0.5, m.back - 1, m.wide + 0.2,
                m.boot - by, m.boot - by + 0.9) for by in (0.9, 2.6)]


def stripe(m):
    """Down the bonnet."""
    return [hull("blue", (m.screen, 1.5, m.waist - 0.5, m.waist + 0.3),
                 (m.nose - 0.5, 1.5, m.hood - 0.5, m.hood + 0.3))]


def packard(m):
    """A spare wheel on either mudguard, and high side windows."""
    s = m.front - 5.5
    return [box("tyre", s - 2, s + 2, 1, m.sill + 1, m.sill + 5,
                p=m.wide / 2 - 1, wheel=True),
            box("hub", s - 1, s + 1, 1, m.sill + 2, m.sill + 4,
                p=m.wide / 2 - 0.9, wheel=True),
            box("glass", m.tail + 2, m.screen - 1, m.cab + 0.6, m.waist - 1,
                m.roof - 0.8)]


def rear_window(m):
    """The one behind is paler than the others."""
    return [hull("pale", (m.back - 0.3, m.cab - 1.5, m.waist - 0.5, m.waist),
                 (m.back_top - 0.3, m.cab - 1.5, m.waist - 0.5,
                  m.roof - 0.9))]


SHAPES = [
    shape(saloon, "MHz-Taxi", sign),
    shape(saloon, "MHz_car_1", glass=(85, 90, 82)),
    shape(saloon, "MHz_car_2 ms1_lifeblue ms1_lifered ms1_lifewhite"
          " ms1_tantoblue ms1_tantogreen ms1_tantored ms_hijet_brown"
          " ms_hijet_green ms_lapin_blue ms_van1_red"),
    shape(saloon, "MHz_car_3", rear_window, glass=(80, 85, 100),
          pale=(80, 215, 255)),
    shape(saloon, "MHz_car_4", off_road),
    shape(saloon, "MHz_car_5"),
    shape(saloon, "MHz_car_6"),
    shape(saloon, "MHz_car_7", glass=(160, 160, 165)),
    shape(saloon, "TK_CAR_0 TK_CAR_1 TK_CAR_2 TK_CAR_3 TK_CAR_4 TK_CAR_5"),
    shape(saloon, "ms1_barchettaorange ms1_barchettared ms_brachta_red"
          " ms_sedan1_orange ms_sedan1_red"),
    shape(saloon, "ms1_barchettayellow", glass=(42, 43, 48)),
    shape(saloon, "ms1_civichatchblue ms1_civichatchgreen"
          " ms1_civichatchyellow ms_civic_blue ms_civic_yellow"),
    shape(saloon, "ms1_civicsedan_blue ms1_civicsedan_brown"
          " ms1_civicsedan_red ms_civic_biege ms_civic_blue_s"
          " ms_civic_red_s"),
    shape(saloon, "ms1_ctcar_neweconyellow", glass=(82, 94, 85)),
    shape(saloon, "ms1_ctcar_oldeconored ms_old1_red",
          glass=(85, 92, 85)),
    shape(saloon, "ms1_ctcar_oldsedangreen ms_czr_green",
          glass=(80, 74, 70)),
    shape(saloon, "ms1_ctcar_sedanyellow"),
    shape(saloon, "ms1_marchgreen ms1_marchred ms_cube_red"),
    shape(saloon, "ms1_max_blue ms1_max_brown ms1_max_green ms1_max_red"
          " ms_lapin_beige ms_megane_blue ms_megane_green ms_megane_red"),
    shape(saloon, "ms1_modusblue ms1_modusgold ms_modus_biege"
          " ms_scenic_green"),
    shape(saloon, "ms1_sclassgrey ms_car_green", glass=(20, 20, 20),
          roof=(115, 121, 119)),
    shape(saloon, "ms_accent_brown ms_accent_white ms_accent_yellow"),
    shape(saloon, "ms_c1_blue ms_c1_green ms_c1_orange ms_c1_yellow"),
    shape(saloon, "ms_chevelle_red ms_chevelle_yellow", glass=(75, 80, 82)),
    shape(saloon, "ms_cube_blue"),
    shape(saloon, "ms_elantra_blue ms_elantra_green ms_elantra_red"
          " ms_elantra_silver"),
    shape(saloon, "ms_foord_gallaxie_brown", glass=(88, 90, 93)),
    shape(saloon, "ms_foord_gallaxie_white", glass=(80, 80, 80)),
    shape(saloon, "ms_latio_blue ms_latio_gold ms_latio_red"),
    shape(saloon, "ms_march_beige ms_march_green ms_march_red"),
    shape(saloon, "ms_mustang_blue ms_mustang_red", glass=(62, 58, 60)),
    shape(saloon, "ms_mustang_green", glass=(62, 52, 56)),
    shape(saloon, "ms_rx8_red ms_rx8_yellow", glass=(76, 76, 76)),
    shape(saloon, "ms_tuscon_blue ms_tuscon_brown ms_tuscon_red"),
    shape(saloon, "ms_tuscon_white"),
    shape(pickup, "PMNV_Pickup_0 PMNV_Pickup_1", sills, sill=(0, 56, 128)),
    shape(pickup, "PMNV_Pickup_2 PMNV_Pickup_3", sills, sill=(0, 56, 128)),
    shape(pickup, "mhz_old_car_2", rails, glass=(160, 160, 160),
          gap=(32, 24, 24)),
    shape(pickup, "mhz_old_car_3", stripe, glass=(96, 96, 96),
          bed=(180, 132, 80), blue=(3, 11, 188)),
    shape(pickup, "ms1_carrybrown ms_carry_brown ms_carry_white"
          " ms_carryblue"),
    shape(open_car, "MHz_car_0", inside=(16, 18, 18), seat=(105, 100, 115),
          glass=(125, 135, 150)),
    shape(open_car, "ms1_ctcar_roadstergreen ms_coupe_green",
          inside=(70, 50, 45), seat=(222, 180, 160), glass=(140, 130, 130)),
    shape(vintage, "AVG_car_0", glass=(180, 180, 180), guard=(0, 0, 0)),
    shape(vintage, "green_car_0", glass=(130, 150, 175)),
    shape(vintage, "MHz_car_9", glass=(190, 190, 195)),
    shape(vintage, "MS_28_mercedes_brown MS_28_mercedes_red",
          glass=(95, 105, 115), guard=(20, 20, 20)),
    shape(vintage, "MS_30s_car_green MS_30s_car_grey MS_30s_car_white",
          glass=(75, 85, 95)),
    shape(vintage, "MS_packard_brown MS_packard_white", packard,
          glass=(60, 48, 42)),
    shape(vintage, "ms_1932_dodge_green ms_1932_dodge_yellow",
          glass=(62, 80, 105), guard=(20, 20, 24)),
    shape(vintage, "mhz_old_car_1", lettering, glass=(160, 160, 160)),
    shape(beetle, "AVG_car_1", glass=(150, 150, 150), guard=(0, 0, 0)),
    shape(beetle, "MHz_car_8", glass=(134, 128, 134)),
    shape(own.ambulance, "ambulance_0", glass=WINDOW, head=YELLOW,
          blue=(0, 0, 255), cross=(128, 0, 0)),
    shape(own.ambulance, "ambulance_1", glass=WINDOW, head=YELLOW,
          blue=(0, 0, 255), cross=(0, 72, 0)),
    shape(own.ambulance_bus, "MHz_car_10", blue=(0, 0, 255),
          cross=(252, 62, 18), panel=(255, 255, 128), mark=(107, 57, 255)),
    shape(own.army_lorry, "VS_T-813-cammo"),
    shape(own.container_lorry, "PMNV_car_0 PMNV_car_1",
          white=(227, 227, 255)),
    shape(own.dust_cart, "RVg_dumptruck_1", cab=WHITE),
    shape(own.dust_cart, "RVg_dumptruck_2", cab=WHITE, skirt=(96, 150, 96),
          low=(130, 170, 130)),
    shape(own.school_bus, "school_bus_0", glass=WINDOW, head=YELLOW,
          black=(0, 0, 0), mirror=(184, 176, 184)),
    shape(own.skip_lorry, "RVg_dumptruck_3 RVg_dumptruck_6", own.green_waste,
          cab=WHITE, lift=ORANGE,
          load=(24, 56, 8), leaf=(78, 120, 16), twig=(92, 64, 8)),
    shape(own.skip_lorry, "RVg_dumptruck_4 RVg_dumptruck_5",
          cab=WHITE, lift=ORANGE),
]


def specs(found) -> dict[str, dict]:
    """Name -> what `parts.build` takes, of what `fit.py` found."""
    return {name: s.spec(found[s.names[0]]["measures"], paints)
            for s in SHAPES
            for name, paints in found[s.names[0]]["paints"].items()}
