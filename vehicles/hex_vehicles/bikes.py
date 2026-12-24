"""The private cars that are none: a chopper, a trike and a policeman on
his motorcycle.  Wheels, handlebar and rider are too thin to be measured
as sections, so they are built like the motorcycles of the pedestrians;
only where they stand comes from the measurements."""
from __future__ import annotations

from tools.threed.riders import STEEL, TYRE, motorcycle, rider, ring
from tools.threed.sprite_kit import Body

LAMP = (255, 255, 83)
UPRIGHT = {"back": 0.064, "arm": 0.008}      # how they sit


def chopper() -> Body:
    """The front wheel far out on a long fork."""
    red, dark = (255, 0, 0), (156, 0, 0)
    m = motorcycle(red, (224, 218, 124), (160, 20, 16), (170, 122, 0),
                   **UPRIGHT)
    for s in (-0.075, 0.085):
        ring(m, s, 0.030, 0.012, 0.012, red)
    m.box(-0.06, 0.03, -0.02, 0.02, 0.036, 0.062, dark)
    return m


def trike() -> Body:
    green, dark = (110, 255, 130), (40, 120, 50)
    m = Body()
    ring(m, 0.09, 0.030, 0.016, 0.010, TYRE)
    for p in (-0.036, 0.036):
        wheel = Body()
        ring(wheel, -0.055, 0.036, 0.036, 0.014, TYRE)
        m.add(wheel, p=p)
        m.box(-0.09, -0.02, p - 0.016, p + 0.016, 0.074, 0.082, green)
    m.box(-0.08, 0.03, -0.026, 0.026, 0.026, 0.060, (44, 62, 82))
    m.box(-0.01, 0.05, -0.018, 0.018, 0.060, 0.084, green)
    m.box(0.06, 0.115, -0.012, 0.012, 0.064, 0.074, green)
    m.bar((0.09, 0.0, 0.03), (0.05, 0.0, 0.11), 0.016, dark)
    m.bar((0.048, -0.045, 0.112), (0.048, 0.045, 0.112), 0.010, STEEL)
    m.box(0.064, 0.074, -0.01, 0.01, 0.084, 0.10, LAMP)
    rider(m, (150, 112, 92), (240, 134, 26), (44, 62, 96), (-0.03, 0.078),
          (0.046, 0.114), 0.03, **UPRIGHT)
    return m


def police() -> Body:
    """Cases over the hind wheel, a fairing and a blue light in front."""
    white, grey, black = (238, 228, 222), (168, 156, 150), (44, 44, 46)
    m = Body()
    for s in (-0.07, 0.085):
        ring(m, s, 0.036, 0.020, 0.013, TYRE)
    m.box(-0.045, 0.05, -0.026, 0.026, 0.022, 0.070, grey)
    m.box(-0.005, 0.06, -0.022, 0.022, 0.070, 0.092, white)
    m.box(-0.06, 0.0, -0.022, 0.022, 0.070, 0.086, black)
    m.box(0.055, 0.12, -0.018, 0.018, 0.072, 0.084, white)
    m.box(-0.01, 0.045, -0.040, 0.040, 0.030, 0.062, white, grey)
    for p in (-0.052, 0.052):
        m.box(-0.115, -0.045, p - 0.025, p + 0.025, 0.040, 0.092, white, grey)
    m.box(-0.12, -0.08, -0.024, 0.024, 0.088, 0.116, white)
    m.box(0.06, 0.08, -0.034, 0.034, 0.080, 0.118, white)
    m.box(0.056, 0.064, -0.028, 0.028, 0.118, 0.142, (150, 172, 178))
    m.box(0.080, 0.090, -0.022, 0.022, 0.098, 0.118, (60, 76, 220))
    rider(m, black, (104, 178, 184), black, (-0.035, 0.088), (0.052, 0.122),
          0.02, **UPRIGHT)
    return m


BIKES = {"MOTO_RIDER_0": chopper, "MOTO_RIDER_1": trike,
         "police_bike_0": police}


def model(name: str, spec) -> Body | None:
    if name not in BIKES:
        return None
    m = BIKES[name]()
    middle = (spec["sections"][0]["s"][0] + spec["sections"][-1]["s"][1]) / 2
    placed = Body()
    placed.add(m, middle)
    return placed
