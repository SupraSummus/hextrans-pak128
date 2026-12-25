"""Private cars that are like no other: each a list of its own, in place of
a kind (`kinds.py`), with its numbers read off pak128's drawing."""
from __future__ import annotations

from .kinds import axles, box, hull


def lorry_cab(s0, s1):
    """The cab of the two dust carts."""
    return [box("cab", s0, s1, 10, 3, 11), box("low", s0, s1 - 4, 10.2, 3, 5),
            box("glass", s1 - 4, s1 - 1, 10.4, 7, 10),
            box("glass", s1 - 7, s1 - 5, 10.4, 8, 10),
            box("glass", s1 - 0.5, s1 + 0.2, 8, 7, 10.3),
            box("head", s1, s1 + 0.2, 2, 3, 4, p=3.5),
            *axles(s0 + 4, 4, 4.8), *axles(-13, 4, 4.8, (2, 5))]


def dust_cart(m):
    return [*lorry_cab(9, 22),
            box("wall", -15, 9, 10, 3, 14),
            box("roof", -15, 9, 10, 13.5, 14.5, r=0.3),
            box("skirt", -15, 9, 10.2, 3, 6),
            box("rib", -13, -12, 10.6, 3, 14, row=(8, 3)),
            box("tail", -22, -15, 10, 3, 12),
            box("rib", -16, -15, 10.4, 5, 12.3),
            box("under", -20, 22, 9, 2, 3),
            box("dark", -22.2, -22, 6, 5, 9),
            box("red", -22.2, -22, 1, 3, 4.2, p=4.4)]


def skip_lorry(m):
    return [*lorry_cab(7, 18),
            box("wall", -21, 2, 10, 3, 11), box("rim", -21, 2, 10, 11, 12),
            box("load", -20, 1, 8, 11, 12.2),
            box("rib", -20, -19, 10.3, 5, 11, row=(8, 3)),
            box("skirt", -21, 2, 10.4, 3, 5),
            box("lift", 4, 6, 10, 3, 12.5), box("frame", 2, 7, 9.6, 2, 8),
            box("frame", 4, 5, 10.3, 3, 10),
            box("under", -21, 18, 9, 2, 3),
            box("red", -21.2, -21, 2, 3, 4, p=4)]


def green_waste(m):
    return [box("leaf", -19, -17.5, 2, 12, 12.6, p=1.2, row=(5, 4)),
            box("leaf", -17, -15.5, 1.5, 12, 12.6, p=3.1, row=(4, 5)),
            box("twig", -18, -16.5, 1.5, 12, 12.4, p=2.8, row=(5, 4))]


def ambulance_bus(m):
    return [box("side", -12, 18, 11, 2, 11),
            box("roof", -12, 17.5, 11, 10.8, 11.3),
            hull("nose", (18, 11, 2, 11), (21, 10.5, 2, 8)),
            hull("glass", (17.8, 9.6, 7.5, 11.1), (20.9, 9.2, 7, 8.6)),
            box("glass", 13, 18, 11.3, 7, 10),
            box("dark", 2, 9, 11.3, 10, 10.8),
            box("panel", -5, 1, 11.4, 7, 10),
            box("cross", 3, 6, 11.4, 8, 9), box("cross", 4, 5, 11.4, 7, 10),
            box("navy", 9, 11, 11.4, 8, 10),
            box("slate", -9, 0, 11.3, 5, 7), box("slate", -9, -7, 11.3, 8, 10),
            box("mark", 3, 7, 3, 11, 12.4),
            box("stem", -7, -6, 1, 11, 12.5, row=(2, 18)),
            box("blue", -7, -6, 1, 12.5, 13.5, row=(2, 18)),
            box("cross", -12.4, -12, 3, 6, 7),
            box("cross", -12.4, -12, 1, 5, 8),
            box("red", -12.2, -12, 1, 3, 4.2, p=4.6),
            box("bumper", 19, 21.5, 10, 1.5, 3),
            box("orange", 21, 21.2, 1, 3, 4, p=4.6),
            box("head", 21, 21.2, 1.5, 3, 4, p=2.5),
            *axles(-2, 4, 5.3, (2, 16))]


def ambulance(m):
    return [box("body", -15, 7, 11, 2, 10), box("roof", -14, 7, 9, 10, 10.4),
            hull("body", (7, 11, 2, 10), (9.5, 10.5, 2, 7)),
            box("bonnet", 9, 14.5, 10, 2, 5.5),
            hull("glass", (8, 9, 6.5, 9.2), (9.4, 9, 6.5, 7.6)),
            box("glass", 3, 6, 11.4, 7, 9.5),
            box("cross", -9, -4, 11.5, 7, 8),
            box("cross", -7, -6, 11.5, 5, 10),
            box("red", 6, 7, 1, 10.4, 11.6, p=3.2),
            box("blue", 6, 7, 1, 10.4, 11.6, p=2.2),
            box("orange", -15.4, -15, 1, 3, 4, p=3),
            box("red", -15.4, -15, 1, 2, 3, p=3),
            box("head", 14.5, 14.9, 1, 3, 4, p=4),
            box("bumper", 14.5, 15, 10, 1, 2),
            *axles(-8, 4, 5.6, (2, 19))]


def container_lorry(m):
    return [box("box", -22, 4, 11, 3, 11), box("rim", -22, 4, 11.2, 11, 11.6),
            box("roof", -21, 3, 9, 11.6, 12),
            box("rib", -20, -19, 11.6, 3, 11, row=(5, 5.75)),
            box("cab", 5, 15, 11, 3, 11), box("sill", -22, 15, 11.2, 2, 3),
            box("arch", -17, -11, 11.8, 3, 5, row=(2, 22)),
            box("frame", -22, 15, 10.5, 1, 2),
            box("frame", 8, 15.2, 11.4, 7.5, 10.5),
            box("glass", 9, 14, 11.8, 8, 10),
            box("glass", 15.2, 15.5, 9, 8, 10),
            box("grille", 15, 15.4, 5, 3, 5.2),
            box("head", 15, 15.4, 1, 3, 4, p=4.8),
            box("white", 15, 15.4, 1, 4, 5, p=4.8),
            box("red", -22.4, -22, 1, 3, 5, p=4.8),
            *axles(-14, 4, 5.6, (2, 22))]


def school_bus(m):
    return [box("body", -18, 15, 11, 2, 11),
            box("roof", -18, 15, 11, 11, 12, r=0.3),
            hull("body", (15, 10, 2, 7.5), (22, 9, 2, 6.5)),
            hull("roof", (15, 8, 7, 7.7), (22, 7, 6, 6.7)),
            box("black", -17, 15.3, 11.2, 8, 11),
            box("glass", -16, -14, 11.4, 8, 10.3, row=(9, 3)),
            box("black", 12, 14, 11.3, 3, 11),
            box("glass", 15, 15.5, 4, 8, 10),
            box("black", -18, 15, 11.2, 5, 6),
            box("black", -18, 15, 11.2, 2, 3),
            box("glass", -18.3, -18, 3, 8, 10.5, p=3.5),
            box("glass", -18.3, -18, 3, 8, 10.5),
            box("mirror", 14.5, 15.5, 1, 8, 10, p=6.2),
            box("black", 22, 22.2, 6, 3.5, 5.5),
            box("bumper", 22, 22.6, 9.5, 2, 3.5),
            box("head", 22, 22.4, 1.2, 4, 5.2, p=4),
            box("red", -18.4, -18, 1.2, 3, 4.2, p=4.5),
            *axles(-4.5, 4, 5.3, (2, 24))]


def army_lorry(m):
    return [box("sheet", -18, 8, 13, 9, 13.5), box("body", -18, 8, 13, 5, 9),
            box("dark", -18.3, -18, 11, 9.5, 12.5),
            box("body", 8, 20, 13, 4, 13), box("roof", 9, 19, 11, 13, 13.3),
            box("glass", 9, 13, 13.3, 10, 12.7),
            box("glass", 14, 15, 13.3, 10, 12.7),
            box("glass", 16, 20.3, 13.3, 10, 12.7),
            box("body", 20, 20.4, 1, 10, 12.7),
            box("plate", 20, 20.4, 12.5, 5.5, 8),
            box("frame", -19, 21, 11, 2, 4),
            box("frame", 20, 21, 13, 2.5, 4), box("frame", -19, -18, 13, 3, 4),
            box("head", 20.8, 21.3, 1.4, 3, 4.2, p=6),
            box("red", -19.4, -18.8, 1.4, 4, 5.2, p=6),
            *axles(-12, 5, 5.9, (2, 6)), *axles(8, 5, 5.9, (2, 6))]
