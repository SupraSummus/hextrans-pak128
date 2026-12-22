"""The model of a road, rail or water vehicle from its measured `body`
(`measure.py`): sections one behind the other, each with its walls, a
roof with bevelled edges and, where it stands higher than the next one,
an end wall; posts, pantographs and trolley poles over them."""
from __future__ import annotations

from tools.threed.sprite_kit import Body

# How much of the width the bevel of a roof takes on either side.
BEVEL = 0.12
ROUND = 0.30            # of a boiler or a tank
END = 0.16              # how far from an end a wall still shows its face


def pieces(stretches, colour, other):
    """`(from, to, colour)` along a band, its stretches in `other`."""
    at, out = 0.0, []
    for a, b in stretches:
        if a > at:
            out.append((at, a, colour))
        out.append((a, b, other))
        at = b
    if at < 1.0:
        out.append((at, 1.0, colour))
    return out


def main_colour(side):
    """The colour that covers most of a side."""
    solid = [b for b in side if b[2] is not None]
    return max(solid, key=lambda b: b[1] - b[0])[2] if solid else None


def section(m: Body, sec, w, round_) -> None:
    s0, s1 = sec["s"]
    h0, h1 = sec["h"]
    bevel = (ROUND if round_ else BEVEL) * w
    half = w / 2

    def at(t):
        return s0 + (s1 - s0) * t, h0 + (h1 - h0) * t

    for k, (z0, z1, colour, other, runs) in enumerate(sec["side"]):
        last = k == len(sec["side"]) - 1
        for a, b, c in pieces(runs, colour, other):
            (sa, ha), (sb, hb) = at(a), at(b)
            wall = [(sa, z0), (sb, z0), (sb, z1), (sa, z1)]
            tops = [max(ha - bevel, 0.01), max(hb - bevel, 0.01)]
            zs = [min(z0, tops[0]), min(z0, tops[1]),
                  tops[1] if last else min(z1, tops[1]),
                  tops[0] if last else min(z1, tops[0])]
            for side in (half, -half):
                m.face([(s, side, z) for (s, _), z in zip(wall, zs)], c,
                       ((sa + sb) / 2, 0.0, (z0 + z1) / 2))
    depth = sec["roof"][-1][1] or w
    for k, (q0, q1, colour, other, runs) in enumerate(sec["roof"]):
        lo = half - w * q0 / depth
        hi = half - w * q1 / depth
        lo, hi = (min(max(v, -half + bevel), half - bevel) for v in (lo, hi))
        for a, b, c in pieces(runs, colour, other):
            (sa, ha), (sb, hb) = at(a), at(b)
            m.face([(sa, lo, ha), (sb, lo, hb), (sb, hi, hb), (sa, hi, ha)],
                   c, ((sa + sb) / 2, (lo + hi) / 2, -1.0))
            for edge, p in ((0, half), (len(sec["roof"]) - 1, -half)):
                if k == edge:
                    q = p - bevel if p > 0 else p + bevel
                    m.face([(sa, p, ha - bevel), (sb, p, hb - bevel),
                            (sb, q, hb), (sa, q, ha)], c,
                           ((sa + sb) / 2, 0.0, 0.0))


def end_wall(m: Body, s, z_from, height, w, bands, colour, forwards) -> None:
    """The wall that closes a section at `s` over `z_from`, painted with
    `bands` where they reach, with the roof's bevel on its corners."""
    half, bevel = w / 2, BEVEL * w
    inside = (s - (1.0 if forwards else -1.0), 0.0, height / 2)

    def wall(p0, p1, z0, z1, c):
        if z1 > z0:
            m.face([(s, p0, z0), (s, p1, z0), (s, p1, z1), (s, p0, z1)], c,
                   inside)
    top = height - bevel
    painted = 0.0
    for z0, z1, c, other, runs in bands:
        for a, b, cc in pieces(runs, c, other):
            # a view from the front has the vehicle's left on the right
            p0, p1 = (-half + w * v if forwards else half - w * v
                      for v in (a, b))
            wall(p0, p1, max(z0, z_from), min(z1, top), cc)
        painted = z1
        colour = c or colour
    wall(-half, half, max(painted, z_from), top, colour)
    if height > z_from + bevel:
        m.face([(s, -half, top), (s, half, top), (s, half - bevel, height),
                (s, -half + bevel, height)], colour, inside)


def pantograph(m: Body, s0, s1, z0, z1, w, colour) -> None:
    """Two arms folded at the knee, the collector across the top."""
    mid, reach = (s0 + s1) / 2, min((s1 - s0) / 2, 0.06)
    for p in (-0.2 * w, 0.2 * w):
        m.bar((mid - reach / 2, p, z0), (mid + reach, p, (z0 + z1) / 2),
              0.012, colour)
        m.bar((mid + reach, p, (z0 + z1) / 2), (mid, p, z1), 0.012, colour)
    m.bar((mid, -0.42 * w, z1), (mid, 0.42 * w, z1), 0.016, colour)


def build(spec, *, electric=False, round_=()) -> Body:
    """`round_` holds the numbers of the sections with a round back."""
    m = Body()
    secs, w = spec["sections"], spec["w"]
    for i, sec in enumerate(secs):
        section(m, sec, w, i in round_)
    front, back = secs[-1]["s"][1], secs[0]["s"][0]
    for i, sec in enumerate(secs):
        colour = main_colour(sec["side"])
        ahead = secs[i + 1]["h"][0] if i + 1 < len(secs) else 0.0
        behind = secs[i - 1]["h"][1] if i else 0.0
        if sec["h"][1] > ahead + 0.005:
            near = front - sec["s"][1] < END
            end_wall(m, sec["s"][1], ahead, sec["h"][1], w,
                     spec["front"] if near else [], colour, True)
        if sec["h"][0] > behind + 0.005:
            near = sec["s"][0] - back < END
            end_wall(m, sec["s"][0], behind, sec["h"][0], w,
                     spec["back"] if near else [], colour, False)
    for s0, s1, z0, z1, lean, colour in spec["posts"]:
        if colour is None:
            continue
        roof = max(sec["h"][0] for sec in secs)
        if z1 < roof / 2:       # a drawbar
            at, z = min(((abs(e - s), e)
                         for sec in secs for e in sec["s"]
                         for s in (s0, s1)))[1], \
                max((z0 + z1) / 2, 0.03)
            m.bar((min(s0, at), 0.0, z), (max(s1, at), 0.0, z), 0.02, colour)
            continue
        z0 = min(z0, roof)
        if lean and s1 - s0 > 0.035:
            ends = ((s0, z0), (s1, z1)) if lean > 0 else ((s1, z0), (s0, z1))
            for p in (-0.15 * w, 0.15 * w) if electric else (0.0,):
                m.bar(*((s, p, z) for s, z in ends), 0.012, colour)
        elif electric:
            pantograph(m, s0, s1, z0, z1, w, colour)
        else:
            half = min(max((s1 - s0) / 2, 0.012), 0.035)
            mid = (s0 + s1) / 2
            m.box(mid - half, mid + half, -half, half, z0, z1, colour)
    return m


def hang(m: Body, spec, beam, colour=(100, 78, 44)) -> None:
    """Lift the car `m` as far off the ground as it was drawn, and hang it
    from a rail at the height `beam`: a yoke at either end, or one where
    the car is short."""
    lift = spec["z"]
    m.faces = [(pts + (0.0, 0.0, lift), n, c) for pts, n, c in m.faces]
    s0 = spec["sections"][0]["s"][0]
    s1 = spec["sections"][-1]["s"][1]
    roof = lift + min(sec["h"][0] for sec in spec["sections"])
    reach = 0.28 * (s1 - s0) if s1 - s0 > 0.3 else 0.0
    for at in sorted({(s0 + s1) / 2 - reach, (s0 + s1) / 2 + reach}):
        m.box(at - 0.02, at + 0.02, -0.02, 0.02, roof, beam, colour)
        m.box(at - 0.05, at + 0.05, -0.03, 0.03, beam - 0.02, beam, colour)


def funnel(m: Body, spec, colour=(42, 42, 44)) -> None:
    """Chimney near the front and a dome behind it, on an engine whose own
    were too low to measure."""
    front = spec["sections"][-1]["s"][1]
    for back, height, half in ((0.07, 0.05, 0.022), (0.17, 0.025, 0.026)):
        s = front - back
        sec = next((x for x in spec["sections"] if x["s"][0] <= s < x["s"][1]),
                   spec["sections"][-1])
        z = max(sec["h"])
        m.box(s - half, s + half, -half, half,
              z - 0.02, z + height, colour)
