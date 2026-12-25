"""The model of a road, rail or water vehicle from its measured `body`
(`measure.py`): sections one behind the other, each with its walls, a
roof with bevelled edges and, where it stands higher than the next one,
an end wall; posts, pantographs and trolley poles over them."""
from __future__ import annotations

import math

from tools.threed.render import ELEV
from tools.threed.special_colours import lit
from tools.threed.sprite_kit import Body, Shades

ARM = 0.016         # thickness of a pole, a pixel of the hex view
# So high that its top and its side together take that pixel.
FLAT = ARM * (1 - math.sin(ELEV)) / math.cos(ELEV)
COLLECTOR = 0.40    # half of a pantograph's, a share of the vehicle's width
RIM = 0.010         # thickness of the boards round an open bed
ROUND = 0.30        # share of the width a boiler's or a tank's bevel takes
# A height is measured as if the roof were flat.  A barrel that ends as high
# on the screen stands higher by this share of its width.
BARREL = (1 - (1 - math.sin(ELEV)) / math.cos(ELEV)) / 2


def sunlight(shares):
    """The light on a vehicle whose drawings show its flanks and its ends,
    `shares` of either, as bright turned away from the sun and towards it,
    where the side view shows them as painted: `Body.shown`."""
    def light(own, normal, sun):
        x, y, z = normal
        flat = math.hypot(x, y)
        if flat < 1e-6:
            return 1.0
        towards = -(x * sun[0] + y * sun[1]) / flat / math.hypot(*sun[:2])
        away, facing = shares[int(abs(own[0]) > abs(own[1]))]
        half = math.sqrt(0.5)       # of the way: a wall square to the camera
        wall = away + (1.0 - away) * max(towards, 0.0) / half \
            if towards < half else \
            1.0 + (facing - 1.0) * (towards - half) / (1.0 - half)
        return wall + (1.0 - wall) * max(z, 0.0)

    def shown(paint, own, normal, sun):
        share = light(own, normal, sun)
        if abs(share - 1.0) > 0.05 and len(set(paint)) == 1:
            # The greys that do not darken at night are paint here, which
            # pak128 shaded as any other.
            paint = (*paint[:2], paint[2] - (paint[2] > 0))
        return lit(paint, share)
    return shown


def pieces(stretches, colour):
    """`(from, to, colour)` all along a band, the `stretches` between its
    own colour."""
    at, out = 0.0, []
    for a, b, other in stretches:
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


def abreast(post, across, w):
    """Two posts, `across` of the width `w` apart, for one measured in the
    middle: the nearer of two hides behind no roof, the farther rises the
    highest."""
    s0, s1, z0, z1, lean, _, colour = post
    up = across * w / 2 * math.tan(ELEV)
    return [s0, s1, round(z0 + up, 3), round(z1 - up, 3), lean, across, colour]


def closed(roof) -> list:
    """The bands of a `roof` that one cannot see through, as a boiler's."""
    own = main_colour(roof)
    return [[a, b, colour or own, [[p, q, c or own] for p, q, c in runs]]
            for a, b, colour, runs in roof]


class Plan:
    """The half width along a vehicle, drawn in at round ends."""

    def __init__(self, spec):
        s0, s1 = spec["sections"][0]["s"][0], spec["sections"][-1]["s"][1]
        half = spec["w"] / 2
        (in0, along0), (in1, along1) = spec.get("ends", ((0, 0), (0, 0)))
        room = 0.4 * (s1 - s0)
        self.at = [(s0, half - in0), (s0 + min(along0, room), half),
                   (s1 - min(along1, room), half), (s1, half - in1)]

    def __call__(self, s: float) -> float:
        for (a, wa), (b, wb) in zip(self.at, self.at[1:]):
            if s <= b and b > a:
                return wa + (wb - wa) * max(s - a, 0.0) / (b - a)
        return self.at[-1][1]

    def cut(self, a: float, b: float):
        """The stretches of `a` to `b` along which it is straight."""
        stops = [a, *(s for s, _ in self.at[1:3] if a + 1e-6 < s < b - 1e-6),
                 b]
        return zip(stops, stops[1:])


class Slim:
    """A `share` of the half width of a plan."""

    def __init__(self, plan: Plan, share: float):
        self.plan, self.share, self.cut = plan, share, plan.cut

    def __call__(self, s: float) -> float:
        return self.share * self.plan(s)


def clipped(bands, lo, hi, down=0.0) -> list:
    """What `bands` have between `lo` and `hi`, brought `down`."""
    return [[max(a, lo) - down, min(b, hi) - down, *rest]
            for a, b, *rest in bands if min(b, hi) > max(a, lo)]


def stepped(sec, w) -> list[tuple[dict, float]]:
    """A section and the share of the width it takes; two where it is
    narrower, `sec["wide"]`, from the ledge at the height `sec["step"]`
    up, as a boiler over its running plate or a frame between its wheels.
    It was measured as wide as the vehicle: a wall that stands further in
    is seen higher, and begins where the ledge before it ends."""
    if "wide" not in sec:
        return [(sec, 1.0)]
    share, step, slope = sec["wide"], sec["step"], math.tan(ELEV)
    up = (1.0 - share) * w / 2 * slope
    low = max(sec["h"])
    upper = {**sec, "h": [h + up for h in sec["h"]]}
    for side in ("side", "right"):
        if side in sec:
            seen = [*sec[side], *([low + a * slope, low + b * slope, *rest]
                                  for a, b, *rest in sec["roof"])]
            upper[side] = clipped(seen, step + up if step else 0.0,
                                  low + 2 * up, up if step else 0.0)
    a, b = 2 * up / slope, sec["roof"][-1][1]
    upper["roof"] = clipped(sec["roof"], min(a, 0.8 * b), b, min(a, 0.8 * b))
    for end in ("front", "back"):
        if end in sec:
            upper[end] = [
                [z0, z1, c, [[*(min(max((v - 0.5) / share + 0.5, 0.0), 1.0)
                                for v in run[:2]), *run[2:]] for run in runs]]
                for z0, z1, c, runs in sec[end]]
    if not step:
        return [(upper, share)]
    ledge = next((band for band in sec["side"] if band[1] > step + up / 2),
                 sec["side"][-1])
    lower = {**sec, "h": [step, step], "roof": [[0.0, 1.0, *ledge[2:]]]}
    return [(lower, 1.0), (upper, share)]


def section(m: Body, sec, bevel, plan: Plan, ends=(True, True)) -> None:
    s0, s1 = sec["s"]
    h0, h1 = sec["h"]

    def high(s):
        return h0 + (h1 - h0) * (s - s0) / (s1 - s0)

    def stretches(runs, colour):
        for a, b, c in pieces(runs, colour):
            for sa, sb in plan.cut(s0 + (s1 - s0) * a, s0 + (s1 - s0) * b):
                yield sa, sb, c

    def under(pieces, *heights):
        """Cut also where a sloping top comes down to one of the `heights`,
        so that a band ends on it as the bands next to it do."""
        stops = [s0 + (z + bevel - h0) * (s1 - s0) / (h1 - h0)
                 for z in heights] if h0 != h1 else []
        for a, b, c in pieces:
            cuts = [a, *sorted(s for s in stops if a + 1e-6 < s < b - 1e-6), b]
            for sa, sb in zip(cuts, cuts[1:]):
                yield sa, sb, c

    for way, side in ((1, sec["side"]), (-1, sec.get("right", sec["side"]))):
        for k, (z0, z1, colour, runs) in enumerate(side):
            last = k == len(side) - 1
            for sa, sb, c in under(stretches(runs, colour), z0, z1):
                ta, tb = (max(high(s) - bevel, 0.01) for s in (sa, sb))
                pa, pb = way * plan(sa), way * plan(sb)
                m.face([(sa, pa, min(z0, ta)), (sb, pb, min(z0, tb)),
                        (sb, pb, tb if last else min(z1, tb)),
                        (sa, pa, ta if last else min(z1, ta))], c,
                       ((sa + sb) / 2, 0.0, (z0 + z1) / 2))
    if "bed" in sec:
        stops = [s0, *(b for _, b in plan.cut(s0, s1))]
        trough(m, sec, plan, high, stops, ends)
        return
    depth = sec["roof"][-1][1] or 1.0
    for k, (q0, q1, colour, runs) in enumerate(sec["roof"]):
        for sa, sb, c in stretches(runs, colour):
            ha, hb = high(sa), high(sb)

            def across(s, q):
                half = plan(s)
                return min(max(half * (1 - 2 * q / depth), bevel - half),
                           half - bevel)
            m.face([(sa, across(sa, q0), ha), (sb, across(sb, q0), hb),
                    (sb, across(sb, q1), hb), (sa, across(sa, q1), ha)],
                   c, ((sa + sb) / 2, 0.0, -1.0))
            for edge, way in ((0, 1), (len(sec["roof"]) - 1, -1)):
                if k == edge:
                    pa, pb = plan(sa), plan(sb)
                    m.face([(sa, way * pa, ha - bevel),
                            (sb, way * pb, hb - bevel),
                            (sb, way * (pb - bevel), hb),
                            (sa, way * (pa - bevel), ha)], c,
                           ((sa + sb) / 2, 0.0, 0.0))


def at(bands, share):
    """The band at a `share` of the way through `bands`."""
    end = share * bands[-1][1]
    return next(b for b in bands if b[1] >= end)


def trough(m: Body, sec, half, high, stops, ends) -> None:
    """What a section that is open on top has in the place of a roof: the
    `rim` of its boards, their insides and a floor `sec["bed"]` lower.  It
    is `half(s)` wide and `high(s)` high, straight between the `stops`,
    and has an inner wall at those of its `ends` that are true."""
    s0, s1 = sec["s"]
    _, _, floor, runs = at(sec["roof"], 0.4)
    deep, wall = sec["bed"], at(sec["roof"], 0.8)[2] or floor
    edges = sec["side"][-1][2], sec["roof"][0][2], sec["roof"][-1][2]
    rim = sec.get("rim") or max(filter(None, edges), key=sum, default=wall)
    for a, b in zip(stops, stops[1:]):
        za, zb = high(a), high(b)
        for way in (1, -1):
            pa, pb = way * half(a), way * half(b)
            qa, qb = pa - way * RIM, pb - way * RIM
            m.face([(a, pa, za), (b, pb, zb), (b, qb, zb), (a, qa, za)],
                   rim, (a, 0.0, -1.0))
            m.face([(a, qa, za), (b, qb, zb), (b, qb, zb - deep),
                    (a, qa, za - deep)], wall, ((a + b) / 2, 2 * pa, za))
    for a, b, c in pieces(runs, floor):
        at_ = [s0 + (s1 - s0) * a, s0 + (s1 - s0) * b]
        at_[1:1] = [s for s in stops if at_[0] < s < at_[1]]
        for a, b in zip(at_, at_[1:]):
            za, zb = high(a) - deep, high(b) - deep
            pa, pb = half(a) - RIM, half(b) - RIM
            m.face([(a, pa, za), (b, pb, zb), (b, -pb, zb), (a, -pa, za)],
                   c or wall, (a, 0.0, -1.0))
    for s, way, closed in ((s0, 1, ends[0]), (s1, -1, ends[1])):
        if closed:
            p, z = half(s) - RIM, high(s)
            m.box(*sorted((s, s + way * RIM)), -p, p, z - deep, z, wall, rim)


def flat(secs, height, floor) -> list[dict]:
    """The sections `secs` cut down to a wagon as high as `height`, with a
    `floor` of that colour."""
    return [{"s": sec["s"], "h": [height, height],
             **{side: sec[side] for side in ("side", "right") if side in sec},
             "roof": [[0.0, 1.0, floor, []]]} for sec in secs]


def vat(m: Body, s, p, long, wide, z0, z1, colours, upright=False) -> None:
    """A round vessel standing on `z0`, `long` along the vehicle: the
    first of its `colours` is that of its foot, the others are its shades;
    an `upright` one is as wide below as in the middle."""
    foot, shades = tuple(colours[0]), Shades(map(tuple, colours[1:]))
    n, k = 20, 12
    rings = []
    for i in range(k + 1):
        up = -math.pi / 2 + math.pi * i / k
        out = 1.0 if upright and up < 0 else math.cos(up)
        rings.append([(s + long / 2 * out * math.cos(math.tau * j / n),
                       p + wide / 2 * out * math.sin(math.tau * j / n),
                       (z0 + z1) / 2 + (z1 - z0) / 2 * math.sin(up))
                      for j in range(n)])
    inside = (s, p, (z0 + z1) / 2)
    for i, (low, high) in enumerate(zip(rings, rings[1:])):
        for j in range(n):
            m.face([low[j], low[(j + 1) % n], high[(j + 1) % n], high[j]],
                   foot if i < k // 5 else shades, inside)


def end_wall(m: Body, s, z_from, height, half, bevel, bands, colour,
             forwards) -> None:
    """The wall that closes a section at `s` over `z_from`, painted with
    `bands` where they reach, with the roof's bevel on its corners."""
    w = 2 * half
    inside = (s - (1.0 if forwards else -1.0), 0.0, height / 2)

    def wall(p0, p1, z0, z1, c):
        if z1 > z0:
            m.face([(s, p0, z0), (s, p1, z0), (s, p1, z1), (s, p0, z1)], c,
                   inside)
    top = height - bevel
    painted = z_from
    for z0, z1, c, runs in bands:
        for a, b, cc in pieces(runs, c):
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


def lamp(m: Body, item, plan: Plan) -> None:
    """A light just before the wall it is on."""
    where, a, b, z0, z1, s, colour = item
    out = 0.003
    if where in ("left", "right"):
        way = 1 if where == "left" else -1
        m.face([(a, way * (plan(a) + out), z0), (b, way * (plan(b) + out), z0),
                (b, way * (plan(b) + out), z1),
                (a, way * (plan(a) + out), z1)], colour, (a, 0.0, z0))
        return
    way, half = 1 if where == "front" else -1, plan(s)
    p0, p1 = (way * half * (2 * v - 1) for v in (a, b))
    s += way * out
    m.face([(s, p0, z0), (s, p1, z0), (s, p1, z1), (s, p0, z1)], colour,
           (s - way, 0.0, z0))


def wheel(m: Body, s, r, tyre, hub, plan: Plan) -> None:
    ring = [(math.cos(math.tau * (k + 0.5) / 8), math.sin(math.tau
             * (k + 0.5) / 8)) for k in range(8)]
    for way in (1, -1):
        for size, out, colour in ((r, 0.002, tyre), (0.45 * r, 0.004, hub)):
            p = way * (plan(s) + out)
            pts = [(s + size * x, p, r + size * z) for x, z in ring]
            for i in range(1, 7):
                m.face([pts[0], pts[i], pts[i + 1]], colour, (s, 0.0, r))


def pantograph(m: Body, s0, s1, z0, z1, kind, w, colour) -> None:
    """The arms between a roof at `z0` and the collector across it at
    `z1`: a `diamond`, or a single arm with its knee `ahead` of its foot
    or `behind` it."""
    knee = z0 + 0.45 * (z1 - z0)
    mid, half = (s0 + s1) / 2, (s1 - s0) / 2
    if kind == "diamond":
        head = mid
        arms = [((mid + 0.3 * way * half, 0.22 * w), way * half + mid)
                for way in (1, -1)]
    else:
        way = 1 if kind == "ahead" else -1
        head = mid - 0.6 * way * half
        arms = [((mid - way * half, 0.0), mid + way * half)]
    for (foot, out), s in arms:
        for p in sorted({out, -out}):
            m.bar((foot, p, z0), (s, p, knee), ARM, colour)
            m.bar((s, p, knee), (head, 0.5 * p, z1), ARM, colour)
    m.bar((head, -COLLECTOR * w, z1), (head, COLLECTOR * w, z1), ARM, colour)


def bed_ends(secs, i: int) -> tuple[bool, bool]:
    """Whether the open section `i` has a wall at its back and its front,
    or goes on in the next one."""
    return tuple(not (0 <= j < len(secs) and "bed" in secs[j])
                 for j in (i - 1, i + 1))


def build(spec, *, round_=()) -> Body:
    """`round_` holds the numbers of the sections with a round back."""
    m = Body()
    if "light" in spec:
        m.shown = sunlight(spec["light"])
    w, plan = spec["w"], Plan(spec)
    secs, parts = spec["sections"], []
    for i, sec in enumerate(secs):
        for part, share in stepped(sec, w):
            across = share * w
            top = i in round_ and max(part["h"]) >= max(sec["h"])
            if top:
                part = {**part, "h": [h + BARREL * across for h in part["h"]],
                        "roof": closed(part["roof"])}
            bevel = 0.0 if "bed" in part else \
                (ROUND if top else spec["bevel"]) * across
            parts.append((i, part, share, bevel))
    for i, sec, share, bevel in parts:
        own = plan if share == 1.0 else Slim(plan, share)
        section(m, sec, bevel, own, bed_ends(secs, i))
        colour = main_colour(sec["side"])
        for end, other, key in ((1, i + 1, "front"), (0, i - 1, "back")):
            # What a neighbour as wide covers, up to the shoulders of its
            # roof.
            crown, shoulder = max(
                ((part["h"][1 - end], part["h"][1 - end] - round_off)
                 for k, part, wide, round_off in parts
                 if k == other and wide >= share), default=(0.0, 0.0))
            if sec["h"][end] > crown + 0.005 \
                    or sec["h"][end] - bevel > shoulder + 0.005:
                end_wall(m, sec["s"][end], max(shoulder, 0.0), sec["h"][end],
                         own(sec["s"][end]), bevel, sec.get(key, []),
                         colour, end == 1)
    secs = [part for i, part, *_ in parts]
    for item in spec.get("vats", ()):
        vat(m, *item)
    for item in spec["lamps"]:
        lamp(m, item, plan)
    for item in spec["wheels"]:
        wheel(m, *item, plan)
    for s0, s1, z1, kind, colour in spec.get("arms", ()):
        roof = max((max(sec["h"]) for sec in secs
                    if sec["s"][0] < s1 and s0 < sec["s"][1]), default=0.0)
        pantograph(m, s0, s1, min(roof, z1 - 0.02), z1, kind, w, colour)
    for s0, s1, z0, z1, lean, across, colour in spec["posts"]:
        if colour is None:
            continue
        roof = max([sec["h"][0] for sec in secs]
                   + [item[5] for item in spec.get("vats", ())])
        if z1 < roof / 2:       # a drawbar
            at, tip = min(((abs(e - s), e, s0 + s1 - s)
                           for sec in secs for e in sec["s"]
                           for s in (s0, s1)))[1:]
            z = max((z0 + z1) / 2, 0.03)
            # as high on the screen as its two arms are apart
            out = max(z1 - z0 - ARM, 0.0) / 2 / math.tan(ELEV)
            for p in (-out, out):
                m.bar((at, p, z), (tip, 0.0, z), ARM, colour, FLAT)
            continue
        under = [max(sec["h"]) for sec in secs
                 if sec["s"][0] < s1 and s0 < sec["s"][1]]
        z0 = min(z0, max(under) if across and under else roof)
        wide = s1 - s0
        places = (-across * w / 2, across * w / 2) if across else (0.0,)
        if lean and wide > 0.035:
            ends = ((s0, z0), (s1, z1)) if lean > 0 else ((s1, z0), (s0, z1))
            for p in places:
                m.bar(*((s, p, z) for s, z in ends), ARM, colour, FLAT)
        else:
            mid = (s0 + s1) / 2
            half = min(max(wide / 2, ARM / 2), 0.009 if across else 0.035)
            for p in places:
                # its far edge is what was measured
                m.box(mid - half, mid + half, p - half, p + half, z0,
                      z1 - (half - ARM / 2) * math.tan(ELEV),
                      colour)
    return m


HANGER, FRAME, WHEEL = (126, 82, 54), (120, 116, 112), (130, 4, 10)
WHEELBASE = 0.13        # of a bogie on the rail


def hang(m: Body, spec, beam) -> None:
    """Lift the car `m` as far off the ground as it was drawn, and hang it
    from a rail at the height `beam`, from as many bogies and as far apart
    as were drawn over it, or from one."""
    lift = spec["z"]
    m.faces = [(pts + (0.0, 0.0, lift), n, c) for pts, n, c in m.faces]
    s0 = spec["sections"][0]["s"][0]
    s1 = spec["sections"][-1]["s"][1]
    roof = lift + min(sec["h"][0] for sec in spec["sections"])
    # Of what is drawn over the roof the rods are thin, the bogies long.
    drawn = [(a + b) / 2 for a, b, *_ in spec["posts"] if b - a > 0.1] or [0]
    reach = (max(drawn) - min(drawn)) / 2
    half = min(WHEELBASE / 2, 0.2 * (s1 - s0))
    for at in sorted({(s0 + s1) / 2 - reach, (s0 + s1) / 2 + reach}):
        m.box(at - 0.011, at + 0.011, -0.011, 0.011, roof, beam, HANGER)
        m.box(at - half, at + half, -0.010, 0.010, beam - 0.016, beam, FRAME)
        for s in (at - half, at + half):
            m.box(s - 0.014, s + 0.014, -0.016, 0.016, beam - 0.022,
                  beam + 0.010, WHEEL)


def funnel(m: Body, spec) -> None:
    """Chimney near the front and a dome behind it, on an engine whose own
    were too low to measure."""
    front = spec["sections"][-1]["s"][1]
    for back, height, half in ((0.07, 0.014, 0.022), (0.17, 0.008, 0.026)):
        s = front - back
        sec = next((x for x in spec["sections"] if x["s"][0] <= s < x["s"][1]),
                   spec["sections"][-1])
        z = max(sec["h"]) + BARREL * spec["w"]
        colour = [int(0.7 * v) for v in main_colour(sec["roof"])
                  or (60, 60, 60)]
        m.box(s - half, s + half, -half, half,
              z - 0.02, z + height, colour)
