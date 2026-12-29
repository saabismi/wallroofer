"""Clean shapes fitted to parking lots: a few straight sides or even curves outside, even strips and rounded islands inside.

The photo says for each place how much it looks like asphalt. A shape is good when it covers much asphalt and little else, and
each corner has its price. So a side stays straight past a parked car, a crown or a shadow.
"""
import logging
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import shapely
from scipy import ndimage

from . import shapes

log = logging.getLogger("roader")
CELL = 0.4
PRICE = 9.0             # square metres of asphalt that a corner must be worth
CROOKED = 4.0           # the same for a side that runs neither along nor across the lot
MARGIN = 5.0            # metres around the detected lot where the shape may lie
ARM = 3.0               # metres; what is narrower than twice this leads to the lot and is no part of its shape
LEAST = 300             # square metres of a lot that gets a clean shape
BEND = 32               # degrees; a smaller turn between two sides is part of a curve
CROWN = 1.2             # metres by which a crown reaches over the asphalt around its island
STRIP = (1.2, 4.5)      # metres; width of a strip of grass or a hedge
LONG = 9.0              # metres of the shortest strip
ISLE = 12.0             # square metres of the smallest island that is no strip
LEAD = 22.0             # metres of the longest way to a road that is looked for
LED = 3.0               # metres between a lot and the end of a road that leads to it
NOTCH = 5.0             # metres; half the width of a notch in the outline that may be a strip of grass
BESIDE = 7.0            # metres from a road within which a lot lies along it
BAY = 8, 35             # metres; length of a bus stop or lay-by
CRUMB = 5.0             # square metres of a hole that is no island
REACH = 15.0            # metres that a strip goes on up to an island in its line
PALE = 0.15             # what the ground of a lot must be worth on average; gravel is worth less and keeps the shape that was found
GAP = 9.0               # metres of a gap in a strip


class Worth:
    """How much each place is worth to the lot, and the sum of it inside any polygon."""

    def __init__(self, photo, lot, apart):
        x0, y0, x1, y1 = lot.buffer(MARGIN + 2).bounds
        self.origin = np.array((x0, y0))
        x, y = np.arange(x0, x1, CELL), np.arange(y0, y1, CELL)
        at = np.stack(np.meshgrid(x, y), -1)
        self.grid = at
        hard = photo.sample(photo.hard, at)
        crown, dark = photo.sample(photo.covered.astype("f4"), at) > 0.5, photo.sample(photo.dark.astype("f4"), at) > 0.5
        self.looks, self.crown = np.where(dark, 0.4, hard), crown
        inside = within(shapes.polygons(lot), at)
        near, other = within(lot.buffer(MARGIN), at), within(apart, at)
        value = np.clip(hard, -1, 1) * np.where(crown, 0.25, 1.0)
        value = np.where(dark, np.where(inside, 0.15, -0.1), value)
        value = np.where(inside, value, np.minimum(value, 0.5))
        value[~near] = -1
        value[other] = -0.03                                       # behind a wall or on a road: cut off afterwards
        self.value = value
        self.sum = np.cumsum(value, 1) * CELL

    def side(self, a, b):
        """What one side adds to the sum inside a polygon that runs against the clock."""
        n = max(int(np.hypot(*(b - a)) / CELL), 1)
        p = a + (b - a) * ((np.arange(n) + 0.5) / n)[:, None]
        c, r = ((p - self.origin) / CELL).T
        r = np.clip(np.round(r).astype(int), 0, self.sum.shape[0] - 1)
        c = np.clip(np.round(c).astype(int), 0, self.sum.shape[1] - 1)
        return float(self.sum[r, c].mean() * (b[1] - a[1]))


def within(g, at):
    shapely.prepare(g)
    return shapely.contains_xy(g, at[..., 0], at[..., 1])


def way(v):
    return np.degrees(np.arctan2(v[..., 1], v[..., 0]))


def off(a, b, turn=180):
    """Degrees between two directions, when a turn by `turn` makes no difference."""
    return np.abs((a - b + turn / 2) % turn - turn / 2)


def main_way(xy):
    """The direction, from 0 to 90 degrees, that most of the outline runs along or across."""
    step = np.roll(xy, -1, 0) - xy
    size, a = np.hypot(*step.T), way(step)
    tried = np.arange(0, 90, 1.0)
    return float(tried[np.argmax([(size * np.exp(-(off(a, t, 90) / 4)**2)).sum() for t in tried])])


def fitted(worth, xy, rounds=12):
    """The outline moved, straightened and simplified until nothing makes it better."""
    main = main_way(xy)
    xy = [np.array(p) for p in xy]

    def price(a, b, c):
        """Of the corner at b."""
        turn = off(way(b - a), way(c - b), 360)
        return PRICE * (0.6 if turn < BEND else 1.0) + (CROOKED if 15 < off(way(c - b), main, 90) and np.hypot(*(c - b)) > 6 and turn > BEND else 0)

    def local(points):
        """Value of a run of sides less the price of its corners."""
        return sum(worth.side(a, b) for a, b in zip(points, points[1:])) - sum(price(a, b, c) for a, b, c in zip(points, points[1:], points[2:]))

    def simple(k, new):
        ring = shapely.Polygon(new)
        return ring.is_valid and ring.area > 0

    for turn in range(rounds):
        changed = False
        k = 0
        while k < len(xy) and len(xy) > 4:                         # corners that are not worth their price
            n = len(xy)
            around = [xy[(k + d) % n] for d in range(-2, 3)]
            new = xy[:k] + xy[k + 1:]
            if local(around[:2] + around[3:]) > local(around) and simple(k, new):
                xy, changed = new, True
            else:
                k += 1
        for k in range(len(xy)):                                   # whole sides moved, or turned along or across the lot
            n = len(xy)
            p, a, b, q = (xy[(k + d) % n] for d in (-1, 0, 1, 2))
            pp, qq = xy[(k - 2) % n], xy[(k + 3) % n]
            along = b - a
            size = np.hypot(*along)
            if size < 0.5:
                continue
            u = along / size
            out = np.array((-u[1], u[0]))
            tries = [(a + d * out, b + d * out) for d in (-3, -1.5, -0.7, -0.3, 0.3, 0.7, 1.5, 3)]
            tries += [(meet(p, a, a + d * out, u), meet(q, b, b + d * out, u)) for d in (-2, -1, -0.4, 0.4, 1, 2)]
            skew = (way(along) - main + 45) % 90 - 45
            if 0.3 < abs(skew) < 20:
                t = np.radians(-skew)
                v = np.array((u[0] * np.cos(t) - u[1] * np.sin(t), u[0] * np.sin(t) + u[1] * np.cos(t)))
                m = (a + b) / 2
                tries += [(m + d * out - v * size / 2, m + d * out + v * size / 2) for d in (-1, 0, 1)]
            bonus = lambda a, b: 3.0 if off(way(b - a), main, 90) < 0.5 else 0.0
            best, pick = local([pp, p, a, b, q, qq]) + bonus(a, b), None
            for s, e in tries:
                if s is None or e is None or (e - s) @ along <= 0:
                    continue
                got = local([pp, p, s, e, q, qq]) + bonus(s, e)
                if got > best + 0.3:
                    new = list(xy)
                    new[k], new[(k + 1) % n] = s, e
                    if simple(k, new):
                        best, pick = got, new
            if pick is not None:
                xy, changed = pick, True
        for k in range(len(xy)):                                   # single corners
            n = len(xy)
            pp, p, a, q, qq = (xy[(k + d) % n] for d in (-2, -1, 0, 1, 2))
            best, pick = local([pp, p, a, q, qq]), None
            for size in (2.5, 1.0, 0.4):
                for t in np.radians(np.arange(0, 360, 45)):
                    s = a + size * np.array((np.cos(t), np.sin(t)))
                    got = local([pp, p, s, q, qq])
                    if got > best + 0.5:
                        new = list(xy)
                        new[k] = s
                        if simple(k, new):
                            best, pick = got, new
            if pick is not None:
                xy, changed = pick, True
        if not changed:
            break
    return np.array(xy)


def meet(p, a, on, u):
    """Where the side from p to a meets the line through `on` in direction u."""
    v = a - p
    cross = v[0] * u[1] - v[1] * u[0]
    if abs(cross) < 0.3 * np.hypot(*v):
        return None
    d = on - p
    t = (d[0] * u[1] - d[1] * u[0]) / cross
    return p + v * t if 0.2 < t < 5 else None


def curved(xy):
    """Sides that turn only a little from one to the next become one even curve; real corners stay, a little rounded."""
    n = len(xy)
    step = np.roll(xy, -1, 0) - xy
    turn = off(way(step), way(np.roll(step, 1, 0)), 360)
    out = []
    for k in range(n):
        p, a, q = xy[k - 1], xy[k], xy[(k + 1) % n]
        sp, sq = np.hypot(*(p - a)), np.hypot(*(q - a))
        cut = min(sp, sq) * 0.45 if turn[k] < BEND else min(1.5, 0.3 * sp, 0.3 * sq)
        s, e = a + (p - a) / sp * cut, a + (q - a) / sq * cut
        t = np.linspace(0, 1, 7 if turn[k] < BEND else 5)[:, None]
        out.append((1 - t)**2 * s + 2 * t * (1 - t) * a + t**2 * e)
    return shapes.polygons(shapely.make_valid(shapely.Polygon(np.vstack(out))))


def strip(xy, weight):
    """The even line through the pieces of a strip of grass, and its width."""
    middle = np.average(xy, 0, weight)
    axis = np.linalg.svd((xy - middle) * weight[:, None]**0.5, full_matrices=False)[2][0]
    normal = np.array((-axis[1], axis[0]))
    s, v = (xy - middle) @ axis, (xy - middle) @ normal
    if s.max() - s.min() < LONG:
        return None
    on = np.ones(len(s), bool)
    bend = 2 if s.max() - s.min() > 25 else 1
    for _ in range(4):
        fit = np.polynomial.Polynomial.fit(s[on], v[on], bend, w=weight[on]**0.5)
        far = np.abs(v - fit(s))
        on = far < max(STRIP[0] / 2, 2.0 * np.median(far[on]))
    slot = np.floor(s[on]).astype(int)
    size = np.bincount(slot - slot.min(), weight[on]) * CELL**2       # square metres in each metre along the strip
    wide = float(np.clip(np.median(size[size > 0.3]) if (size > 0.3).any() else 0, *STRIP))
    t = np.arange(s[on].min(), s[on].max() + 0.5, 1.0)
    if len(t) < LONG:
        return None
    line = shapely.LineString(middle + t[:, None] * axis + fit(t)[:, None] * normal)
    return line, wide


def islands(worth, outside):
    """Strips and islands of grass inside a clean outline, which may have fallen into several parts."""
    rims = [p.exterior for p in shapes.parts(outside)]
    if not rims:
        return shapely.Polygon()
    rim = shapely.union_all(rims)
    looks = ndimage.gaussian_filter(worth.looks, 0.7)
    h, w = looks.shape
    grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1) * CELL + worth.origin
    free = within(outside.buffer(-0.8), grid)
    grass = (looks < 0.12) & free
    label, n = ndimage.label(grass, np.ones((3, 3)))
    found = []
    for k, where in enumerate(ndimage.find_objects(label), 1):
        mask = label[where] == k
        if mask.sum() * CELL**2 < 3 or looks[where][mask].min() > -0.15:
            continue
        found.append((grid[where][mask], np.clip(0.3 - looks[where][mask], 0.05, 0.6) / 0.6))
    strips, blobs = [], []
    for xy, weight in found:
        shape = shapely.union_all(shapely.box(*(xy - CELL / 2).T, *(xy + CELL / 2).T))
        fat = shapes.polygons(shapes.opened(shape.buffer(0.3), STRIP[1] / 2 + 0.3))
        fat = [p for p in shapes.parts(fat) if p.area > ISLE and long_and_wide(p)[0] < 2.2 * long_and_wide(p)[1]]
        blobs += fat
        fat = shapely.union_all(fat)
        slim = ~shapely.contains_xy(fat.buffer(0.5), xy) if not fat.is_empty else np.ones(len(xy), bool)
        for q, v in pieces(xy[slim], weight[slim]):
            if len(q) * CELL**2 > 2 and stretch(q) > 2.5:
                strips.append((q, v))
    round_ones = []
    for p in blobs:
        at = np.clip(np.round((np.array(p.representative_point().coords[0]) - worth.origin) / CELL).astype(int), 0, (w - 1, h - 1))
        cells = grid[where_near(p, grid, 3.0) & grass]
        rows = np.clip(np.round((cells - worth.origin) / CELL).astype(int), 0, (w - 1, h - 1))
        if p.area < 1.6 * ISLE and not worth.crown[at[1], at[0]] or looks[rows[:, 1], rows[:, 0]].mean() > -0.25:
            strips += [(q, np.full(len(q), 0.6)) for q in [cells[shapely.contains_xy(p, cells)]] if stretch(q) > 2.5]       # a strip between parked cars
            continue
        g = shapely.MultiPoint(cells[shapely.contains_xy(p.buffer(1.8), cells)]).convex_hull if not worth.crown[at[1], at[0]] else p.convex_hull
        inner = grid[within(g, grid)]
        rows = np.clip(np.round((inner - worth.origin) / CELL).astype(int), 0, (w - 1, h - 1))
        green = (looks[rows[:, 1], rows[:, 0]] < -0.3).mean() if len(rows) else 0
        if green < 0.6 and not worth.crown[at[1], at[0]]:
            strips += [(q, np.full(len(q), 0.6)) for q in [cells[shapely.contains_xy(p, cells)]] if stretch(q) > 2.5]
            continue
        g = g.buffer(-CROWN if worth.crown[at[1], at[0]] else 0.2)
        g = shapes.polygons(shapely.simplify(g, 0.6).buffer(-2.0).buffer(2.0)) if g.area > 40 else shapes.polygons(shapely.simplify(g, 0.8).buffer(-0.8).buffer(0.8))
        if g.area > ISLE / 2:
            round_ones.append(g)
    sides = [shapely.LineString(p) for xy in (shapely.get_coordinates(shapely.simplify(g, 1.0)) for g in rims) for p in zip(xy, xy[1:])]
    sides = [g for g in sides if g.length > 0.3 * max(q.length for q in sides)]
    out = []
    while strips:                                                  # the longest first, with every piece that lies in its line
        strips.sort(key=lambda p: -stretch(p[0]))
        xy, weight = strips.pop(0)
        if stretch(xy) < 5:
            break
        while True:
            more = [k for k, (q, _) in enumerate(strips) if np.hypot(*(xy[::3, None] - q[None, ::3]).transpose(2, 0, 1)).min() < GAP and in_line(xy, q)]
            if not more:
                break
            for k in reversed(more):
                q, v = strips.pop(k)
                xy, weight = np.vstack((xy, q)), np.r_[weight, v]
        band = strip(xy, weight)
        if band is None:
            continue
        line, wide = band
        full = line.buffer(wide / 2, cap_style="flat")
        if len(xy) * CELL**2 < 0.45 * full.area or line.length < 25 and line.distance(rim) < 4 and aslant(line, rim):
            continue                                               # mostly bare ground, or the edge of the lot
        ends = shapely.get_coordinates(line)
        aim = way(ends[-1] - ends[0])
        if sides and min(off(aim, way(np.diff(shapely.get_coordinates(g), axis=0)[0]), 90) for g in sides if g.distance(line) < 40 or g is sides[0]) > 14:
            continue                                               # a strip runs along or across the lot
        for turn in (0, 1):                                        # it goes on up to the island in its line
            u = (ends[-1] - ends[-4]) / np.hypot(*(ends[-1] - ends[-4]))
            ahead = shapely.LineString((ends[-1], ends[-1] + u * REACH))
            hit = [p for p in round_ones if ahead.intersects(p)]
            if hit:
                p = min(hit, key=lambda p: p.distance(shapely.Point(ends[-1])))
                ends = np.vstack((ends, ends[-1] + u * (p.distance(shapely.Point(ends[-1])) + 1.5)))
            ends = ends[::-1]
        out.append(shapely.LineString(ends).buffer(wide / 2, cap_style="flat").buffer(-0.4).buffer(0.4))
    kept = [p for p in round_ones if p.distance(outside.boundary) > 0.5]
    return shapes.polygons(shapely.union_all([*out, *kept])) if out or kept else shapely.Polygon()


def aslant(line, rim):
    """Whether a short strip lies beside the edge of the lot and is only what the clean outline left over there."""
    ends = shapely.points(shapely.get_coordinates(line)[[0, -1]])
    return shapely.distance(ends, rim).max() < line.length


def where_near(p, grid, far):
    return within(p.buffer(far), grid)


def ways(photo, g, lanes, apart):
    """Short pieces of asphalt that lead from a lot to a road and were not found with it. `lanes`: roads, `apart`: also buildings."""
    near = g.buffer(LEAD)
    lanes = shapes.around(lanes, near)
    if lanes.is_empty or not lanes.intersects(near):
        return shapely.Polygon()
    x0, y0, x1, y1 = near.bounds
    grid = np.stack(np.meshgrid(np.arange(x0, x1, CELL), np.arange(y0, y1, CELL)), -1)
    hard = ndimage.gaussian_filter(photo.sample(photo.hard, grid), 1.0)
    paved = (hard > 0.35) & ~within(g, grid) & ~within(shapes.around(apart, near), grid) & within(near, grid)
    size = int(round(1.3 / CELL))
    disc = np.hypot(*np.mgrid[-size:size + 1, -size:size + 1]) <= size + 0.3
    label, n = ndimage.label(ndimage.binary_opening(paved, disc))
    out = []
    for k, where in enumerate(ndimage.find_objects(label), 1):
        xy = grid[where][label[where] == k]
        if len(xy) * CELL**2 > 500:
            continue
        to_lot, to_lane = shapely.distance(g, shapely.points(xy)), shapely.distance(lanes, shapely.points(xy))
        a, b = xy[to_lot.argmin()], xy[to_lane.argmin()]
        if to_lot.min() > 1.5 or to_lane.min() > 1.5 or np.hypot(*(a - b)) < 2:
            continue
        a, b = xy[to_lot < to_lot.min() + 0.8].mean(0), xy[to_lane < to_lane.min() + 0.8].mean(0)
        far = np.hypot(*(b - a))
        u = (b - a) / far
        wide = float(np.clip(len(xy) * CELL**2 / far, 3.0, 6.0))
        out.append(shapely.LineString((a - 2 * u, b + 2 * u)).buffer(wide / 2, cap_style="flat"))
    return shapes.polygons(shapely.union_all(out)) if out else shapely.Polygon()


def stretch(xy):
    """How far places reach along their own direction."""
    if len(xy) < 3:
        return 0.0
    return float(np.ptp((xy - xy.mean(0)) @ np.linalg.svd(xy - xy.mean(0), full_matrices=False)[2][0]))


def long_and_wide(p):
    c = shapely.get_coordinates(shapely.minimum_rotated_rectangle(p))
    a, b = np.hypot(*(c[1] - c[0])), np.hypot(*(c[2] - c[1]))
    return max(a, b), min(a, b)


def pieces(xy, weight):
    """Places that touch each other, as groups."""
    if not len(xy):
        return
    c = np.round((xy - xy.min(0)) / CELL).astype(int)
    mask = np.zeros(c.max(0) + 1, bool)
    mask[c[:, 0], c[:, 1]] = True
    label, n = ndimage.label(mask, np.ones((3, 3)))
    k = label[c[:, 0], c[:, 1]]
    for i in range(1, n + 1):
        yield xy[k == i], weight[k == i]


def in_line(xy, q):
    """Whether further places continue the line that the first ones make."""
    middle = xy.mean(0)
    axis = np.linalg.svd(xy - middle, full_matrices=False)[2][0]
    s, v = (xy - middle) @ axis, (xy - middle) @ (-axis[1], axis[0])
    if np.ptp(s) < 4:
        return False
    fit = np.polynomial.Polynomial.fit(s, v, 2 if np.ptp(s) > 25 else 1)
    t, e = (q - middle) @ axis, (q - middle) @ (-axis[1], axis[0])
    return np.median(np.abs(e - fit(t))) < 1.6


def tidy(g, r=1.1):
    """A small yard or a way to a lot without its spikes and teeth."""
    calm = shapely.simplify(shapes.without_tips(g, r), 0.8)
    return shapes.polygons(calm.buffer(-0.7).buffer(1.4).buffer(-0.7))


def closed(whole, apart):
    """The outline over long, narrow notches: a strip of grass between two rows that is open at one end is still a strip inside the lot."""
    filled = []
    for p in shapes.parts(shapes.polygons(whole.buffer(NOTCH).buffer(-NOTCH).difference(whole).buffer(-0.2).buffer(0.2))):
        long, wide = long_and_wide(p)
        if long > 2 * LONG and p.area / long < 1.6 * STRIP[1] and p.intersection(apart).area < 0.1 * p.area:
            filled.append(p.buffer(0.25))
    return shapes.polygons(shapely.union_all([whole, *filled])) if filled else whole


def lot(photo, g, apart):
    """A clean shape in place of a detected lot. `apart`: roads and buildings, which cut it."""
    if g.area < LEAST:
        return shapes.polygons(tidy(g).difference(apart))
    whole = shapes.polygons(shapely.union_all([shapely.Polygon(p.exterior) for p in shapes.parts(g)]))
    apart = shapes.around(apart, whole.buffer(MARGIN + 3))
    whole = closed(whole, apart)
    core = whole.buffer(-ARM).buffer(ARM)
    out = []
    for p in shapes.parts(core):
        worth = Worth(photo, p, apart)
        if p.area < LEAST / 2 or worth.value[within(p.buffer(-0.5), worth.grid)].mean() < PALE:           # small, or not asphalt
            out.append(tidy(p.intersection(g)))
            continue
        ring = shapely.get_coordinates(shapely.simplify(shapely.geometry.polygon.orient(shapely.Polygon(p.exterior)), 1.0))[:-1]
        outline = shapes.opened(curved(fitted(worth, ring)), 0.5)
        out.append(outline.difference(islands(worth, outline.difference(apart.buffer(1.0)))))
    clean = shapes.polygons(shapely.union_all(out))
    arms = [a for a in shapes.parts(tidy(shapes.polygons(g.difference(core.buffer(0.3))))) if a.area > 12]
    return shapes.polygons(shapely.union_all([clean, *shapely.buffer(arms, 0.4)]).difference(apart))


def bay(g, lanes):
    """The part of a lot that belongs to the road: a bus stop or lay-by, where the verge between them is paved for a stretch.

    The lot keeps the distance to the road there that it has along the grass beside it.
    """
    edge = shapes.polygons(shapes.around(lanes, g.buffer(BESIDE + 2))).boundary.intersection(g.buffer(BESIDE))
    edge = shapely.line_merge(edge) if edge.geom_type == "MultiLineString" else edge
    out = []
    for line in shapes.parts(edge):
        if line.geom_type != "LineString" or line.length < 3 * BAY[0]:
            continue
        at = shapely.line_interpolate_point(line, np.arange(0, line.length, 1.0))
        far = shapely.distance(at, g)
        on = ndimage.binary_closing(np.r_[False, far < 0.4, False], np.ones(3))[1:-1]
        verge = far[(far > 1.0) & (far < BESIDE - 1)]
        if len(verge) < 1.5 * on.sum():
            continue
        label, n = ndimage.label(on)
        for k in range(1, n + 1):
            here = np.flatnonzero(label == k)
            if BAY[0] <= len(here) <= BAY[1]:
                wide = float(np.median(verge))
                out.append(shapely.LineString(at[here]).buffer(wide).intersection(g))
    return shapes.polygons(shapely.union_all(out)) if out else shapely.Polygon()


def without_crumbs(g):
    """Without holes too small for an island."""
    return shapely.union_all([shapely.Polygon(p.exterior, [r for r in p.interiors if shapely.Polygon(r).area > CRUMB]) for p in shapes.parts(g)])


def everything(photo, found, lanes, apart, only=None, entries=()):
    """Clean shapes for all detected lots, (area, facts), and their missing ways to a road, and the bays that belong to the road. `only`: where
    they are needed."""
    before, bays = [g for g, _ in found], []
    tree = shapely.STRtree(before)
    def safe(n):
        try:
            return one(n)
        except Exception as e:                                     # one odd lot must not stop a run of hours
            log.warning("the parking lot at %.0f, %.0f keeps its detected shape: %s: %s", *before[n].representative_point().coords[0], type(e).__name__, e)
            return before[n]
    def one(n):
        g = before[n]
        if only is not None and not only.intersects(g):
            return g
        near = shapes.around(apart, g.buffer(LEAD + MARGIN))
        others = [before[m] for m in tree.query(g, predicate="dwithin", distance=LEAD + MARGIN) if m != n]
        beside = shapely.union_all([near, *others])
        new = without_crumbs(lot(photo, g, beside))
        if g.area < LEAST or new.is_empty:
            return new
        led = any(new.dwithin(p, LED) for p in entries)                       # a lot that a road of the map leads to needs no other way in
        more = shapely.Polygon() if led else ways(photo, new, lanes, beside)
        new = new if more.is_empty else shapes.polygons(new.union(more).difference(beside))
        found = bay(new, lanes)
        if not found.is_empty:
            bays.append(found)
            new = shapes.opened(shapes.polygons(new.difference(found)), 0.5)
        return new
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        new = list(pool.map(safe, range(len(found))))
    return [(g, facts) for g, (_, facts) in zip(new, found) if g.area > 8], shapely.union_all(bays)
