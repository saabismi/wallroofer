"""Parking spots laid out from the shape of a lot: rows along its sides and back to back in its middle, with room to drive to each of them."""
import numpy as np
import shapely

from . import shapes

WIDE, DEEP = 2.5, 5.0       # metres of one spot
LEAST = 200                 # square metres of a lot that gets spots
AISLE = 4.5                 # metres of free ground in front of a spot, to turn in and out
LANE = 3.0                  # metres of the narrowest way through the lot
FEWEST = 4                  # spots in a row, at least
CORNER = 35                 # degrees from which a side of the lot ends
SIDE = 9.0                  # metres of the shortest side that gets a row
FITS = 0.97                 # share of a spot that must lie on the lot
SHORT, MANY = 6, 40         # rows of fewer spots than SHORT are left out of a lot with more than MANY: there they stand in the way
NARROW = 5.5                # metres; half the width of a passage between two parts of a lot, which stays free
GATE = 3.5                  # metres to both sides of a way in that stay free
NOTCH = 1.5                 # metres; half the width of the notches and bumps in the outline that a row passes by
STRIP = 15.0                # metres of the shortest strip of grass that rows follow
EVEN = 1.0                  # metres that the outline may differ from an even side
PAINT = 0.10                # metres; width of a line


def sides(lot):
    """The even sides of the outline and of the islands in it, each as points with the lot on the left."""
    out = []
    whole = shapes.polygons(shapely.union_all([shapely.Polygon(p.exterior) for p in shapely.get_parts(lot)]))
    whole = whole.buffer(NOTCH, join_style="mitre").buffer(-2 * NOTCH, join_style="mitre").buffer(NOTCH, join_style="mitre")
    islands = [shapely.Polygon(r) for p in shapely.get_parts(lot) for r in p.interiors]
    even = shapes.polygons(whole.simplify(EVEN).difference(shapely.union_all(shapely.simplify(islands, 0.7)) if islands else shapely.Polygon()))
    for p in shapely.get_parts(even):
        for ring in (p.exterior, *p.interiors):
            xy = shapely.get_coordinates(shapely.LinearRing(ring))[:-1]
            if shapely.is_ccw(ring) != (ring is p.exterior or ring.equals(p.exterior)):
                xy = xy[::-1]
            step = np.roll(xy, -1, 0) - xy
            a = np.degrees(np.arctan2(step[:, 1], step[:, 0]))
            turn = np.abs((a - np.roll(a, 1) + 180) % 360 - 180)
            corners = np.flatnonzero(turn > CORNER)
            if not len(corners):
                corners = np.array([0])
            for i, j in zip(corners, np.r_[corners[1:], corners[0] + len(xy)]):
                g = shapely.LineString(xy[np.arange(i, j + 1) % len(xy)])
                if g.length > SIDE:
                    out.append(g)
    return sorted(out, key=lambda g: -g.length)


def stations(line, start):
    """Places every WIDE metres along a line, and the direction to its left there, which changes slowly."""
    s = np.arange(start, line.length + 0.01, 0.5)
    at = lambda d: shapely.get_coordinates(shapely.line_interpolate_point(line, np.clip(d, 0, line.length)))
    ahead = at(s + 6) - at(s - 6)
    ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-9)
    left = np.column_stack((-ahead[:, 1], ahead[:, 0]))
    xy, picked = at(s), [0]
    for k in range(1, len(s)):                                     # in a bend the narrower end must be wide enough
        p = picked[-1]
        if min(np.linalg.norm(xy[k] + d * left[k] - xy[p] - d * left[p]) for d in (0, DEEP)) >= WIDE - 0.05:
            picked.append(k)
    return xy[picked], left[picked]


def passages(lot):
    """The narrow places that lead from one part of a lot to another."""
    wide = shapely.get_parts(lot.buffer(-NARROW)).tolist()
    if len(wide) < 2:
        return shapely.Polygon()
    wide = [g.buffer(NARROW * 1.02) for g in wide]
    left = [p for p in shapely.get_parts(shapes.polygons(lot.difference(shapely.union_all(wide)))) if sum(p.dwithin(g, 0.1) for g in wide) > 1]
    return shapely.union_all(left).buffer(1.0) if left else shapely.Polygon()


def box(a, b, u, v, near, far):
    return shapely.Polygon([a + near * u, b + near * v, b + far * v, a + far * u])


class Lot:
    def __init__(self, lot, gates):
        self.lot, self.gates = lot, gates
        self.keep = shapely.union_all([shapely.Point(g).buffer(GATE) for g in gates]) if len(gates) else shapely.Polygon()
        self.keep = self.keep.union(passages(lot))
        self.spots, self.fronts, self.rows = shapely.Polygon(), shapely.Polygon(), []
        empty = shapely.get_parts(shapes.polygons(lot.buffer(-LANE / 2 + 0.05)))
        self.apart = [p for p in empty if not any(p.dwithin(shapely.Point(g), LANE + 1) for g in gates)]

    def fit(self, line, both=False):
        """The spots that fit along a line; `both`: two rows back to back on it."""
        best = []
        for inset in (0.0,) if both else (0.0, 0.5, 1.0, 1.5):
            for start in np.arange(0.2, WIDE, 0.6):
                xy, left = stations(line, start)
                row = []
                for k in range(len(xy) - 1):
                    a, b, u, v = xy[k], xy[k + 1], left[k], left[k + 1]
                    pair = []
                    for sign in (1, -1) if both else (1,):
                        spot, front = box(a, b, sign * u, sign * v, inset, inset + DEEP), box(a, b, sign * u, sign * v, inset + DEEP, inset + DEEP + AISLE)
                        if not self.free(spot, front):
                            break
                        pair.append((k, sign, spot, front, a, b, u, v, inset))
                    else:
                        row += pair
                row = self.long_enough(row)
                if len(row) > len(best):
                    best = row
            if len(best) * WIDE > 0.6 * line.length * (2 if both else 1):
                break
        return best

    def free(self, spot, front):
        if not (spot.is_valid and front.is_valid):                  # a bend too tight for spots
            return False
        if spot.intersection(self.lot).area < FITS * spot.area or spot.intersection(self.keep).area > 0.1:
            return False
        if spot.intersection(self.fronts).area > 0.1 or spot.intersection(self.spots).area > 0.1:
            return False
        return front.intersection(self.lot).area > 0.96 * front.area and front.intersection(self.spots).area < 0.1

    @staticmethod
    def long_enough(row):
        """Without runs of too few spots."""
        ks = sorted({r[0] for r in row})
        runs = np.split(np.array(ks, int), np.flatnonzero(np.diff(ks) > 1) + 1) if ks else []
        good = {int(k) for r in runs if len(r) >= FEWEST for k in r}
        return [r for r in row if r[0] in good]

    def reached(self, spots):
        """The ground that a car can get to from the ways in, when `spots` are taken."""
        way = shapes.polygons(self.lot.difference(spots).buffer(-LANE / 2 + 0.05))
        parts = shapely.get_parts(way).tolist()
        if not parts:
            return shapely.Polygon()
        at = [p for p in parts if any(p.dwithin(shapely.Point(g), LANE + 1) for g in self.gates)]
        for whole in self.apart:                                   # what no known way in leads to: its largest part
            inside = [p for p in parts if p.intersects(whole)]
            if inside and not any(p is q for p in inside for q in at):
                at.append(max(inside, key=lambda p: p.area))
        return shapely.union_all(at).buffer(LANE / 2 + 0.1)

    def add(self, row):
        """Take a row, if every spot can still be reached; else without its ends, so that cars get around it."""
        while len({r[0] for r in row}) >= FEWEST:
            new = self.spots.union(shapely.union_all([r[2] for r in row]).buffer(0.01))
            way = self.reached(new)
            fronts = [r[3] for r in row] + [r[3] for old in self.rows for r in old]
            bad = [f for f in fronts if f.intersection(way).area < 0.9 * f.area]
            if not bad:
                self.spots, self.fronts = new, self.fronts.union(shapely.union_all([r[3] for r in row]))
                self.rows.append(row)
                return True
            first, last = min(r[0] for r in row), max(r[0] for r in row)
            row = [r for r in row if first < r[0] < last]
        return False

    def centres(self):
        """The two ends of each line: one line between each two spots and one at both ends, a list for each row."""
        out = []
        for row in self.rows:
            found = {}
            for k, sign, _, _, a, b, u, v, inset in row:
                for i, p, w in ((k, a, u), (k + 1, b, v)):
                    found[sign, i] = p + inset * sign * w, p + (inset + DEEP) * sign * w
            out.append([found[i] for i in sorted(found)])
        return out

    def lines(self):
        """The painted lines as thin polygons, a list for each row."""
        return [list(shapely.buffer(shapely.linestrings(np.array(row)), PAINT / 2, cap_style="flat")) for row in self.centres()]


def middle(lot, side):
    """Lines through the whole lot beside one of its sides, a metre apart."""
    for d in np.arange(DEEP + AISLE + DEEP, 200, 1.0):
        g = shapely.offset_curve(side, d, join_style="mitre")
        xy = shapely.get_coordinates(g)
        if len(xy) < 2:
            return
        ahead, back = xy[-1] - xy[-2], xy[0] - xy[1]
        far = lambda v: v / max(np.linalg.norm(v), 1e-9) * 200
        g = shapely.LineString(np.vstack((xy[0] + far(back), xy, xy[-1] + far(ahead))))
        parts = [p for p in shapely.get_parts(g.intersection(lot)) if p.geom_type == "LineString" and p.length > SIDE]
        if not parts:
            return
        yield from parts


def seen(rows, look):
    """How much paler the lines of a layout are in the photo than the ground beside them, of 255. `look`: brightness at points."""
    ends = np.array([q for row in rows for q in row])
    t = np.linspace(0.15, 0.85, 8)[None, :, None]
    at = ends[:, :1] * (1 - t) + ends[:, 1:] * t
    along = ends[:, 1] - ends[:, 0]
    right = np.column_stack((along[:, 1], -along[:, 0]))[:, None] / np.linalg.norm(along, axis=1)[:, None, None]
    line = np.max([look(at + d * right).mean(1) for d in (-0.4, -0.2, 0, 0.2, 0.4)], 0)
    return float((line - np.max([look(at + d * right).mean(1) for d in (-1.2, -1.0, 1.0, 1.2)], 0)).mean())


def even_outline(lot):
    """The outer edges of a lot, without its islands."""
    return shapely.union_all([p.exterior for p in shapely.get_parts(lot)])


def lay_out(lot, gates=(), look=None):
    """The rows of one lot. `gates`: points where a road or driveway comes in; `look`: brightness of the photo at points, which
    helps to choose between layouts when old paint can be seen."""
    even = shapes.polygons(shapes.opened(lot, 1.0))
    around = sides(even)
    if not around:
        return None
    way = lambda g: np.arctan2(*np.diff(shapely.get_coordinates(g)[[0, -1]], axis=0)[0][::-1])
    inside = [g for g in around if not g.dwithin(even_outline(even), DEEP)]
    led = bool(inside) and inside[0].length > STRIP
    if led:                                                    # rows stand along the grass strips between them
        lead = way(inside[0])
        strips = shapely.union_all(inside)                         # cars drive around their ends and along slanted sides
        rest = [g for g in around if not any(g is q for q in inside) and (abs(np.sin(way(g) - lead)) < 0.5 or abs(np.sin(way(g) - lead)) > 0.95 and g.distance(strips) > DEEP + AISLE)]
        around = inside + sorted(rest, key=lambda g: (abs(np.sin(way(g) - lead)) > 0.5, -g.length))
    elif around[0].length > 40:                                    # cars drive around the ends of the rows along a short end
        around = [g for g in around if abs(np.sin(way(g) - way(around[0]))) < 0.5 or g.length > 0.6 * around[0].length]
    across = next((g for g in around if abs(np.sin(way(g) - way(around[0]))) > 0.7), None)
    best = None
    for base in [around[0]] + ([across] if across is not None and not led else []):
        for first in ("sides",) if led else ("sides", "middle"):
            out = Lot(even, gates)
            for step in ("sides", "middle") if first == "sides" else ("middle", "sides"):
                if step == "sides":
                    for g in around if base is around[0] else sorted(around, key=lambda g: (abs(np.sin(way(g) - way(base))) > 0.7, -g.length)):
                        out.add(out.fit(g))
                else:
                    for g in middle(even, base):
                        out.add(out.fit(g, both=True))
            if sum(map(len, out.rows)) > MANY:
                out.rows = [r for r in out.rows if len({k for k, *_ in r}) >= SHORT]
            n = sum(map(len, out.rows))
            if n:
                score = n * (1 + 0.6 * np.tanh(seen(out.centres(), look) / 4) if look else 1)
                if best is None or score > best[0] * 1.15:         # rows along the real sides are the likeliest
                    best = score, out
    return best and best[1]
