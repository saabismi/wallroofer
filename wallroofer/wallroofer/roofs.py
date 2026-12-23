"""Fit clean, simple roofs to a sparse point cloud.

A footprint is cut into parts by straight lines, either along its own walls or
parallel to its main directions. Each part gets one flat, shed, gable or hip roof.
A cut is kept only when it explains the points clearly better, so sparse data
gives simple roofs and never ragged outlines.
"""
import math
from dataclasses import dataclass, field, replace

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import split

NOISE = 0.15              # expected vertical scatter of roof points, metres
CAP = 0.6                 # larger misses all count the same (trees, chimneys, errors)
EFFECTIVE_POINTS = 300    # more points than this do not make the fit any fussier
PART_COST = 14.0          # evidence needed for one more roof part
SLOPE_COST = 4.0          # evidence needed for a sloping roof instead of a flat one
MIN_POINTS, MIN_AREA, MIN_WIDTH = 6, 10.0, 2.5
SHED_SLOPE, GABLE_SLOPE = (5, 40), (5, 62)      # allowed slopes, degrees


@dataclass
class Roof:
    """Height z = a + b * f, where f depends on the distance t along `across`."""
    kind: str                       # flat, shed, gable or hip
    a: float
    b: float = 0.0
    across: tuple = (0.0, 1.0)      # unit vector across the eaves
    ridge: float = 0.0              # position of the ridge along `across`
    middle: float = 0.0             # hip only: middle of the ridge, measured along it
    half: float = 0.0               # hip only: half the length of the ridge

    def t(self, x, y):
        return np.asarray(x) * self.across[0] + np.asarray(y) * self.across[1] - self.ridge

    @property
    def along(self):
        return -self.across[1], self.across[0]

    def z(self, x, y):
        t = self.t(x, y)
        if self.kind in ("gable", "hip"):
            t = np.abs(t)
        if self.kind == "hip":
            u = self.along
            t = np.maximum(t, np.abs(np.asarray(x) * u[0] + np.asarray(y) * u[1] - self.middle) - self.half)
        return self.a + self.b * t

    def moved(self, dx, dy, dz=0.0):
        """The same roof after shifting the coordinates by (dx, dy, dz)."""
        d = np.array((dx, dy))
        return replace(self, a=self.a + dz, ridge=self.ridge + float(d @ np.array(self.across)),
                       middle=self.middle + float(d @ np.array(self.along)))

    def faces(self):
        """Large plan polygons, one per roof plane, each with its uphill direction."""
        v, u, m = np.array(self.across), np.array(self.along), 1e3
        if self.kind == "flat":
            return []
        c = v * self.ridge + u * self.middle
        at = lambda s, t: tuple(c + u * s + v * t)
        if self.kind == "shed":
            return [(Polygon([at(-m, -m), at(m, -m), at(m, m), at(-m, m)]), v * math.copysign(1, self.b))]
        if self.kind == "gable":
            return [(Polygon([at(-m, 0), at(m, 0), at(m, k * m), at(-m, k * m)]), -v * k) for k in (1, -1)]
        h = self.half
        long_faces = [(Polygon([at(-h, 0), at(h, 0), at(h + m, k * m), at(-h - m, k * m)]), -v * k) for k in (1, -1)]
        return long_faces + [(Polygon([at(k * h, 0), at(k * (h + m), m), at(k * (h + m), -m)]), -u * k) for k in (1, -1)]

    @property
    def pitch(self):
        return math.degrees(math.atan(abs(self.b)))


@dataclass
class Cell:
    polygon: Polygon
    index: np.ndarray               # points inside
    roof: Roof
    cost: float
    median: float = 0.0             # median height of the points
    fit: dict = field(default_factory=dict)


def axes(polygon):
    """The two main directions of a polygon, weighted by wall length."""
    c = np.asarray(polygon.exterior.coords)
    d = np.diff(c, axis=0)
    length = np.maximum(np.hypot(*d.T), 1e-9)
    angle = np.arctan2(d[:, 1], d[:, 0]) * 4             # equal for all four right-angle turns
    main = np.angle((length * np.exp(1j * angle)).sum())
    # The mean can fall between two wings; use the closest real wall direction instead.
    off = np.abs(np.angle(np.exp(1j * (angle - main))))
    best = np.argmax(length * np.exp(-2 * off))
    u = d[best] / length[best]
    return u, np.array([-u[1], u[0]])


def body(corners, v):
    """Extent of a polygon along v between its long walls, leaving out small projections."""
    d = np.diff(corners, axis=0)
    across = np.abs(d @ v) < 0.1 * np.hypot(*d.T)         # walls at right angles to v
    length = np.where(across, np.hypot(*d.T), 0)
    t = (corners[:-1] + d / 2) @ v
    in_line = (length * (np.abs(t[:, None] - t) < 0.3)).sum(1)      # wall length at the same distance
    keep = t[in_line > 0.5 * in_line.max()]
    if len(keep) < 2 or np.ptp(keep) < 2:
        keep = corners @ v
    return float(keep.min()), float(keep.max())


def fit_one(xy, z, polygon, weight):
    """Best single roof for a set of points: (cost, Roof)."""
    corners = np.asarray(polygon.exterior.coords)
    rows, meta = [np.zeros(len(z))], [("flat", (0.0, 1.0), 0.0, 0.0)]
    shape = {}
    for v in axes(polygon):
        t, tc = xy @ v, corners @ v
        mid, span = (tc.min() + tc.max()) / 2, np.ptp(tc)
        rows.append(t - mid)
        meta.append(("shed", tuple(v), mid, 0.0))
        for share in np.linspace(-0.25, 0.25, 11):
            ridge = mid + share * span
            rows.append(np.abs(t - ridge))
            meta.append(("gable", tuple(v), ridge, 0.0 if abs(share) < 1e-9 else 3.0))
        u = np.array((-v[1], v[0]))
        s, sc = xy @ u, corners @ u
        for (t0, t1), (s0, s1) in {(outline, outline_along) for outline, outline_along in (
                ((tc.min(), tc.max()), (sc.min(), sc.max())), (body(corners, v), body(corners, u)))}:
            half = ((s1 - s0) - (t1 - t0)) / 2            # a hip has the same slope on all four sides
            if half < 0 or polygon.area < 0.75 * (t1 - t0) * (s1 - s0):
                continue
            shape[len(rows)] = dict(middle=float((s0 + s1) / 2), half=float(half))
            rows.append(np.maximum(np.abs(t - (t0 + t1) / 2), np.abs(s - (s0 + s1) / 2) - half))
            meta.append(("hip", tuple(v), (t0 + t1) / 2, 0.0))
    f = np.array(rows)
    w = np.ones_like(f)
    a, b = np.full(len(f), np.median(z)), np.zeros(len(f))
    for step in range(12):                                # robust line fit for every candidate at once
        r = z - a[:, None] - b[:, None] * f
        scale = max(0.2, 1.5 * 0.7 ** step)               # start tolerant, end strict
        w = 1 / (1 + (r / scale) ** 2) ** 2 + 1e-9
        sw = w.sum(1)
        mf, mz = (w * f).sum(1) / sw, (w * z).sum(1) / sw
        var = (w * (f - mf[:, None]) ** 2).sum(1)
        b = np.where(var > 1e-6, (w * (f - mf[:, None]) * (z - mz[:, None])).sum(1) / np.maximum(var, 1e-6), 0)
        a = mz - b * mf
    r = z - a[:, None] - b[:, None] * f
    cost = weight * (np.minimum(np.abs(r), CAP) ** 2).sum(1) / (2 * NOISE ** 2)
    best = None
    for i, (kind, v, ridge, extra) in enumerate(meta):
        slope = math.degrees(math.atan(b[i]))
        if kind == "shed" and not SHED_SLOPE[0] <= abs(slope) <= SHED_SLOPE[1]:
            continue
        if kind in ("gable", "hip"):
            side = xy @ np.array(v) - ridge
            if not GABLE_SLOPE[0] <= -slope <= GABLE_SLOPE[1] or min((side < 0).sum(), (side > 0).sum()) < 3:
                continue
        total = cost[i] + extra + (0 if kind == "flat" else SLOPE_COST)
        if best is None or total < best[0]:
            best = (total, Roof(kind, float(a[i]), 0.0 if kind == "flat" else float(b[i]),
                                tuple(map(float, v)), float(ridge), **shape.get(i, {})))
    return best


def cuts(polygon):
    """Candidate cut lines with their extra cost; walls of the footprint are preferred."""
    c = np.asarray(polygon.exterior.coords)
    x0, y0, x1, y1 = polygon.bounds
    reach = 2 * math.hypot(x1 - x0, y1 - y0) + 1
    out = []
    for p, q in zip(c[:-1], c[1:]):
        if np.hypot(*(q - p)) > 1.0:
            out.append((p, (q - p) / np.hypot(*(q - p)), 0.0))
    for u in axes(polygon):
        n = np.array([-u[1], u[0]])
        t = c @ n
        for s in np.arange(t.min() + MIN_WIDTH, t.max() - MIN_WIDTH + 0.01, max(1.0, np.ptp(t) / 40)):
            out.append((n * s + u * (c[0] @ u), u, 6.0))
    return [([LineString([p - u * reach, p + u * reach])], extra) for p, u, extra in out]


def strips(cell, xy, z, weight):
    """Pairs of cuts that isolate a raised or sunken block in the middle of a part."""
    pts, h = xy[cell.index], z[cell.index]
    now = np.minimum(np.abs(h - cell.roof.z(*pts.T)), CAP) ** 2
    c = np.asarray(cell.polygon.exterior.coords)
    for u in axes(cell.polygon):
        n = np.array([-u[1], u[0]])
        t, tc = pts @ n, c @ n
        edges = np.linspace(tc.min(), tc.max(), max(4, min(40, int(np.ptp(tc)))) + 1)
        best = (0, None)
        for i in range(1, len(edges) - 2):
            for j in range(i + 1, len(edges) - 1):
                if edges[j] - edges[i] < MIN_WIDTH:
                    continue
                m = (t >= edges[i]) & (t < edges[j])
                if m.sum() < MIN_POINTS:
                    continue
                gain = (now[m] - np.minimum(np.abs(h[m] - np.median(h[m])), CAP) ** 2).sum()
                if gain > best[0]:
                    best = (gain, (edges[i], edges[j]))
        if best[1] and weight * best[0] / (2 * NOISE ** 2) > 2 * PART_COST:
            at = c[0] @ u
            yield [LineString([n * s + u * (at - 1e3), n * s + u * (at + 1e3)]) for s in best[1]], 6.0


def divide(polygon, lines):
    pieces = [polygon]
    for line in lines:
        pieces = [g for p in pieces for g in split(p, line).geoms]
    return [g for g in pieces if g.area > 0.05]


def width(polygon):
    r = np.asarray(polygon.minimum_rotated_rectangle.exterior.coords)
    return min(np.hypot(*(r[1] - r[0])), np.hypot(*(r[2] - r[1])))


def best_cut(cell, xy, z, weight):
    best = None
    for lines, extra in [*cuts(cell.polygon), *strips(cell, xy, z, weight)]:
        pieces = divide(cell.polygon, lines)
        if len(pieces) < 2 or any(p.area < MIN_AREA or width(p) < MIN_WIDTH for p in pieces):
            continue
        found, total = [], extra + PART_COST * (len(pieces) - 1)
        for p in pieces:
            i = cell.index[shapely.contains_xy(p, xy[cell.index, 0], xy[cell.index, 1])]
            if len(i) < MIN_POINTS:
                break
            cost, roof = fit_one(xy[i], z[i], p, weight)
            total += cost
            found.append(Cell(p, i, roof, cost))
        else:
            if total < cell.cost and (best is None or total < best[0]):
                best = (total, found)
    return best


def join_level(cells):
    """Join neighbouring flat parts whose heights are practically the same."""
    for i, p in enumerate(cells):
        for q in cells[i + 1:]:
            if p.roof.kind == q.roof.kind == "flat" and abs(p.roof.a - q.roof.a) < 0.35 \
                    and p.polygon.intersection(q.polygon).length > 1:
                joined = p.polygon.union(q.polygon)
                if joined.geom_type != "Polygon":
                    continue
                n, m = len(p.index), len(q.index)
                roof = Roof("flat", (p.roof.a * n + q.roof.a * m) / (n + m))
                rest = [c for c in cells if c is not p and c is not q]
                return join_level(rest + [Cell(joined, np.r_[p.index, q.index], roof, p.cost + q.cost)])
    return cells


def fit(polygon, points, max_parts=10):
    """Roof parts for one footprint; an empty list when there are too few points."""
    if len(points) < MIN_POINTS:
        return []
    origin = np.array(polygon.centroid.coords[0])         # small numbers keep the fit accurate
    poly = shapely.transform(polygon, lambda c: c - origin)
    xy, z = points[:, :2] - origin, points[:, 2]
    weight = min(1.0, EFFECTIVE_POINTS / len(z))
    cost, roof = fit_one(xy, z, poly, weight)
    todo, done = [Cell(poly, np.arange(len(z)), roof, cost)], []
    while todo:
        cell = todo.pop()
        found = best_cut(cell, xy, z, weight) if len(todo) + len(done) + 2 <= max_parts else None
        if found:
            todo += found[1]
        else:
            done.append(cell)
    out = join_level(done)
    for c in out:
        c.median = float(np.median(z[c.index]))
        r = np.abs(z[c.index] - c.roof.z(*xy[c.index].T))
        c.fit = dict(points=len(c.index), median_error=round(float(np.median(r)), 3),
                     within_30cm=round(float((r < 0.3).mean()), 3))
        c.polygon = shapely.transform(c.polygon, lambda p: p + origin)
        c.roof = c.roof.moved(*origin)
    return out
