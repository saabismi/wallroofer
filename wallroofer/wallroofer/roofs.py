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
EFFECTIVE_POINTS = 300    # more points than this do not make the fit any fussier,
EFFECTIVE_DENSITY = 0.5   # except on a large building: this many for every square metre
MOST_PARTS = 10, 150, 60  # roof parts in one building: this many, one more for so many square metres, never over the last
PART_COST = 14.0          # evidence needed for one more roof part
SLOPE_COST = 4.0          # evidence needed for a sloping roof instead of a flat one
MIN_POINTS, MIN_AREA, MIN_WIDTH = 6, 10.0, 2.5
MIN_SHARE = 0.3           # a part needs this share of the usual number of points for its area
ENOUGH_POINTS = 1200      # cuts of a larger part are compared with a random sample of this many
MOVE_GAIN = 6.0         # how much better a strip beside a wall must fit the next part to be moved there
RIDGE_STEP = 1.0         # two halves of a gable may be fitted this much apart at the ridge, metres
SAME_LINE = 0.4           # cut lines closer than this are the same, metres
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
    points: np.ndarray = None       # the points: x and y from the centroid of the polygon, height as measured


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


def fit_one(xy, z, polygon, weight, middle_gable=False, only=None):
    """Best single roof for a set of points: (cost, Roof).

    middle_gable: only a gable with its ridge in the middle, or None if the points do not suit one.
    only: the one kind of roof that is allowed, or None if the points do not suit it.
    """
    corners = np.asarray(polygon.exterior.coords)
    rows, meta = [np.zeros(len(z))], [("flat", (0.0, 1.0), 0.0, 0.0)]
    shape = {}
    for v in axes(polygon):
        t, tc = xy @ v, corners @ v
        mid, span = (tc.min() + tc.max()) / 2, np.ptp(tc)
        rows.append(t - mid)
        meta.append(("shed", tuple(v), mid, 0.0))
        for share in [0.0] if middle_gable else np.linspace(-0.25, 0.25, 11):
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
        if middle_gable and kind != "gable" or only and kind != only:
            continue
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


def quality(xy, z, roof):
    """How well a roof fits its points, for the report."""
    r = np.abs(z - roof.z(*xy.T))
    return dict(points=len(z), median_error=round(float(np.median(r)), 3), within_30cm=round(float((r < 0.3).mean()), 3))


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
    seen, lines = set(), []
    for p, u, extra in out:                                # walls in line with each other give the same cut
        u = u if (u[0], u[1]) > (0, 0) else -u
        key = round(math.degrees(math.atan2(u[1], u[0])) / 2), round(float(p @ (-u[1], u[0])) / SAME_LINE)
        if key not in seen:
            seen.add(key)
            lines.append(([LineString([p - u * reach, p + u * reach])], extra))
    return lines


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


def complete(parts, whole):
    """True if the parts are single valid polygons that together have the area of the whole ones.

    Overlays of outlines that touch themselves can lose a piece, and the last decimals differ between computers.
    """
    return all(p.geom_type == "Polygon" and p.is_valid and p.area > 0.05 for p in parts) \
        and abs(sum(p.area for p in parts) - sum(w.area for w in whole)) < 0.1


def divide(polygon, lines):
    pieces = [polygon]
    for line in lines:
        cut = []
        for p in pieces:
            found = [g for g in split(p, line).geoms if g.area > 1e-6]
            if not complete([g for g in found if g.area > 0.05], [p]):     # split lost a piece, for example beside a courtyard
                a, b = np.asarray(line.coords)
                n = np.array([a[1] - b[1], b[0] - a[0]])
                side = Polygon([a, b, b + n, a + n])
                found = [g for part in (shapely.intersection(p, side, grid_size=0.001), shapely.difference(p, side, grid_size=0.001))
                         for g in shapely.get_parts(part) if g.geom_type == "Polygon"]
            cut += found
        pieces = cut
    return [g for g in pieces if g.area > 0.05]


def width(polygon):
    r = np.asarray(polygon.minimum_rotated_rectangle.exterior.coords)
    return min(np.hypot(*(r[1] - r[0])), np.hypot(*(r[2] - r[1])))


def squares(cell, index, xy, z):
    r = np.minimum(np.abs(z[index] - cell.roof.z(*xy[index].T)), CAP)
    return float((r ** 2).sum()) / (2 * NOISE ** 2) + (0 if cell.roof.kind == "flat" else SLOPE_COST)


def nearby_lines(lines):
    """The same single cut, moved a little to both sides."""
    a, b = np.asarray(lines[0].coords)
    n = np.array([a[1] - b[1], b[0] - a[0]]) / np.hypot(*(b - a))
    return [([LineString([a + n * s, b + n * s])], 6.0) for s in (-1.2, -0.9, -0.6, -0.3, 0.3, 0.6, 0.9, 1.2)]


def best_cut(cell, xy, z, weight):
    """The cut that explains the points best: (cost of its parts, parts), or None."""
    best = try_cuts(cell, [*cuts(cell.polygon), *strips(cell, xy, z, weight)], xy, z, weight)
    if best and best[2][1] > 0 and len(best[2][0]) == 1:   # not along a wall: look for the exact place
        better = try_cuts(cell, nearby_lines(best[2][0]), xy, z, weight)
        best = better if better and better[0] < best[0] else best
    return best


def try_cuts(cell, candidates, xy, z, weight):
    if len(cell.index) > 1.5 * ENOUGH_POINTS:              # find the best cut with a sample, then measure it with all points
        some = np.random.default_rng(1).choice(cell.index, ENOUGH_POINTS, replace=False)
        more = weight * len(cell.index) / ENOUGH_POINTS
        sample = Cell(cell.polygon, some, cell.roof, more * squares(cell, some, xy, z))
        best = try_cuts(sample, candidates, xy, z, more)
        candidates = [best[2]] if best else []
    best = None
    least = MIN_SHARE * len(cell.index) / cell.polygon.area
    for lines, extra in candidates:
        pieces = divide(cell.polygon, lines)
        if len(pieces) < 2 or any(p.area < MIN_AREA or width(p) < MIN_WIDTH for p in pieces):
            continue
        found, total = [], extra + PART_COST * (len(pieces) - 1)
        for p in pieces:
            i = cell.index[shapely.contains_xy(p, xy[cell.index, 0], xy[cell.index, 1])]
            if len(i) < max(MIN_POINTS, least * p.area):
                break
            cost, roof = fit_one(xy[i], z[i], p, weight)
            total += cost
            found.append(Cell(p, i, roof, cost))
        else:
            if total < cell.cost and (best is None or total < best[0]):
                best = (total, found, (lines, extra))
    return best


def join_alike(cells, xy, z, weight):
    """Join neighbouring parts that one roof explains almost as well, such as the two halves of a gable."""
    tried = {}
    while True:
        best = None
        for i, p in enumerate(cells):
            for q in cells[i + 1:]:
                key = id(p), id(q)
                if key not in tried:
                    tried[key] = None
                    if p.polygon.distance(q.polygon) < 0.01 and p.polygon.intersection(q.polygon.buffer(0.01)).area > 0.02:
                        joined = shapely.union(p.polygon, q.polygon, grid_size=0.001)
                        if complete([joined], [p.polygon, q.polygon]):
                            index = np.r_[p.index, q.index]
                            cost, roof = fit_one(xy[index], z[index], joined, weight)
                            tried[key] = p.cost + q.cost + PART_COST - cost, Cell(joined, index, roof, cost), (p, q)
                if tried[key] and tried[key][0] > 0 and (best is None or tried[key][0] > best[0]):
                    best = tried[key]
        if not best:
            return cells
        cells = [c for c in cells if c is not best[2][0] and c is not best[2][1]] + [best[1]]


def to_walls(polygon, cells, xy, z, weight):
    """Move the borders between parts to the lines of the walls where that suits the points.

    A cut is chosen before the parts beside it are known, so it can miss a wall by a metre or two and leave a
    strip of one part under the roof of the next. Such a strip goes to the neighbour whose roof fits its points
    better, and a strip without points of its own to the neighbour it shares most of its edge with.
    """
    lines = [c[0] for c in cuts(polygon) if c[1] == 0]
    misfit = lambda index, roof: weight * float((np.minimum(np.abs(z[index] - roof.z(*xy[index].T)), CAP) ** 2).sum()) / (2 * NOISE ** 2)
    known = {}

    def moves(a, near):
        """The strips of a part that suit a neighbour better: (gain, part, neighbour, what stays, joined, points moved)."""
        found = []
        for line in lines:
            if not line[0].intersects(a.polygon):
                continue
            for piece in divide(a.polygon, line):
                if not 0.2 < piece.area < 0.3 * a.polygon.area:
                    continue
                beside = [(b, piece.boundary.intersection(b.polygon.buffer(0.01)).length) for b in near]
                beside = [(b, length) for b, length in beside if length >= 1]
                index = a.index[shapely.contains_xy(piece, *xy[a.index].T)] if beside else ()
                empty = len(index) < 3 and piece.buffer(-0.75).is_empty
                for b, length in beside:
                    gain = misfit(index, a.roof) - misfit(index, b.roof)
                    if gain <= MOVE_GAIN and not (empty and length > 0.55 * piece.length / 2 and length > piece.boundary.intersection(line[0].buffer(0.01)).length):
                        continue
                    rest = shapely.difference(a.polygon, piece, grid_size=0.001)
                    joined = shapely.union(b.polygon, piece, grid_size=0.001)
                    joined = next((g for g in (joined.buffer(0.02, join_style="mitre").buffer(-0.02, join_style="mitre"), joined)
                                   if complete([rest, g], [a.polygon, b.polygon])), None)
                    if joined is not None:
                        found.append((max(gain, MOVE_GAIN), a, b, rest, joined, index))
        return found

    done = set()
    for _ in range(3 * len(cells)):
        best = None
        for a in cells:
            near = [b for b in cells if b is not a and a.polygon.distance(b.polygon) < 0.01]
            key = id(a), *map(id, near)
            if key not in known:
                known[key] = moves(a, near), a, near            # kept, so that the ids stay unique
            for m in known[key][0]:
                if (best is None or m[0] > best[0]) and round(m[3].area, 1) not in done:
                    best = m
        if not best:
            break
        _, a, b, rest, joined, index = best
        done |= {round(a.polygon.area, 1), round(b.polygon.area, 1)}      # never back again
        changed = []
        for old, shape, own in ((a, rest, np.setdiff1d(a.index, index)), (b, joined, np.r_[b.index, index].astype(int))):
            cost, roof = fit_one(xy[own], z[own], shape, weight) if len(own) >= MIN_POINTS else (old.cost, old.roof)
            changed.append(Cell(shape, own, roof, cost))
        cells = [c for c in cells if c is not a and c is not b] + changed
    return cells


def join_ridges(cells, xy, z, weight):
    """Let two sheds that rise towards each other meet in one ridge.

    A raised cap along the ridge can make the two halves of a gable look like separate roofs, one a little above
    the other. They become one gable, or keep their own slopes when those differ and meet where the planes cross.
    When neither suits the points, the step is real and stays.
    """
    corners = lambda c: np.asarray(c.polygon.exterior.coords)
    close = lambda index, roof: int((np.abs(z[index] - roof.z(*xy[index].T)) < 2 * NOISE).sum())
    cells = list(cells)
    for p, q in [(p, q) for i, p in enumerate(cells) for q in cells[i + 1:]]:
        if not any(c is p for c in cells) or not any(c is q for c in cells) or not p.roof.kind == q.roof.kind == "shed" \
                or p.polygon.distance(q.polygon) > 0.01:
            continue
        up = np.array(p.roof.across) * math.copysign(1, p.roof.b)
        if up @ np.array(q.roof.across) * math.copysign(1, q.roof.b) > -0.98:
            continue
        along = np.array((-up[1], up[0]))
        border = p.polygon.intersection(q.polygon.buffer(0.02))
        middle = np.array(border.centroid.coords[0])
        if np.ptp(shapely.get_coordinates(border) @ along) < 0.6 * min(np.ptp(corners(c) @ along) for c in (p, q)) \
                or not np.mean(corners(p) @ up) < middle @ up < np.mean(corners(q) @ up) \
                or abs(p.roof.z(*middle) - q.roof.z(*middle)) > RIDGE_STEP:
            continue
        joined = shapely.union(p.polygon, q.polygon, grid_size=0.001)
        if not complete([joined], [p.polygon, q.polygon]):
            continue
        index = np.r_[p.index, q.index]
        enough = close(p.index, p.roof) + close(q.index, q.roof) - 0.03 * len(index)
        found = fit_one(xy[index], z[index], joined, weight, only="gable")
        if found and close(index, found[1]) > enough:
            new = [Cell(joined, index, found[1], found[0])]
        else:
            step = lambda x, y: p.roof.z(x, y) - q.roof.z(x, y)             # below zero on the side of p
            slope = np.array([step(1, 0) - step(0, 0), step(0, 1) - step(0, 0)])
            across, far = slope / np.hypot(*slope), 1e3
            at = middle - across * step(*middle) / np.hypot(*slope)
            side = np.array((-across[1], across[0])) * far
            own = Polygon([at - side, at + side, at + side - across * far, at - side - across * far])
            halves = shapely.intersection(joined, own, grid_size=0.001), shapely.difference(joined, own, grid_size=0.001)
            if not complete(halves, [joined]):
                continue
            inside = shapely.contains_xy(own, *xy[index].T)
            new = [replace(p, polygon=halves[0], index=index[inside]), replace(q, polygon=halves[1], index=index[~inside])]
            if sum(close(c.index, c.roof) for c in new) <= enough:
                continue
        cells = [c for c in cells if c is not p and c is not q] + new
    return cells


def join_level(cells):
    """Join neighbouring flat parts whose heights are practically the same."""
    for i, p in enumerate(cells):
        for q in cells[i + 1:]:
            if p.roof.kind == q.roof.kind == "flat" and abs(p.roof.a - q.roof.a) < 0.35 \
                    and p.polygon.intersection(q.polygon).length > 1:
                joined = p.polygon.union(q.polygon)
                if not complete([joined], [p.polygon, q.polygon]):
                    continue
                n, m = len(p.index), len(q.index)
                roof = Roof("flat", (p.roof.a * n + q.roof.a * m) / (n + m))
                rest = [c for c in cells if c is not p and c is not q]
                return join_level(rest + [Cell(joined, np.r_[p.index, q.index], roof, p.cost + q.cost)])
    return cells


def drawn(items, footprint, points, ground):
    """Roof parts whose outline is drawn by hand, each with the height measured there unless it is given."""
    out, free = [], footprint
    for i, item in enumerate(items):
        shape = Polygon(item["outline"]).buffer(0)
        area = max(shapely.get_parts(shape.intersection(free)), key=lambda g: g.area, default=None)
        if area is None or area.geom_type != "Polygon" or area.area < 1:
            raise ValueError(f"roofs: outline {i + 1} is not on a free part of the footprint")
        free = free.difference(shape)
        inside = points[shapely.contains_xy(area, points[:, 0], points[:, 1])]
        origin, kind = np.array(area.centroid.coords[0]), item.get("type", "flat")
        xy, z = inside[:, :2] - origin, inside[:, 2]
        if "height" in item:
            roof = Roof("flat", ground + item["height"])
        elif len(z) < MIN_POINTS:
            raise ValueError(f"roofs: outline {i + 1} has too few points; give it a height")
        else:
            found = fit_one(xy, z, shapely.transform(area, lambda c: c - origin), 1.0, only=kind)
            if found is None:
                raise ValueError(f"roofs: the points in outline {i + 1} do not suit a {kind} roof")
            roof = found[1].moved(*origin)
        good = quality(inside[:, :2], z, roof) if len(z) else dict(points=0)
        out.append(Cell(area, np.arange(len(z)), roof, 0.0, float(np.median(z)) if len(z) else roof.a, dict(good, by_hand=True), np.c_[xy, z]))
    return out


def fit(polygon, points, max_parts=None):
    """Roof parts for one footprint; an empty list when there are too few points."""
    if len(points) < MIN_POINTS:
        return []
    origin = np.array(polygon.centroid.coords[0])         # small numbers keep the fit accurate
    poly = shapely.transform(polygon, lambda c: c - origin)
    xy, z = points[:, :2] - origin, points[:, 2]
    weight = min(1.0, max(EFFECTIVE_POINTS, EFFECTIVE_DENSITY * poly.area) / len(z))
    most = max_parts or min(MOST_PARTS[2], MOST_PARTS[0] + int(poly.area / MOST_PARTS[1]))
    cost, roof = fit_one(xy, z, poly, weight)
    whole = Cell(poly, np.arange(len(z)), roof, cost)
    parts = [(whole, best_cut(whole, xy, z, weight))]
    while True:                                           # the cut that explains most comes first
        i = max(range(len(parts)), key=lambda k: parts[k][0].cost - parts[k][1][0] if parts[k][1] else -1)
        cell, found = parts[i]
        if not found or len(parts) - 1 + len(found[1]) > most:
            break
        parts[i:i + 1] = [(c, best_cut(c, xy, z, weight)) for c in found[1]]
    out = to_walls(poly, join_alike([c for c, _ in parts], xy, z, weight), xy, z, weight)
    out = join_level(join_alike(out, xy, z, weight) if len(out) > 1 else out)
    out = join_ridges(out, xy, z, weight)
    for c in out:
        c.median = float(np.median(z[c.index]))
        c.fit = quality(xy[c.index], z[c.index], c.roof)
        c.points = np.c_[xy[c.index] - c.polygon.centroid.coords[0], z[c.index]]
        c.polygon = shapely.transform(c.polygon, lambda p: p + origin)
        c.roof = c.roof.moved(*origin)
    return out
