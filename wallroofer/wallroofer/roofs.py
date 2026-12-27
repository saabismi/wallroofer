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
from scipy.spatial import cKDTree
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
MOST_DENSE = 4.0          # of a denser cloud a random sample of this many points for every square metre is used
SMOOTH = 5.0, 10, 0.12    # from this many points for every square metre, a point is on a roof if its so many nearest lie this flat
UNDER_TREES = 100, 0.5, 3.0   # smaller than this, with fewer points than this share on a roof: its points are within so many metres
ENOUGH_POINTS = 1200      # cuts of a larger part are compared with a random sample of this many
MOVE_GAIN = 6.0         # how much better a strip beside a wall must fit the next part to be moved there
RIDGE_STEP = 1.0         # two halves of a gable may be fitted this much apart at the ridge, metres
SAME_LINE = 0.4           # cut lines closer than this are the same, metres
ARCH_STRIPS = 16              # flat strips that an arched roof is drawn with
ARCH = 8.0, 1.0, (0.06, 0.5), 10.0      # least span and rise in metres, rise as a share of the span, evidence needed for the shape
THIN = 1.2               # a strip of a roof part narrower than this can belong to the part beside it
BEYOND = 2.5              # how far above or below its highest and lowest point a sloping roof may continue
SKIRT = dict(over=0.3, off=1.8, plane=0.15, share=0.75, below=0.45, drop=0.7, level=0.6, round=0.6, strip=0.02,
             gentle=14, some=0.25)      # mansard roofs, see mansard()
SHED_SLOPE, GABLE_SLOPE = (5, 40), (5, 62)      # allowed slopes, degrees


@dataclass
class Roof:
    """Height z = a + b * f, where f depends on the distance t along `across`."""
    kind: str                       # flat, shed, gable, hip, arch (a barrel vault: f is t squared) or mansard (a low roof inside steep skirts)
    a: float
    b: float = 0.0
    across: tuple = (0.0, 1.0)      # unit vector across the eaves
    ridge: float = 0.0              # position of the ridge along `across`
    middle: float = 0.0             # hip only: middle of the ridge, measured along it
    half: float = 0.0               # hip only: half the length of the ridge; arch only: half the span
    inner: str = "shed"             # mansard only: the kind of the low roof inside the skirts: shed (one plane), gable or hip
    upper: tuple = ()               # mansard only: corners of the low roof; between them and the eaves are the skirts
    eaves: tuple = ()               # mansard only: corners of the outline at the eaves
    foot: float = 0.0               # mansard only: height of the eaves, the same all round

    def t(self, x, y):
        return np.asarray(x) * self.across[0] + np.asarray(y) * self.across[1] - self.ridge

    @property
    def along(self):
        return -self.across[1], self.across[0]

    def within(self):
        """Mansard only: the low roof inside the skirts."""
        return replace(self, kind=self.inner)

    def z(self, x, y):
        t = self.t(x, y)
        if self.kind == "mansard":
            plane = self.within().z(x, y)
            low = np.full(np.shape(plane), self.foot)
            for face, up, (k, h) in self.skirts():
                low = np.where(shapely.intersects_xy(face.buffer(1e-6), x, y), np.asarray(x) * k[0] + np.asarray(y) * k[1] + h, low)
            return np.where(shapely.intersects_xy(Polygon(self.upper), x, y), plane, low)
        if self.kind == "arch":
            return self.a + self.b * t ** 2
        if self.kind in ("gable", "hip"):
            t = np.abs(t)
        if self.kind == "hip":
            u = self.along
            t = np.maximum(t, np.abs(np.asarray(x) * u[0] + np.asarray(y) * u[1] - self.middle) - self.half)
        return self.a + self.b * t

    def moved(self, dx, dy, dz=0.0):
        """The same roof after shifting the coordinates by (dx, dy, dz)."""
        d = np.array((dx, dy))
        if self.kind == "mansard":
            shift = lambda corners: tuple((float(x + dx), float(y + dy)) for x, y in corners)
            return replace(self, a=self.a + dz, foot=self.foot + dz, ridge=self.ridge + float(d @ np.array(self.across)),
                           middle=self.middle + float(d @ np.array(self.along)), upper=shift(self.upper), eaves=shift(self.eaves))
        return replace(self, a=self.a + dz, ridge=self.ridge + float(d @ np.array(self.across)),
                       middle=self.middle + float(d @ np.array(self.along)))

    def skirts(self):
        """Mansard only: the triangles between the eaves and the low roof: (polygon, uphill direction, (slope in x and y, height at 0, 0))."""
        known = self.__dict__.get("_skirts")
        if known is None:
            upper, eaves = Polygon(self.upper), Polygon(self.eaves)
            known, within = [], self.within()
            plane = lambda q: float(within.z(*q))
            for g in shapely.get_parts(shapely.constrained_delaunay_triangles(shapely.difference(eaves, upper))):
                c = np.asarray(g.exterior.coords)[:3]
                z = [plane(q) if upper.distance(shapely.Point(q)) < 1e-6 else self.foot for q in c]
                kx, ky, h = np.linalg.solve(np.c_[c, np.ones(3)], z)
                up, longest = np.array((kx, ky)) / (math.hypot(kx, ky) or 1), 0.0
                for p, q in zip(c, np.roll(c, -1, 0)):      # the seams go straight up from the eaves
                    middle, length = shapely.Point((p + q) / 2), float(np.hypot(*(q - p)))
                    if length > longest and min(upper.exterior.distance(middle), eaves.exterior.distance(middle)) < 1e-6:
                        n = np.array((q[1] - p[1], p[0] - q[0])) / length
                        up, longest = n if n @ (kx, ky) >= 0 else -n, length
                known.append((g, up, ((kx, ky), h)))
            self.__dict__["_skirts"] = known
        return known

    def faces(self):
        """Large plan polygons, one per roof plane, each with its uphill direction."""
        v, u, m = np.array(self.across), np.array(self.along), 1e3
        if self.kind == "flat":
            return []
        c = v * self.ridge + u * self.middle
        at = lambda s, t: tuple(c + u * s + v * t)
        if self.kind == "shed":
            return [(Polygon([at(-m, -m), at(m, -m), at(m, m), at(-m, m)]), v * math.copysign(1, self.b))]
        if self.kind == "mansard":
            low, upper = self.within().faces(), Polygon(self.upper)
            return [(shapely.intersection(upper, g), up) for g, up in low] + [(g, up) for g, up, _ in self.skirts()]
        if self.kind == "gable":
            return [(Polygon([at(-m, 0), at(m, 0), at(m, k * m), at(-m, k * m)]), -v * k) for k in (1, -1)]
        h = self.half
        if self.kind == "arch":                             # flat strips side by side, the outermost ones without an end
            stops = np.linspace(-h, h, ARCH_STRIPS + 1)
            stops[[0, -1]] = -m, m
            return [(Polygon([at(-m, p), at(m, p), at(m, q), at(-m, q)]), v) for p, q in zip(stops[:-1], stops[1:])]
        long_faces = [(Polygon([at(-h, 0), at(h, 0), at(h + m, k * m), at(-h - m, k * m)]), -v * k) for k in (1, -1)]
        return long_faces + [(Polygon([at(k * h, 0), at(k * (h + m), m), at(k * (h + m), -m)]), -u * k) for k in (1, -1)]

    def length(self, t):
        """Arch only: distance along the curve from its top, for the texture."""
        k = 2 * self.b * np.asarray(t)
        return np.asarray(t) / 2 * np.sqrt(1 + k ** 2) + np.arcsinh(k) / (4 * self.b)

    @property
    def pitch(self):
        if self.kind == "arch":                             # from the eaves straight to the top
            return math.degrees(math.atan(abs(self.b) * self.half))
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
    domes: list = field(default_factory=list)       # domes on the building, kept with its first part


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
        if span >= ARCH[0] and polygon.area >= 0.75 * span * np.ptp(corners @ np.array((-v[1], v[0]))):
            shape[len(rows)] = dict(half=float(span / 2))
            rows.append((t - mid) ** 2)
            meta.append(("arch", tuple(v), mid, ARCH[3]))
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
        if kind == "arch":
            half = shape[i]["half"]
            rise = -b[i] * half ** 2
            if rise < ARCH[1] or not ARCH[2][0] <= rise / (2 * half) <= ARCH[2][1]:
                continue
            near = np.abs(xy @ np.array(v) - ridge) < half / 3              # points on the top and on both sides
            if min(near.sum(), (~near & (xy @ np.array(v) < ridge)).sum(), (~near & (xy @ np.array(v) > ridge)).sum()) < 5:
                continue
        if kind in ("gable", "hip"):
            side = xy @ np.array(v) - ridge
            if not GABLE_SLOPE[0] <= -slope <= GABLE_SLOPE[1] or min((side < 0).sum(), (side > 0).sum()) < 3:
                continue
        if kind != "flat":                                  # points in one corner say little about the far end
            ends = Roof(kind, float(a[i]), float(b[i]), tuple(map(float, v)), float(ridge), **shape.get(i, {})).z(*corners.T)
            if max(max(ends.max(), a[i] if kind != "shed" else -np.inf) - z.max(), z.min() - ends.min()) > BEYOND:
                continue
        total = cost[i] + extra + (0 if kind == "flat" else SLOPE_COST)
        if best is None or total < best[0]:
            best = (total, Roof(kind, float(a[i]), 0.0 if kind == "flat" else float(b[i]),
                                tuple(map(float, v)), float(ridge), **shape.get(i, {})))
    return best


def mansard(polygon, xy, z):
    """A nearly flat roof with steep skirts down to a level eave all round, or None if the points show something else.

    The skirts are seen from above as a narrow strip, so only a dense cloud shows them. Roofs like this were built
    on many flat-roofed blocks when they were repaired.
    """
    k = SKIRT
    if polygon.area < 60 or polygon.interiors or len(z) < 2 * polygon.area:
        return None
    inner = shapely.contains_xy(polygon.buffer(-k["off"]), *xy.T)
    if inner.sum() < 30:
        return None
    _, roof = fit_one(xy[inner], z[inner], polygon, 1.0)
    if roof.kind == "arch" or roof.pitch > k["gentle"]:
        return None
    roof = replace(roof, kind="shed") if roof.kind == "flat" else roof
    miss = z - roof.z(*xy.T)
    on, low = np.abs(miss) < k["plane"], miss < -k["below"]
    if on.sum() < k["share"] * len(z) or on[inner].mean() < 0.85 or low.mean() < k["strip"] or low[inner].mean() > 0.03:
        return None
    u, v = axes(polygon)                                    # the plane reaches as far as its points do
    ends = [np.percentile(xy[on] @ d, (0.3, 99.7)) for d in (u, v)]
    upper = Polygon([u * ends[0][i] + v * ends[1][j] for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))])
    upper = shapely.intersection(upper, polygon.buffer(-0.1, join_style="mitre"), grid_size=0.001)
    if upper.geom_type != "Polygon" or upper.interiors:
        return None
    foot = float(np.percentile(z[low], 30))
    level = np.abs(z[low] - foot) < k["level"]
    inside = shapely.contains_xy(upper.buffer(-0.3), *xy.T)
    ring = polygon.exterior
    stops = shapely.get_coordinates(shapely.line_interpolate_point(ring, np.arange(0, ring.length, 1.0)))
    seen = cKDTree(xy[low]).query(stops)[0] < 1.5     # how much of the outline has low points beside it
    drop = float(np.median(roof.z(*stops.T))) - foot
    # trees hide part of some skirts; the points of a low hip roof end beside them, so fewer are enough there
    if seen.mean() < (k["some"] if roof.kind == "hip" else k["round"]) or level.mean() < 0.6 or drop < k["drop"] or low[inside].mean() > 0.02:
        return None
    eaves = polygon.buffer(k["over"], join_style="mitre")
    corners = lambda p: tuple((float(x), float(y)) for x, y in shapely.geometry.polygon.orient(p.simplify(0.01)).exterior.coords[:-1])
    upper = Polygon(corners(upper))
    bends = [q for face, _ in roof.faces() for q in shapely.get_coordinates(shapely.intersection(upper.exterior, face.exterior))]
    ring = np.unique(np.round([upper.exterior.project(shapely.Point(q)) for q in [*upper.exterior.coords[:-1], *bends]], 3))
    ring = ring[np.diff(ring, prepend=-1) > 0.02]           # the outline also bends where a ridge or a hip ends at it
    upper = tuple(tuple(map(float, q)) for q in shapely.get_coordinates(shapely.line_interpolate_point(upper.exterior, ring)))
    return replace(roof, kind="mansard", inner=roof.kind, upper=upper, eaves=corners(eaves), foot=foot)


def without_trees(polygon, points):
    """The points without the branches over the roof, when the cloud is dense enough to tell them apart."""
    dense, count, flat = SMOOTH
    if len(points) < max(dense * polygon.area, 5 * count):
        return points
    local = points - points.mean(0)
    near = local[cKDTree(local).query(local, count)[1]]
    near = near - near.mean(1, keepdims=True)
    rough = np.sqrt(np.maximum(np.linalg.eigvalsh(np.einsum("nki,nkj->nij", near, near) / count)[:, 0], 0))
    smooth = rough < flat
    if polygon.area < UNDER_TREES[0] and smooth.mean() < UNDER_TREES[1]:     # mostly trees: the roof is the lowest layer
        lowest = np.percentile(points[smooth, 2], 5) if smooth.any() else points[:, 2].min()
        return points[smooth & (points[:, 2] < lowest + UNDER_TREES[2])]
    return points[smooth] if smooth.sum() >= max(MIN_POINTS, 0.5 * polygon.area) else points


def quality(xy, z, roof):
    """How well a roof fits its points, for the report."""
    if not len(z):
        return dict(points=0)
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
    """Pairs of cuts that isolate a raised or sunken block, or an arch, in the middle of a part."""
    pts, h = xy[cell.index], z[cell.index]
    if cell.roof.kind == "arch":                            # an arch on flat strips: one cut alone would move its middle
        r, t = cell.roof, cell.roof.t(*pts.T)
        def left(w):
            """Squared misses when the arch ends at both sides w metres from its middle and a flat roof goes on."""
            sides = [h[m] - np.median(h[m]) for m in (t < -w, t > w) if m.any()]
            return sum((np.minimum(np.abs(q), CAP) ** 2).sum() for q in [*sides, (h - r.z(*pts.T))[np.abs(t) <= w]])
        w = min(np.arange(ARCH[0] / 2, r.half - MIN_WIDTH + 0.01, 0.25), key=left, default=None)
        if w is not None:
            v, u = np.array(r.across), np.array(r.along)
            yield [LineString([v * (r.ridge + k * w) - u * 1e3, v * (r.ridge + k * w) + u * 1e3]) for k in (1, -1)], 6.0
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


def thin_strips(cells, xy, z, weight):
    """Give long, thin strips of a part to the part beside them, unless their own points speak against it.

    The outline often has a small step where two parts meet. The strip behind the step would stand up as a wall
    without a room behind it, or cut a slot into the roof beside it.
    """
    misfit = lambda index, roof: weight * float((np.minimum(np.abs(z[index] - roof.z(*xy[index].T)), CAP) ** 2).sum()) / (2 * NOISE ** 2)
    cells = list(cells)
    density = len(z) / sum(c.polygon.area for c in cells)
    for i, a in enumerate(cells):
        half = THIN / 2
        body = a.polygon.buffer(-half, join_style="mitre").buffer(half + 0.01, join_style="mitre")
        if body.is_empty:
            continue
        for strip in shapely.get_parts(shapely.difference(a.polygon, body, grid_size=0.001)):
            if strip.geom_type != "Polygon" or strip.length < 4 * THIN:
                continue
            strip = max(shapely.get_parts(shapely.intersection(cells[i].polygon, strip.buffer(0.02, join_style="mitre"), grid_size=0.001)),
                        key=lambda g: g.area)
            index = cells[i].index[shapely.contains_xy(strip, *xy[cells[i].index].T)]
            usual = density * strip.area
            if usual >= 6 and len(index) < MIN_SHARE * usual:   # without points it is lower than the roof beside it
                continue
            beside = [(strip.boundary.intersection(b.polygon.buffer(0.01)).length, j) for j, b in enumerate(cells) if j != i]
            length, j = max(beside, default=(0, None))
            if length < 0.7 * strip.length / 2 or misfit(index, cells[j].roof) - misfit(index, a.roof) > (0 if len(index) >= 3 else MOVE_GAIN) \
                    or len(cells[i].index) - len(index) < MIN_POINTS:
                continue
            rest = shapely.difference(cells[i].polygon, strip, grid_size=0.001)
            joined = shapely.union(cells[j].polygon, strip, grid_size=0.001)
            joined = next((g for g in (joined.buffer(0.02, join_style="mitre").buffer(-0.02, join_style="mitre"), joined)
                           if complete([rest, g], [cells[i].polygon, cells[j].polygon])), None)
            if joined is not None:
                b = cells[j]
                cells[i] = Cell(rest, np.setdiff1d(cells[i].index, index), cells[i].roof, cells[i].cost)
                cells[j] = Cell(joined, np.r_[b.index, index].astype(int), b.roof, b.cost)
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


def join_arches(cells, xy, z, weight):
    """Put an arched roof together again when it was cut into sloping strips.

    Strips side by side with the same ends are one arch when its curve explains their points better. Pairs of them
    never do, so join_alike cannot find it. The arch then takes over what it still covers of the flat roofs beside it.
    """
    found = True
    while found:
        found = None
        for v in {tuple(np.round(c.roof.across, 3)): np.array(c.roof.across) for c in cells if c.roof.kind == "shed"}.values():
            u = np.array((-v[1], v[0]))
            spans = []
            for c in cells:
                corners = np.asarray(c.polygon.exterior.coords)
                s, t = corners @ u, corners @ v
                if c.polygon.area >= 0.9 * np.ptp(s) * np.ptp(t):
                    spans.append((t.min(), t.max(), s.min(), s.max(), c))
            spans.sort(key=lambda q: q[:4])
            for i, first in enumerate(spans):
                run = [first]
                for q in spans[i + 1:]:
                    if abs(q[0] - run[-1][1]) < 0.1 and abs(q[2] - first[2]) < 1 and abs(q[3] - first[3]) < 1:
                        run.append(q)
                        if len(run) < 3 or q[1] - first[0] < ARCH[0]:
                            continue
                        old = [r[4] for r in run]
                        joined = shapely.union_all([c.polygon for c in old], grid_size=0.001)
                        index = np.concatenate([c.index for c in old])
                        arch = fit_one(xy[index], z[index], joined, weight, only="arch") if complete([joined], [c.polygon for c in old]) else None
                        gain = sum(c.cost for c in old) + PART_COST * (len(old) - 1) - arch[0] if arch else 0
                        if gain > (found[0] if found else 0):
                            found = gain, old, Cell(joined, index, arch[1], arch[0])
        if found:
            cells = whole_arch(found[2], [c for c in cells if not any(c is q for q in found[1])], xy, z, weight)
    return cells


def whole_arch(arch, others, xy, z, weight):
    """An arch with what its curve still covers of the flat roofs beside it, and the other parts.

    The first cuts can miss its feet and its ends by a few metres.
    """
    others, most = list(others), 2 * MIN_WIDTH
    for end in (False, True):
        r = arch.roof                                           # both feet are measured from the same curve
        v, u = np.array(r.across), np.array(r.along)
        for k, side in [(k, side) for k in range(len(others)) for side in (1, -1)]:
            b = others[k]
            if b.roof.kind != "flat" or b.polygon.distance(arch.polygon) > 0.01 or b.roof.a >= r.a:
                continue
            s = np.asarray(arch.polygon.exterior.coords) @ u
            if end:                                             # metre by metre, as long as the points follow the curve
                own = b.index[np.abs(r.t(*xy[b.index].T)) < r.half]
                past = side * (xy[own] @ u) - max(side * s)
                near = np.abs(z[own] - r.z(*xy[own].T)) < 2 * NOISE
                reach = 0.0
                while reach < most and (now := (past >= reach) & (past < reach + 0.5)).sum() >= 3 and near[now].mean() > 0.7:
                    reach += 0.5
                edge = max(side * s) * side
                spots = [(t, q) for t, q in ((-r.half, edge - 0.05 * side), (r.half, edge - 0.05 * side), (r.half, edge + reach * side), (-r.half, edge + reach * side))]
                size = 2 * r.half * reach
            else:                                               # to where the curve meets the flat roof
                foot = math.sqrt((r.a - b.roof.a) / -r.b)
                reach = foot - r.half if foot - r.half < most else 0.0
                spots = [(side * t, q) for t, q in ((r.half - 0.05, s.min()), (r.half - 0.05, s.max()), (foot, s.max()), (foot, s.min()))]
                size = reach * np.ptp(s)
            piece = shapely.intersection(b.polygon, Polygon([v * (r.ridge + t) + u * q for t, q in spots]), grid_size=0.001) if reach > 0.2 else Polygon()
            if piece.area < 0.8 * max(size, 1.0):
                continue
            rest, joined = shapely.difference(b.polygon, piece, grid_size=0.001), shapely.union(arch.polygon, piece, grid_size=0.001)
            if not complete([rest, joined], [b.polygon, arch.polygon]):
                continue
            inside = shapely.contains_xy(piece, *xy[b.index].T)
            index = np.r_[arch.index, b.index[inside]]
            better = fit_one(xy[index], z[index], joined, weight, only="arch")
            if better:
                arch, others[k] = Cell(joined, index, better[1], better[0]), replace(b, polygon=rest, index=b.index[~inside])
    return [*others, arch]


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
    middle = np.array(polygon.centroid.coords[0])           # small numbers keep the fit accurate
    local = np.c_[points[:, :2] - middle, points[:, 2]]
    skirted = None if max_parts else mansard(shapely.transform(polygon, lambda c: c - middle), local[:, :2], local[:, 2])
    if skirted:                                             # its skirts are narrow: all points are needed to see them
        return [Cell(polygon, np.arange(len(local)), skirted.moved(*middle), 0.0, float(np.median(local[:, 2])),
                     quality(local[:, :2], local[:, 2], skirted), local)]
    if len(points) > max(EFFECTIVE_POINTS, MOST_DENSE * polygon.area):
        points = points[np.random.default_rng(0).choice(len(points), int(max(EFFECTIVE_POINTS, MOST_DENSE * polygon.area)), replace=False)]
    origin = middle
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
    out = thin_strips(join_alike(out, xy, z, weight), xy, z, weight) if len(out) > 1 else out
    arched = join_arches(out, xy, z, weight)
    if len(arched) < len(out):
        out = join_alike(arched, xy, z, weight)
    out = join_level(out)
    out = join_ridges(out, xy, z, weight)
    if len(out) > 1:                                        # the main part can have skirts although a low wing has none
        every = local[:, :2]
        for c in out:
            if c.roof.kind == "hip" and c.roof.pitch <= SKIRT["gentle"]:
                own = shapely.contains_xy(c.polygon, *every.T)
                c.roof = mansard(c.polygon, every[own], local[own, 2]) or c.roof
    for c in out:
        c.median = float(np.median(z[c.index])) if len(c.index) else float(c.roof.z(*c.polygon.centroid.coords[0]))
        c.fit = quality(xy[c.index], z[c.index], c.roof)
        c.points = np.c_[xy[c.index] - c.polygon.centroid.coords[0], z[c.index]]
        c.polygon = shapely.transform(c.polygon, lambda p: p + origin)
        c.roof = c.roof.moved(*origin)
    return out
