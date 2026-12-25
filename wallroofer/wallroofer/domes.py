"""Domes: rounded shells, such as the roof of a cinema hall, that rise from a flat roof.

They are found in the building points before the other roof parts are fitted. The flat roof is then fitted as if
it went on under the dome, and the dome is drawn on top of it.
"""
from dataclasses import dataclass, replace

import numpy as np
import shapely
from scipy.optimize import least_squares
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

from .roofs import CAP, fit_one

LEAST_POINTS = 40         # on the dome
MOST_POINTS = 4000        # a random sample of this many is enough
SAMPLES = 6               # so many of them are tried
LEAST = 3.0, 0.8          # half the width, and the height of the smallest dome
HIGHEST = 12.0            # above the flat roof
STEP = 0.25               # points this much above the flat roof belong to something on it
BASE_SHARE = 0.06         # share of all points that a flat roof under a dome has
GOOD = 0.8, 0.15          # share of points within 0.3 m of the dome, and their median distance
BETTER = 0.5              # squared distances to the dome, compared with the best flat, sloping, gable or hip roof
NEARLY = 0.65, 0.25, 0.9  # the same three limits for a first look at a dense cloud
REACH = 1.2               # the measured shape is smoothed over about this many metres
AROUND, RINGS = 32, (0.0, 0.2, 0.4, 0.58, 0.73, 0.85, 0.94, 1.0)


@dataclass
class Dome:
    """centre, direction of the long axis, half lengths, base and height; square: 2 is an ellipse, more has squarer corners.

    full: 2 is a paraboloid, more is flatter on top. lift: measured differences from that shape at the drawn points.
    """
    centre: tuple
    along: tuple
    half: tuple
    base: float
    height: float
    square: float
    full: float
    lift: np.ndarray = None
    fit: dict = None

    def share(self, x, y):
        """0 in the middle, 1 at the edge."""
        dx, dy = np.asarray(x) - self.centre[0], np.asarray(y) - self.centre[1]
        a, b = dx * self.along[0] + dy * self.along[1], dy * self.along[0] - dx * self.along[1]
        return (np.abs(a / self.half[0]) ** self.square + np.abs(b / self.half[1]) ** self.square) ** (1 / self.square)

    def z(self, x, y):
        return self.base + self.height * np.maximum(0, 1 - self.share(x, y) ** self.full)

    def moved(self, dx, dy, dz=0.0):
        return replace(self, centre=(self.centre[0] + dx, self.centre[1] + dy), base=self.base + dz)

    def ring(self, share):
        """Points of the drawn mesh at one distance from the middle, anticlockwise."""
        t = np.arange(AROUND) * 2 * np.pi / AROUND
        c, s = np.cos(t), np.sin(t)
        a, b = (np.sign(q) * np.abs(q) ** (2 / self.square) * h * share for q, h in ((c, self.half[0]), (s, self.half[1])))
        return np.c_[self.centre[0] + a * self.along[0] - b * self.along[1], self.centre[1] + a * self.along[1] + b * self.along[0]]

    @property
    def outline(self):
        return Polygon(self.ring(1.0))

    def grid(self):
        """The drawn points: (rings, around, 3)."""
        plan = np.array([self.ring(r) for r in RINGS])
        z = self.z(plan[..., 0], plan[..., 1])
        return np.dstack([plan, z if self.lift is None else z + self.lift])


def levels(z):
    """Heights where many points lie: the flat roofs."""
    count, edges = np.histogram(z, np.arange(z.min() - 0.1, z.max() + 0.2, 0.1))
    near = np.convolve(count, (1, 1, 1), "same")
    top = [i for i in np.flatnonzero(near >= BASE_SHARE * len(z)) if near[i] == near[max(0, i - 3):i + 4].max()]
    return [float(np.median(z[np.abs(z - (edges[i] + 0.05)) < 0.15])) for i in top]


def shape(xy, z, base):
    """The dome that fits points on it and around it best, or None."""
    box = shapely.convex_hull(shapely.MultiPoint(xy[z > base + STEP])).minimum_rotated_rectangle
    if box.geom_type != "Polygon":
        return None
    c = np.asarray(box.exterior.coords)
    sides = sorted((c[1] - c[0], c[2] - c[1]), key=lambda q: -np.hypot(*q))
    half = [float(np.hypot(*q)) / 2 for q in sides]
    if half[1] < LEAST[0]:
        return None
    turn = float(np.arctan2(sides[0][1], sides[0][0]))
    middle = box.centroid.coords[0]

    def dome(p):
        return Dome((p[0], p[1]), (np.cos(p[2]), np.sin(p[2])), (p[3], p[4]), base, p[5], p[6], p[7])
    start = np.array([*middle, turn, *half, max(LEAST[1], np.percentile(z, 98) - base), 2.5, 2.5])
    low = np.array([middle[0] - half[0], middle[1] - half[0], turn - 0.4, 0.5 * half[0], 0.5 * half[1], 0.3, 1.6, 1.3])
    high = np.array([middle[0] + half[0], middle[1] + half[0], turn + 0.4, 1.5 * half[0], 1.5 * half[1], HIGHEST + 1, 6, 6])
    found = least_squares(lambda p: dome(p).z(*xy.T) - z, np.clip(start, low + 1e-6, high - 1e-6), loss="soft_l1", f_scale=0.1,
                          bounds=(low, high), x_scale=[1, 1, 0.05, 1, 1, 0.3, 0.3, 0.3])
    return dome([float(q) for q in found.x])


def measured(dome, xy, z):
    """The dome with its drawn points moved to the measured ones, as far as those agree with each other."""
    off = z - dome.z(*xy.T)
    use = np.abs(off) < 0.6                                     # not trees or vents
    tree, off = cKDTree(xy[use]), off[use]
    lift = np.zeros((len(RINGS), AROUND))
    for i, share in enumerate(RINGS[:-1]):
        for k, p in enumerate(dome.ring(share)):
            near = tree.query_ball_point(p, 2 * REACH)
            if near:
                w = np.exp(-0.5 * np.sum((tree.data[near] - p) ** 2, 1) / REACH ** 2)
                lift[i, k] = float((w * off[near]).sum() / (w.sum() + 0.5))
    return replace(dome, lift=lift)


def find(polygon, points):
    """Domes in the points of one building (map coordinates, absolute heights)."""
    if polygon.area < 100 or len(points) < 2 * LEAST_POINTS:
        return []
    if len(points) <= MOST_POINTS:
        return search(polygon, points)
    order = np.random.default_rng(0)                            # one sample can just miss a dome, so the best of several counts
    sample = lambda: points[order.choice(len(points), MOST_POINTS, replace=False)]
    first = sample()
    if not search(polygon, first, nearly=True):
        return []
    tries = [search(polygon, p) for p in (first, *(sample() for _ in range(SAMPLES - 1)))]
    return max(tries, key=lambda t: sum(d.outline.area * (d.fit["within_30cm"] - 0.5) for d in t))


def search(polygon, points, nearly=False):
    """The domes in one sample; nearly: also those that just miss the limits."""
    (good, near_by), better = (NEARLY[:2], NEARLY[2]) if nearly else (GOOD, BETTER)
    origin = np.array(polygon.centroid.coords[0])
    xy, z = points[:, :2] - origin, points[:, 2]
    reach = 1.7 * (polygon.area / len(z)) ** 0.5
    outline = shapely.transform(polygon, lambda c: c - origin)
    found, whole = [], None
    for base in levels(z):
        up = np.flatnonzero((z > base + STEP) & (z < base + HIGHEST))
        if len(up) < LEAST_POINTS:
            continue
        tree = cKDTree(xy[up])
        group = connected_components(tree.sparse_distance_matrix(tree, reach), directed=False)[1]
        for k in np.flatnonzero(np.bincount(group) >= LEAST_POINTS):
            own = up[group == k]
            hull = shapely.convex_hull(shapely.MultiPoint(xy[own]))
            if hull.area < 4 * LEAST[0] ** 2:
                continue
            near = shapely.contains_xy(hull.buffer(1.0), *xy.T) & (z > base - 0.2) & (z < base + HIGHEST)
            dome = shape(xy[near], z[near], base)
            if dome is None or dome.half[1] < LEAST[0] or not LEAST[1] <= dome.height <= HIGHEST:
                continue
            for _ in range(10):                                 # few points can make it a little too long for the building
                if dome.outline.difference(outline).area > 0.01 * dome.outline.area:
                    dome = replace(dome, half=(0.98 * dome.half[0], 0.98 * dome.half[1]))
            inside = dome.share(*xy.T) < 1
            if inside.sum() < LEAST_POINTS or dome.outline.difference(outline).area > 0.01 * dome.outline.area:
                continue
            off = np.abs(z[inside] - dome.z(*xy[inside].T))
            fit = dict(points=int(inside.sum()), median_error=round(float(np.median(off)), 3), within_30cm=round(float((off < 0.3).mean()), 3))
            if fit["within_30cm"] < good or fit["median_error"] > near_by:
                continue
            if whole is None:                                   # one plain roof on the whole building may explain it too
                whole = [o[1] for o in (fit_one(xy, z, outline, 1.0, only=only) for only in (None, "hip")) if o]
            others = whole + [o[1] for o in (fit_one(xy[inside], z[inside], dome.outline, 1.0, only=only) for only in (None, "hip")) if o]
            plain = min((np.minimum(np.abs(z[inside] - o.z(*xy[inside].T)), CAP) ** 2).sum() for o in others)
            if (np.minimum(off, CAP) ** 2).sum() > better * plain:
                continue
            dome = replace(measured(dome, xy[inside], z[inside]), fit=fit)
            if all(dome.outline.intersection(d.outline).area < 0.1 * dome.outline.area for d in found):
                found.append(dome)
    return [d.moved(*origin) for d in found]


def without(points, domes):
    """The points with the domes taken away: the ones on a dome are put on the flat roof around it."""
    points = points.copy()
    for d in domes:
        on = d.share(points[:, 0], points[:, 1]) < 1.05
        points[on, 2] = np.where(points[on, 2] > d.base - 0.2, d.base, points[on, 2])
    return points


def draw(mesh, dome, foot, material, ground):
    """Draw a dome. foot: the lowest roof under its edge, where the roof beside it is lower than the base."""
    g = dome.grid()
    edges = np.roll(g, -1, 1) - np.roll(g, 1, 1), np.gradient(g, axis=0)
    normal = np.cross(edges[1], edges[0])
    normal[0] = normal[1].mean(0)                               # the rings shrink to one point in the middle
    normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-9)
    a, b = np.array(dome.along), np.array((-dome.along[1], dome.along[0]))
    spot = lambda i, k: tuple(g[i, k % AROUND] + (0, 0, ground))
    uv = lambda i, k: (float((g[i, k % AROUND, :2] - dome.centre) @ a), float((g[i, k % AROUND, :2] - dome.centre) @ b))
    for i in range(len(RINGS) - 1):
        for k in range(AROUND):
            q = [(i, k), (i + 1, k), (i + 1, k + 1)] + ([(i, k + 1)] if i else [])
            for t in ([q[0], q[1], q[2]], [q[0], q[2], q[3]]) if i else (q,):
                mesh.face([spot(*c) for c in t], [uv(*c) for c in t], material, [tuple(normal[c[0], c[1] % AROUND]) for c in t])
    run = 0.0
    for k in range(AROUND):                                     # upright edge down to the lowest roof
        p, q = g[-1, k], g[-1, (k + 1) % AROUND]
        L = float(np.hypot(*(q - p)[:2]))
        mesh.face([(p[0], p[1], foot + ground), (q[0], q[1], foot + ground), (q[0], q[1], q[2] + ground), (p[0], p[1], p[2] + ground)],
                  [(run, foot), (run + L, foot), (run + L, q[2]), (run, p[2])], material)
        run += L
