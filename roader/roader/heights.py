"""Heights of roads and ground from the ground points of the lidar."""
import numpy as np
import shapely
from scipy import ndimage, sparse
from scipy.interpolate import LinearNDInterpolator
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from . import shapes

STIFF = 3000.0          # how evenly a road rises and falls; larger is smoother
NOISE = 0.12            # metres, usual scatter of ground points on a road
SHORE = 8.0             # metres from the nearest ground point, where low ground is taken for sea
SEA = 1.2               # metres above sea level, highest ground that can turn into sea
AROUND = 200.0          # metres of ground read around a tile, so that neighbours see the same triangles
SPARSE, LOST = 15.0, 30.0           # metres to the nearest point: up to the first the ground is measured, from the second it is a guess
SEABED = -1.5           # metres; height of the flat ground under the sea
BANK = 4.0              # metres from the shoreline to the flat bottom
BLEND = 2.0             # metres; how far neighbouring stations influence a point


def solve(chains, half, level, points, fixed=()):
    """Height of every station of every chain. Chains that share a node share its height.

    level: -1, 0 or 1 at each station. Points near the upper roads of a crossing (1) are not used: they hit whatever is below.
    fixed: extra (chain, station, height) to hold on to. Returns heights and, per station, the number of points used.
    """
    size, number, node = 0, [], {}
    for c in chains:
        index = np.arange(size, size + len(c))
        size += len(c)
        for k, n in c.knots:
            index[k] = node.setdefault(n, index[k])
        number.append(index)
    xy = np.vstack([c.xy for c in chains])
    owner = np.concatenate(number)
    reach, up = np.concatenate(half), np.concatenate(level)
    distance, near = cKDTree(xy).query(points[:, :2], distance_upper_bound=reach.max(), workers=-1)
    ok = np.isfinite(distance)
    ok[ok] &= (distance[ok] < np.maximum(reach[near[ok]], 1.5)) & (up[near[ok]] < 1)
    at, z = owner[near[ok]], points[ok, 2]
    rows, cols, vals, m = [], [], [], 0
    for index in number:
        if len(index) > 2:
            k = np.arange(m, m + len(index) - 2)
            rows += [k, k, k]
            cols += [index[:-2], index[1:-1], index[2:]]
            vals += [np.ones(len(k)), np.full(len(k), -2.0), np.ones(len(k))]
            m += len(k)
    bend = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (m, size))
    a, b = np.concatenate([i[:-1] for i in number]), np.concatenate([i[1:] for i in number])
    k = np.arange(len(a))
    slope = sparse.csr_matrix((np.r_[np.ones(len(k)), -np.ones(len(k))], (np.r_[k, k], np.r_[a, b])), (len(k), size))
    base = STIFF * bend.T @ bend + 0.02 * slope.T @ slope + 1e-7 * sparse.identity(size)
    hold = np.array([number[c][s] for c, s, _ in fixed], int)
    held = np.array([h for *_, h in fixed], float)
    middle, weight = np.median(z), np.ones(len(z))
    for step in range(8):
        scale = NOISE * max(1, 8 / 2**step)
        total = np.bincount(at, weight, size) + np.bincount(hold, np.full(len(hold), 1e4), size)
        right = np.bincount(at, weight * (z - middle), size) + np.bincount(hold, 1e4 * (held - middle), size)
        out = spsolve((base + sparse.diags(total)).tocsc(), right) + middle
        weight = 1 / (1 + ((z - out[at]) / scale)**2)
    used = np.bincount(at, np.abs(z - out[at]) < 3 * NOISE, size)
    return [out[i] for i in number], [used[i] for i in number]


def nearby(points, tree):
    """Ground height anywhere from the closest points, for measuring across a line. No area has to be known beforehand."""
    def height(at):
        d, i = tree.query(at, k=min(5, len(points)))
        w = 1 / np.maximum(d.reshape(len(at), -1), 0.3)**2
        return (w * points[i, 2].reshape(w.shape)).sum(1) / w.sum(1)
    return height


class Field:
    """Road height at any point: the nearest stations, each continuing with its own slope."""

    def __init__(self, xy, along, z, grade):
        self.xy, self.along, self.z, self.grade = xy, along, z, grade
        self.tree = cKDTree(xy) if len(xy) else None

    def __call__(self, at):
        k = min(12, len(self.z))
        d, i = self.tree.query(at, k=k)
        d, i = d.reshape(len(at), k), i.reshape(len(at), k)
        ahead = np.einsum("ijk,ijk->ij", at[:, None] - self.xy[i], self.along[i])
        w = np.exp(-(d**2 - d[:, :1]**2) / (2 * BLEND**2))
        return (w * (self.z[i] + self.grade[i] * np.clip(ahead, -3, 3))).sum(1) / w.sum(1)

    def only(self, keep):
        return Field(self.xy[keep], self.along[keep], self.z[keep], self.grade[keep])

    def distance(self, at):
        return self.tree.query(at)[0]


class Ground:
    """The ground between the points, as measured and smoothed."""

    def __init__(self, points, area, step=1.0, tree=None, sea=None):
        x0, y0, x1, y1 = area
        tree = tree or cKDTree(points[:, :2])
        rough = np.stack(np.meshgrid(np.arange(x0 - 12, x1 + 17, 5), np.arange(y0 - 12, y1 + 17, 5)), -1).reshape(-1, 2)
        holes = (tree.query(rough, distance_upper_bound=SPARSE)[0] > SPARSE - 4).any()
        reach = AROUND * (1 if holes else 0.3)            # long triangles come only where points are far apart
        near = points[np.all((points[:, :2] > (x0 - reach, y0 - reach)) & (points[:, :2] < (x1 + reach, y1 + reach)), 1)]
        self.zero = np.floor(points[:, :2].min(0))        # small numbers: triangles come out the same in every tile
        self.tin = LinearNDInterpolator(near[:, :2] - self.zero, near[:, 2]) if len(near) > 3 else lambda at: np.full(len(at), np.nan)
        self.points, self.tree = points, tree
        self.sea = sea if sea is None else clip(sea, shapely.box(x0 - 40, y0 - 40, x1 + 40, y1 + 40))
        self.step, self.corner = step, np.floor((x0 - 12, y0 - 12))      # room for the smoothing, so that tiles agree
        nx, ny = int(np.ceil((x1 - x0 + 24) / step)) + 2, int(np.ceil((y1 - y0 + 24) / step)) + 2
        x, y = np.meshgrid(np.arange(nx) * step, np.arange(ny) * step)
        z = self(np.column_stack((x.ravel(), y.ravel())) + self.corner).reshape(ny, nx)
        self.even = ndimage.gaussian_filter(z, 2.5 / step, mode="nearest")

    def __call__(self, at):
        z = self.tin(at - self.zero)
        far = self.tree.query(at, distance_upper_bound=60)[0]
        trust = np.where(np.isnan(z), 0, np.clip((LOST - far) / (LOST - SPARSE), 0, 1))       # long triangles differ from tile to tile
        gap = trust < 1
        if gap.any():                                      # what the nearest points say, wherever they are
            d, i = self.tree.query(at[gap], k=min(16, len(self.points)))
            w = 1 / np.maximum(d.reshape(gap.sum(), -1), 0.1) ** 2
            guess = (w * self.points[i, 2].reshape(w.shape)).sum(1) / w.sum(1)
            z[gap] = guess + trust[gap] * (np.nan_to_num(z[gap]) - guess)
        if self.sea is not None:                           # the shoreline is known
            shapely.prepare(self.sea)
            wet = shapely.contains_xy(self.sea, *at.T)
            t = np.clip(shapely.distance(self.sea.boundary, shapely.points(at[wet])) / BANK, 0, 1)
            z[wet] = (1 - t) * z[wet] + t * SEABED
            return z
        far = self.tree.query(at)[0] - SHORE               # no points come back from water: the bottom goes below its surface
        sea = (far > 0) & (z < SEA)
        z[sea] -= np.minimum(far[sea] * 0.25, 2.0)
        return z

    def smooth(self, at):
        x, y = ((at - self.corner) / self.step).T
        return ndimage.map_coordinates(self.even, (y, x), order=1, mode="nearest")


def clip(g, place):
    return shapes.polygons(shapes.around(g, place).intersection(place))


def toward(at, edge_xy, edge_change):
    """How much ground near a road is raised or lowered to meet it: all of it at the edge, less with distance."""
    d, i = cKDTree(edge_xy).query(at, k=min(4, len(edge_xy)))
    d, i = d.reshape(len(at), -1), i.reshape(len(at), -1)
    w = 1 / (d + 0.05)**2
    change = (w * edge_change[i]).sum(1) / w.sum(1)
    reach = np.clip(1.6 * np.abs(change), 1.5, 14)
    t = np.clip(1 - d[:, 0] / reach, 0, 1)
    return change * t


def lines_distance(g, at):
    shapely.prepare(g)
    return shapely.distance(g, shapely.points(at))
