"""Triangles for the things that are modelled: flat surfaces laid on the ground, boxes, tubes and upright sheets.

Everything is in map coordinates (east, north, height) until `parts` turns it to a tile's own coordinates.
"""
import numpy as np
import shapely

from .gltf import Part


def triangles_of(areas):
    """Triangles (n x 3 x 2, counterclockwise) of polygons, and the number of the polygon each one comes from."""
    parts, owner = shapely.get_parts(areas, return_index=True)
    flat = (shapely.get_type_id(parts) == 3) & (shapely.area(parts) > 1e-6)
    parts, owner = parts[flat], owner[flat]
    if not len(parts):
        return np.empty((0, 3, 2)), owner
    simple = shapely.get_num_coordinates(parts) == 4
    out, who = [shapely.get_coordinates(parts[simple]).reshape(-1, 4, 2)[:, :3]], [owner[simple]]
    if (~simple).any():
        t, k = shapely.get_parts(shapely.constrained_delaunay_triangles(parts[~simple]), return_index=True)
        out.append(shapely.get_coordinates(t).reshape(-1, 4, 2)[:, :3])
        who.append(owner[~simple][k])
    t, who = np.concatenate(out), np.concatenate(who)
    a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    turn = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    t[turn < 0] = t[turn < 0][:, ::-1]
    keep = np.abs(turn) > 1e-7
    return t[keep], who[keep]


class Mesh:
    def __init__(self, library, origin):
        self.library, self.origin, self.rows = library, np.asarray(origin, float), {}

    def add(self, material, p, n, uv, index):
        """uv in metres."""
        look, width = self.library.material(material)
        rows = self.rows.setdefault(material, (look, [], [], [], []))
        start = sum(map(len, rows[1]))
        for goal, v in zip(rows[1:], (p, n, np.asarray(uv, float) / width, np.asarray(index, int) + start)):
            goal.append(np.asarray(v))

    # ---- shapes
    def drape(self, material, area, ground, lift=0.03, angle=0.0, level=None):
        """Lays an area on the ground triangles (n x 3 x 3), a little above them. `level` answers heights that it never goes below."""
        if not len(ground) or area.is_empty:
            return
        tree = shapely.STRtree(shapely.polygons(ground[..., :2]))
        hit = np.sort(tree.query(area, predicate="intersects"))
        if not len(hit):
            return
        shapely.prepare(area)
        cut = shapely.intersection(tree.geometries[hit], area)
        t, who = triangles_of(cut)
        if not len(t):
            return
        g = ground[hit[who]]
        a, b = g[:, 1] - g[:, 0], g[:, 2] - g[:, 0]
        n = np.cross(a, b)
        n /= np.linalg.norm(n, axis=1)[:, None]
        d = t - g[:, None, 0, :2]
        z = g[:, None, 0, 2] - (d[..., 0] * n[:, None, 0] + d[..., 1] * n[:, None, 1]) / n[:, None, 2]
        if level:
            high = level(t.reshape(-1, 2)).reshape(-1, 3)
            n = np.where((high > z).all(1)[:, None], (0.0, 0.0, 1.0), n)
            z = np.maximum(z, high)
        self.flat(material, t, z + lift, n, angle)

    def flat(self, material, t, z, n=None, angle=0.0):
        p = np.dstack((t, np.broadcast_to(z, t.shape[:2]))).reshape(-1, 3)
        q = p[:, :2] - self.origin
        c, s = np.cos(angle), np.sin(angle)
        uv = np.column_stack((q[:, 0] * c + q[:, 1] * s, q[:, 0] * s - q[:, 1] * c))
        self.add(material, p, np.repeat(n, 3, 0) if n is not None else np.tile((0.0, 0, 1), (len(p), 1)), uv, np.arange(len(p)))

    def quad(self, material, a, b, c, d, uv=None):
        """Counterclockwise corners as seen from the front."""
        p = np.array((a, b, c, d), float)
        n = np.cross(p[1] - p[0], p[3] - p[0])
        w, h = np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[3] - p[0])
        self.add(material, p, np.tile(n / max(np.linalg.norm(n), 1e-9), (4, 1)), uv if uv is not None else [(0, h), (w, h), (w, 0), (0, 0)], (0, 1, 2, 0, 2, 3))

    def box(self, material, middle, along, half, low, high):
        """An upright box: `along` is the direction of its length, `half` the half length and half width."""
        u = np.asarray(along, float) / np.linalg.norm(along)
        v = np.array((-u[1], u[0]))
        c = [np.asarray(middle[:2]) + u * a * half[0] + v * b * half[1] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for i in range(4):
            a, b = c[i], c[(i + 1) % 4]
            self.quad(material, (*a, low), (*b, low), (*b, high), (*a, high))
        self.quad(material, *((*p, high) for p in c))
        self.quad(material, *((*p, low) for p in c[::-1]))

    def tube(self, material, a, b, r, sides=6):
        a, b = np.asarray(a, float), np.asarray(b, float)
        w = b - a
        long = np.linalg.norm(w)
        w = w / long
        u = np.cross(w, (0, 0, 1) if abs(w[2]) < 0.9 else (1, 0, 0))
        u /= np.linalg.norm(u)
        v = np.cross(w, u)
        t = np.linspace(0, 2 * np.pi, sides + 1)
        n = np.cos(t)[:, None] * u + np.sin(t)[:, None] * v
        i = np.arange(sides)
        self.add(material, np.concatenate((a + n * r, b + n * r)), np.tile(n, (2, 1)), np.column_stack((np.tile(t * r, 2), np.repeat((0, long), sides + 1))),
                 np.column_stack((i, i + 1, i + sides + 1, i + 1, i + sides + 2, i + sides + 1)).ravel())

    # ---- out
    def parts(self, middle):
        turn = lambda v: np.column_stack((v[:, 0], v[:, 2], -v[:, 1]))
        out = []
        for look, p, n, uv, index in self.rows.values():
            out.append(Part(look, turn(np.concatenate(p) - (*middle, 0)), turn(np.concatenate(n)), np.concatenate(uv), np.concatenate(index)))
        return out
