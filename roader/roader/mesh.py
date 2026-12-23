"""One surface out of many areas: neighbours share every point of their common edge, so nothing can overlap or poke through."""
import numpy as np
import shapely

from .shapes import polygons

GRID = 0.001            # metres; all points are rounded to this


class Mesh:
    """Triangles per material, as separate corners: position, normal, texture position in metres."""

    def __init__(self):
        self.parts = {}

    def add(self, material, xyz, normal, uv):
        self.parts.setdefault(material, []).append(tuple(np.asarray(a, float).reshape(-1, n) for a, n in ((xyz, 3), (normal, 3), (uv, 2))))

    def quad(self, material, a, b, c, d):
        """Flat quads, counterclockwise from outside; a, b, c, d are (n, 3)."""
        a, b, c, d = (np.atleast_2d(np.asarray(p, float)) for p in (a, b, c, d))
        n = np.cross(c - a, d - b)
        size = np.linalg.norm(n, axis=1, keepdims=True)
        ok = size[:, 0] > 1e-9
        a, b, c, d, n = a[ok], b[ok], c[ok], d[ok], (n / np.maximum(size, 1e-12))[ok]
        flat = np.abs(n[:, 2]) > 0.7
        run = np.column_stack((-n[:, 1], n[:, 0]))
        run /= np.maximum(np.linalg.norm(run, axis=1, keepdims=True), 1e-9)
        uv = lambda p: np.where(flat[:, None], p[:, :2], np.column_stack(((p[:, :2] * run).sum(1), p[:, 2])))
        self.add(material, np.stack((a, b, c, a, c, d), 1), np.repeat(n, 6, 0), np.stack([uv(p) for p in (a, b, c, a, c, d)], 1))

    def box(self, material, a, b, width, low, high):
        """Straight beams from a to b (n, 3), between `low` and `high` metres over the line."""
        a, b = np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float))
        d = b - a
        s = np.column_stack((-d[:, 1], d[:, 0], np.zeros(len(d))))
        s *= width / 2 / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-9)
        lo, hi = np.array((0, 0, low)), np.array((0, 0, high))
        c = {(e, k, h): p + k * s + (hi if h else lo) for e, p in ((0, a), (1, b)) for k in (-1, 1) for h in (0, 1)}
        for q in (((0, -1, 1), (1, -1, 1), (1, 1, 1), (0, 1, 1)), ((0, 1, 0), (1, 1, 0), (1, -1, 0), (0, -1, 0)),
                  ((0, -1, 0), (1, -1, 0), (1, -1, 1), (0, -1, 1)), ((1, 1, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)),
                  ((0, 1, 0), (0, -1, 0), (0, -1, 1), (0, 1, 1)), ((1, -1, 0), (1, 1, 0), (1, 1, 1), (1, -1, 1))):
            self.quad(material, *(c[k] for k in q))

    def cylinder(self, material, foot, top, radius, sides=12):
        """Round upright column at foot (x, y, z) up to height top."""
        t = np.linspace(0, 2 * np.pi, sides + 1)
        ring = np.column_stack((np.cos(t), np.sin(t)))
        p = np.asarray(foot[:2]) + radius * ring
        lo, hi = np.column_stack((p, np.full(len(p), foot[2]))), np.column_stack((p, np.full(len(p), top)))
        n = np.column_stack((ring, np.zeros(len(ring))))
        u = t * radius
        i, j = np.arange(sides), np.arange(1, sides + 1)
        uv = lambda k, v: np.column_stack((u[k], v[k][:, 2]))
        self.add(material, np.stack((lo[i], lo[j], hi[j], lo[i], hi[j], hi[i]), 1), np.stack((n[i], n[j], n[j], n[i], n[j], n[i]), 1),
                 np.stack((uv(i, lo), uv(j, lo), uv(j, hi), uv(i, lo), uv(j, hi), uv(i, hi)), 1))

    def triangles(self):
        return sum(len(p[0]) // 3 for v in self.parts.values() for p in v)


class Surface:
    """A plane divided into areas and cut into triangles.

    areas: list of (name, polygon) in order of priority; what they leave over in `box` gets the name `rest`
    (None: nothing). `step`: {name: grid size}, other areas use `usual`.
    """

    def __init__(self, areas, box, rest=None, step=None, usual=3.0, margin=15):
        wide = box.buffer(margin, join_style="mitre")
        taken, found = shapely.Polygon(), []
        for name, g in areas:
            g = polygons(g.intersection(wide))
            free = polygons(g.difference(taken))
            if not free.is_empty:
                found.append([name, free])
                taken = taken.union(free)
        if rest is not None:
            left = polygons(wide.difference(taken))
            whole = polygons(left.buffer(-0.2, join_style="mitre").buffer(0.21, join_style="mitre").intersection(left))
            for gap in shapely.get_parts(polygons(left.difference(whole))):       # slits go to a neighbour
                ring = gap.buffer(0.02)
                near = max(found, key=lambda f: f[1].intersection(ring).area if f[1].intersects(ring) else 0, default=None)
                if near is not None and near[1].intersects(ring):
                    near[1] = near[1].union(gap)
            found.append([rest, whole])
        self.areas = {}
        for name, g in found:
            g = polygons(g.intersection(box))
            if not g.is_empty:
                self.areas[name] = polygons(self.areas[name].union(g)) if name in self.areas else g
        self.names = list(self.areas)
        lines = [g.boundary for g in self.areas.values()]
        x0, y0, x1, y1 = box.bounds
        for name, g in self.areas.items():
            s = (step or {}).get(name, usual)
            grid = [shapely.linestrings([[(x, y0), (x, y1)] for x in np.arange(np.ceil(x0 / s) * s, x1, s)]),
                    shapely.linestrings([[(x0, y), (x1, y)] for y in np.arange(np.ceil(y0 / s) * s, y1, s)])]
            shapely.prepare(g)
            lines.append(shapely.intersection(shapely.multilinestrings(np.concatenate(grid)), g))
        flat = [p for g in lines for p in shapely.get_parts(g) if p.geom_type in ("LineString", "LinearRing", "MultiLineString")]
        net = shapely.union_all(np.array(flat), grid_size=GRID)
        faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(net)))
        inside = shapely.point_on_surface(faces)
        owner = np.full(len(faces), -1)
        for k, g in enumerate(self.areas.values()):
            shapely.prepare(g)
            owner[(owner < 0) & shapely.intersects(g, inside)] = k
        faces, owner = faces[owner >= 0], owner[owner >= 0]
        pieces = shapely.constrained_delaunay_triangles(faces)
        parts, index = shapely.get_parts(pieces, return_index=True)
        corners = shapely.get_coordinates(parts).reshape(-1, 4, 2)[:, :3]
        whole = np.round(corners / GRID).astype(np.int64)
        flatten = whole.reshape(-1, 2)
        nodes, tri = np.unique(flatten, axis=0, return_inverse=True)
        self.xy, self.tri, self.owner = nodes * GRID, tri.reshape(-1, 3), owner[index]
        p = self.xy[self.tri]
        turn = np.cross(np.pad(p[:, 1] - p[:, 0], ((0, 0), (0, 1))), np.pad(p[:, 2] - p[:, 0], ((0, 0), (0, 1))))[:, 2]
        self.tri[turn < 0] = self.tri[turn < 0][:, ::-1]
        self.tri, self.owner = self.tri[np.abs(turn) > 2e-6], self.owner[np.abs(turn) > 2e-6]

    def nodes_of(self, name):
        return np.unique(self.tri[self.owner == self.names.index(name)]) if name in self.names else np.empty(0, int)

    def shared(self):
        """Edges between two different areas: node a, node b, area on the left, area on the right."""
        e = np.concatenate([np.column_stack((self.tri[:, k], self.tri[:, (k + 1) % 3], self.owner)) for k in range(3)])
        n = len(self.xy)
        key = {int(v): i for i, v in enumerate(e[:, 0] * n + e[:, 1])}
        back = np.array([key.get(int(v), -1) for v in e[:, 1] * n + e[:, 0]])
        ok = (back >= 0) & (e[:, 0] < e[:, 1])
        a, b = e[ok], e[back[ok]]
        differ = a[:, 2] != b[:, 2]
        return np.column_stack((a[differ], b[differ, 2]))
