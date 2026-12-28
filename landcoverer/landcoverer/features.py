"""Things that are drawn as map features and built as models: sports fields, courts, beds of flowers, hedges, piers.

They are read from a GeoJSON file that can be edited in QGIS. `kind` says what a feature is; wallroofer/docs/usage.md lists the kinds
and their settings. Nothing here comes from a photo at run time.
"""
import json
import logging
from pathlib import Path

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter1d
from shapely import affinity

from . import street

log = logging.getLogger("landcoverer")

KINDS = dict(track="lanes radius straight lane_width angle material", court="sport length width angle material margin goals net", surface="material radius lift angle",
             fence="height", terrace="steps depth rise", pier="width height", hedge="height width species", bed="plants height ground width", ground="ground",
             stones="density size", tree="species height", no_trees="", playground="angle", allotment="", pool="rim", cleared="ground",
             noise_barrier="height", path_barrier="width angle", power_line="high height stands")
LINE = 0.05             # metres, half the width of a painted line is half of this


def arc(x, y, r, a, b, n=24):
    t = np.radians(np.linspace(a, b, n))
    return shapely.LineString(np.column_stack((x + r * np.cos(t), y + r * np.sin(t))))


def markings(sport, long, wide):
    """Painted lines, with the length along x and the middle at 0, 0; and the width of a line."""
    a, b = long / 2, wide / 2
    out = [shapely.box(-a, -b, a, b).exterior]
    line = lambda *p: out.append(shapely.LineString(p))
    if sport == "tennis":
        for y in (-4.115, 4.115):
            line((-a, y), (a, y))
        for x in (-6.4, 6.4):
            line((x, -4.115), (x, 4.115))
        line((-6.4, 0), (6.4, 0))
        return out, 0.06
    line((0, -b), (0, b))
    if sport == "football":
        out.append(arc(0, 0, 9.15, 0, 360, 48))
        for s in (-1, 1):
            for depth, half in ((16.5, 20.16), (5.5, 9.16)):
                line((s * a, -half), (s * (a - depth), -half), (s * (a - depth), half), (s * a, half))
            t = np.degrees(np.arccos(5.5 / 9.15))
            out.append(arc(s * (a - 11), 0, 9.15, (180 if s > 0 else 0) - t, (180 if s > 0 else 0) + t))
        return out, 0.12
    if sport == "basketball":
        out.append(arc(0, 0, 1.8, 0, 360, 32))
        for s in (-1, 1):
            line((s * a, -1.8), (s * (a - 5.8), -1.8), (s * (a - 5.8), 1.8), (s * a, 1.8))
            out.append(arc(s * (a - 1.575), 0, 6.25, 90 if s > 0 else -90, 270 if s > 0 else 90))
    return out, 0.05


class Feature:
    def __init__(self, kind, shape, settings, name):
        if kind not in KINDS:
            raise SystemExit(f"landcoverer: features: there is no kind {kind}; use {', '.join(KINDS)}")
        extra = set(settings) - set(KINDS[kind].split()) - {"note"}
        if extra:
            raise SystemExit(f"landcoverer: features: {name} ({kind}) has no setting {', '.join(sorted(extra))}")
        need = dict(track=(0,), court=(0,), tree=(0,), surface=(0, 3), fence=(1,), terrace=(1,), pier=(1,), hedge=(1,), bed=(1, 3), noise_barrier=(1,), path_barrier=(0,), power_line=(1,)).get(kind, (3,))
        if shapely.get_type_id(shape) not in need:
            raise SystemExit(f"landcoverer: features: {name} ({kind}) must be a {' or a '.join({0: 'point', 1: 'line', 3: 'polygon'}[i] for i in need)}")
        self.kind, self.shape, self.set, self.name = kind, shape, settings, name

    def get(self, key, default):
        v = self.set.get(key)
        return default if v is None else v

    @property
    def turn(self):
        """The settings give the direction of the length as a compass bearing."""
        return np.radians(90 - float(self.get("angle", 0)))

    def place(self, shape):
        c, s = np.cos(self.turn), np.sin(self.turn)
        return affinity.affine_transform(shape, (c, -s, s, c, self.shape.x, self.shape.y))

    def ring(self, r):
        """The oval at a distance `r` from the line between the two bends."""
        h = self.get("straight", 84.39) / 2
        return self.place(shapely.LineString(((-h, 0), (h, 0))).buffer(r, quad_segs=24))

    @property
    def size(self):
        d = dict(tennis=(23.77, 10.97), basketball=(28, 15), football=(105, 68)).get(self.get("sport", ""), (40, 20))
        return self.get("length", d[0]), self.get("width", d[1])

    @property
    def area(self):
        """The ground it covers."""
        k = self.kind
        if k == "track":
            return self.ring(self.get("radius", 36.5) + self.get("lanes", 6) * self.get("lane_width", 1.22) + 0.3)
        if k == "court":
            m, (a, b) = self.get("margin", 1.0), self.size
            return self.place(shapely.box(-a / 2 - m, -b / 2 - m, a / 2 + m, b / 2 + m))
        if k == "surface" and self.shape.geom_type == "Point":
            return self.shape.buffer(self.get("radius", 1.0))
        if k == "pier":
            return self.shape.buffer(self.get("width", 2.0) / 2, cap_style="flat")
        if k in ("hedge", "bed") and self.shape.geom_type == "LineString":
            return self.shape.buffer(self.get("width", 1.0) / 2, cap_style="flat")
        if k == "pool":
            return self.shape.buffer(self.get("rim", 0.6), join_style="mitre")
        if k == "noise_barrier":
            return self.shape.buffer(0.6, cap_style="flat")
        if k == "terrace":
            return self.shape.buffer(self.get("steps", 5) * self.get("depth", 0.8), single_sided=True)
        return self.shape if self.shape.area else shapely.Polygon()


class Flat:
    """The even ground of a sports field: the point cloud's own bumps of 10 to 20 cm would show in the painted lines."""

    def __init__(self, area, base):
        self.area = area
        x0, y0, x1, y1 = area.bounds
        inner = area.buffer(-2) if area.buffer(-2).area > area.area / 3 else area
        xy = np.stack(np.meshgrid(np.arange(x0, x1, 1.0), np.arange(y0, y1, 1.0)), -1).reshape(-1, 2)
        xy = xy[shapely.contains_xy(inner, *xy.T)]
        z = base(xy)
        self.middle = xy.mean(0)
        self.plane = np.linalg.lstsq(self.row(xy), z, rcond=None)[0]
        self.plane[2] += np.percentile(z - self(xy), 99)

    def row(self, xy):
        return np.column_stack((xy - self.middle, np.ones(len(xy))))

    def __call__(self, xy):
        return self.row(xy) @ self.plane


class Level:
    """A pool: one height for all of it."""

    def __init__(self, area, height):
        self.area, self.height = area, height

    def __call__(self, xy):
        return np.full(len(xy), self.height)


class Features:
    def __init__(self, paths=None):
        self.all, self.flats = [], []
        self.ditches, self.cliffs, self.base = [], [], None                   # what roader has shaped the ground for
        for path in [paths] if isinstance(paths, (str, Path)) else paths or ():
            d = json.loads(Path(path).read_text(encoding="utf-8"))
            for i, f in enumerate(d["features"]):
                p = {k: json.loads(v) if isinstance(v, str) and v[:1] in "{[" else v for k, v in f["properties"].items() if v is not None}
                kind, name = p.pop("kind", None), p.pop("name", None) or f"feature {i + 1}"
                for g in shapely.get_parts(shapely.from_geojson(json.dumps(f["geometry"]))):
                    self.all.append(Feature(kind, shapely.force_2d(g), p, name))
        if self.all:
            log.info("%d features", len(self.all))

    def level(self, base):
        """Finds the even areas: tracks and courts together with the surfaces that touch them. `base` answers ground heights."""
        self.base = base
        parts = self.of("track", "court", "surface")
        for area in shapely.get_parts(shapely.union_all([f.area.buffer(0.5) for f in parts])) if parts else ():
            mine = [f for f in parts if area.contains(f.area.representative_point())]
            if any(f.kind != "surface" for f in mine):
                self.flats.append(Flat(shapely.union_all([f.area for f in mine]), base))
        for f in self.of("pool"):
            # as high as the lowest part of its edge, but never under the ground that the sparse cloud has there
            edge, inside = (base(shapely.get_coordinates(shapely.segmentize(g, 1.0))) for g in (f.area.exterior, f.shape.buffer(-1.5).union(f.shape.representative_point())))
            self.flats.append(Level(f.area, float(max(np.percentile(edge, 20), inside.max())) + 0.02))

    def of(self, *kinds):
        return [f for f in self.all if f.kind in kinds]

    @property
    def no_plants(self):
        return [f.area for f in self.of("track", "court", "surface", "terrace", "pier", "hedge", "bed", "playground", "allotment", "stones", "pool", "cleared", "noise_barrier")] + [d.bed for d in self.ditches] + [c.area for c in self.cliffs]

    @property
    def no_trees(self):
        return [f.shape for f in self.of("no_trees")] + [f.area for f in self.of("ground") if f.get("ground", "lawn") == "sand"]

    @staticmethod
    def paint(raster, areas):
        return raster.paint(areas) if areas else np.zeros(raster.shape, bool)

    def ground(self):
        """[(area, kind of ground)] that replaces what was read from the photos."""
        out = [(d.area, "meadow") for d in self.ditches] + [(d.bed, "marsh") for d in self.ditches] + [(c.area, "moss") for c in self.cliffs]
        out += [(f.shape, f.get("ground", "lawn")) for f in self.of("ground")]
        out += [(f.area, f.get("ground", "soil")) for f in self.of("bed")] + [(f.area, "soil") for f in self.of("allotment", "hedge")]
        out += [(f.shape, f.get("ground", "worn")) for f in self.of("cleared")]
        return out + [(f.area, "sand") for f in self.of("playground", "pool")]

    # ---- plants
    def plants(self, raster, spread):
        from .grid import Raster
        from .plants import Plants, seed_of
        out = []

        def fill(area, name, plants, tall):
            fine = Raster(area.bounds, 0.25)
            cells = np.argwhere(fine.paint([area]))
            for k, (species, density) in enumerate(plants.items()):
                rng = np.random.default_rng(seed_of(f"{name} {species} {area.bounds}"))
                xy = spread(cells, fine, float(density), rng, 0.62)
                lo, hi = tall.get(species, (0.5, 0.8)) if isinstance(tall, dict) else (tall * 0.8, tall * 1.1)
                out.append(Plants.make(xy, species, rng.uniform(lo, hi, len(xy)), "undergrowth", name, seed=k))
        usual = dict(shrub_red=(0.7, 1.0), shrub_brown=(0.6, 0.85), shrub_green=(0.9, 1.4), shrub_low=(0.45, 0.75), mountain_pine=(0.7, 1.2), boulder=(0.3, 0.7))
        for f in self.of("bed"):
            fill(f.area, f.name, f.get("plants", dict(flowers_mixed=4)), f.get("height", usual))
        for f in self.of("stones"):
            fill(f.shape, f.name, dict(boulder=f.get("density", 0.8)), f.get("size", 0.6))
        for f in self.of("allotment"):
            fill(f.shape, f.name, dict(shrub_low=0.25, flowers_mixed=0.25, tall_grass=0.2, shrub_green=0.03), usual)
        for f in self.of("tree"):
            out.append(Plants.make(shapely.get_coordinates(f.shape), f.get("species", "birch"), f.get("height", 10.0), "trees", f.name, seed=seed_of(f.name)))
        for f in self.of("hedge"):
            n = max(1, round(f.shape.length))
            at = (np.arange(n) + 0.5) / n
            a, b = (shapely.get_coordinates(shapely.line_interpolate_point(f.shape, np.clip(at + d, 0, 1), normalized=True)) for d in (-0.4 / n, 0.4 / n))
            turn = np.arctan2(*(b - a)[:, ::-1].T)
            out.append(Plants.make((a + b) / 2, f.get("species", "hedge"), f.get("height", 1.2), "undergrowth", f.name, radius=f.get("width", 1.0) / 2, turn=turn))
        return out

    # ---- models
    def build(self, mesh, box, ground, height, water_level):
        """Adds everything inside a tile. `ground` are the triangles to lay surfaces on, `height` answers heights at points."""
        near = box.buffer(5)
        bare = height

        def height(at):
            z = bare(at)
            for flat in self.flats:
                on = shapely.contains_xy(flat.area.buffer(0.3), *np.asarray(at, float).reshape(-1, 2).T)
                z = np.where(on, np.maximum(z, flat(np.asarray(at, float).reshape(-1, 2))), z)
            return z
        self.now = None
        inside = lambda p: box.contains(shapely.Point(p[:2]))
        for f in self.all:
            if f.kind in ("bed", "ground", "tree", "no_trees", "stones", "allotment", "hedge", "cleared") or not f.area.union(f.shape).intersects(near):
                continue
            self.now = next((v for v in self.flats if f.kind in ("track", "court", "surface", "pool") and v.area.buffer(0.1).contains(f.area.representative_point())), None)
            getattr(self, "_" + f.kind)(f, mesh, box, ground, height, inside, water_level)

        for flat in self.flats:
            if flat.area.intersects(box):
                self.edge(mesh, flat, box, bare)

    @staticmethod
    def edge(mesh, flat, box, height):
        """A low concrete edge where the even ground stands above the ground around it."""
        for area in shapely.get_parts(flat.area):
            line = shapely.get_coordinates(shapely.segmentize(shapely.simplify(area, 0.05).exterior.normalize(), 2.0))
            line = line if shapely.LinearRing(line).is_ccw else line[::-1]
            middle = (line[:-1] + line[1:]) / 2
            on = shapely.contains_xy(box, *middle.T)
            low, high = height(line), flat(line) + 0.045
            for i in np.flatnonzero(on):
                if max(high[i] - low[i], high[i + 1] - low[i + 1]) > 0.05:
                    a, b = line[i], line[i + 1]
                    mesh.quad("concrete", (*a, low[i] - 0.1), (*b, low[i + 1] - 0.1), (*b, max(high[i + 1], low[i + 1])), (*a, max(high[i], low[i])))

    def _surface(self, f, mesh, box, ground, *_):
        mesh.drape(f.get("material", "concrete"), f.area.intersection(box), ground, f.get("lift", 0.03), f.turn, self.now)

    def _pool(self, f, mesh, box, ground, *_):
        mesh.drape("water", f.shape.intersection(box), ground, 0.0, f.turn, self.now)
        mesh.drape("concrete", f.area.difference(f.shape).intersection(box), ground, 0.045, f.turn, self.now)

    def _track(self, f, mesh, box, ground, *_):
        r, n, w = f.get("radius", 36.5), f.get("lanes", 6), f.get("lane_width", 1.22)
        mesh.drape("pitch_grass", f.ring(r - 0.2).intersection(box), ground, 0.01, f.turn, self.now)
        mesh.drape(f.get("material", "tartan"), f.area.difference(f.ring(r - 0.3)).intersection(box), ground, 0.035, 0.0, self.now)
        lines = [f.ring(r + i * w).exterior.buffer(LINE / 2) for i in range(n + 1)]
        h = f.get("straight", 84.39) / 2
        lines += [f.place(shapely.LineString(((x, -r - n * w), (x, -r)))).buffer(LINE / 2, cap_style="flat") for x in (-h, h)]
        for line in lines:
            mesh.drape("white", line.intersection(box), ground, 0.05, 0.0, self.now)

    def _court(self, f, mesh, box, ground, height, inside, _):
        sport, (a, b) = f.get("sport", ""), f.size
        mesh.drape(f.get("material", "court_grey"), f.area.intersection(box), ground, 0.045, f.turn, self.now)
        lines, w = markings(sport, a, b)
        for line in lines:
            mesh.drape("white", f.place(line.buffer(w / 2, cap_style="flat")).intersection(box), ground, 0.06, 0.0, self.now)
        to = lambda x, y: np.array(f.place(shapely.Point(x, y)).coords[0])
        way = np.array((np.cos(f.turn), np.sin(f.turn)))
        if sport == "tennis" and f.get("net", True) and inside(to(0, 0)):
            p, q = to(0, -b / 2 - 0.9), to(0, b / 2 + 0.9)
            zp, zq = height(np.array((p, q)))
            for e, z in ((p, zp), (q, zq)):
                mesh.tube("metal", (*e, z - 0.1), (*e, z + 1.07), 0.04)
            mesh.quad("net", (*p, zp + 0.05), (*q, zq + 0.05), (*q, zq + 0.98), (*p, zp + 0.98))
            m = (p + q) / 2
            mesh.box("white", m, q - p, (np.linalg.norm(q - p) / 2, 0.02), (zp + zq) / 2 + 0.96, (zp + zq) / 2 + 1.02)
        if sport == "football" and f.get("goals", True):
            for s in (-1, 1):
                if inside(to(s * a / 2, 0)):
                    self.goal(mesh, [to(s * a / 2, y) for y in (-3.66, 3.66)], way * s, height)
        if sport == "basketball" and f.get("goals", True):
            for s in (-1, 1):
                p = to(s * (a / 2 + 0.8), 0)
                if inside(p):
                    z, out = height(p[None])[0], way * s
                    mesh.tube("metal", (*p, z - 0.1), (*p, z + 3.2), 0.07)
                    e = p - out * 1.9
                    mesh.tube("metal", (*p, z + 3.1), (*e, z + 3.3), 0.05)
                    mesh.box("white", e, (-out[1], out[0]), (0.9, 0.02), z + 2.9, z + 3.95)
                    t = np.linspace(0, 2 * np.pi, 9)
                    hoop = e - out * 0.38
                    for i in range(8):
                        c = [(*(hoop + 0.23 * np.array((np.cos(v), np.sin(v)))), z + 3.05) for v in t[i:i + 2]]
                        mesh.tube("painted_red", *c, 0.015, 4)

    @staticmethod
    def goal(mesh, posts, back, height):
        p, q = posts
        zp, zq = height(np.array(posts))
        for e, z in ((p, zp), (q, zq)):
            mesh.tube("white", (*e, z - 0.1), (*e, z + 2.44), 0.06, 8)
            mesh.tube("metal", (*e, z + 2.44), (*(e + back * 0.9), z + 2.44), 0.03)
            mesh.tube("metal", (*(e + back * 0.9), z + 2.44), (*(e + back * 2.0), z), 0.03)
        mesh.tube("white", (*p, zp + 2.44), (*q, zq + 2.44), 0.06, 8)
        a, b, c, d = p + back * 2, q + back * 2, q + back * 0.9, p + back * 0.9
        mesh.quad("net", (*a, zp), (*b, zq), (*c, zq + 2.44), (*d, zp + 2.44))
        mesh.quad("net", (*d, zp + 2.44), (*c, zq + 2.44), (*q, zq + 2.44), (*p, zp + 2.44))
        for e, z in ((p, zp), (q, zq)):
            mesh.quad("net", (*e, z), (*(e + back * 2), z), (*(e + back * 0.9), z + 2.44), (*e, z + 2.44), [(0, 2.44), (2, 2.44), (0.9, 0), (0, 0)])

    def _fence(self, f, mesh, box, ground, height, inside, _):
        tall = f.get("height", 3.0)
        for a, b in zip(*(lambda c: (c[:-1], c[1:]))(shapely.get_coordinates(f.shape))):
            n = max(1, round(np.linalg.norm(b - a) / 2.5))
            p = a + (b - a) * np.linspace(0, 1, n + 1)[:, None]
            z = height(p)
            for i in range(n):
                if inside((p[i] + p[i + 1]) / 2):
                    mesh.tube("metal", (*p[i], z[i] - 0.1), (*p[i], z[i] + tall), 0.03)
                    mesh.tube("metal", (*p[i], z[i] + tall), (*p[i + 1], z[i + 1] + tall), 0.02, 4)
                    mesh.quad("wire", (*p[i], z[i]), (*p[i + 1], z[i + 1]), (*p[i + 1], z[i + 1] + tall), (*p[i], z[i] + tall))
                    if i == n - 1:
                        mesh.tube("metal", (*p[n], z[n] - 0.1), (*p[n], z[n] + tall), 0.03)

    def _noise_barrier(self, f, mesh, box, ground, height, inside, _):
        """Panels between posts. On a slope it goes down in steps, one at each post."""
        tall = float(f.get("height", 2.5))
        p = street.posts(f.shape)
        z = height(p)
        level = (z[:-1] + z[1:]) / 2 + 0.05
        level += np.clip(gaussian_filter1d(np.pad(level, 6, "reflect", reflect_type="odd"), 1.5)[6:-6] - level, -0.3, 0.3)          # not every small bump shows in the top
        for i in range(len(p)):
            sides = level[max(i - 1, 0):i + 1]
            if inside(p[i]):
                way = p[min(i + 1, len(p) - 1)] - p[max(i - 1, 0)]
                street.post(mesh, p[i], way, z[i] - street.FOOT, sides.max() + tall + street.OVER, i)
            if i < len(p) - 1 and inside((p[i] + p[i + 1]) / 2):
                street.put(mesh, street.bay(tall, i % 4), p[i], p[i + 1] - p[i], level[i], np.linalg.norm(p[i + 1] - p[i]) / street.BAY)

    def _path_barrier(self, f, mesh, box, ground, height, inside, _):
        at = np.array(f.shape.coords[0])
        if inside(at):
            street.put(mesh, street.path_barrier(float(f.get("width", 3.6))), at, (np.cos(f.turn), np.sin(f.turn)), float(height(at[None])[0]))

    def _power_line(self, f, mesh, box, ground, height, inside, _):
        """Poles or pylons at the corners of the line and wires between them. The heights come from the point cloud's ground
        everywhere, so that a wire meets itself at the border of two tiles."""
        p = shapely.get_coordinates(f.shape)
        high = bool(f.get("high", False))
        tall = np.broadcast_to(np.asarray(f.get("height", 25.0 if high else 9.0), float), len(p))
        stands = np.broadcast_to(f.get("stands", True), len(p))
        z = (self.base or height)(p)
        ways = np.gradient(p, axis=0)
        ways /= np.maximum(np.linalg.norm(ways, axis=1, keepdims=True), 1e-9)
        left = np.column_stack((-ways[:, 1], ways[:, 0]))
        make, ends = (street.pylon, street.pylon_wires) if high else (street.pole, street.pole_wires)
        hang = np.array([[(*(p[i] + left[i] * side), z[i] + up) for side, up in ends(float(tall[i]))] for i in range(len(p))])
        for i in range(len(p)):
            if stands[i] and inside(p[i]):
                street.put(mesh, make(float(tall[i])), p[i], ways[i], z[i])
            for a, b in zip(hang[i], hang[i + 1]) if i < len(p) - 1 else ():
                street.wire(mesh, a, b, inside)

    def _terrace(self, f, mesh, box, ground, height, inside, _):
        """Concrete steps to sit on. They rise to the left of the line, which is the front edge of the lowest step."""
        c = shapely.get_coordinates(f.shape)
        steps, deep, rise = f.get("steps", 5), f.get("depth", 0.8), f.get("rise", 0.4)
        for a, b in zip(c[:-1], c[1:]):
            if not inside((a + b) / 2):
                continue
            way = (b - a) / np.linalg.norm(b - a)
            left = np.array((-way[1], way[0]))
            z = height(np.array((a, b, (a + b) / 2)))
            for i in range(steps):
                m = (a + b) / 2 + left * (i + 0.5) * deep
                mesh.box("concrete", m, way, (np.linalg.norm(b - a) / 2, deep / 2), z.min() - 1.0, z.max() + rise * (i + 1))

    def _pier(self, f, mesh, box, ground, height, inside, water_level):
        half, top = f.get("width", 2.0) / 2, water_level + f.get("height", 0.8)
        for a, b in zip(*(lambda c: (c[:-1], c[1:]))(shapely.get_coordinates(f.shape))):
            way, long = b - a, np.linalg.norm(b - a)
            n = max(1, round(long / 3))
            u = way / long
            v = np.array((-u[1], u[0]))
            for i in range(n):
                p, q = a + way * i / n, a + way * (i + 1) / n
                if not inside((p + q) / 2):
                    continue
                c = np.array([p - v * half, q - v * half, q + v * half, p + v * half])
                s = np.array((0, long / n)) + i * long / n
                mesh.quad("planks", *((*e, top) for e in c), uv=[(0, s[0]), (0, s[1]), (2 * half, s[1]), (2 * half, s[0])])
                for w in (-1, 1):
                    m = (p + q) / 2 + v * w * (half - 0.08)
                    mesh.box("timber", m, u, (long / n / 2, 0.06), top - 0.25, top - 0.01)
                    mesh.tube("timber", (*(q + v * w * (half - 0.15)), top - 3.0), (*(q + v * w * (half - 0.15)), top + 0.12), 0.09)

    def _playground(self, f, mesh, box, ground, height, inside, _):
        """A swing, a slide and a sandbox, as far as they fit; which ones were there is not known. `angle` turns them."""
        m = np.array(f.shape.representative_point().coords[0])
        if not inside(m):
            return
        u = np.array((np.cos(f.turn), np.sin(f.turn)))
        v = np.array((-u[1], u[0]))
        at = lambda x, y: m + u * x + v * y

        def fits(x0, y0, x1, y1):
            return f.shape.contains(shapely.Polygon([at(x0, y0), at(x1, y0), at(x1, y1), at(x0, y1)]))

        def base(x, y):
            return float(height(at(x, y)[None])[0])
        if fits(-5.0, -1.2, -1.0, 1.2):
            z, x0 = base(-3, 0), -3.0
            for x in (x0 - 1.6, x0 + 1.6):
                for y in (-0.8, 0.8):
                    mesh.tube("painted_red", (*at(x, y), z - 0.2), (*at(x, 0), z + 2.2), 0.04)
            mesh.tube("painted_red", (*at(x0 - 1.6, 0), z + 2.2), (*at(x0 + 1.6, 0), z + 2.2), 0.04)
            for x in (x0 - 0.7, x0 + 0.7):
                for d in (-0.22, 0.22):
                    mesh.tube("metal", (*at(x + d, 0), z + 2.2), (*at(x + d, 0), z + 0.5), 0.01, 4)
                mesh.box("timber", at(x, 0), u, (0.24, 0.1), z + 0.46, z + 0.5)
        if fits(2.0, -3.4, 3.0, 0.5):
            z = base(2.5, 0)
            mesh.box("timber", at(2.5, 0), u, (0.45, 0.45), z + 1.45, z + 1.5)
            for x in (2.1, 2.9):
                for y in (-0.4, 0.4):
                    mesh.tube("timber", (*at(x, y), z - 0.2), (*at(x, y), z + 2.2), 0.05)
            mesh.quad("metal", (*at(2.2, -3.2), z + 0.25), (*at(2.8, -3.2), z + 0.25), (*at(2.8, -0.45), z + 1.5), (*at(2.2, -0.45), z + 1.5))
        for x, y in ((0, 3.2), (0, -3.2), (5.5, 0), (0, 0)):
            if fits(x - 1.6, y - 1.6, x + 1.6, y + 1.6):
                z = base(x, y)
                for d in (-1.4, 1.4):
                    mesh.box("timber", at(x, y + d), u, (1.45, 0.07), z - 0.2, z + 0.25)
                    mesh.box("timber", at(x + d, y), v, (1.45, 0.07), z - 0.2, z + 0.25)
                break
