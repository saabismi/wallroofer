"""Things that Maastotietokanta knows, turned into the same features that can be drawn by hand: fences, noise barriers, pools,
barriers on paths and power lines. The map is up to 15 m off, so the point cloud and roader's roads say where exactly they are.
What is drawn by hand always wins.
"""
import json
import logging
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree

from .features import Feature

log = logging.getLogger("landcoverer")

THINGS = ("fences", "pools", "path-barriers", "power-lines")
BESIDE = 40.0           # metres from a main road; a fence there is a noise barrier
SOLID = 3.0             # so many times more points stand on a solid barrier than beside it
STEP = 2.0
SPAN = 45.0             # metres between wooden poles


def split(line, step=STEP):
    n = max(2, int(round(line.length / step)) + 1)
    xy = shapely.get_coordinates(shapely.line_interpolate_point(line, np.linspace(0, 1, n), normalized=True))
    d = np.gradient(xy, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    return xy, np.column_stack((-d[:, 1], d[:, 0]))


def runs(keep):
    """Slices of the places that follow each other."""
    edge = np.flatnonzero(np.diff(np.r_[False, keep, False].astype(int)))
    return [slice(a, b) for a, b in zip(edge[::2], edge[1::2])]


class Finder:
    """`maps`: what sources.map_things read, `hand`: the features that are drawn by hand."""

    def __init__(self, maps, survey, hand):
        self.map, self.s, self.hand = maps, survey, hand
        self.free = ndimage.distance_transform_edt(~(survey.hard | survey.built)) * survey.raster.cell          # metres to a road or a building
        p = survey.standing
        self.low, self.high = p[(p[:, 2] < 4.5)], p[p[:, 2] > 6]
        self.low_tree, self.high_tree = (cKDTree(v[:, :2]) if len(v) else None for v in (self.low, self.high))

    def near(self, kind, shape, reach):
        return bool(self.map[kind]) and bool(shapely.dwithin(self.map[kind], shape, reach).any())

    def all(self, leave_out=()):
        out = []
        for name, make in zip(THINGS, (self.fences, self.pools, self.path_barriers, self.power)):
            found = [] if name in leave_out else list(make())
            out += found
            log.info("map: %s", ", ".join(f"{sum(f.kind == k for f in found)} {k.replace('_', ' ')}" for k in dict.fromkeys(f.kind for f in found)) or f"no {name}")
        return out

    # ---- fences
    def solid(self, xy, left):
        """Metres to the left where most points stand up in the cloud, and whether they form a solid barrier."""
        if self.low_tree is None:
            return 0.0, False
        near = np.unique(np.concatenate(self.low_tree.query_ball_point(xy, 8)).astype(int))
        if len(near) < 8:
            return 0.0, False
        q = self.low[near, :2]
        d = q[:, None] - xy[None]
        k = np.argmin((d**2).sum(2), 1)
        off = np.einsum("ij,ij->i", q - xy[k], left[k])
        ahead = np.abs(np.einsum("ij,ij->i", q - xy[k], np.column_stack((left[k][:, 1], -left[k][:, 0]))))
        count = np.histogram(off[ahead < STEP], np.arange(-7.75, 8, 0.5))[0].astype(float)
        wide = np.convolve(count, np.ones(3), "same")
        at = np.arange(-7.5, 7.6, 0.5)
        k = np.argmax(np.where(np.abs(at) <= 4, wide, -1))
        around = np.median(wide[np.abs(at - at[k]) > 1.6])
        peak = np.abs(at - at[k]) <= 1
        middle = float((at * count)[peak].sum() / max(count[peak].sum(), 1))
        return middle, bool(wide[k] > SOLID * max(around, 1) and wide[k] > 0.1 * len(xy) * STEP)

    def fences(self):
        known = shapely.union_all([f.shape.buffer(8) for f in self.hand if f.kind in ("fence", "noise_barrier")] or [shapely.Polygon()])
        sports = shapely.union_all(self.s.maps["sports"]) if self.s.maps["sports"] else shapely.Polygon()
        for line in self.map["fence"]:
            line = line.difference(known)
            for part in shapely.get_parts(line):
                if part.geom_type != "LineString" or part.length < 4:
                    continue
                xy, left = split(part)
                beside_main, beside_other = (self.near(k, part.centroid, BESIDE) for k in ("main_road", "regional_road"))
                pieces = [slice(a, min(a + 13, len(xy))) for a in range(0, len(xy), 12)]
                shift, sure = zip(*(self.solid(xy[p], left[p]) for p in pieces))
                kind = "noise_barrier" if beside_main or (beside_other and np.mean(sure) > 0.5) else "fence"
                off = np.zeros(len(xy))
                if any(sure):                                              # the parts that are seen carry the others along
                    mid = [(p.start + p.stop) / 2 for p in pieces]
                    off = np.interp(np.arange(len(xy)), [m for m, s in zip(mid, sure) if s], [o for o, s in zip(shift, sure) if s])
                xy, keep = self.along_roads(xy, left, ndimage.gaussian_filter1d(off, 3, mode="nearest"))
                for run in runs(keep):
                    if run.stop - run.start < 3:
                        continue
                    shape = shapely.LineString(xy[run]).simplify(0.1)
                    yield Feature(kind, shape, dict(height=2.5 if kind == "noise_barrier" else 3.0 if sports.distance(shape) < 5 else 2.0), "map fence")

    def along_roads(self, xy, left, off):
        """Moves a fence sideways off the roads, as one smooth line: `off` is how far to the left each place should be. Also says
        which places are free: a fence has an opening where a road or a path goes through it, but none in a narrow strip between them."""
        side = np.arange(-7, 7.1, 0.25)
        at = xy[:, None] + left[:, None] * side[None, :, None]
        free = self.s.raster.at(self.free, at.reshape(-1, 2), 99.0).reshape(len(xy), -1) > 0.4
        open_at = np.zeros(len(xy), bool)
        want = off.copy()
        for _ in range(12):
            for i, row in enumerate(free):
                strips = [(side[q.start], side[q.stop - 1]) for q in runs(row)]
                # 0.5 m from the edges of a strip, or in the middle of a narrow one
                spots = [np.clip(want[i], a + 0.5, b - 0.5) if b - a > 1 else (a + b) / 2 for a, b in strips]
                best = min(spots, key=lambda v: abs(v - want[i]), default=np.inf)
                open_at[i] = abs(best - off[i]) <= 3
                want[i] = best if open_at[i] else np.nan
            if not open_at.any():
                break
            want = np.interp(np.arange(len(xy)), np.flatnonzero(open_at), want[open_at])
            want = ndimage.gaussian_filter1d(want, 4, mode="nearest")
        return xy + left * want[:, None], open_at

    def beside_roads(self, xy):
        """Moves places on the edge of a road off it, in any direction."""
        r = self.s.raster
        for _ in range(6):
            low = r.at(self.free, xy, 99.0) < 1.0
            if not low.any():
                break
            g = np.column_stack([(r.at(self.free, xy + step, 99.0) - r.at(self.free, xy - step, 99.0)) for step in ((1.5, 0), (0, 1.5))])
            size = np.linalg.norm(g, axis=1, keepdims=True)
            xy = xy + np.where(low[:, None] & (size > 0.1), g / np.maximum(size, 1e-6) * 0.5, 0)
        return xy

    # ---- pools
    def pools(self):
        hand = [f.shape for f in self.hand if f.kind == "pool"]
        for p in self.map["pool"]:
            built = self.s.raster.paint([p]) & self.s.built
            if not any(h.dwithin(p, 5) for h in hand) and built.sum() * self.s.raster.cell**2 < 0.3 * p.area:
                yield Feature("pool", p.simplify(0.1), {}, "map pool")

    # ---- barriers
    def path_barriers(self):
        ways = self.map["path"]
        if not ways:
            return
        tree = shapely.STRtree(ways)
        hand = [f.shape for f in self.hand if f.kind == "path_barrier"]
        for p in self.map["path_barrier"]:
            k = tree.nearest(p)
            way = ways[k]
            if way.distance(p) > 20 or any(h.dwithin(p, 8) for h in hand):
                continue
            at = way.project(p)
            a, b = (np.array(way.interpolate(np.clip(at + d, 0, way.length)).coords[0]) for d in (-1.5, 1.5))
            along = (b - a) / max(np.linalg.norm(b - a), 1e-9)
            across = np.array((-along[1], along[0]))
            middle, width, off = np.array(way.interpolate(at).coords[0]), 2.6, np.arange(-6, 6.1, 0.25)
            found = []
            for step in (0, 2, -2, 4, -4, 6, -6, 8, -8):                     # beside a junction the path is wide; the barrier stands where it is narrow
                here = middle + along * step
                on = self.s.raster.at(self.s.hard, here + off[:, None] * across, False)         # the path as roader has drawn it
                for q in runs(on):
                    if np.abs(off[q]).min() <= 2.5:
                        found.append((max(off[q.stop - 1] - off[q.start] + 0.25, 2.5) + 0.12 * abs(step), step, off[q].mean(), off[q.stop - 1] - off[q.start] + 0.25))
            if found:
                _, step, side, width = min(found)
                middle = middle + along * step + across * (side if width < 9 else 0)
            yield Feature("path_barrier", shapely.Point(middle), dict(width=float(np.clip(round(width * 2) / 2 + 0.6, 2.6, 5.6)), angle=float(np.degrees(np.arctan2(across[0], across[1])) % 360)), "map barrier")

    # ---- power
    def power(self):
        pylons = [(p, self.height(p, 5.0, 15, 45, 25.0)) for p in self.map["pylon"]]
        for line in shapely.get_parts(shapely.line_merge(shapely.union_all(self.map["high_voltage"]))) if self.map["high_voltage"] else ():
            mine = sorted((line.project(p), h) for p, h in pylons if line.distance(p) < 8)
            spots = [s for s, _ in mine]
            ends = ([] if spots and spots[0] < 10 else [0.0]) + ([] if spots and spots[-1] > line.length - 10 else [line.length])
            height = float(np.median([h for _, h in mine])) if mine else 25.0
            both = sorted([(s, h, True) for s, h in mine] + [(s, height, False) for s in ends])
            if len(both) > 1:
                at = shapely.LineString([line.interpolate(s) for s, *_ in both])
                yield Feature("power_line", at, dict(high=True, height=[round(h, 1) for _, h, _ in both], stands=[t for *_, t in both]), "map power line")
        for line in shapely.get_parts(shapely.line_merge(shapely.union_all(self.map["power_line"]))) if self.map["power_line"] else ():
            if line.length < 10:
                continue
            line = line.simplify(1.0)
            spots = []
            for a, b in zip(*(lambda c: (c[:-1], c[1:]))(shapely.get_coordinates(line))):
                n = max(1, round(np.linalg.norm(b - a) / SPAN))
                spots += [a + (b - a) * i / n for i in range(n)]
            spots = np.array([*spots, shapely.get_coordinates(line)[-1]])
            far = np.r_[True, np.linalg.norm(np.diff(spots, axis=0), axis=1) > 8]
            spots = self.beside_roads(spots[far])
            if len(spots) > 1:
                height = float(np.median([self.height(shapely.Point(p), 1.5, 7, 12, 9.0) for p in spots]))
                yield Feature("power_line", shapely.LineString(spots), dict(high=False, height=[round(height, 1)] * len(spots), stands=[True] * len(spots)), "map power line")

    def height(self, p, reach, low, high, usual):
        """Metres from the ground to the highest point near a pole."""
        near = self.high_tree.query_ball_point(p.coords[0], reach) if self.high_tree is not None else []
        top = self.high[near, 2].max() if len(near) else 0
        return float(round(np.clip(top, low, high), 1)) if low <= top <= high + 2 else usual


def read_land(folder):
    """The ditches and cliffs that roader has shaped the ground for, from its tiles folder."""
    f = Path(folder) / "land.json"
    d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    return [Ditch(v) for v in d.get("ditches", ())], [Cliff(v) for v in d.get("cliffs", ())]


class Ditch:
    def __init__(self, v):
        line = np.array(v["line"], float)
        self.xy, self.z, self.half, self.bank, self.stream = line[:, :2], line[:, 2], v["bottom"], v["bank"], v["stream"]
        self.deep = np.array(v["deep"], float)
        self.line = shapely.LineString(self.xy)
        self.bed, self.area = self.line.buffer(self.half + 0.1, cap_style="flat"), self.line.buffer(self.half + self.bank)

    def water(self, mesh, inside, sea_level, height):
        """A strip of water along the bottom, as wide as the ground lets it be. At the shore it is as high as the sea."""
        deep = np.minimum(0.3 if self.stream else 0.1, 0.5 * self.deep)
        d = np.gradient(self.xy, axis=0)
        left = np.column_stack((-d[:, 1], d[:, 0])) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        z = np.maximum(self.z + deep, np.where(self.z < sea_level, sea_level, -1e9))
        out = np.arange(self.half, self.half + self.bank + 0.35, 0.1)

        def shore(side):
            at = self.xy[:, None] + side * left[:, None] * out[None, :, None]
            dry = height(at.reshape(-1, 2)).reshape(len(z), -1) >= z[:, None]
            return at[np.arange(len(z)), np.where(dry.any(1), np.minimum(dry.argmax(1) + 1, len(out) - 1), len(out) - 1)]
        a, b = shore(-1), shore(1)
        for i in range(len(z) - 1):
            if inside((self.xy[i] + self.xy[i + 1]) / 2):
                p = [(*a[i], z[i]), (*a[i + 1], z[i + 1]), (*b[i + 1], z[i + 1]), (*b[i], z[i])]
                mesh.quad("water", *p, uv=[q[:2] - np.floor(self.xy[0]) for q in p])


class Cliff:
    """A rough rock face in front of the steep ground, because a texture laid on it from above would be stretched."""

    def __init__(self, v):
        self.foot, self.edge = np.array(v["foot"], float), np.array(v["edge"], float)
        self.area = shapely.make_valid(shapely.Polygon(np.vstack((self.foot[:, :2], self.edge[::-1, :2])))).buffer(1.0)

    def build(self, mesh, inside):
        rows = 6
        seed = int(abs(self.foot[0, 0] * 7 + self.foot[0, 1] * 13)) % 2**31
        rng = np.random.default_rng(seed)
        n = 2 * len(self.foot) - 1
        t = np.linspace(0, len(self.foot) - 1, n)
        fine = lambda v: np.column_stack([np.interp(t, np.arange(len(v)), v[:, k]) for k in range(3)])
        foot, edge = fine(self.foot), fine(self.edge)
        out = foot[:, :2] - edge[:, :2]
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)
        up = np.linspace(0, 1, rows)[None, :, None]
        p = foot[:, None] * (1 - up) + edge[:, None] * up
        p[:, 0, 2] -= 0.4
        rough = ndimage.gaussian_filter(rng.normal(size=(n, rows)), (0.8, 0.7), mode="nearest")        # ledges, and a little of everything else
        push = np.clip(0.55 + 0.7 * rough + rng.uniform(-0.15, 0.15, (n, rows)), 0.08, 1.1)
        push[:, 0], push[:, -1] = push[:, 0] + 0.15, 0.02
        p[..., :2] += out[:, None] * push[..., None]
        p[:, 1:-1, 2] += rng.uniform(-0.18, 0.18, (n, rows - 2))
        p[:, -1, 2] += 0.03
        along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(foot[:, :2], axis=0), axis=1))]
        for i in range(n - 1):
            m = p[i:i + 2, :, :2].mean((0, 1))
            if not inside(m):
                continue
            for k in range(rows - 1):
                q = [p[i, k], p[i + 1, k], p[i + 1, k + 1], p[i, k + 1]]
                uv = [(along[i], -q[0][2]), (along[i + 1], -q[1][2]), (along[i + 1], -q[2][2]), (along[i], -q[3][2])]
                q, uv = (q, uv) if np.cross(q[1] - q[0], q[2] - q[0])[:2] @ out[i] > 0 else (q[::-1], uv[::-1])
                for tri in ((0, 1, 2), (0, 2, 3)):
                    c = np.array([q[j] for j in tri])
                    nrm = np.cross(c[1] - c[0], c[2] - c[0])
                    size = np.linalg.norm(nrm)
                    if size > 1e-6:
                        mesh.add("rock", c, np.tile(nrm / size, (3, 1)), [uv[j] for j in tri], (0, 1, 2))
