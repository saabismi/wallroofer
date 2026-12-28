"""Ground that the map knows better than a sparse point cloud: ditches and streams, embankments and cliffs.

The lines come from Maastotietokanta (any edition from 2005 on). The point cloud says how high things are and where
exactly the line runs. A ditch goes into a pipe wherever a road, a yard or a building is on top of it.
"""
import logging

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from scipy import ndimage

from . import shapes

log = logging.getLogger("roader")

LAYERS = {"virtavesikapea": "water", "luiska": "bank", "jyrkanne": "cliff"}
CLASSES = {36311: "water", 36312: "water", 34800: "bank", 34400: "cliff"}
# bottom: half the width of the flat bottom, bank: width of each side, deep: metres below the ground beside it, pipe: radius
DITCH = dict(bottom=0.25, bank=1.1, deep=0.6, pipe=0.3)            # up to 2 m wide
STREAM = dict(bottom=0.9, bank=1.6, deep=0.9, pipe=0.55)           # 2 to 5 m wide
DEEPEST = 2.0           # metres below the ground beside it
STEP = 2.0              # metres between the places where a line is measured
SEARCH = 3.0            # metres to each side where the lowest ground is looked for
SHORT = 5.0             # metres of the shortest open piece between two pipes
FAR = 9.0               # metres to each side of an embankment's line where its foot and its edge are looked for
RISE = 0.8              # metres of the lowest embankment that is shaped
APRON = 2.0             # metres of ground before a cliff that are fitted to its foot
FACE = 0.5              # metres; half the width of a cliff's face


class Track:
    """A line with a point every STEP metres."""

    def __init__(self, line):
        n = max(2, int(round(line.length / STEP)) + 1)
        self.xy = shapely.get_coordinates(shapely.line_interpolate_point(line, np.linspace(0, 1, n), normalized=True))
        self.turn()

    def turn(self):
        d = np.gradient(self.xy, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        self.left = np.column_stack((-d[:, 1], d[:, 0]))
        self.line = shapely.LineString(self.xy)
        self.along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.xy, axis=0), axis=1))]

    def across(self, height, offsets):
        """Ground heights beside every point, (points, offsets)."""
        at = self.xy[:, None] + self.left[:, None] * np.asarray(offsets)[None, :, None]
        return height(at.reshape(-1, 2)).reshape(len(self.xy), -1)

    def where(self, at):
        """How far along the line the points are, and how far to its left."""
        p = shapely.points(at)
        s = shapely.line_locate_point(self.line, p)
        i = np.clip(np.searchsorted(self.along, s, side="right") - 1, 0, len(self.xy) - 2)
        d = self.xy[i + 1] - self.xy[i]
        q = at - self.xy[i]
        side = np.where(d[:, 0] * q[:, 1] - d[:, 1] * q[:, 0] < 0, -1.0, 1.0)
        return s, side * shapely.distance(self.line, p)


def even(v, wide):
    return ndimage.gaussian_filter1d(ndimage.median_filter(v, 5, mode="nearest"), wide, mode="nearest")


def falling(z):
    """The nearest heights that never rise along the line, in whichever direction it falls."""
    if z[: len(z) // 3 + 1].mean() < z[-(len(z) // 3 + 1):].mean():
        return falling(z[::-1])[::-1]
    blocks = []
    for v in z:
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-1][0] > blocks[-2][0]:
            v2, n2 = blocks.pop()
            v1, n1 = blocks.pop()
            blocks.append([(v1 * n1 + v2 * n2) / (n1 + n2), n1 + n2])
    return np.concatenate([np.full(n, v) for v, n in blocks])


def read(paths, crs, area):
    """[(kind, class, level, line)] inside the area, from files with the layers or the class numbers of Maastotietokanta."""
    out = []
    for path in np.atleast_1d(paths).tolist():
        for layer, kind in pyogrio.list_layers(path):
            if not kind or "Line" not in kind or layer == "layer_styles":
                continue
            g = gpd.read_file(path, layer=layer, bbox=area.bounds)
            name = next((f for f in g if f.lower() in ("luokka", "kohdeluokka")), None)
            if g.empty or name is None or (layer.lower() not in LAYERS and not g[name].isin(CLASSES).any()):
                continue
            g = g.to_crs(crs) if g.crs is not None and crs is not None and g.crs.to_epsg() != crs.to_epsg() else g
            level = next((f for f in g if f.lower() in ("versuh", "vertikaalisuhde")), None)
            levels = pd.to_numeric(g[level], errors="coerce").fillna(0) if level else pd.Series(0, g.index)
            for shape, c, up in zip(g.geometry, g[name].astype(int), levels):
                if c in CLASSES and shape is not None:
                    for line in shapely.get_parts(shapely.force_2d(shape).intersection(area)):
                        if line.geom_type == "LineString" and line.length > 1:
                            out.append((CLASSES[c], c, int(up), line))
    return out


class Ditch:
    """One open piece. `z` is the height of the bottom at each point of its line, `deep` how far it is below the ground beside it."""

    def __init__(self, name, track, z, deep, size, pipes):
        self.id, self.track, self.z, self.deep, self.size, self.pipes = name, track, z, deep, size, pipes
        self.bottom = track.line.buffer(size["bottom"], cap_style="flat")
        self.sides = shapes.polygons(track.line.buffer(size["bottom"] + size["bank"], quad_segs=3).difference(self.bottom))
        self.area = shapely.union_all([self.bottom, self.sides])

    def parts(self, ground):
        low = lambda at: np.interp(self.track.where(at)[0], self.track.along, self.z)

        def side(at):
            t = np.clip(shapely.distance(self.bottom, shapely.points(at)) / self.size["bank"], 0, 1)
            up = ground(at)
            return np.minimum((1 - t) * low(at) + t * up, np.maximum(up, low(at)))
        return [(self.bottom, low), (self.sides, side)]


class Bank:
    """An embankment or a cliff: straight up between its foot and its edge, both of which are sharp lines."""

    def __init__(self, name, kind, track, foot, edge, low, high):
        self.id, self.kind, self.track = name, kind, track
        self.foot, self.edge, self.low, self.high = foot, edge, low, high
        middle = (foot + edge) / 2
        face = np.full(len(foot), FACE) if kind == "cliff" else (edge - foot) / 2
        self.face = middle - np.minimum(face, (edge - foot) / 2), middle + np.minimum(face, (edge - foot) / 2)
        self.area = self.strip(foot - (APRON if kind == "cliff" else 0), edge)

    def at(self, offset):
        return self.track.xy + self.track.left * np.asarray(offset)[:, None]

    def strip(self, a, b):
        p, q = self.at(a), self.at(b)
        quads = shapely.make_valid(shapely.polygons(np.stack((p[:-1], p[1:], q[1:], q[:-1]), 1)))
        return shapes.opened(shapes.polygons(shapely.union_all(quads)), 0.05)

    def parts(self, ground):
        def height(at):
            s, off = self.track.where(at)
            a, b, low, high = (np.interp(s, self.track.along, v) for v in (*self.face, self.low, self.high))
            return low + np.clip((off - a) / np.maximum(b - a, 0.05), 0, 1) * (high - low)
        if self.kind == "bank":
            return [(self.area, height)]

        def before(at):                                  # the ground meets the foot of the cliff without humps
            s, off = self.track.where(at)
            t = np.clip((np.interp(s, self.track.along, self.foot) - off) / APRON, 0, 1)
            return (1 - t) * height(at) + t * ground(at)
        a, b = self.face
        parts = [(self.strip(a, b), height), (self.strip(self.foot, a), height), (self.strip(b, self.edge), height), (self.strip(self.foot - APRON, self.foot), before)]
        return [(g, h) for g, h in parts if not g.is_empty]


def ditches(lines, height, blocked, open_water):
    """The open pieces of all ditches. `blocked`: what lies on top of them. `open_water`: the sea and lakes they run into."""
    out = []
    hidden = [line for kind, _, up, line in lines if kind == "water" and up < 0]
    tunnels = shapely.union_all(hidden) if hidden else shapely.LineString()
    for c, size in ((36311, DITCH), (36312, STREAM)):
        mine = [line for kind, k, up, line in lines if k == c and up >= 0]
        if not mine:
            continue
        cover = blocked.buffer(size["bank"] + 0.4)
        merged = shapely.line_merge(shapely.union_all(mine))
        for line in shapely.get_parts(merged):
            if line.length < SHORT:
                continue
            t = Track(line)
            offsets = np.arange(-SEARCH, SEARCH + 0.1, 0.5)
            off = offsets[np.argmin(t.across(height, offsets) + 0.04 * np.abs(offsets), 1)]
            fade = np.clip(np.minimum(t.along, t.along[-1] - t.along) / 6, 0, 1)            # the ends stay where other lines join them
            t.xy = t.xy + t.left * (even(off, 3) * fade)[:, None]
            t.turn()
            beside = size["bottom"] + size["bank"] + 0.5
            rim = np.sort(t.across(height, (-beside - 1, -beside, beside, beside + 1)), 1)[:, 1]
            low = np.minimum(height(t.xy), rim - size["deep"])
            z = np.clip(falling(even(low, 2)), rim - DEEPEST, rim - 0.25)
            for piece in shapely.get_parts(t.line.difference(shapely.union_all([cover, open_water]))):
                if piece.geom_type != "LineString" or piece.length < SHORT:
                    continue
                p = Track(piece)
                bottom, top = (np.interp(shapely.line_locate_point(t.line, shapely.points(p.xy)), t.along, v) for v in (z, rim))
                pipes = []
                for k, n in ((0, 1), (-1, -2)):
                    end = shapely.Point(p.xy[k])
                    if cover.distance(end) < 0.1 or tunnels.distance(end) < 4:
                        way = p.xy[k] - p.xy[n]
                        pipes.append((p.xy[k], way / np.linalg.norm(way), float(bottom[k]), float(top[k] - bottom[k])))
                out.append(Ditch("D{:.0f}_N{:.0f}".format(*np.floor(p.xy[len(p.xy) // 2])), p, bottom, top - bottom, size, pipes))
    return out


def banks(lines, height):
    out = []
    offsets = np.arange(-FAR, FAR + 0.1, 0.5)
    for kind, _, _, line in lines:
        if kind == "water" or line.length < 3 * STEP:
            continue
        t = Track(line)
        z = ndimage.gaussian_filter1d(t.across(height, offsets), 1.0, axis=0, mode="nearest")
        if (z[:, offsets > 0].mean(1) - z[:, offsets < 0].mean(1)).mean() < 0:                    # the high side goes to the left
            t = Track(shapely.reverse(line))
            z = z[::-1, ::-1]
        grade = np.diff(z, axis=1) / 0.5
        foot, edge = np.zeros(len(z)), np.zeros(len(z))
        near = np.abs(offsets[:-1] + 0.25) <= 3
        for i, g in enumerate(grade):
            k = np.flatnonzero(near)[np.argmax(g[near])]
            steep = g > max(0.4 * g[k], 0.12)
            a = b = k
            while a > 0 and steep[a - 1]:
                a -= 1
            while b < len(g) - 1 and steep[b + 1]:
                b += 1
            foot[i], edge[i] = offsets[a], offsets[b + 1]
        foot, edge = even(foot, 2), even(edge, 2)
        edge = np.maximum(edge, foot + 0.8)
        at = lambda v: height(t.xy + t.left * v[:, None])
        low, high = even(at(foot), 1.5), even(at(edge), 1.5)
        good = ndimage.binary_opening(high - low > RISE, np.ones(3))
        for n, run in enumerate(np.split(np.arange(len(good)), np.flatnonzero(np.diff(good)) + 1)):
            if good[run[0]] and len(run) >= 3:
                part = Track(shapely.LineString(t.xy[run]))
                part.xy = t.xy[run]
                part.turn()
                part.left = t.left[run]
                out.append(Bank("B{:.0f}_N{:.0f}_{}".format(*np.floor(line.centroid.coords[0]), n), kind, part, foot[run], edge[run], low[run], high[run]))
    return out


def find(lines, height, blocked, open_water, keep_off):
    """All ditches and banks. Banks stay off the ditches and off `keep_off`: bridges, stairs and retaining walls."""
    water = ditches(lines, height, blocked, open_water)
    slopes = banks(lines, height)
    log.info("%d open ditches and streams, %.1f km, with %d ends of pipes; %d embankments and cliffs", len(water), sum(d.track.line.length for d in water) / 1000,
             sum(len(d.pipes) for d in water), len(slopes))
    off = shapely.union_all([keep_off, open_water])
    return [(d, off) for d in water] + [(b, off) for b in slopes]


def pipe(mesh, d, box):
    """The open ends of the pipes inside a tile. They stick out of the slope, and a shallow ditch has a thinner pipe."""
    turn = np.linspace(0, 2 * np.pi, 13)
    for at, way, z, deep in d.pipes:
        if deep < 0.35 or not box.covers(shapely.Point(at)):
            continue
        r = min(d.size["pipe"], 0.55 * deep)
        side = np.array((-way[1], way[0], 0.0))
        ring = lambda radius, far: np.r_[at + way * far, z + r * 0.8] + radius * (np.cos(turn)[:, None] * side + np.sin(turn)[:, None] * np.array((0, 0, 1.0)))
        out0, out1, in0, in1 = ring(r * 1.18, -0.3), ring(r * 1.18, d.size["bank"] + 0.2), ring(r, -0.3), ring(r, 0.1)
        mesh.quad("concrete", out0[:-1], out0[1:], out1[1:], out1[:-1])
        mesh.quad("concrete", in0[:-1], in0[1:], out0[1:], out0[:-1])
        mesh.quad("concrete", in1[:-1], in1[1:], in0[1:], in0[:-1])
        middle = in1[:-1].mean(0)
        for i in range(0, 12, 2):
            mesh.quad("pipe_dark", *(v[None] for v in (middle, in1[i + 2], in1[i + 1], in1[i])))


def as_text(found):
    """What landcoverer needs to know: where the water runs and where bare rock faces are."""
    row = lambda xy, z: np.column_stack((xy, z)).round(2).tolist()
    ditch = [dict(id=d.id, line=row(d.track.xy, d.z), deep=d.deep.round(2).tolist(), bottom=d.size["bottom"], bank=d.size["bank"], stream=d.size is STREAM) for d, _ in found if isinstance(d, Ditch)]
    cliff = [dict(id=b.id, foot=row(b.at(b.face[0]), b.low), edge=row(b.at(b.face[1]), b.high)) for b, _ in found if isinstance(b, Bank) and b.kind == "cliff"]
    return dict(ditches=ditch, cliffs=cliff)
