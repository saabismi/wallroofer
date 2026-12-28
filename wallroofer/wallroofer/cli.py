"""The wallroofer command: point cloud + footprints in, textured glTF tiles out."""
import argparse
import json
import logging
import math
import os
import re
import sys
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import geopandas as gpd
import laspy
import numpy as np
import pandas as pd
import shapely
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import QhullError, cKDTree
from shapely.geometry import box

from . import __version__, domes, doors, extras, georef, qgis, roofs, scans, site, stairs
from .geometry import Library
from .gltf import Gltf, save

log = logging.getLogger("wallroofer")
TERRAIN_EDGE, TERRAIN_STEP = 25, 1.25     # metres
DENSE = 3.0                               # a file with more points than this for every square metre is a dense one
FAR_GROUND = 30.0                         # metres to the nearest ground point: farther than this, the ground is a guess
YEAR, PURPOSE, FLOORS = "VALMISTUNUTYYYYMMDD", "KAYTTOTARKOITUS_KOODI", "KERROSLUKU"         # building register of the city of Espoo
ID = "wallroofer_id"                      # footprint attribute: the building's id, when the outline has changed since the id was given
SURVEY, OLD_SURVEY = "points", "2008"     # footprint attribute: which survey the roof comes from. The old one is for buildings that are gone now
GONE = 0.6                                # share of the outline that roof points must cover, or the building was gone in the old survey too
ROOF_FIT = 0.45                           # share of the old survey's points that must be on the fitted roof, or they are trees
ORIGIN, OWN = "origin", "own"             # footprint attribute: where it comes from. The usual rules were made for the area of the "own" ones
USAGE = """wallroofer [options] <pointcloud-path>... <polygon-source> <output-directory>
       wallroofer [options] -c <config-file> [<pointcloud-path>... <polygon-source>] <output-directory>"""


def parser():
    p = argparse.ArgumentParser("wallroofer", usage=USAGE, description="Textured buildings from footprints and airborne lidar.")
    p.add_argument("paths", nargs="*", metavar="path", help="point cloud files or folders, footprints, output directory")
    p.add_argument("-v", "--version", action="version", version=f"wallroofer {__version__}")
    p.add_argument("-c", "--config", type=Path, help="TOML file; options on the command line win over it")
    p.add_argument("-j", "--jobs", type=int, help="number of worker processes")
    g = p.add_argument_group("input")
    g.add_argument("--id-attribute", help="footprint attribute used as building id; by default the id comes from the location")
    g.add_argument("--polygon-source-layer", help="layer of the footprint file; default: the first")
    g.add_argument("--filter", help="WHERE clause that selects footprints")
    g.add_argument("--box", nargs=4, type=float, metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
                   help="region of interest; every tile it touches is built completely")
    g.add_argument("--bld-class", type=int, help="LAS class of building points; default 6")
    g.add_argument("--grnd-class", type=int, help="LAS class of ground points; default 2")
    g.add_argument("--use-source", help="polygons with a building use class (MTK)")
    g.add_argument("--use-attribute", help="use class attribute; default LUOKKA")
    g.add_argument("--year-attribute", help=f"footprint attribute with the year or date of completion; default {YEAR}, if there is one")
    g.add_argument("--purpose-attribute",
                   help=f"footprint attribute with the purpose code (building classification 2018); default {PURPOSE}, if there is one")
    g.add_argument("--stairs-source", help="list of outdoor stairs and retaining walls, the same file as in roader; those with builder = building are drawn")
    g.add_argument("--passage-source", action="append",
                   help="openings through buildings where a road runs inside them, for example passages.geojson from roader; can be repeated")
    g.add_argument("--floors-attribute", help=f"footprint attribute with the number of floors; default {FLOORS}, if there is one")
    g.add_argument("--door-source", help="points where a map shows a door, made with tools/door_spots.py")
    g.add_argument("--road-source", help="road lines; entrances face a nearby road; highways are ignored")
    g.add_argument("--road-attribute", help="road class attribute; default LUOKKA")
    g.add_argument("--highway-class", type=int, action="append",
                   help="road class that is ignored when entrances are placed; default 12111 and 12112 (MTK); can be repeated")
    g.add_argument("--own-model", nargs=2, action="append", metavar=("MODEL", "POINTS"),
                   help="your own model or scan (.glb) and its control points (.csv, at least 3); can be repeated")
    g.add_argument("--scans", help="models.json of the viewer; buildings inside a scan go into a file that the viewer hides while the scan shows")
    g = p.add_argument_group("output")
    g.add_argument("--tile", action="append", metavar="I_J", help="build only this tile, for example 4_5; can be repeated")
    g.add_argument("--tilesize", type=float, help="tile size in metres; default 150, or the manifest's")
    g.add_argument("--manifest", help="manifest.json of the viewer's tiles; the grid is read from it, the file is not changed")
    g.add_argument("--map-origin", nargs=2, type=float, metavar=("E", "N"), help="map coordinates of the scene origin")
    g.add_argument("--terrain", action="store_true", default=None,
                   help="also write a simple ground surface for each tile, for previews; it is not added to the manifest")
    g.add_argument("--library", help="folder with styles, rules and textures; default: the ones in wallroofer")
    return p


def settings(argv):
    """Command line on top of the config file on top of the defaults."""
    p = parser()
    a = vars(p.parse_args(argv))
    paths, conf = a.pop("paths"), {}
    s = dict(jobs=max(1, (os.cpu_count() or 2) - 1), bld_class=6, grnd_class=2, use_attribute="LUOKKA",
             road_attribute="LUOKKA", highway_class=[12111, 12112])
    if a["config"]:
        try:
            conf = tomllib.loads(a["config"].read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as e:
            p.error(f"cannot read {a['config']}: {e}")
        if "own-models" in conf.get("input", {}):
            p.error("own-models is not used any more; give each model at least 3 control points under [[input.own-model]], see usage.md")
        known = set(a) | {"polygon_source", "pointclouds", "output_directory"}
        for section, table in conf.items():
            if section not in ("input", "output"):
                p.error(f"{a['config']}: unknown section or key [{section}]; use [input] and [output]")
            for key, value in table.items():
                if key.replace("-", "_") not in known:
                    p.error(f"{a['config']}: unknown key {key} in [{section}]")
                s[key.replace("-", "_")] = value
        clouds = s.pop("pointclouds", [])
        s["clouds"] = [f for c in clouds for f in (c["source"] if isinstance(c["source"], list) else [c["source"]])]
    s.update({k: v for k, v in a.items() if v is not None})
    s["own_model"] = own_model_settings(p, s.get("own_model", []))
    if len(paths) >= 3:
        *s["clouds"], s["polygon_source"], s["output_directory"] = paths
    elif len(paths) == 1:
        s["output_directory"] = paths[0]
    elif paths:
        p.error("give the point cloud, the footprints and the output directory")
    for key, what in (("clouds", "point cloud"), ("polygon_source", "footprints"), ("output_directory", "output directory")):
        if not s.get(key):
            p.error(f"no {what} given")
    for key in ("polygon_source", "use_source", "road_source", "stairs_source", "door_source", "scans", "manifest", "library"):
        if s.get(key) and not Path(s[key]).exists():
            p.error(f"{key.replace('_', '-')}: {s[key]} does not exist")
    if isinstance(s.get("passage_source"), str):
        s["passage_source"] = [s["passage_source"]]
    for file in s.get("passage_source") or ():
        if not Path(file).exists():
            p.error(f"passage-source: {file} does not exist")
    if s.get("manifest") and not s.get("map_origin"):
        p.error("--manifest also needs --map-origin: the scene's crs x and crs y in Blender")
    return s


def own_model_settings(p, models):
    """Own models from the command line or the config file as tables with name, file, points, scale and terrain-fit."""
    out = {}
    for m in models:
        m = dict(m) if isinstance(m, dict) else dict(zip(("file", "points"), m))
        if not {"file", "points"} <= set(m) <= {"name", "file", "points", "scale", "terrain-fit"}:
            p.error("own-model: each model needs file and points, and can have name, scale and terrain-fit")
        for key in ("file", "points"):
            if not Path(m[key]).exists():
                p.error(f"own-model: {m[key]} does not exist")
        if not isinstance(m.setdefault("terrain-fit", True), bool):
            p.error("own-model: terrain-fit is true or false")
        scale = m.setdefault("scale", 1.0)
        if scale != "fit" and not (isinstance(scale, (int, float)) and scale > 0):
            p.error('own-model: scale is a number above 0 or "fit"')
        name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(m.get("name") or Path(m["file"]).stem)).strip("_") or "model"
        if name in out:
            p.error(f"own-model: two models are called {name}; give one of them another name")
        out[name] = dict(m, name=name)
    return list(out.values())


def las_files(paths):
    out = []
    for p in map(Path, paths):
        found = sorted(f for f in p.rglob("*") if f.suffix.lower() in (".las", ".laz")) if p.is_dir() else [p]
        if not found or not found[0].exists():
            sys.exit(f"wallroofer: no point cloud at {p}")
        out += found
    return out


def one_per_cell(points, cell):
    """The first point in every square cell."""
    keys = np.floor(points[:, :2] / cell).astype(np.int64)
    return points[np.sort(np.unique(keys[:, 0] * 100_000_000 + keys[:, 1], return_index=True)[1])]


def read_points(files, area, classes, thin=None):
    """Points of the given classes inside a box, read in chunks: {class: xyz}.

    thin: a class of which a dense file gives only one point for every square metre, to save memory and time.
    """
    kept = {c: [] for c in classes}
    x0, y0, x1, y1 = area
    for f in files:
        with laspy.open(f) as las:
            lo, hi = las.header.mins, las.header.maxs
            if lo[0] > x1 or hi[0] < x0 or lo[1] > y1 or hi[1] < y0:
                continue
            dense = las.header.point_count > DENSE * max(1.0, (hi[0] - lo[0]) * (hi[1] - lo[1]))
            for chunk in las.chunk_iterator(2_000_000):
                x, y, c = np.asarray(chunk.x), np.asarray(chunk.y), np.asarray(chunk.classification)
                inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
                for k in classes:
                    m = inside & (c == k)
                    if m.any():
                        found = np.column_stack((x[m], y[m], np.asarray(chunk.z)[m]))
                        kept[k].append(one_per_cell(found, 1.0) if dense and k == thin else found)
            if dense and kept.get(thin):
                kept[thin] = [one_per_cell(np.vstack(kept[thin]), 1.0)]
    return {k: np.vstack(v) if v else np.empty((0, 3)) for k, v in kept.items()}


class Points:
    """Points sorted into square cells, so that the ones inside a polygon are found quickly even among many millions."""

    def __init__(self, xyz, cell=10.0):
        self.cell, self.low = cell, xyz[:, :2].min(0) if len(xyz) else np.zeros(2)
        at = np.floor((xyz[:, :2] - self.low) / cell).astype(np.int64)
        self.rows = int(at[:, 1].max()) + 1 if len(xyz) else 1
        keys = at[:, 0] * self.rows + at[:, 1]
        order = np.argsort(keys, kind="stable")
        self.xyz, self.keys = xyz[order], keys[order]

    def inside(self, polygon):
        x0, y0, x1, y1 = polygon.bounds
        (i0, j0), (i1, j1) = (np.floor((np.array(p) - self.low) / self.cell).astype(int) for p in ((x0, y0), (x1, y1)))
        j0, j1 = max(j0, 0), min(j1, self.rows - 1)
        if j1 < j0:
            return self.xyz[:0]
        runs = [slice(*np.searchsorted(self.keys, (i * self.rows + j0, i * self.rows + j1 + 1))) for i in range(max(i0, 0), i1 + 1)]
        near = np.vstack([self.xyz[r] for r in runs]) if runs else self.xyz[:0]
        return near[shapely.contains_xy(polygon, near[:, 0], near[:, 1])]


def read_layer(path, crs=None, **kw):
    g = gpd.read_file(path, **kw)
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    return g.to_crs(crs) if crs is not None and g.crs is not None and g.crs != crs else g


def building_id(geometry):
    return "E{:.0f}_N{:.0f}".format(*np.floor(geometry.representative_point().coords[0]))


def building_ids(layer):
    """The id of every footprint: the one it already has, or else the coordinates of a point inside it."""
    given = layer[ID] if ID in layer else [None] * len(layer)
    return [i if isinstance(i, str) and i else building_id(g) for i, g in zip(given, layer.geometry)]


def old_survey(source, i):
    return SURVEY in source and str(source[SURVEY][i]) == OLD_SURVEY


def poor_roof(cells):
    """Whether most of the points are away from the fitted roof parts, as they are when they come from trees."""
    if isinstance(cells, Exception) or not cells:
        return False
    fits = [c.fit for c in cells if c.fit.get("points") and "within_30cm" in c.fit]
    count = sum(f["points"] for f in fits)
    return bool(count) and sum(f["points"] * f["within_30cm"] for f in fits) < ROOF_FIT * count


def was_gone(source, i, points, shape):
    """Whether a building that is gone now was gone, or being torn down, already in the old survey.

    What the survey has there instead is an empty lot with a few high points of trees or cranes.
    """
    if not old_survey(source, i) or not len(points):
        return False
    size = 2.0
    cells = len(np.unique(np.floor(points[:, :2] / size), axis=0))
    return cells * size ** 2 < GONE * shape.area


def clean(geometry):
    """Largest valid polygon of a footprint without nearly straight corners."""
    parts = [g for g in shapely.get_parts(shapely.make_valid(shapely.force_2d(geometry))) if g.geom_type == "Polygon"]
    return max(parts, key=lambda g: g.area).simplify(0.1) if parts else None


class Grid:
    """The viewer's tile grid in map coordinates."""

    def __init__(self, s, bounds):
        if s.get("manifest"):
            m = json.loads(Path(s["manifest"]).read_text(encoding="utf-8"))
            self.size = float(m["tile_size"])
            self.terrain = {k: t["files"].get("terrain") for k, t in m["tiles"].items()}
            if s.get("tilesize") and s["tilesize"] != self.size:
                sys.exit(f"wallroofer: the manifest's tile size is {self.size:g} m, not {s['tilesize']:g} m")
            self.origin = np.array(s["map_origin"], float)
            self.grid, self.centre = np.array(m["grid_origin"], float), np.array(m["world_origin"], float)
        else:
            self.size = float(s.get("tilesize") or 150)
            self.origin = np.array(s.get("map_origin") or np.floor(np.array(bounds[:2]) / self.size) * self.size, float)
            self.grid, self.centre = np.zeros(2), np.zeros(2)

    def empty_manifest(self):
        return dict(tile_size=self.size, world_origin=self.centre.tolist(), grid_origin=self.grid.tolist(),
                    map_origin=self.origin.tolist(), tiles={}, swaps={})

    def earlier_manifest(self, folder):
        """What is left of an earlier run in the same folder, if it has the same grid."""
        new = self.empty_manifest()
        try:
            old = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return new
        same = all(np.allclose(old.get(k, np.nan), new[k]) for k in ("tile_size", "world_origin", "grid_origin"))
        if not same or old.get("map_origin", new["map_origin"]) != new["map_origin"]:
            return new
        there = lambda name: bool(name) and (folder / name).exists()
        for key, tile in old.get("tiles", {}).items():
            if there(tile["files"].get("buildings")):
                new["tiles"][key] = {k: {"buildings": v["buildings"]} if k in ("files", "bounds") else v for k, v in tile.items()}
        for name, swap in old.get("swaps", {}).items():
            if there(swap.get("buildings", {}).get("file")):
                new["swaps"][name] = dict(buildings=swap["buildings"])
        return new

    def key(self, geometry):
        x0, y0, x1, y1 = geometry.bounds
        i, j = np.floor((np.array([x0 + x1, y0 + y1]) / 2 - self.origin - self.grid) / self.size).astype(int)
        return int(i), int(j)

    def middle(self, key):
        """Tile centre in map coordinates."""
        return self.origin + self.grid + (np.array(key) + 0.5) * self.size

    def touched(self, area):
        lo = np.floor((np.array(area[:2]) + 0.01 - self.origin - self.grid) / self.size).astype(int)
        hi = np.floor((np.array(area[2:]) - 0.01 - self.origin - self.grid) / self.size).astype(int)
        return {(int(i), int(j)) for i in range(lo[0], hi[0] + 1) for j in range(lo[1], hi[1] + 1)}

    def position(self, key):
        return self.viewer(self.middle(key))

    def viewer(self, point):
        """Position of a map point in the viewer."""
        x, y = np.array(point) - self.origin - self.centre
        return [float(x), 0.0, -float(y)]


def read_roads(s, crs):
    """Road lines, and separately the highways among them."""
    layer, name = read_layer(s["road_source"], crs), s["road_attribute"]
    if name not in layer:
        log.warning("%s has no attribute %s: highways are treated like other roads", s["road_source"], name)
        return layer.geometry.tolist(), []
    high = pd.to_numeric(layer[name], errors="coerce").isin(s["highway_class"])
    return layer.geometry[~high].tolist(), layer.geometry[high].tolist()


def read_doors(s, crs):
    """Places where a map shows a door: {building id: items for site.build}."""
    out = {}
    for row in read_layer(s["door_source"], crs).itertuples():
        item = dict(at=row.geometry.coords[0], source=row.source, weight=float(row.weight), confidence=float(row.confidence))
        if row.width == row.width and row.depth == row.depth and row.width and row.depth:
            item["canopy"] = float(row.width), float(row.depth)
        out.setdefault(row.building, []).append(item)
    return out


def read_passages(files, crs):
    """Openings through buildings: (polygons with the height of their floor and the clear height over it, pillars)."""
    areas, pillars = [], []
    for file in files or ():
        for row in read_layer(file, crs).to_dict("records"):
            g, value = row["geometry"], lambda key, usual: row[key] if row.get(key) is not None and row[key] == row[key] else usual
            if g.geom_type == "Point":
                pillars.append(dict(at=list(g.coords[0][:2]), radius=float(value("radius", site.PILLAR))))
            elif value("floor", None) is None:
                sys.exit(f"wallroofer: {file}: a passage needs the attribute floor, the height of the road")
            else:
                areas += [dict(area=shapely.force_2d(q), floor=float(row["floor"]), top=float(value("top", row["floor"])), clear=float(value("clear", site.ROAD_CLEAR)), name=str(value("name", "")))
                          for q in shapely.get_parts(shapely.make_valid(g)) if q.geom_type == "Polygon"]
    return areas, pillars


def through(shape, areas, pillars):
    """The openings of the list that go through one building, each with the pillars inside it."""
    out = []
    for q in areas:
        if q["area"].intersects(shape) and q["area"].intersection(shape).area > 1:
            both = shape.intersection(q["area"])
            out.append(dict(q, pillars=[p for p in pillars if both.contains(shapely.Point(p["at"]))]))
    return out


def nearby(lines, tree, shape):
    """The lines close enough to affect the entrance, as one geometry, or None."""
    found = tree.query(shape, predicate="dwithin", distance=site.ROAD_REACH + 5)
    return shapely.union_all([lines[i] for i in found]) if len(found) else None


def use_classes(footprints, source, attribute):
    """Use class of the polygon that covers most of each footprint (at least a third of it)."""
    if attribute not in source:
        sys.exit(f"wallroofer: the use source has no attribute {attribute}; it has {', '.join(source.columns[:-1])}")
    shapes, values = [shapely.make_valid(g) for g in source.geometry], source[attribute].tolist()
    tree, out = shapely.STRtree(shapes), []
    for f in footprints:
        best = max(((f.intersection(shapes[i]).area, i) for i in tree.query(f)), default=(0, 0))
        value = values[best[1]] if best[0] > f.area / 3 else None
        missing = value is None or (isinstance(value, float) and math.isnan(value))
        out.append("" if missing else str(int(value)) if isinstance(value, float) else str(value))
    return out


def ground_level(footprint, points, tree):
    """Ground height on the uphill side of a building, and how far the lowest ground lies under it."""
    c = np.array(footprint.centroid.coords[0])
    reach = shapely.hausdorff_distance(footprint.centroid, footprint) + 6
    near = points[tree.query_ball_point(c, reach)]
    if len(near):
        gap = shapely.distance(footprint, shapely.points(near[:, :2]))
        near = near[(gap > 0) & (gap < 6)]
    if len(near) < 5:
        near = points[np.atleast_1d(tree.query(c, k=min(12, len(points)))[1])]
    level = float(np.percentile(near[:, 2], 80))        # so that doors and windows are not buried
    return level, max(0.0, level - float(np.percentile(near[:, 2], 3))) + 0.5


def around(footprint, points, tree):
    """The ground points around a building, and at least the nearest one."""
    c = np.array(footprint.centroid.coords[0])
    near = tree.query_ball_point(c, shapely.hausdorff_distance(footprint.centroid, footprint) + 15)
    return points[near if len(near) else [tree.query(c)[1]]]


def surface(near, middle):
    """Function that gives the ground height at x, y (metres from the tile centre), from the ground points around a building."""
    tree = cKDTree(near[:, :2])
    try:
        plane = LinearNDInterpolator(near[:, :2] - middle, near[:, 2])
    except (QhullError, ValueError):                            # too few points
        plane = lambda x, y: np.nan

    def height(x, y):
        z = float(plane(x, y))
        return z if math.isfinite(z) else float(near[tree.query((x + middle[0], y + middle[1]))[1], 2])
    return height


def terrain_heights(s, grid, ground, area):
    """Terrain around a model: the viewer's terrain tiles if they are beside its manifest, else the ground points."""
    points, folder = [], Path(s["manifest"]).parent if s.get("manifest") else None
    for key in sorted(grid.touched(area)) if folder else ():
        name = grid.terrain.get("{}_{}".format(*key), "")
        if name and (folder / name).exists():
            points.append(georef.read_model(folder / name)[0] + (*grid.middle(key), 0))
    if points:
        log.info("terrain height from %d terrain tiles of the viewer", len(points))
        near = np.vstack(points)
    else:
        near = ground
    x0, y0, x1, y1 = area
    near = near[(near[:, 0] > x0) & (near[:, 0] < x1) & (near[:, 1] > y0) & (near[:, 1] < y1)]
    if len(near) < 4:
        return lambda at: np.full(len(at), np.nan)
    return LinearNDInterpolator(near[:, :2], near[:, 2])


def write_terrain(path, grid, key, ground, roads, highways):
    """Ground points as a simple surface with the roads coloured, reaching a little over the tile's edges."""
    middle, half = grid.middle(key), grid.size / 2 + TERRAIN_EDGE
    near = ground[(np.abs(ground[:, :2] - middle) < half + 20).all(1)]
    steps = np.arange(-half, half + 0.01, TERRAIN_STEP)
    x, y = (a.ravel() for a in np.meshgrid(steps, steps))
    at = np.column_stack((x, y)) + middle
    z = LinearNDInterpolator(near[:, :2], near[:, 2])(at) if len(near) > 3 else np.full(len(at), np.nan)
    gaps = np.isnan(z)
    if gaps.any():
        z[gaps] = ground[cKDTree(ground[:, :2]).query(at[gaps])[1], 2]
    n = len(steps)
    i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    faces = np.vstack((np.column_stack((i, i + 1, i + n + 1)), np.column_stack((i, i + n + 1, i + n))))
    centres = shapely.points(at[faces].mean(1))
    kind = np.zeros(len(faces), int)
    for k, lines, reach in ((1, roads, 2.0), (2, highways, 4.0)):
        tree = shapely.STRtree(lines)
        kind[np.unique(tree.query(centres, predicate="dwithin", distance=reach)[0])] = k
    colours = [("ground", (0.17, 0.22, 0.10)), ("road", (0.30, 0.29, 0.27)), ("highway", (0.12, 0.12, 0.13))]
    doc = Gltf(None)
    doc.add_surface(path.stem + "-col", np.column_stack((x, y, z)),
                    {name: (c, faces[kind == k]) for k, (name, c) in enumerate(colours) if (kind == k).any()})
    doc.write(path)


def register(s, source):
    """Year and purpose of every footprint, as far as the footprint file has them."""
    columns = []
    for key, usual in (("year_attribute", YEAR), ("purpose_attribute", PURPOSE)):
        name = s.get(key) or usual
        if s.get(key) and name not in source:
            sys.exit(f"wallroofer: the footprints have no attribute {name}; they have {', '.join(c for c in source.columns if c != 'geometry')}")
        columns.append(source[name].tolist() if name in source else [None] * len(source))
    return doors.register(source.geometry.tolist(), *columns)


def floor_counts(s, source):
    """Number of floors of every footprint in the building register, None where it is not known.

    The buildings of the "own" footprints were checked one by one without it, so they keep their floors.
    """
    name = s.get("floors_attribute") or FLOORS
    if s.get("floors_attribute") and name not in source:
        sys.exit(f"wallroofer: the footprints have no attribute {name}; they have {', '.join(c for c in source.columns if c != 'geometry')}")
    if name not in source:
        return [None] * len(source)
    count = pd.to_numeric(source[name], errors="coerce").fillna(0)
    own = source[ORIGIN] == OWN if ORIGIN in source else [False] * len(source)
    return [int(n) if n >= 1 and not mine else None for n, mine in zip(count, own)]


def fit_job(job):
    """The roof parts of one building, or the error, so that one building cannot stop the others."""
    shape, points = job
    points = points[np.lexsort(points.T)]                       # random samples are the same whatever else is in the run
    out = []
    try:
        for g in shapely.get_parts(shape):
            own = points if g is shape else points[shapely.contains_xy(g, points[:, 0], points[:, 1])]
            own = roofs.without_trees(g, own)
            round_ones = domes.find(g, own)
            cells = roofs.fit(g, domes.without(own, round_ones) if round_ones else own)
            if cells:
                cells[0].domes = round_ones
            out += cells
    except Exception as e:
        return e
    return out


def start_worker(folder):
    """Every worker process reads the styles once."""
    global LIBRARY, RULES
    LIBRARY = Library(folder)
    RULES = json.loads((LIBRARY.dir / "style_rules.json").read_text(encoding="utf-8"))["rules"]


def build_job(job):
    """The mesh, the facts and the completed specification of one building, or the error."""
    middle, spec, cells, shape = job["middle"], job["spec"], job["cells"], job["shape"]
    local = lambda g: shapely.transform(g, lambda c: c - middle)
    try:
        if isinstance(cells, Exception):
            raise cells
        if spec.get("roofs"):
            cells = cells + roofs.drawn(spec["roofs"], shape, job["points"], job["level"])
        on_top = [d.moved(*-middle) for c in cells for d in c.domes]
        for c in cells:
            c.polygon = local(c.polygon)
            c.roof = c.roof.moved(*-middle)
        areas = [dict(a, outline=local(shapely.Polygon(a["outline"]).buffer(0) if "outline" in a else shape)) for a in spec.get("areas", [])]
        passages = [(local(shapely.Polygon(p["outline"])), p["height"]) for p in spec.get("passages", [])]
        at = lambda q: (np.array(q[:2]) - middle).tolist()
        place = lambda item: {k: at(v) if k in ("from", "to", "at") else v for k, v in item.items()}
        given = {k: [place(item) for item in spec.get(k, [])] for k in ("facades", "recesses", "doors")}
        for item in given["recesses"]:
            if "columns" in item and "at" in item["columns"]:
                item["columns"] = dict(item["columns"], at=[at(q) for q in item["columns"]["at"]])
            item["facades"] = [place(k) for k in item.get("facades", [])]
        given["door_spots"], given["stair_doors"] = ([place(d) for d in job[k]] for k in ("doors", "stair_doors"))
        given["passages"] = [dict(q, area=local(q["area"]), pillars=[dict(p, at=at(p["at"])) for p in q["pillars"]]) for q in job["passages"]]
        mesh, facts = site.build(local(shape), cells, job["level"], job["below"], surface(job["ground"], middle), job["use"],
                                 [local(g) for g in job["near"]], *(local(g) if g else None for g in (job["road"], job["highway"])),
                                 spec, LIBRARY, RULES, passages, job["wall"], areas, job["known"], on_top, job["outside"], job["floors"], given)
        for part in facts["parts"]:
            for o in part["features"]:
                if "at" in o:
                    o["at"] = [round(float(v), 2) for v in np.array(o["at"]) + middle]
        if spec.get("extras"):
            extras.add(mesh, spec["extras"], middle, facts["ground"], LIBRARY)
            facts["extras"] = [e["kind"] for e in spec["extras"]]
    except Exception as e:
        return e
    return mesh, facts, spec


def connected_walls(links, chosen, shapes, fitted, levels, classes, specs, library, rules, outside, years):
    """Walls that buildings take from the ones they are connected to: {place in the list: (material, place of the source)}."""
    place = {i: n for n, i in enumerate(chosen)}
    links = [[place[i] for i in k] for k in links]
    walls, own = [None] * len(links), set()
    for n, spec in enumerate(specs):
        if not links[n]:
            continue
        if "parts.0.wall" in spec.get("overrides", {}) or spec.get("style") not in (None, spec.get("suggested_style")):
            own.add(n)
        cells = [] if isinstance(fitted[n], Exception) else fitted[n]
        trial = dict(spec)                                      # the real one is filled in when the building is made
        _, rule = site.choose(shapes[n], cells, levels[n][0], classes[n], trial, rules, outside[n], years[n])
        walls[n] = site.usual_wall(trial, library.resolve(trial), rule)
    return site.shared_walls(links, walls, [g.area for g in shapes], own)


def append(total, mesh):
    """Add the faces of one mesh to another."""
    start = len(total.v)
    total.v += mesh.v
    total.f += [tuple(i + start for i in f) for f in mesh.f]
    total.uv += mesh.uv
    total.m += mesh.m
    total.n += mesh.n


def listed_stairs(s, ground, tree, houses, crs):
    """The outdoor stairs and retaining walls of the list, with the platforms at the top of the stairs."""
    steps, slabs = stairs.read(s["stairs_source"], crs) if s.get("stairs_source") else ([], [])
    return stairs.finish(stairs.settle(steps, ground, tree), ground, tree, houses), slabs


def outdoor_stairs(s, grid, wanted, ground, tree, library, steps, slabs):
    """Stairs and retaining walls that touch buildings: (tile, mesh)."""
    if not steps and not slabs:
        return
    beside = shapely.STRtree([w.area for w in slabs])
    number = 0
    for f in steps + slabs:
        key = grid.key(f.area)
        if f.builder != "building" or key not in wanted and (s.get("tile") or s.get("box")):      # a tile can have stairs and no building
            continue
        if f.material not in library.materials:
            log.warning("stairs %s: there is no material %s; concrete is used", f.id, f.material)
            f.material = "concrete"
        middle, mesh = grid.middle(key), site.Mesh()

        def add(material, xyz, normals, uv):
            for p, n, t in zip(xyz, normals, uv):
                mesh.face([(*(q[:2] - middle), q[2]) for q in p], t.tolist(), material, [tuple(v) for v in n])

        height = surface(around(f.area, ground, tree), middle)
        make = stairs.Builder(add, lambda at: np.array([height(*(p - middle)) for p in at]), [slabs[i] for i in beside.query(f.area.buffer(3))])
        (make.wall if isinstance(f, stairs.Wall) else make.staircase)(f)
        number += 1
        yield key, mesh
    log.info("%d outdoor stairs and retaining walls beside buildings", number)


def run(s):
    started = time.time()
    out = Path(s["output_directory"])
    library = Library(Path(s["library"]) if s.get("library") else Path(__file__).parent / "data")
    rules = json.loads((library.dir / "style_rules.json").read_text(encoding="utf-8"))["rules"]
    kw = {k: s[v] for k, v in (("layer", "polygon_source_layer"), ("where", "filter")) if s.get(v)}
    source = read_layer(s["polygon_source"], **kw)
    if source.empty:
        sys.exit("wallroofer: no footprints selected")
    source["geometry"] = [clean(g) for g in source.geometry]
    source = source[source.geometry.notna()].reset_index(drop=True)
    grid = Grid(s, source.total_bounds)
    keys = [grid.key(g) for g in source.geometry]
    wanted = set(keys)
    if s.get("tile"):
        try:
            wanted = {tuple(int(v) for v in t.split("_")) for t in s["tile"]}
        except ValueError:
            sys.exit("wallroofer: write a tile as column_row, for example --tile 4_5")
    if s.get("box"):
        wanted &= grid.touched(s["box"])
    chosen = [i for i, k in enumerate(keys) if k in wanted]
    if not chosen:
        sys.exit("wallroofer: no buildings in the selected area")
    if s.get("id_attribute"):
        names = [str(v) for v in source[s["id_attribute"]]]
    else:
        names = building_ids(source)
    models = scans.read(s["scans"], grid.origin) if s.get("scans") else {}
    own = [georef.Placement(m["name"], m["file"], m["points"], grid.origin, m["scale"], m["terrain-fit"]) for m in s["own_model"]]
    placed = scans.earlier(out / "tiles" / "models.json")
    models.update({m.name: scans.Scan(m.name, dict(nudge=placed.get(m.name, {}).get("nudge"), footprint=m.footprint())) for m in own})
    hidden = scans.covered(source.geometry.values, names, models)
    # the buildings of a scan share one file, so all of them are built, also those of other tiles
    chosen = sorted(set(chosen) | {i for i, m in hidden.items() if m in {hidden.get(k) for k in chosen}})
    built = len(chosen)
    # connected buildings share their wall, so those in other tiles are studied too, but not built
    links = site.connected(source.geometry.values)
    known, floors = register(s, source), floor_counts(s, source)
    chosen += sorted(set(site.spread(chosen, links)) - set(chosen))
    shapes, ids = [source.geometry[i] for i in chosen], [names[i] for i in chosen]
    if len(set(ids)) < len(ids):
        sys.exit("wallroofer: building ids are not unique; choose another --id-attribute")
    specs, halls = [], []
    for n, i in enumerate(ids):
        file = out / "buildings" / f"{i}.json"
        specs.append(json.loads(file.read_text(encoding="utf-8")) if file.exists() else dict(id=i, style=None, overrides={}))
        if specs[n].get("outline"):                         # a footprint corrected by hand
            shapes[n] = clean(shapely.Polygon(specs[n]["outline"]))
        halls.append(extras.instead_of(specs[n].get("extras")))
        if halls[n] is not None:                                # drawn separately: the rest gets its roof without it
            rest = shapes[n].difference(halls[n])
            shapes[n] = clean(rest.buffer(-0.25, join_style="mitre").buffer(0.25, join_style="mitre"))      # no slivers beside it
    log.info("%d buildings in %d tiles", built, len({keys[i] for i in chosen[:built]}))

    area = shapely.union_all([box(*g.bounds) for g in shapes + [models[m.name].shape for m in own]]).buffer(30).bounds
    if s.get("terrain"):
        area = shapely.union_all([box(*area)] + [box(*(grid.middle(k) - grid.size), *(grid.middle(k) + grid.size)) for k in wanted]).bounds
    cloud = read_points(las_files(s["clouds"]), area, {s["bld_class"], s["grnd_class"]}, s["grnd_class"])
    building, ground = Points(cloud.pop(s["bld_class"])), cloud.pop(s["grnd_class"])
    log.info("%d building points, %d ground points", len(building.xyz), len(ground))
    if not len(ground):
        sys.exit("wallroofer: no ground points in the selected area; check --grnd-class")
    ground_tree = cKDTree(ground[:, :2])
    houses = dict(zip(names, source.geometry.values)) | dict(zip(ids, shapes))              # those that are drawn, with the outlines they get
    houses = {i: g for i, g in houses.items() if i not in {i for i, spec in zip(ids, specs) if spec.get("leave_out")}}
    listed = listed_stairs(s, ground, ground_tree, list(houses.values()), source.crs)
    at_stairs = {}
    for house, door in stairs.doors(listed[0], list(houses.values())):
        at_stairs.setdefault(list(houses)[house], []).append(door)
    classes = [""] * len(shapes)
    if s.get("use_source"):
        classes = use_classes(shapes, read_layer(s["use_source"], source.crs), s["use_attribute"])
    else:
        log.warning("no --use-source: styles are chosen from size and roof shape only")
    roads, highways = read_roads(s, source.crs) if s.get("road_source") else ([], [])
    road_tree, highway_tree = shapely.STRtree(roads), shapely.STRtree(highways)
    for m in own:
        m.settle(terrain_heights(s, grid, ground, models[m.name].shape.buffer(10).bounds))

    # roofs drawn by hand are left out of the fit; what remains beside them must be wide enough for a roof
    left = [shapely.MultiPolygon([p for p in shapely.get_parts(g.difference(shapely.union_all([shapely.Polygon(r["outline"]).buffer(0) for r in spec["roofs"]]))
                                                               .buffer(-0.25, join_style="mitre").buffer(0.25, join_style="mitre")) if p.area > 2])
            if spec.get("roofs") else g for g, spec in zip(shapes, specs)]
    # a building that was demolished before the survey is made without the points, which belong to something else
    gone = [not spec.get("use_points", True) or was_gone(source, i, building.inside(g), g) for i, g, spec in zip(chosen, shapes, specs)]
    for n in np.flatnonzero(gone[:built]):
        if specs[n].get("use_points", True):
            log.info("building %s was already gone when it was surveyed: its points are ignored", ids[n])
    inside = lambda g, away: building.xyz[:0] if away else building.inside(g)
    every = [inside(g, away) for g, away in zip(shapes, gone)]
    jobs = [(g, inside(g, away)) for g, away in zip(left, gone)]
    for n, spec in enumerate(specs):                            # a round hall or a canopy on the roof is not part of the roof
        on_roof = extras.on_roof(spec.get("extras"))
        if on_roof is not None:
            g, points = jobs[n]
            jobs[n] = g, points[~shapely.contains_xy(on_roof, points[:, 0], points[:, 1])]
    if s["jobs"] > 1 and len(jobs) > 8:
        with ProcessPoolExecutor(s["jobs"]) as pool:
            fitted = list(pool.map(fit_job, jobs, chunksize=4))
    else:
        fitted = [fit_job(j) for j in jobs]
    for n, i in enumerate(chosen):                              # trees that grew on the lot of a building that is gone
        if old_survey(source, i) and len(jobs[n][1]) and poor_roof(fitted[n]):
            log.info("the old survey shows no roof on building %s: its points are ignored", ids[n])
            every[n] = every[n][:0]
            fitted[n] = fit_job((left[n], every[n]))
    log.info("roofs fitted")

    levels = [ground_level(g, ground, ground_tree) for g in shapes]
    outside = [bool(source[ORIGIN][i] != OWN) if ORIGIN in source else False for i in chosen]
    walls = connected_walls([links[i] for i in chosen], chosen, shapes, fitted, levels, classes, specs, library, rules, outside, [k and k[0] for k in map(known.__getitem__, chosen)])
    footprint_tree = shapely.STRtree(source.geometry.values)
    # a canopy on columns doesn't hide the wall beside it
    open_air = {i for i, spec in zip(chosen, specs) if spec.get("style") and "petrol" in library.styles[spec["style"]]["parts"][0]}
    spots = read_doors(s, source.crs) if s.get("door_source") else {}
    openings = read_passages(s.get("passage_source"), source.crs)
    absent = {i for i, spec in zip(chosen, specs) if spec.get("leave_out")}
    tiles, covered, report, pieces = {}, {}, [], []
    (out / "buildings").mkdir(parents=True, exist_ok=True)
    far = ground_tree.query([g.centroid.coords[0] for g in shapes[:built]])[0] > FAR_GROUND
    if far.any():
        log.warning("%d buildings have no ground points near them: their ground height is the nearest one there is", far.sum())
    work = []
    for n, (points, cells) in enumerate(zip(every[:built], fitted)):
        if chosen[n] in absent:
            log.info("building %s is left out, as its file says", ids[n])
            continue
        shape, scan = shapes[n], models.get(hidden.get(chosen[n]))
        near = [source.geometry[i] for i in footprint_tree.query(shape.buffer(1)) if i != chosen[n] and i not in absent | open_air]
        work.append((n, dict(
            middle=scan.middle if scan else grid.middle(keys[chosen[n]]), spec=specs[n], shape=shape, cells=cells,
            points=points if specs[n].get("roofs") else None, level=levels[n][0], below=levels[n][1],
            ground=around(shape, ground, ground_tree), use=classes[n], near=near + ([halls[n]] if halls[n] is not None else []),
            road=nearby(roads, road_tree, shape), highway=nearby(highways, highway_tree, shape), wall=walls.get(n, (None,))[0],
            known=known[chosen[n]], outside=outside[n], floors=floors[chosen[n]], doors=spots.get(ids[n], []), stair_doors=at_stairs.get(ids[n], []),
            passages=through(shape, *openings))))
    if s["jobs"] > 1 and len(work) > 8:
        with ProcessPoolExecutor(s["jobs"], initializer=start_worker, initargs=(library.dir,)) as pool:
            made = list(pool.map(build_job, [job for _, job in work], chunksize=4))
    else:
        start_worker(library.dir)
        made = [build_job(job) for _, job in work]
    for (n, job), result in zip(work, made):
        key, file, points = keys[chosen[n]], out / "buildings" / f"{ids[n]}.json", every[n]
        scan, middle = models.get(hidden.get(chosen[n])), job["middle"]
        if isinstance(result, Exception):
            e = result
            log.warning("building %s was left out: %s: %s (its file: %s)", ids[n], type(e).__name__, e, file)
            report.append(dict(id=ids[n], failed=f"{type(e).__name__}: {e}", tile="{}_{}".format(*key)))
            continue
        mesh, facts, spec = result
        for q in facts.get("passages", ()):
            if q["clear"] < q["wanted"]:
                log.warning("building %s: %s", ids[n], f"its roof is too low for the passage {q['name']}, which is left out".replace("  ", " ") if not q["clear"]
                            else f"the passage {q['name']} is only {q['clear']} m high, because the roof is low".replace("  ", " "))
        if far[n]:
            facts["ground_from"] = "the nearest ground points, which are far away"
        save({file: json.dumps(spec, indent=1, ensure_ascii=False)})
        for k, p in enumerate(facts["parts"]):
            pieces.append((ids[n], k, shapely.transform(p.pop("shape"), lambda c: c + middle)))
        facts["edited"] = site.by_hand(spec)
        if n in walls:
            facts["wall_from"] = ids[walls[n][1]]
        if scan:
            facts["scan"] = scan.name
        report.append(dict(facts, points=len(points), tile="{}_{}".format(*key)))
        total = covered.setdefault(scan.name, site.Mesh()) if scan else tiles.setdefault(key, site.Mesh())
        append(total, mesh)
    for key, mesh in outdoor_stairs(s, grid, wanted, ground, ground_tree, library, *listed):
        append(tiles.setdefault(key, site.Mesh()), mesh)
    manifest = grid.earlier_manifest(out / "tiles")
    for key in wanted:
        manifest["tiles"].pop("{}_{}".format(*key), None)
    for name in set(manifest["swaps"]) - set(hidden.values()):
        del manifest["swaps"][name]
    for key, mesh in sorted(tiles.items()):
        name = f"t{key[0]:02d}_{key[1]:02d}_buildings"
        doc = Gltf(library)
        doc.add_mesh(f"{name}-col", mesh)
        doc.write(out / "tiles" / f"{name}.gltf")
        if s.get("terrain"):
            write_terrain(out / "tiles" / f"{name.replace('buildings', 'terrain_preview')}.gltf", grid, key, ground, roads, highways)
        manifest["tiles"]["{}_{}".format(*key)] = dict(
            pos=grid.position(key), files=dict(buildings=f"{name}.gltf"), bounds=dict(buildings=doc.bounds()))
        log.info("%s.gltf: %d triangles", name, sum(len(f) - 2 for f in mesh.f))
    for name, mesh in covered.items():
        scan, doc = models[name], Gltf(library)
        doc.add_mesh(f"{scan.file}-col", mesh)
        doc.write(out / "tiles" / f"{scan.file}.gltf")
        reach = float(np.hypot(*np.array(mesh.v, float)[:, :2].T).max())
        manifest["swaps"][name] = dict(buildings=dict(file=f"{scan.file}.gltf", pos=grid.viewer(scan.middle), radius=round(reach + 10, 1)))
        log.info("%s.gltf: %d buildings that the viewer hides while %s shows", scan.file, sum(b.get("scan") == name for b in report), name)
    if own or placed:
        (out / "tiles" / "models").mkdir(parents=True, exist_ok=True)
        save({out / "tiles" / "models" / f"{m.name}.glb": m.file.read_bytes() for m in own})
        e, n = grid.origin.tolist()
        data = dict(version=1, crs=dict(epsg=source.crs.to_epsg(), origin_e=e, origin_n=n, height_datum="N2000", z_offset=0.0),
                    models={m.name: m.entry(placed.get(m.name, {})) for m in own})
        save({out / "tiles" / "models.json": json.dumps(data, indent=1)})
    save({out / "tiles" / "manifest.json": json.dumps(manifest, indent=1),
          out / "report.json": json.dumps(report, indent=1, ensure_ascii=False)})
    qgis.write(out / "report.gpkg", report, dict(zip(ids, shapes)), pieces,
               {k: v["title"] for k, v in library.styles.items()}, source.crs)
    failed = [b["id"] for b in report if "failed" in b]
    if failed:
        log.warning("%d of %d buildings were left out because of errors: %s", len(failed), len(report), ", ".join(failed))
    log.info("done in %.0f s: %s", time.time() - started, out / "tiles")


def main():
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)-7s %(message)s", stream=sys.stderr)
    run(settings(sys.argv[1:]))


if __name__ == "__main__":
    main()
