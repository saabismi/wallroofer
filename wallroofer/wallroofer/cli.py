"""The roofer command: point cloud + footprints in, textured glTF tiles out."""
import argparse
import json
import logging
import math
import os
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

from . import __version__, extras, qgis, roofs, scans, site
from .geometry import Library
from .gltf import Gltf, save

log = logging.getLogger("roofer")
TERRAIN_EDGE, TERRAIN_STEP = 25, 1.25     # metres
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
    g.add_argument("--road-source", help="road lines; entrances face a nearby road; highways are ignored")
    g.add_argument("--road-attribute", help="road class attribute; default LUOKKA")
    g.add_argument("--highway-class", type=int, action="append",
                   help="road class that is ignored when entrances are placed; default 12111 and 12112 (MTK); can be repeated")
    g.add_argument("--own-models", help="layer of points or polygons where your own model replaces a building")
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
    if len(paths) >= 3:
        *s["clouds"], s["polygon_source"], s["output_directory"] = paths
    elif len(paths) == 1:
        s["output_directory"] = paths[0]
    elif paths:
        p.error("give the point cloud, the footprints and the output directory")
    for key, what in (("clouds", "point cloud"), ("polygon_source", "footprints"), ("output_directory", "output directory")):
        if not s.get(key):
            p.error(f"no {what} given")
    for key in ("polygon_source", "use_source", "road_source", "own_models", "scans", "manifest", "library"):
        if s.get(key) and not Path(s[key]).exists():
            p.error(f"{key.replace('_', '-')}: {s[key]} does not exist")
    if s.get("manifest") and not s.get("map_origin"):
        p.error("--manifest also needs --map-origin: the scene's crs x and crs y in Blender")
    return s


def las_files(paths):
    out = []
    for p in map(Path, paths):
        found = sorted(f for f in p.rglob("*") if f.suffix.lower() in (".las", ".laz")) if p.is_dir() else [p]
        if not found or not found[0].exists():
            sys.exit(f"wallroofer: no point cloud at {p}")
        out += found
    return out


def read_points(files, area, classes):
    """Points of the given classes inside a box, read in chunks: {class: xyz}."""
    kept = {c: [] for c in classes}
    x0, y0, x1, y1 = area
    for f in files:
        with laspy.open(f) as las:
            lo, hi = las.header.mins, las.header.maxs
            if lo[0] > x1 or hi[0] < x0 or lo[1] > y1 or hi[1] < y0:
                continue
            for chunk in las.chunk_iterator(2_000_000):
                x, y, c = np.asarray(chunk.x), np.asarray(chunk.y), np.asarray(chunk.classification)
                inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
                for k in classes:
                    m = inside & (c == k)
                    if m.any():
                        kept[k].append(np.column_stack((x[m], y[m], np.asarray(chunk.z)[m])))
    return {k: np.vstack(v) if v else np.empty((0, 3)) for k, v in kept.items()}


def read_layer(path, crs=None, **kw):
    g = gpd.read_file(path, **kw)
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    return g.to_crs(crs) if crs is not None and g.crs is not None and g.crs != crs else g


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


def surface(footprint, points, tree, middle):
    """Function that gives the ground height at x, y (metres from the tile centre) around a building."""
    c = np.array(footprint.centroid.coords[0])
    near = points[tree.query_ball_point(c, shapely.hausdorff_distance(footprint.centroid, footprint) + 15)]
    try:
        plane = LinearNDInterpolator(near[:, :2] - middle, near[:, 2])
    except (QhullError, ValueError):                            # too few points
        plane = lambda x, y: np.nan

    def height(x, y):
        z = float(plane(x, y))
        return z if math.isfinite(z) else float(points[tree.query((x + middle[0], y + middle[1]))[1], 2])
    return height


def own_models(path, crs, shapes, ids):
    """Models from the own-models layer: which footprints they replace and where they stand."""
    layer, out = read_layer(path, crs), []
    if "file" not in layer:
        sys.exit("wallroofer: the own-models layer needs a text attribute called file")
    folder = Path(path).parent
    number = lambda row, key, default: default if row.get(key) is None or row.get(key) != row.get(key) else float(row[key])
    for _, row in layer.iterrows():
        g, name = row.geometry, row["file"] if isinstance(row["file"], str) else ""
        file = folder / name if name else None
        if file and not file.exists():
            log.warning("own model %s does not exist; the building is generated as usual", file)
            continue
        if g.geom_type == "Point":
            hit = [i for i, f in zip(ids, shapes) if f.contains(g)]
        else:
            hit = [i for i, f in zip(ids, shapes) if f.intersection(g).area > 0.1 * f.area]
        if not hit:
            log.warning("own model %s does not replace any building", name or "(no file)")
        out.append(dict(file=file, replaces=hit, at=g.centroid, rotation=number(row, "rotation", 0.0),
                        scale=number(row, "scale", 1.0), height=number(row, "height", None)))
    return out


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


def fit_job(job):
    return roofs.fit(*job)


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
        names = ["E{:.0f}_N{:.0f}".format(*np.floor(g.representative_point().coords[0])) for g in source.geometry]
    models = scans.read(s["scans"], grid.origin) if s.get("scans") else {}
    hidden = scans.covered(source.geometry.values, names, models)
    # the buildings of a scan share one file, so all of them are built, also those of other tiles
    chosen = sorted(set(chosen) | {i for i, m in hidden.items() if m in {hidden.get(k) for k in chosen}})
    shapes, ids = [source.geometry[i] for i in chosen], [names[i] for i in chosen]
    if len(set(ids)) < len(ids):
        sys.exit("wallroofer: building ids are not unique; choose another --id-attribute")
    specs = []
    for n, i in enumerate(ids):
        file = out / "buildings" / f"{i}.json"
        specs.append(json.loads(file.read_text(encoding="utf-8")) if file.exists() else dict(id=i, style=None, overrides={}))
        if specs[n].get("outline"):                         # a footprint corrected by hand
            shapes[n] = clean(shapely.Polygon(specs[n]["outline"]))
    log.info("%d buildings in %d tiles", len(chosen), len({keys[i] for i in chosen}))

    area = shapely.union_all([box(*g.bounds) for g in shapes]).buffer(30).bounds
    if s.get("terrain"):
        area = shapely.union_all([box(*area)] + [box(*(grid.middle(k) - grid.size), *(grid.middle(k) + grid.size)) for k in wanted]).bounds
    cloud = read_points(las_files(s["clouds"]), area, {s["bld_class"], s["grnd_class"]})
    building, ground = cloud[s["bld_class"]], cloud[s["grnd_class"]]
    log.info("%d building points, %d ground points", len(building), len(ground))
    if not len(ground):
        sys.exit("wallroofer: no ground points in the selected area; check --grnd-class")
    ground_tree = cKDTree(ground[:, :2])
    building_tree = shapely.STRtree(shapely.points(building[:, :2]))
    classes = [""] * len(shapes)
    if s.get("use_source"):
        classes = use_classes(shapes, read_layer(s["use_source"], source.crs), s["use_attribute"])
    else:
        log.warning("no --use-source: styles are chosen from size and roof shape only")
    roads, highways = read_roads(s, source.crs) if s.get("road_source") else ([], [])
    road_tree, highway_tree = shapely.STRtree(roads), shapely.STRtree(highways)
    own = own_models(s["own_models"], source.crs, shapes, ids) if s.get("own_models") else []
    replaced = {i for m in own for i in m["replaces"]}

    todo = [n for n, i in enumerate(ids) if i not in replaced]
    jobs = [(shapes[n], building[building_tree.query(shapes[n], predicate="contains")]) for n in todo]
    if s["jobs"] > 1 and len(jobs) > 8:
        with ProcessPoolExecutor(s["jobs"]) as pool:
            fitted = list(pool.map(fit_job, jobs, chunksize=4))
    else:
        fitted = [fit_job(j) for j in jobs]
    log.info("roofs fitted")

    footprint_tree = shapely.STRtree(source.geometry.values)
    tiles, covered, report, pieces = {}, {}, [], []
    (out / "buildings").mkdir(parents=True, exist_ok=True)
    for n, (_, points), cells in zip(todo, jobs, fitted):
        key, shape = keys[chosen[n]], shapes[n]
        scan = models.get(hidden.get(chosen[n]))
        middle = scan.middle if scan else grid.middle(key)
        local = lambda g: shapely.transform(g, lambda c: c - middle)
        for c in cells:
            c.polygon = local(c.polygon)
            c.roof = c.roof.moved(*-middle)
        near = [local(source.geometry[i]) for i in footprint_tree.query(shape.buffer(1)) if i != chosen[n]]
        road = nearby(roads, road_tree, shape)
        highway = nearby(highways, highway_tree, shape)
        level, below = ground_level(shape, ground, ground_tree)
        terrain = surface(shape, ground, ground_tree, middle)
        file = out / "buildings" / f"{ids[n]}.json"
        spec = specs[n]
        try:
            mesh, facts = site.build(local(shape), cells, level, below, terrain, classes[n], near,
                                     local(road) if road else None, local(highway) if highway else None,
                                     spec, library, rules)
            if spec.get("extras"):
                extras.add(mesh, spec["extras"], middle, level, library)
                facts["extras"] = [e["kind"] for e in spec["extras"]]
        except Exception as e:
            raise RuntimeError(f"building {ids[n]} ({file}): {e}") from e
        save({file: json.dumps(spec, indent=1, ensure_ascii=False)})
        for k, p in enumerate(facts["parts"]):
            pieces.append((ids[n], k, shapely.transform(p.pop("shape"), lambda c: c + middle)))
        facts["edited"] = bool(spec.get("overrides") or spec.get("outline") or spec.get("extras") or spec["style"] != spec["suggested_style"])
        if scan:
            facts["scan"] = scan.name
        report.append(dict(facts, points=len(points), tile="{}_{}".format(*key)))
        total = covered.setdefault(scan.name, site.Mesh()) if scan else tiles.setdefault(key, (site.Mesh(), []))[0]
        start = len(total.v)
        total.v += mesh.v
        total.f += [tuple(i + start for i in f) for f in mesh.f]
        total.uv += mesh.uv
        total.m += mesh.m
    for m in own:
        key = keys[chosen[ids.index(m["replaces"][0])]] if m["replaces"] else grid.key(m["at"])
        if m["file"] and key in wanted:
            level = m["height"] if m["height"] is not None else ground_level(m["at"].buffer(3), ground, ground_tree)[0]
            tiles.setdefault(key, (site.Mesh(), []))[1].append((m, level))
        report += [dict(id=i, style=None, own_model=str(m["file"] or ""), tile="{}_{}".format(*key)) for i in m["replaces"]]

    manifest = grid.earlier_manifest(out / "tiles")
    for key in wanted:
        manifest["tiles"].pop("{}_{}".format(*key), None)
    for name in set(manifest["swaps"]) - set(hidden.values()):
        del manifest["swaps"][name]
    for key, (mesh, placed) in sorted(tiles.items()):
        name = f"t{key[0]:02d}_{key[1]:02d}_buildings"
        doc = Gltf(library)
        if mesh.f:
            doc.add_mesh(f"{name}-col", mesh)
        for k, (m, level) in enumerate(placed):
            x, y = np.array(m["at"].coords[0][:2]) - grid.middle(key)
            doc.add_model(m["file"], f"own_model_{k}_{m['file'].stem}", (float(x), float(y), level), m["rotation"], m["scale"])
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
    save({out / "tiles" / "manifest.json": json.dumps(manifest, indent=1),
          out / "report.json": json.dumps(report, indent=1, ensure_ascii=False)})
    qgis.write(out / "report.gpkg", report, dict(zip(ids, shapes)), pieces,
               {k: v["title"] for k, v in library.styles.items()}, source.crs)
    log.info("done in %.0f s: %s", time.time() - started, out / "tiles")


def main():
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)-7s %(message)s", stream=sys.stderr)
    s = settings(sys.argv[1:])
    try:
        run(s)
    except RuntimeError as e:
        sys.exit(f"wallroofer: {e}")


if __name__ == "__main__":
    main()
