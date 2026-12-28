"""The roader command: road lines, orthophoto and point cloud in, road and terrain tiles out."""
import argparse
import json
import logging
import multiprocessing
import sys
import time
import tomllib
from pathlib import Path

import geopandas as gpd
import laspy
import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

from . import __version__, clean, gltf, heights, land, marks, paths, qgis, roads, shapes, stairs, tiles, yards
from .library import Library
from .photo import Photo

log = logging.getLogger("roader")
CELL = 1.2              # metres; see `thin`
FILL = 6.0              # metres; a place of this size without points is filled from the next cloud
DENSE = 1.5             # points per square metre from which a cloud is thinned
NO_GROUND = 4.0         # metres without any ground point: a roof or a bridge, not a road on the ground
LEAVE = ("surface", "playground", "pool", "allotment", "bed")      # kinds of landcoverer's drawn places
USAGE = "roader [options] -c <config-file> <output-directory>\n       roader [options] <pointcloud> <orthophoto> <road-lines> <output-directory>"


def parser():
    p = argparse.ArgumentParser("roader", usage=USAGE, description="Roads and terrain from road lines, an orthophoto and airborne lidar.")
    p.add_argument("paths", nargs="*", metavar="path", help="point cloud, orthophoto, road lines, output directory")
    p.add_argument("-v", "--version", action="version", version=f"roader {__version__}")
    p.add_argument("-c", "--config", type=Path, help="TOML file; options on the command line win over it")
    g = p.add_argument_group("input")
    g.add_argument("--road-class", help="road class attribute; default LUOKKA")
    g.add_argument("--level", help="attribute for the level at crossings: -1 below, 0 ground, 1 above; default VERSUH")
    g.add_argument("--parking-source", help="map areas for parking; they say where to look, the photo gives the shape")
    g.add_argument("--polygon-source", help="building footprints, so that roofs are not taken for paved yards, and every house gets its driveway")
    g.add_argument("--yard-source", help="yards drawn by hand, where the photo shows something newer or older; attribute surface: asphalt, gravel or none (nothing is paved there); a road that lies mostly inside gets the surface too")
    g.add_argument("--leave-source", action="append", help="sports fields, playgrounds, pools and gardens that landcoverer makes, so that they are not taken for parking or yards; can be repeated")
    g.add_argument("--no-yards", action="store_true", default=None, help="leave out driveways and yards")
    g.add_argument("--tree-source", help="point cloud with trees, so that a treetop over a road is not taken for grass")
    g.add_argument("--tree-class", type=int, action="append", help="LAS class of trees; default 3, 4 and 5")
    g.add_argument("--detail-source", action="append", help="sharp photo (pixels of 0.3 m or less) for crossings and lane markings, a file or a folder with its map sheets; can be repeated, the best first; "
                   "default: the orthophoto, if it is sharp enough")
    g.add_argument("--shade-source", action="append", help="photo of another year, whose shadows fall elsewhere: it tells what lies in the shade beside parking areas and yards; can be repeated")
    g.add_argument("--no-new-paths", action="store_true", default=None, help="only the paths of the map, none that are found in the photo")
    g.add_argument("--no-marks", action="store_true", default=None, help="leave out zebra crossings and lane markings")
    g.add_argument("--stairs-source", help="list of outdoor stairs and retaining walls; the ground is shaped to all of them, those with builder = path are drawn")
    g.add_argument("--map-source", action="append", help="Maastotietokanta file with ditches and streams, embankments and cliffs; the ground is shaped to them; can be repeated")
    g.add_argument("--sea-source", help="sea areas; the ground under them is made flat")
    g.add_argument("--grnd-class", type=int, help="LAS class of ground points; default 2")
    g.add_argument("--bld-class", type=int, help="LAS class of building points; default 6")
    g = p.add_argument_group("output")
    g.add_argument("--tile", action="append", metavar="I_J", help="build only this tile, for example 4_5, or --tile=-5_3; can be repeated")
    g.add_argument("--jobs", type=int, help="tiles built at the same time; default 1. Has no effect on Windows")
    g.add_argument("--tilesize", type=float, help="tile size in metres; default 150, or the manifest's")
    g.add_argument("--manifest", help="manifest.json of the viewer's tiles; the grid is read from it, the file is not changed")
    g.add_argument("--map-origin", nargs=2, type=float, metavar=("E", "N"), help="map coordinates of the scene origin")
    g.add_argument("--texture-area", nargs=4, type=float, metavar=("W", "S", "E", "N"),
                   help="map area that the viewer's ground texture map covers; default: the area of the orthophoto")
    g.add_argument("--library", help="folder with styles and textures; default: the ones in roader")
    return p


def settings(argv):
    """Command line on top of the config file on top of the defaults."""
    p = parser()
    a = vars(p.parse_args(argv))
    paths = a.pop("paths")
    s = dict(road_class="LUOKKA", level="VERSUH", grnd_class=2, bld_class=6, tree_class=[3, 4, 5])
    inputs = ("pointcloud", "orthophoto", "road_source")
    if a["config"]:
        try:
            conf = tomllib.loads(a["config"].read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as e:
            p.error(f"cannot read {a['config']}: {e}")
        for section, table in conf.items():
            if section not in ("input", "output"):
                p.error(f"{a['config']}: unknown section [{section}]; use [input] and [output]")
            for key, value in table.items():
                if key.replace("-", "_") not in {*a, *inputs, "output_directory"}:
                    p.error(f"{a['config']}: unknown key {key} in [{section}]")
                s[key.replace("-", "_")] = value
    s.update({k: v for k, v in a.items() if v is not None})
    if len(paths) == 4:
        s.update(zip((*inputs, "output_directory"), paths))
    elif len(paths) == 1:
        s["output_directory"] = paths[0]
    elif paths:
        p.error("give the point cloud, the orthophoto, the road lines and the output directory")
    for key in (*inputs, "output_directory"):
        if not s.get(key):
            p.error(f"no {key.replace('_', ' ')} given")
    for key in (*inputs, "parking_source", "polygon_source", "stairs_source", "sea_source", "tree_source", "detail_source", "shade_source", "map_source", "yard_source", "leave_source", "manifest", "library"):
        for path in s[key] if isinstance(s.get(key), list) else [s.get(key)]:
            if path and not Path(path).exists():
                p.error(f"{key.replace('_', '-')}: {path} does not exist")
    if s.get("manifest") and not s.get("map_origin"):
        p.error("--manifest also needs --map-origin: the scene's crs x and crs y in Blender")
    return s


class Grid:
    """The viewer's tile grid in map coordinates."""

    def __init__(self, s, bounds):
        self.grid, self.centre = np.zeros(2), np.zeros(2)
        if s.get("manifest"):
            m = json.loads(Path(s["manifest"]).read_text(encoding="utf-8"))
            self.size, self.origin = float(m["tile_size"]), np.array(s["map_origin"], float)
            self.grid, self.centre = np.array(m["grid_origin"], float), np.array(m["world_origin"], float)
        else:
            self.size = float(s.get("tilesize") or 150)
            self.origin = np.array(s.get("map_origin") or np.floor(np.array(bounds[:2]) / self.size) * self.size, float)

    def middle(self, key):
        return self.origin + self.grid + (np.array(key) + 0.5) * self.size

    def box(self, key):
        x, y = self.middle(key)
        h = self.size / 2
        return shapely.box(x - h, y - h, x + h, y + h)

    def keys(self, bounds):
        lo, hi = (np.floor((np.array(b) - self.origin - self.grid) / self.size).astype(int) for b in (bounds[:2], bounds[2:]))
        return [(int(i), int(j)) for i in range(lo[0], hi[0] + 1) for j in range(lo[1], hi[1] + 1)]

    def position(self, key):
        x, y = self.middle(key) - self.origin - self.centre
        return [float(x), 0.0, -float(y)]


def read_points(paths, classes, bounds):
    """Points of the wanted classes inside `bounds`. A cloud only fills the places where the ones listed before it have no points."""
    kept, corner = {c: [] for c in classes}, np.array(bounds[:2])
    size = tuple(int(np.ceil((bounds[k + 2] - bounds[k]) / FILL)) + 1 for k in (0, 1))
    taken = {c: np.zeros(size, bool) for c in classes}
    for path in [paths] if isinstance(paths, (str, Path)) else paths:
        path = Path(path)
        files = sorted(f for f in path.rglob("*") if f.suffix.lower() in (".las", ".laz")) if path.is_dir() else [path]
        found = {c: [] for c in classes}
        for f in files:
            with laspy.open(f) as las:
                for chunk in las.chunk_iterator(2_000_000):
                    kind = np.asarray(chunk.classification)
                    for c in classes:
                        m = kind == c
                        p = np.column_stack([np.asarray(v)[m] for v in (chunk.x, chunk.y, chunk.z)])
                        p = p[within(p, bounds)]
                        i, j = ((p[:, :2] - corner) // FILL).astype(int).T
                        found[c].append(thin(p[~taken[c][i, j]]))
        for c in classes:
            p = np.vstack(found[c]) if found[c] else np.empty((0, 3))
            kept[c].append(thin(p))
            i, j = ((p[:, :2] - corner) // FILL).astype(int).T
            taken[c][i, j] = True
            log.info("%s: %d points of class %d", path.name, len(kept[c][-1]), c)
    return {c: np.vstack(v) if v else np.empty((0, 3)) for c, v in kept.items()}


def within(p, box):
    return (p[:, 0] >= box[0]) & (p[:, 0] <= box[2]) & (p[:, 1] >= box[1]) & (p[:, 1] <= box[3])


def thin(p):
    """A dense cloud cut down to one point per CELL. A sparse one stays as it is."""
    if len(p) < 2:
        return p
    cell = np.floor(p[:, :2] / CELL).astype(np.int64)
    one = np.unique(cell[:, 0] * 10_000_000 + cell[:, 1], return_index=True)[1]
    return p[np.sort(one)] if len(p) / (len(one) * CELL**2) > DENSE else p


def read_lines(s, crs):
    """Road lines as single parts: geometry, class, level and a name that comes from the location."""
    g = gpd.read_file(s["road_source"])
    for key in ("road_class", "level"):
        if s[key] not in g:
            sys.exit(f"roader: the road lines have no attribute {s[key]}; they have {', '.join(g.columns[:-1])}")
    if g.crs is not None and crs is not None and g.crs.to_epsg() != crs.to_epsg():
        g = g.to_crs(crs)
    g = g[g.geometry.notna()].explode(index_parts=False)
    g = g[(g.geometry.geom_type == "LineString") & (g.length > 0.2)].reset_index(drop=True)
    level = np.clip(pd.to_numeric(g[s["level"]], errors="coerce").fillna(0).astype(int).values, -1, 1)
    names, seen = [], {}
    for line in g.geometry:
        n = "E{:.0f}_N{:.0f}".format(*np.floor(line.interpolate(0.5, normalized=True).coords[0]))
        seen[n] = seen.get(n, 0) + 1
        names.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    return shapely.force_2d(g.geometry.values), pd.to_numeric(g[s["road_class"]]).astype(int).values, level, names, g.crs


def write_passages(path, rows, drawn, points, where, crs):
    """The openings that roads and yards need in buildings, for the program that makes the buildings."""
    if drawn is not None and "under" in drawn:
        for i in np.flatnonzero(drawn["under"].fillna(0) > 0):
            g = shapely.force_2d(drawn.geometry.iloc[i])
            near = points[shapely.contains_xy(g.buffer(6), *points[:, :2].T), 2]
            floor = dict(floor=round(float(np.percentile(near, 10)), 2), top=round(float(np.percentile(near, 90)), 2)) if len(near) else {}
            rows.append((g, dict(kind="passage", name=str(drawn["name"].iloc[i]) if "name" in drawn else f"opening {i}", clear=float(drawn["under"].iloc[i]), source="drawn by hand", **floor)))
    rows = [(g, f) for g, f in rows if g.intersects(where)]
    path.unlink(missing_ok=True)
    if rows:
        gpd.GeoDataFrame([f for _, f in rows], geometry=[g for g, _ in rows], crs=crs).to_file(path, driver="GeoJSON", engine="pyogrio")
        log.info("%d passages through buildings: %s", sum(f["kind"] == "passage" for _, f in rows), path)


def find_lots(s, photo, network, library, built, specs, crs, drawn=None, leave=None, only=None):
    """Parking areas with their surface, after the changes made by hand."""
    known = shapely.Polygon()
    if s.get("parking_source"):
        known = shapes.polygons(shapely.union_all(gpd.read_file(s["parking_source"]).to_crs(crs).geometry.values))
    everything = [network.pieces(c) for c in network.chains]
    paved = shapes.polygons(shapely.union_all([network.outline(c, m) for c, m in zip(network.chains, everything)]))
    lanes = shapes.polygons(shapely.union_all([network.outline(c, m) for c, m in zip(network.chains, everything) if c.kind == "car"]))
    fast = network.highways()
    if not fast.is_empty:
        paved, lanes = (shapes.polygons(g.difference(fast)) for g in (paved, lanes))
        beside = shapes.polygons(fast.buffer(shapes.APART))
        built = built | photo.paint(beside)
    lots = shapes.parking(photo, paved, lanes, built, known)
    if not fast.is_empty:
        lots = [(shapes.opened(shapes.polygons(g.difference(beside)), 1.0) if g.intersects(beside) else g, facts) for g, facts in lots]
    walls = shapes.polygons(shapely.union_all([paved, *([] if photo.roofs is None else [photo.roofs])]))
    kept = shapely.union_all([*([] if photo.strips is None else [photo.strips]), *([] if fast.is_empty else [beside])])
    lots = [(q, dict(facts)) for g, facts in lots for q in shapely.get_parts(shapes.calm(g, walls, kept)) if q.area > 8]
    lots, network.bays = clean.everything(photo, lots, lanes, shapely.union_all([walls, *([] if fast.is_empty else [beside])]), only, network.dead_ends())
    if drawn is not None:                                         # a yard drawn by hand replaces what the photo shows there
        by_hand = shapely.union_all(shapely.force_2d(drawn.geometry.values))
        lots = [(g if g.disjoint(by_hand) else shapes.opened(shapes.polygons(g.difference(by_hand)), 1.5), facts) for g, facts in lots]
    if leave is not None:                                         # sports fields look like lots; what sticks out of them is their edge
        beside = leave.buffer(4)
        lots = [(g if g.disjoint(leave) else shapes.opened(shapes.polygons(g.difference(beside)), 2.5), facts) for g, facts in lots if g.intersection(leave).area < 0.5 * g.area]
    return described([(g, facts) for g, facts in lots if not g.is_empty], photo, library, specs)


def left_alone(s, crs):
    """Places that another program makes: sports fields, playgrounds, pools and gardens."""
    places = [gpd.read_file(f).to_crs(crs) for f in np.atleast_1d(s.get("leave_source") or []).tolist()]
    places = [t[t["kind"].isin(LEAVE)] if "kind" in t else t for t in places]
    found = [shapely.force_2d(g) for t in places for g in t.geometry if g is not None and g.geom_type in ("Polygon", "MultiPolygon")]
    return shapes.polygons(shapely.union_all(shapely.make_valid(found))) if found else None


def described(areas, photo, library, specs):
    """Name, surface and the changes made by hand for parking areas and yards."""
    rng, out = np.random.default_rng(0), []
    kind = next(k for k, v in library.styles.items() if v["kind"] == "lot")
    for g, facts in areas:
        name = "{}{:.0f}_N{:.0f}".format("Y" if "yard" in facts else "P", *np.floor(g.centroid.coords[0]))
        spec = specs.setdefault(name, dict(id=name, style=kind, overrides={}))
        hand = spec.get("overrides", {})
        if hand.get("skip"):
            continue
        if hand.get("outline"):
            g = shapes.polygons(shapely.Polygon(hand["outline"]))
        style = dict(library.style(spec.get("style") or kind, {k: v for k, v in hand.items() if k == "surface"}), changed=set(hand))
        at = rng.uniform(g.bounds[:2], g.bounds[2:], (4000, 2))
        surface = facts.pop("drawn", None)
        surface = (surface, 0.95, "drawn by hand", None) if surface else roads.surface_of(photo, at[shapely.contains_xy(g, *at.T)], style)
        facts.update(id=name, surface=surface, edited=bool(hand))
        out.append((g, facts))
    return out


def side_by_side(make, keys, jobs):
    """Results of make(key) for all keys. Several processes only where they can share the memory (not on Windows)."""
    if (jobs or 1) < 2 or len(keys) < 4 or "fork" not in multiprocessing.get_all_start_methods():
        yield from map(make, keys)
        return
    yield make(keys[0])                                           # writes the shared textures
    _work.append(make)
    with multiprocessing.get_context("fork").Pool(jobs) as pool:
        yield from pool.imap(_do, keys[1:], chunksize=2)
    _work.pop()


_work = []                # a function can't be sent to another process, but a copied process already has it


def _do(key):
    return _work[-1](key)


def run(s):
    started = time.time()
    out = Path(s["output_directory"])
    library = Library(s.get("library") or Path(__file__).parent / "data")
    photo = Photo(s["orthophoto"])
    lines, classes, levels, names, crs = read_lines(s, photo.crs)
    unknown = sorted(set(map(str, classes)) - set(library.by_class))
    if unknown:
        log.warning("no style lists road class %s; these roads are left out", ", ".join(unknown))
        keep = np.array([str(c) in library.by_class for c in classes])
        lines, classes, levels, names = lines[keep], classes[keep], levels[keep], [n for n, k in zip(names, keep) if k]
    x0, y0, x1, y1 = photo.bounds
    cloud = read_points(s["pointcloud"], {s["grnd_class"], s["bld_class"]}, (x0 - 60, y0 - 60, x1 + 60, y1 + 60))
    points = cloud[s["grnd_class"]]
    if not len(points):
        sys.exit("roader: the point cloud has no ground points; check --grnd-class")
    area = shapely.box(*photo.bounds).intersection(shapely.box(*points[:, :2].min(0), *points[:, :2].max(0)))
    log.info("%d road lines, %d ground points", len(lines), len(points))

    built, prints = [], ()
    if s.get("polygon_source"):
        prints = gpd.read_file(s["polygon_source"]).to_crs(crs).geometry.values
        built.append(shapely.union_all(shapely.buffer(shapely.make_valid(prints), 0.7, join_style="mitre")))
    buildings = shapes.polygons(shapely.union_all(built)) if built else shapely.Polygon()

    specs = roads.read_specs(out / "roads")
    network = roads.Roads(lines, classes, levels, names, library, photo, points, specs)
    known = [gpd.read_file(s["parking_source"]).to_crs(crs).union_all()] if s.get("parking_source") else []
    ground = photo.dots(points[:, :2])
    built = shapes.roofs(photo.paint(buildings), photo.dots(cloud[s["bld_class"]][:, :2]), ground)
    photo.roofs = shapes.polygons(buildings.union(shapes.traced(photo, built & ~photo.paint(buildings.buffer(1)), 0.8)))
    network.learn(built, photo.paint(shapely.union_all(known)) if known else np.zeros_like(built))
    photo.rule_out(built, ~shapes.grown(ground, NO_GROUND))
    trees = np.zeros_like(built)
    if s.get("tree_source"):
        found = read_points(s["tree_source"], set(np.atleast_1d(s["tree_class"]).tolist()), photo.bounds)
        trees = shapes.grown(photo.dots(np.vstack(list(found.values()))[:, :2]), 1.4)
    if not s.get("no_new_paths"):
        more = paths.added(network, photo, photo.paint(shapely.union_all(known)) if known else np.zeros_like(built), built, trees)
        if more:
            log.info("%d paths found in the photo that the map leaves out", sum(n.startswith(paths.MARK) for n in more[3]))
            lines, classes, levels, names = more
            network = roads.Roads(lines, classes, levels, names, library, photo, points, specs)
    network.through(buildings)
    network.measure()
    photo.slopes(points)
    photo.doubt()                                                 # only for lots and yards; the edges of the roads are measured by now
    if s.get("shade_source"):
        photo.see_through(np.atleast_1d(s["shade_source"]).tolist())
        photo.rule_out(built, ~shapes.grown(ground, NO_GROUND))
    network.surfaces()
    log.info("road edges measured (%.0f s)", time.time() - started)
    network.crossings()
    flights = stairs.read(s["stairs_source"], crs) if s.get("stairs_source") else ([], [])
    tree = cKDTree(points[:, :2])
    stairs.finish(stairs.settle(flights[0], points, tree), points, tree, prints, room=True)
    network.rise(points, flights[0])
    network.fields()
    through = network.passages(buildings)
    drawn = gpd.read_file(s["yard_source"]).to_crs(crs) if s.get("yard_source") and not s.get("no_yards") else None
    if drawn is not None:
        network.drawn_surfaces(drawn)
        photo.hard[photo.paint(shapely.union_all(shapely.force_2d(drawn.geometry.values[drawn["surface"] == "none"])))] = -1       # no asphalt, whatever the photo shows
    leave = left_alone(s, crs)
    grid = Grid(s, photo.bounds)
    try:
        chosen = [tuple(int(v) for v in t.split("_")) for t in s.get("tile") or ()]
    except ValueError:
        sys.exit("roader: write a tile as column_row, for example --tile 4_5 or --tile=-5_3")
    only = shapely.union_all([grid.box(k) for k in chosen]).buffer(grid.size / 4) if chosen else None       # where parking lots get their shape and spots
    lots = find_lots(s, photo, network, library, built, specs, crs, drawn, leave, only)
    log.info("%d parking areas and yards, %d bridges (%.0f s)", len(lots), len(network.bridges), time.time() - started)
    if s.get("tree_source"):
        photo.covered = trees | photo.covered
    detail = None if s.get("no_marks") else marks.Detail(np.atleast_1d(s.get("detail_source") or s["orthophoto"]).tolist())
    if detail and not detail.sharp():
        log.warning("the photo is too coarse for crossings and lane markings: give one with pixels of %.1f m or less as --detail-source", marks.PIXEL)
        detail = None
    plan = tiles.Plan(network, lots, detail, flights, only)
    if s.get("stairs_source"):
        log.info("%d staircases and %d retaining walls", *map(len, flights))
    if s.get("polygon_source") and not s.get("no_yards"):
        found = described(yards.find(photo, shapely.get_parts(shapes.polygons(shapely.union_all(shapely.make_valid(prints)))), plan, built, drawn, leave, network.highways()), photo, library, specs)
        plan.add(found)
        lots += found
        log.info("%d yards and driveways (%.0f s)", len(found), time.time() - started)
    log.info("%d islands, %d zebra crossings (%.0f s)", len(plan.island_rows), sum(r[0] == "zebra crossing" for r in plan.mark_rows), time.time() - started)

    keys = [k for k in chosen or grid.keys(area.bounds) if grid.box(k).intersection(area).area > 1]
    x, y = grid.middle((0, 0)) - grid.size / 2
    seen = set(map(tuple, np.unique(np.floor((points[:, :2] - (x, y)) / grid.size).astype(int), axis=0).tolist()))
    sea = shapes.polygons(shapely.force_2d(gpd.read_file(s["sea_source"]).to_crs(crs).union_all())) if s.get("sea_source") else None
    if sea is None:
        keys = [k for k in keys if k in seen]                     # nothing is built on the open sea
    if not keys:
        sys.exit("roader: no data in the selected area")
    if s.get("map_source"):
        found = land.read(s["map_source"], crs, area)
        if found:
            plan.shape(found, heights.nearby(points, tree), buildings, shapely.Polygon() if sea is None else sea)
    x0, y0, x1, y1 = s.get("texture_area") or photo.bounds
    over = lambda at: np.column_stack(((at[:, 0] - x0) / (x1 - x0), (y1 - at[:, 1]) / (y1 - y0)))
    folder = out / "tiles"
    folder.mkdir(parents=True, exist_ok=True)
    empty = dict(tile_size=grid.size, world_origin=grid.centre.tolist(), grid_origin=grid.grid.tolist(), map_origin=grid.origin.tolist(), tiles={})
    manifest = empty
    if (folder / "manifest.json").exists():                       # keep the tiles of earlier runs on the same grid
        old = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        manifest = old if all(np.allclose(old.get(k, np.nan), empty[k]) for k in empty if k != "tiles") else empty
    checks = {}

    def make(key):
        box = grid.box(key).intersection(area)
        ground = heights.Ground(points, box.bounds, tree=tree, sea=sea)
        files, terrain, result = tiles.build(plan, ground, box)
        name, middle = "t{:02d}_{:02d}".format(*key), grid.middle(key)
        entry = dict(pos=grid.position(key), files={}, bounds={})
        for kind, mesh in {**files, "terrain": terrain}.items():
            path = folder / f"{name}_{kind}.gltf"
            if not mesh.parts:
                for p in (path, path.with_suffix(".bin")):
                    p.unlink(missing_ok=True)
                continue
            if kind == "terrain":
                library.materials.setdefault("ground", dict(width_m=1, height_m=1))
            entry["bounds"][kind] = gltf.write(path, f"{name}_{kind}-col", mesh, library, middle, over if kind == "terrain" else None)
            entry["files"][kind] = path.name
        return key, entry, result, ", ".join(f"{k} {m.triangles()}" for k, m in {**files, "terrain": terrain}.items())

    for key, entry, result, size in side_by_side(make, keys, s.get("jobs")):
        checks["{}_{}".format(*key)] = result
        manifest["tiles"]["{}_{}".format(*key)] = entry
        if result["above"]:
            log.warning("tile %s_%s: terrain is above the road at %d of %d places, at most %.2f m", *key, result["above"], result["points"], result["worst"])
        log.info("tile %s_%s: %s (%.0f s)", *key, size, time.time() - started)
    where = shapely.union_all([grid.box(k) for k in keys])
    (out / "roads").mkdir(exist_ok=True)
    chosen = {names[i] for i in np.flatnonzero(shapely.intersects(lines, where))} | {f["id"] for g, f in lots if g.intersects(where)}
    gltf.save({folder / "manifest.json": json.dumps(manifest, indent=1), folder / "land.json": json.dumps(land.as_text(plan.shaped), separators=(",", ":")), out / "checks.json": json.dumps(checks, indent=1),
               **{out / "roads" / f"{i}.json": json.dumps(specs[i], indent=1, ensure_ascii=False) for i in sorted(chosen)}})
    if s.get("polygon_source"):
        write_passages(out / "passages.geojson", through, drawn, points, where, crs)
    qgis.write(out / "roads_report.gpkg", network, lots, plan, chosen, where, crs)
    worst = sum(c["above"] for c in checks.values())
    log.info("check: terrain stands above a road at %d of %d places", worst, sum(c["points"] for c in checks.values()))
    log.info("done in %.0f s: %s", time.time() - started, folder)


def main():
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)-7s %(message)s", stream=sys.stderr)
    run(settings(sys.argv[1:]))


if __name__ == "__main__":
    main()
