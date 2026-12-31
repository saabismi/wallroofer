"""The landcoverer command: photos, point cloud and map data in; plants, ground, water and sports fields out."""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pyproj
import shapely

from . import __version__, mapped, project, qgis, sources
from .features import Features
from .grid import Raster
from .library import Library
from .plants import Planter
from .survey import Areas, Survey
from .tiles import Tiles, ground_map, save_picture

log = logging.getLogger("landcoverer")
USAGE = "landcoverer [options] -c <config-file> <output-directory>"
FILES = ("pointcloud", "orthophoto", "infrared", "autumn", "building_source", "sea_source", "stairs_source", "terrain_tiles", "scans", "plant_models", "library")
DEFAULTS = dict(grnd_class=2, veg_class=[3, 4, 5], low_class=[1], plants="instanced", format="gltf", water_level=0.5, forest_density=1.0, undergrowth=1.0, reeds=1.0, meadow=1.0,
                autumn_sun=[164, 12.5], leave_out=[])
NEEDED = ("pointcloud", "orthophoto", "terrain_tiles", "output_directory")


def parser():
    p = argparse.ArgumentParser("landcoverer", usage=USAGE, description="Plants, ground, water and sports fields from orthophotos and sparse lidar.")
    p.add_argument("output_directory", nargs="?", metavar="output-directory")
    p.add_argument("-v", "--version", action="version", version=f"landcoverer {__version__}")
    p.add_argument("-c", "--config", type=Path, help="TOML file; options on the command line win over it")
    g = p.add_argument_group("input")
    g.add_argument("--pointcloud", nargs="+", help="LAS or LAZ files or folders with ground and vegetation points")
    g.add_argument("--orthophoto", help="colour photo, or a folder of them")
    g.add_argument("--infrared", help="false colour photo without leaves: infrared, red, green")
    g.add_argument("--autumn", help="colour photo map from late autumn, without leaves; tells evergreens, reeds and uncut grass apart")
    g.add_argument("--autumn-sun", nargs=2, type=float, metavar=("AZIMUTH", "HEIGHT"), help="where the sun was in the autumn photo, degrees; default 164 12.5")
    g.add_argument("--building-source", help="building footprints")
    g.add_argument("--map-source", nargs="+", help="Maastotietokanta files: rock, marsh, meadows, forest types, fences, pools, barriers on paths, power lines")
    g.add_argument("--leave-out", nargs="+", metavar="THING", help=f"things that are not taken from the map: {', '.join(mapped.THINGS)}")
    g.add_argument("--sea-source", help="the sea as areas")
    g.add_argument("--stairs-source", help="list of outdoor stairs and retaining walls, the same file as in roader; nothing grows on them")
    g.add_argument("--terrain-tiles", help="roader's tiles folder; plants stand on its ground; default: the one in roader's output folder of the config file")
    g.add_argument("--features", nargs="+", help="GeoJSON files with sports fields, flower beds, piers and so on")
    g.add_argument("--scans", help="models.json with the places of scanned models; plants under a scan are kept apart so that the viewer can hide them")
    g.add_argument("--plant-models", help="folder with your own plant models; they are copied beside the tiles")
    g.add_argument("--grnd-class", type=int)
    g = p.add_argument_group("output")
    g.add_argument("--plants", choices=("instanced", "linked", "realized"), help="instanced: a list for the viewer; linked: glTF that repeats one mesh; realized: every plant as geometry")
    g.add_argument("--format", choices=("gltf", "glb"), help="for everything that is not a list; default gltf")
    g.add_argument("--library", help="folder with models, textures and species; default: the one in landcoverer")
    project.add_area_options(p)
    return p


def settings(argv, check=None):
    """Command line on top of the config file on top of the defaults. `check` names the files that must exist, if not all."""
    p = parser()
    a = vars(p.parse_args(argv))
    s = dict(DEFAULTS)
    if a["config"]:
        try:
            s.update(project.read_config(a["config"], "landcoverer", {*a, *DEFAULTS}))
        except ValueError as e:
            p.error(str(e))
    s.update({k: v for k, v in a.items() if v is not None})
    folder = s.pop("roader_output", None)
    if folder and not s.get("terrain_tiles"):
        s["terrain_tiles"] = str(Path(folder) / "tiles")
    for key in NEEDED:
        if not s.get(key):
            p.error(f"no {key.replace('_', '-')} given")
    s["map_source"] = [s["map_source"]] if isinstance(s.get("map_source"), str) else s.get("map_source") or []
    s["features"] = [s["features"]] if isinstance(s.get("features"), str) else s.get("features") or []
    s["leave_out"] = [s["leave_out"]] if isinstance(s["leave_out"], str) else s["leave_out"]
    if set(s["leave_out"]) - set(mapped.THINGS):
        p.error(f"leave-out must be some of {', '.join(mapped.THINGS)}")
    for key, path in [(k, v) for k in FILES if s.get(k) for v in (s[k] if isinstance(s[k], list) else [s[k]])] + [(k, v) for k in ("map_source", "features") for v in s[k]]:
        if (check is None or key in check) and not Path(path).exists():
            p.error(f"{key.replace('_', '-')}: {path} does not exist")
    for key, allowed in (("plants", ("instanced", "linked", "realized")), ("format", ("gltf", "glb"))):
        if s[key] not in allowed:
            p.error(f"{key} must be one of {', '.join(allowed)}")
    return s


def scan_areas(path):
    """The ground that each scan covers, from the viewer's models.json."""
    out = {}
    for name, m in json.loads(Path(path).read_text(encoding="utf-8")).get("models", {}).items() if path else ():
        f = m.get("footprint")
        if f:
            c, e, n = f["cell"], f["origin_e"], f["origin_n"]
            out[name] = shapely.union_all([shapely.box(e + a * c, n + row * c, e + b * c, n + (row + 1) * c) for row, runs in f["rows"] for a, b in runs])
    return out


def run(s):
    started = time.time()
    clock = lambda: f"({time.time() - started:.0f} s)"
    out = Path(s["output_directory"])
    grid, keys = project.open_area(s, sources.crs_of_photo(s["orthophoto"]), sources.bounds_of_photo(s["orthophoto"]))
    crs = pyproj.CRS.from_epsg(grid.epsg)
    for key in ("orthophoto", "infrared", "autumn"):
        if s.get(key):
            grid.check(s[key], sources.crs_of_photo(s[key]))
    project.check_clouds(grid, sources.files(s["pointcloud"], (".las", ".laz")))
    library = Library(s.get("library") or Path(__file__).parent / "data", s.get("plant_models"))
    features = Features(s.get("features"))
    raster = Raster(sources.bounds_of_photo(s["orthophoto"]), 1.0)
    points = sources.cloud(s["pointcloud"], raster.bounds)
    soil = points[points[:, 3] == s["grnd_class"]]
    if not len(soil):
        sys.exit("landcoverer: the point cloud has no ground points in the photo's area; check --grnd-class")
    base = sources.Ground(soil, raster)
    log.info("%d points read %s", len(points), clock())
    photo = sources.photo(s["orthophoto"], raster)
    infrared = sources.photo(s["infrared"], raster) if s.get("infrared") else (np.zeros((3, *raster.shape), "f4"), np.zeros(raster.shape, bool))
    if not s.get("infrared"):
        log.warning("no infrared photo: evergreen trees can't be told apart, all trees become deciduous")
    autumn = sources.photo(s["autumn"], raster) if s.get("autumn") else None
    terrain = sources.Terrain(s["terrain_tiles"], grid)
    buildings = sources.shapes(s.get("building_source"), raster.bounds, crs)
    maps = sources.terrain_map(s["map_source"], raster.bounds, crs) | sources.map_things(s["map_source"], raster.bounds, crs)
    features.ditches, features.cliffs = mapped.read_land(s["terrain_tiles"])
    maps["ditch"] = [d.bed for d in features.ditches]
    sea = sources.shapes(s.get("sea_source"), raster.bounds, crs)
    log.info("photos and maps read %s", clock())

    paved = terrain.paved(raster) | raster.paint(sources.stairs(s.get("stairs_source"), raster.bounds, crs))
    survey = Survey(raster.bounds, points, photo, infrared, buildings, paved, maps, sea, base, s["veg_class"], s["low_class"], autumn, s["autumn_sun"])
    del points
    features.all += mapped.Finder(maps, survey, features.all).all(s["leave_out"])
    features.level(base)
    areas = Areas(survey, out / "areas")
    planter = Planter(survey, areas, features, s["water_level"], s)
    plants = planter.all()
    log.info("%d plants: %s %s", len(plants.xy), ", ".join(f"{(plants.kind == k).sum()} {k}" for k in dict.fromkeys(plants.kind)), clock())

    data = shapely.box(*raster.bounds)
    keys = [k for k in keys if grid.box(k).intersection(data).area > 1]
    if not keys:
        sys.exit("landcoverer: no data in the selected area")
    # the sea reaches a few metres under the shore; lakes and streams lie on their own ground
    waters = [(shapely.union_all(sea).buffer(3), s["water_level"])] if len(sea) else []
    for p in maps["lake"] + maps["wide_stream"]:
        xy = np.random.default_rng(0).uniform(p.bounds[:2], p.bounds[2:], (400, 2))
        xy = xy[shapely.contains_xy(p, *xy.T)]
        if len(xy) and not (len(sea) and waters[0][0].contains(p.representative_point())):
            waters.append((p, float(np.percentile(base(xy), 60)) + 0.1))

    folder = out / "tiles"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = grid.adopt(folder / "manifest.json", dict(grid.head(), species={}, swaps={}, tiles={}))      # keeps the tiles of earlier runs on the same grid
    tiles = Tiles(folder, grid, library, features, plants, terrain, base, waters, s, scan_areas(s.get("scans")))
    covered = {}
    for key in keys:
        entry, count, _, _, swaps = tiles.write(key)
        manifest["tiles"][grid.name(key)] = entry
        for (scan, kind), found in swaps.items():
            covered.setdefault((scan, kind), []).append((key, found))
        log.info("tile %s_%s: %s %s", *key, ", ".join(f"{k} {n}" for k, n in count.items()) or "empty", clock())
    write_swaps(tiles, manifest, covered)

    fine, ground = ground_map(survey, library, features)
    save_picture(folder / "ground.png", ground)
    names, slots = library.publish(folder)
    manifest["species"].update(names)
    x0, z0 = grid.world((fine.bounds[0], fine.bounds[3]))
    manifest["ground"] = dict(map="ground.png", origin=[float(x0), float(z0)], size=[fine.shape[1] * fine.cell, fine.shape[0] * fine.cell], textures=slots)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    grid.save(folder)

    where = shapely.union_all([grid.box(k) for k in keys])
    (out / "areas").mkdir(exist_ok=True)
    keep = ("density", "height", "conifers", "species", "undergrowth", "undergrowth_species")
    for row in areas.rows:
        if row["outline"].intersects(where):
            spec = dict(id=row["id"], measured={k: row[k] for k in keep if k not in row["overrides"]}, overrides=row["overrides"])
            (out / "areas" / f"{row['id']}.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    qgis.write(out / "landcover_report.gpkg", survey, areas, plants, planter.confidence, features, where, grid.epsg)
    log.info("done in %.0f s: %s", time.time() - started, folder)


def write_swaps(tiles, manifest, covered):
    """Plants under a scan go to files of their own, one for each scan and class, so that the viewer can hide them."""
    for (scan, kind), found in covered.items():
        middle = tiles.grid.middle(found[0][0])
        plants, foot = type(found[0][1][0]).join([p for _, (p, _) in found]), np.concatenate([f for _, (_, f) in found])
        name, _ = tiles.write_plants(f"swap_{scan}_{kind}", plants, foot, middle)
        reach = float(np.linalg.norm(plants.xy - middle, axis=1).max()) + 10
        manifest["swaps"].setdefault(scan, {})[kind] = dict(file=name, pos=tiles.grid.position(found[0][0]), radius=round(reach, 1))


def main():
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)-7s %(message)s", stream=sys.stderr)
    run(settings(sys.argv[1:]))


if __name__ == "__main__":
    main()
