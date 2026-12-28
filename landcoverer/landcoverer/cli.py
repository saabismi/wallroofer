"""The landcoverer command: photos, point cloud and map data in; plants, ground, water and sports fields out."""
import argparse
import json
import logging
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import shapely

from . import __version__, mapped, qgis, sources
from .features import Features
from .grid import Grid, Raster
from .library import Library
from .plants import Planter
from .survey import Areas, Survey
from .tiles import Tiles, ground_map, save_picture

log = logging.getLogger("landcoverer")
USAGE = "landcoverer [options] -c <config-file> <output-directory>"
FILES = ("pointcloud", "orthophoto", "infrared", "autumn", "building_source", "sea_source", "stairs_source", "terrain_tiles", "scans", "viewer_species", "manifest", "library")
DEFAULTS = dict(grnd_class=2, veg_class=[3, 4, 5], low_class=[1], plants="instanced", format="gltf", water_level=0.5, forest_density=1.0, undergrowth=1.0, reeds=1.0, meadow=1.0,
                viewer_path="res://tiles/species/", autumn_sun=[164, 12.5], leave_out=[])
NEEDED = ("pointcloud", "orthophoto", "terrain_tiles", "manifest", "map_origin", "output_directory")


def parser():
    p = argparse.ArgumentParser("landcoverer", usage=USAGE, description="Plants, ground, water and sports fields from orthophotos and sparse lidar.")
    p.add_argument("output_directory", nargs="?", metavar="output-directory")
    p.add_argument("-v", "--version", action="version", version=f"landcoverer {__version__}")
    p.add_argument("-c", "--config", type=Path, help="TOML file; options on the command line win over it")
    g = p.add_argument_group("input")
    g.add_argument("--pointcloud", help="LAS or LAZ file or folder with ground and vegetation points")
    g.add_argument("--orthophoto", help="colour photo, or a folder of them")
    g.add_argument("--infrared", help="false colour photo without leaves: infrared, red, green")
    g.add_argument("--autumn", help="colour photo map from late autumn, without leaves; tells evergreens, reeds and uncut grass apart")
    g.add_argument("--autumn-sun", nargs=2, type=float, metavar=("AZIMUTH", "HEIGHT"), help="where the sun was in the autumn photo, degrees; default 164 12.5")
    g.add_argument("--building-source", help="building footprints")
    g.add_argument("--map-source", nargs="+", help="Maastotietokanta files: rock, marsh, meadows, forest types, fences, pools, barriers on paths, power lines")
    g.add_argument("--leave-out", nargs="+", metavar="THING", help=f"things that are not taken from the map: {', '.join(mapped.THINGS)}")
    g.add_argument("--sea-source", help="the sea as areas")
    g.add_argument("--stairs-source", help="list of outdoor stairs and retaining walls, the same file as in roader; nothing grows on them")
    g.add_argument("--terrain-tiles", help="roader's tiles folder; plants stand on its ground")
    g.add_argument("--features", nargs="+", help="GeoJSON files with sports fields, flower beds, piers and so on")
    g.add_argument("--scans", help="the viewer's models.json; plants under a scan are kept apart so that the viewer can hide them")
    g.add_argument("--viewer-species", help="the viewer's tiles/species folder with its own plant models")
    g.add_argument("--grnd-class", type=int)
    g = p.add_argument_group("output")
    g.add_argument("--tile", action="append", metavar="I_J", help="build only this tile, for example 10_7; can be repeated")
    g.add_argument("--manifest", help="manifest.json of the viewer's tiles; the grid is read from it, the file is not changed")
    g.add_argument("--map-origin", nargs=2, type=float, metavar=("E", "N"), help="map coordinates of the scene origin")
    g.add_argument("--plants", choices=("instanced", "linked", "realized"), help="instanced: a list for the viewer; linked: glTF that repeats one mesh; realized: every plant as geometry")
    g.add_argument("--format", choices=("gltf", "glb"), help="for everything that is not a list; default gltf")
    g.add_argument("--library", help="folder with models, textures and species; default: the one in landcoverer")
    return p


def settings(argv, check=None):
    """Command line on top of the config file on top of the defaults. `check` names the files that must exist, if not all."""
    p = parser()
    a = vars(p.parse_args(argv))
    s = dict(DEFAULTS)
    if a["config"]:
        try:
            conf = tomllib.loads(a["config"].read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as e:
            p.error(f"cannot read {a['config']}: {e}")
        for section, table in conf.items():
            if section not in ("input", "output", "amounts"):
                p.error(f"{a['config']}: unknown section [{section}]; use [input], [output] and [amounts]")
            for key, value in table.items():
                if key.replace("-", "_") not in {*a, *DEFAULTS}:
                    p.error(f"{a['config']}: unknown key {key} in [{section}]")
                s[key.replace("-", "_")] = value
    s.update({k: v for k, v in a.items() if v is not None})
    for key in NEEDED:
        if not s.get(key):
            p.error(f"no {key.replace('_', '-')} given")
    s["map_source"] = [s["map_source"]] if isinstance(s.get("map_source"), str) else s.get("map_source") or []
    s["features"] = [s["features"]] if isinstance(s.get("features"), str) else s.get("features") or []
    s["leave_out"] = [s["leave_out"]] if isinstance(s["leave_out"], str) else s["leave_out"]
    if set(s["leave_out"]) - set(mapped.THINGS):
        p.error(f"leave-out must be some of {', '.join(mapped.THINGS)}")
    for key, path in [(k, s[k]) for k in FILES if s.get(k)] + [(k, v) for k in ("map_source", "features") for v in s[k]]:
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
    grid = Grid(s["manifest"], s["map_origin"])
    library = Library(s.get("library") or Path(__file__).parent / "data", s.get("viewer_species"), s["viewer_path"])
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
    buildings = sources.shapes(s.get("building_source"), raster.bounds)
    maps = sources.terrain_map(s["map_source"], raster.bounds) | sources.map_things(s["map_source"], raster.bounds)
    features.ditches, features.cliffs = mapped.read_land(s["terrain_tiles"])
    maps["ditch"] = [d.bed for d in features.ditches]
    sea = sources.shapes(s.get("sea_source"), raster.bounds)
    log.info("photos and maps read %s", clock())

    paved = terrain.paved(raster) | raster.paint(sources.stairs(s.get("stairs_source"), raster.bounds))
    survey = Survey(raster.bounds, points, photo, infrared, buildings, paved, maps, sea, base, s["veg_class"], s["low_class"], autumn, s["autumn_sun"])
    del points
    features.all += mapped.Finder(maps, survey, features.all).all(s["leave_out"])
    features.level(base)
    areas = Areas(survey, out / "areas")
    planter = Planter(survey, areas, features, s["water_level"], s)
    plants = planter.all()
    log.info("%d plants: %s %s", len(plants.xy), ", ".join(f"{(plants.kind == k).sum()} {k}" for k in dict.fromkeys(plants.kind)), clock())

    data = shapely.box(*raster.bounds)
    try:
        keys = [tuple(int(v) for v in t.split("_")) for t in s.get("tile") or ()] or grid.keys(raster.bounds)
    except ValueError:
        sys.exit("landcoverer: write a tile as column_row, for example --tile 10_7")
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
    empty = dict(tile_size=grid.size, world_origin=grid.centre.tolist(), grid_origin=grid.grid.tolist(), map_origin=grid.origin.tolist(), species={}, swaps={}, tiles={})
    manifest = empty
    if (folder / "manifest.json").exists():                       # keep the tiles of earlier runs on the same grid
        old = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        manifest = {**empty, **old} if all(np.allclose(old.get(k, np.nan), empty[k]) for k in ("tile_size", "world_origin", "grid_origin", "map_origin")) else empty
    tiles = Tiles(folder, grid, library, features, plants, terrain, base, waters, s, scan_areas(s.get("scans")))
    covered = {}
    for key in keys:
        entry, count, _, _, swaps = tiles.write(key)
        manifest["tiles"]["{}_{}".format(*key)] = entry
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

    where = shapely.union_all([grid.box(k) for k in keys])
    (out / "areas").mkdir(exist_ok=True)
    keep = ("density", "height", "conifers", "species", "undergrowth", "undergrowth_species")
    for row in areas.rows:
        if row["outline"].intersects(where):
            spec = dict(id=row["id"], measured={k: row[k] for k in keep if k not in row["overrides"]}, overrides=row["overrides"])
            (out / "areas" / f"{row['id']}.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    qgis.write(out / "landcover_report.gpkg", survey, areas, plants, planter.confidence, features, where)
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
