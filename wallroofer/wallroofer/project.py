"""What the three programs share: the config file, and the area file with the projection, the tiles and the 3D origin.

roader, landcoverer and wallroofer each have a copy of this file. Change all three together; a test compares them.
"""
import json
import os
import tomllib
import warnings
from pathlib import Path

import numpy as np
import pyproj
import shapely

VERSION, TILE_SIZE = 1, 200
# Every source is named once in [data]; this is what each program calls it.
DATA = {
    "point-cloud": dict(roader="pointcloud", landcoverer="pointcloud", wallroofer="clouds"),
    "orthophoto": dict(roader="orthophoto", landcoverer="orthophoto"),
    "sharp-photo": dict(roader="detail_source"),
    "other-photos": dict(roader="shade_source"),
    "infrared-photo": dict(landcoverer="infrared"),
    "autumn-photo": dict(landcoverer="autumn"),
    "buildings": dict(roader="polygon_source", landcoverer="building_source", wallroofer="polygon_source"),
    "building-use": dict(wallroofer="use_source"),
    "doors": dict(wallroofer="door_source"),
    "passages": dict(wallroofer="passage_source"),
    "roads": dict(roader="road_source", wallroofer="road_source"),
    "parking": dict(roader="parking_source"),
    "map": dict(roader="map_source", landcoverer="map_source"),
    "sea": dict(roader="sea_source", landcoverer="sea_source"),
    "stairs": dict(roader="stairs_source", landcoverer="stairs_source", wallroofer="stairs_source"),
    "yards": dict(roader="yard_source"),
    "features": dict(roader="leave_source", landcoverer="features"),
    "plant-models": dict(landcoverer="plant_models"),
    "scans": dict(landcoverer="scans", wallroofer="scans"),
    "own-models": dict(wallroofer="own_model"),
}
FIELDS = {
    "road-class": dict(roader="road_class", wallroofer="road_attribute"),
    "road-level": dict(roader="level"),
    "building-id": dict(wallroofer="id_attribute"),
    "building-use": dict(wallroofer="use_attribute"),
    "building-purpose": dict(wallroofer="purpose_attribute"),
    "building-year": dict(wallroofer="year_attribute"),
    "building-floors": dict(wallroofer="floors_attribute"),
}
POINT_CLASSES = {
    "ground": dict(roader="grnd_class", landcoverer="grnd_class", wallroofer="grnd_class"),
    "building": dict(roader="bld_class", wallroofer="bld_class"),
    "trees": dict(roader="tree_class", landcoverer="veg_class"),
    "low-plants": dict(landcoverer="low_class"),
}
AREA = {"area-file": "area_file", "extent": "extent", "tile-size": "tile_size", "epsg": "epsg", "origin": "origin"}
SHARED = {"data": DATA, "fields": FIELDS, "point-classes": POINT_CLASSES}
PROGRAMS = ("roader", "landcoverer", "wallroofer")


def add_area_options(p):
    g = p.add_argument_group("area and tiles")
    g.add_argument("--area-file", metavar="FILE", help="the area file, which the programs write: projection, tile size, 3D origin and list of tiles. "
                   "Give all three programs the same one; default: area.json in the output directory")
    g.add_argument("--extent", nargs=4, type=float, metavar=("W", "S", "E", "N"),
                   help="build every tile that this area touches, and add those tiles to the area file; in metres, or in degrees of longitude and latitude. "
                        "Default: the tiles of the area file, or in a new one the area of the data")
    g.add_argument("--tile", action="append", metavar="E_N", help="build only this tile, named by its south-west corner in hundreds of metres, for example 3792_66738; can be repeated")
    g.add_argument("--tile-size", type=float, help=f"metres; only for a new area file; default {TILE_SIZE}")
    g.add_argument("--epsg", type=int, help="projection as an EPSG code, in metres; only for a new area file; default: that of the data if it is UTM, else the UTM zone in the middle of the area")
    g.add_argument("--origin", nargs=2, type=float, metavar=("E", "N"), help="map point at 0, 0 in the 3D scene; only for a new area file; default: a tile corner in the middle of the area")


def read_config(path, program, known):
    """The settings of one program from the shared config file, under the program's own names.

    known: the names of the program's own options. Its section can have those, and any source, field or point class again
    to use other data than the rest. Raises ValueError for anything that nobody reads.
    """
    try:
        conf = tomllib.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise ValueError(f"cannot read {path}: {e}") from e
    if "input" in conf:
        raise ValueError(f"{path} is a config file of the old kind, with [input]. There is now one file for all three programs, see docs/usage.md")
    for name, table in conf.items():
        if not isinstance(table, dict):
            raise ValueError(f"{path}: {name} has to be inside a section, for example under [data]")
        if name not in (*SHARED, *PROGRAMS, "area", "output"):
            raise ValueError(f"{path}: unknown section [{name}]; there are [area], [data], [fields], [point-classes], [output] and one for each program")
    s = {}
    for section, names in SHARED.items():
        for key, value in conf.get(section, {}).items():
            if key not in names:
                raise ValueError(f"{path}: unknown key {key} in [{section}]; there are {', '.join(names)}")
            if program in names[key]:
                s[names[key][program]] = value
    for key, value in conf.get("area", {}).items():
        if key not in AREA:
            raise ValueError(f"{path}: unknown key {key} in [area]; there are {', '.join(AREA)}")
        s[AREA[key]] = value
    folders = conf.get("output", {})
    for key in folders:
        if key not in PROGRAMS:
            raise ValueError(f"{path}: unknown key {key} in [output]; there are {', '.join(PROGRAMS)}")
    if program in folders:
        s["output_directory"] = folders[program]
    if "roader" in folders and program != "roader":             # what one program makes, the next ones read from its output folder
        s["roader_output"] = folders["roader"]
    own = {k: v for k, v in conf.get(program, {}).items() if not isinstance(v, dict) or k not in SHARED}
    for section, names in SHARED.items():                       # [roader.point-classes] and so on
        for key, value in conf.get(program, {}).get(section, {}).items() if isinstance(conf.get(program, {}).get(section), dict) else ():
            if program not in names.get(key, {}):
                raise ValueError(f"{path}: {program} does not read {key} in [{program}.{section}]")
            s[names[key][program]] = value
    for key, value in own.items():
        if program in DATA.get(key, {}):
            s[DATA[key][program]] = value
        elif key.replace("-", "_") in known:
            s[key.replace("-", "_")] = value
        else:
            raise ValueError(f"{path}: unknown key {key} in [{program}]")
    return s


def unit_of(size):
    """Metres in one step of the numbers in a tile's name: 100, or less if the corners would not be whole numbers."""
    if size < 1 or size != int(size):
        raise SystemExit(f"the tile size has to be whole metres, not {size:g}")
    return next(u for u in (100, 10, 1) if int(size) % u == 0)


def same_projection(a, b):
    """Whether two projections put a point in the same place to within a metre. Heights and names don't matter: EPSG:3067 is UTM zone 35."""
    def plain(crs):
        crs = pyproj.CRS.from_user_input(crs)
        crs = crs.sub_crs_list[0] if crs.is_compound else crs
        crs = crs.source_crs if crs.is_bound else crs
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = crs.to_dict()
        for key in ("datum", "ellps", "towgs84", "type", "no_defs", "vunits", "geoidgrids"):
            d.pop(key, None)
        return d or crs.to_wkt()
    return plain(a) == plain(b)


def usual_epsg(crs, extent):
    """The data's own projection if it is a UTM one, else the UTM zone in the middle of the area."""
    if crs is not None:
        crs = pyproj.CRS.from_user_input(crs)
        flat = crs.sub_crs_list[0] if crs.is_compound else crs
        if flat.utm_zone or (flat.is_projected and any(same_projection(flat, 32600 + z) for z in range(1, 61))):
            code = flat.to_epsg()
            if code:
                return code
    if degrees(extent):
        lon, lat = (extent[0] + extent[2]) / 2, (extent[1] + extent[3]) / 2
    elif crs is not None:
        lon, lat = pyproj.Transformer.from_crs(crs, 4326, always_xy=True).transform((extent[0] + extent[2]) / 2, (extent[1] + extent[3]) / 2)
    else:
        raise SystemExit("the data does not say which projection it is in: give it with --epsg, or as epsg in [area]")
    zone = min(60, int((lon + 180) // 6) + 1)
    if 28 <= zone <= 38 and 34 < lat < 84:                       # Europe: ETRS89, elsewhere WGS 84
        return 25800 + zone
    return (32600 if lat >= 0 else 32700) + zone


def degrees(extent):
    return max(abs(extent[0]), abs(extent[2])) <= 180 and max(abs(extent[1]), abs(extent[3])) <= 90


class Area:
    """The tile grid of a project, and the file that keeps it.

    A tile's key is (east, north) of its south-west corner in units of 100 m, and its name is the two with a line between:
    3792_66738 begins at E 379200, N 6673800. The projection, the tile size and the 3D origin never change once the file is there.
    """

    def __init__(self, epsg, size, origin, tiles=(), path=None):
        self.epsg, self.size, self.origin = int(epsg), int(size), np.array(origin, float)
        self.unit = unit_of(size)
        self.step = self.size // self.unit
        self.tiles, self.path = set(tiles), path

    # Keys and places

    def of(self, xy):
        """Keys of the tiles that points lie in, as rows of whole numbers."""
        return np.floor(np.asarray(xy, float)[..., :2] / self.size).astype(int) * self.step

    def key(self, geometry):
        """The tile that the middle of a shape's bounds lies in."""
        x0, y0, x1, y1 = geometry.bounds
        return tuple(self.of([(x0 + x1) / 2, (y0 + y1) / 2]).tolist())

    def middle(self, key):
        return np.array(key, float) * self.unit + self.size / 2

    def box(self, key):
        x, y = np.array(key) * float(self.unit)
        return shapely.box(x, y, x + self.size, y + self.size)

    def keys(self, bounds):
        """The tiles that a box touches, from west to east. A tile that it only borders is not one of them."""
        (i0, j0), (i1, j1) = self.of(np.array(bounds[:2]) + 0.01), self.of(np.array(bounds[2:]) - 0.01)
        return [(i, j) for i in range(int(i0), int(i1) + 1, self.step) for j in range(int(j0), int(j1) + 1, self.step)]

    def world(self, xy):
        """x and z in the 3D scene."""
        return (np.asarray(xy, float) - self.origin) * (1, -1)

    def viewer(self, point):
        x, z = self.world(point)
        return [float(x), 0.0, float(z)]

    def position(self, key):
        return self.viewer(self.middle(key))

    @staticmethod
    def name(key):
        return "{}_{}".format(*key)

    def parse(self, names):
        """Keys from names like 3792_66738."""
        out = []
        for name in names:
            try:
                key = tuple(int(v) for v in name.split("_"))
                i, j = key
            except ValueError:
                raise SystemExit(f"{name} is not a tile: write the south-west corner like 3792_66738") from None
            if i % self.step or j % self.step:
                raise SystemExit(f"there is no tile {name}: tiles are {self.size} m wide, the one at that place is {self.name((i - i % self.step, j - j % self.step))}")
            out.append(key)
        return out

    # The file

    def head(self):
        return dict(version=VERSION, epsg=self.epsg, tile_size=self.size, origin=self.origin.tolist())

    def fits(self, other):
        """Whether a manifest or another area file has the same grid."""
        try:
            return int(other["epsg"]) == self.epsg and float(other["tile_size"]) == self.size and np.allclose(other["origin"], self.origin, rtol=0, atol=1e-6)
        except (KeyError, TypeError, ValueError):
            return False

    def text(self):
        head = json.dumps(self.head())[1:-1]
        rows = {}
        for i, j in sorted(self.tiles):
            rows.setdefault(i, []).append(json.dumps(self.name((i, j))))
        return "{" + head + ',\n "tiles": [\n  ' + ",\n  ".join(", ".join(r) for r in rows.values()) + "\n ]}\n"

    def save(self, copy_to=None):
        """Write the area file, and a copy into a tiles folder, so that a viewer gets it with the tiles."""
        if self.path and self.path.exists():                     # another program may have added tiles meanwhile
            now = json.loads(self.path.read_text(encoding="utf-8"))
            if not self.fits(now):
                raise SystemExit(f"{self.path} was changed during the run and now has another grid")
            self.tiles |= {tuple(map(int, t.split("_"))) for t in now["tiles"]}
        for path in (self.path, Path(copy_to) / "area.json" if copy_to else None):
            if path and not (path.exists() and path.read_text(encoding="utf-8") == self.text()):
                path.parent.mkdir(parents=True, exist_ok=True)
                new = path.with_name(path.name + ".new")
                new.write_text(self.text(), encoding="utf-8")
                try:
                    os.replace(new, path)
                except PermissionError:                          # Windows: a virus scanner or a viewer has it open
                    path.write_text(self.text(), encoding="utf-8")
                    new.unlink(missing_ok=True)

    def check(self, what, crs):
        """Stop if data that can't be converted here is in another projection. Data without one is trusted."""
        if crs is not None and not same_projection(crs, self.epsg):
            name = pyproj.CRS.from_user_input(crs)
            raise SystemExit(f"{what} is in {name.name}, but the area is in EPSG:{self.epsg}. Convert the data, or start a new area file with another epsg")

    def adopt(self, manifest, empty):
        """The manifest of an earlier run in the same folder if it has the same grid, else the empty one."""
        try:
            old = json.loads(Path(manifest).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return empty
        return {**empty, **old} if self.fits(old) else empty


def check_clouds(area, paths):
    """Point clouds are never converted, so they have to be in the area's projection. One that doesn't say is trusted."""
    import laspy
    for path in paths:
        try:
            with laspy.open(path) as las:
                crs = las.header.parse_crs()
        except Exception:                                        # an odd header is no reason to stop
            continue
        area.check(path, crs)


def open_area(s, crs, bounds):
    """The area of this run and the tiles to build: (Area, keys).

    s: the settings. crs and bounds: projection and area of the program's main data, used when nothing else says them.
    """
    data = [float(v) for v in bounds]
    path = Path(s.get("area_file") or Path(s["output_directory"]) / "area.json")
    extent = s.get("extent")
    if extent and not (len(extent) == 4 and extent[0] < extent[2] and extent[1] < extent[3]):
        raise SystemExit("the extent has to be west, south, east, north")
    if path.exists():
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            area = Area(d["epsg"], d["tile_size"], d["origin"], (tuple(map(int, t.split("_"))) for t in d["tiles"]), path)
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise SystemExit(f"cannot read the area file {path}: {type(e).__name__}: {e}") from e
        if d.get("version", 1) > VERSION:
            raise SystemExit(f"{path} was made by a newer version of the programs")
        for key, now in (("epsg", area.epsg), ("tile_size", area.size), ("origin", area.origin)):
            if s.get(key) and not np.allclose(s[key], now, rtol=0, atol=1e-6):
                raise SystemExit(f"{path} already has the {key.replace('_', ' ')} {np.array(now).tolist()}, which can't change. Take {key.replace('_', '-')} out of the settings, or start a new area file")
    else:
        around = extent or data
        epsg = s.get("epsg") or usual_epsg(crs, around)
        if not pyproj.CRS.from_epsg(epsg).is_projected:
            raise SystemExit(f"EPSG:{epsg} is not a projection in metres")
        area = Area(epsg, s.get("tile_size") or TILE_SIZE, (0, 0), path=path)
        x0, y0, x1, y1 = in_metres(area, around) if extent else moved(area, crs, data)
        area.origin = np.array(s.get("origin") or np.round(np.array([x0 + x1, y0 + y1]) / 2 / area.size) * area.size, float)
    before = set(area.tiles)
    if s.get("tile"):
        keys = area.parse(s["tile"])
    elif extent:
        keys = area.keys(in_metres(area, extent))
    else:
        keys = sorted(area.tiles) or area.keys(moved(area, crs, data))
    # one test tile in a new file doesn't make a small area of it
    area.tiles |= set(keys)
    if s.get("tile") and not before:
        area.tiles |= set(area.keys(in_metres(area, extent) if extent else moved(area, crs, data)))
    return area, keys


def moved(area, crs, bounds):
    """Bounds of data in the area's projection."""
    if crs is None or same_projection(crs, area.epsg):
        return bounds
    return pyproj.Transformer.from_crs(crs, area.epsg, always_xy=True).transform_bounds(*bounds, densify_pts=21)


def in_metres(area, extent):
    if not degrees(extent):
        return extent
    return pyproj.Transformer.from_crs(4326, area.epsg, always_xy=True).transform_bounds(*extent, densify_pts=21)
