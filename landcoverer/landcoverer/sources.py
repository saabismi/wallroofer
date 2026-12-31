"""Everything that is read: photos, point clouds, map layers and roader's tiles."""
import json
import logging
from pathlib import Path

import geopandas as gpd
import laspy
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import shapely
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from scipy import ndimage

log = logging.getLogger("landcoverer")

# MTK's class numbers. Older files have them in LUOKKA, newer ones in kohdeluokka.
MTK = dict(field=(32611, 32612), meadow=(32800,), park=(32900,), sports=(33100,), rock=(34100,), sand=(34300,), mire=(35300, 35400, 35411, 35412, 35421, 35422),
           lake=(36200,), wide_stream=(36313,))
# lines, points and small areas: {kind: (class numbers, type of shape)}
MTK_THINGS = dict(fence=((44211,), "LineString"), pool=((44300,), "Polygon"), path_barrier=((12200,), "Point"), power_line=((22312,), "LineString"),
                  high_voltage=((22311,), "LineString"), pylon=((22392,), "Point"), conifers=((32710,), "Point"), deciduous=((32713,), "Point"),
                  main_road=((12111, 12112), "LineString"), regional_road=((12121, 12122), "LineString"), path=((12141, 12312, 12313, 12314, 12316), "LineString"))
MTK_LAYERS = dict(field="maatalousmaa", meadow="niitty", park="puisto", sports="urheilujavirkistysalue", rock="kallioalue", sand="hietikko", mire="suo",
                  lake="jarvi", wide_stream="virtavesialue")


def files(paths, endings):
    out = []
    for p in map(Path, [paths] if isinstance(paths, (str, Path)) else paths):
        out += sorted(f for f in p.rglob("*") if f.suffix.lower() in endings) if p.is_dir() else [p]
    return out


def photo(path, raster):
    """The first three bands on the cells of `raster`, and where the photo has data."""
    out, seen = np.zeros((3, *raster.shape), "f4"), np.zeros(raster.shape, bool)
    for f in files(path, (".tif", ".tiff", ".jp2", ".vrt")):
        with rasterio.open(f) as r:
            w = from_bounds(*raster.bounds, r.transform)
            if w.col_off >= r.width or w.row_off >= r.height or w.col_off + w.width <= 0 or w.row_off + w.height <= 0:
                continue
            a = r.read([1, 2, 3], window=w, out_shape=(3, *raster.shape), resampling=Resampling.average, boundless=True, fill_value=0)
            new = (a.max(0) > 0) & ~seen
            out[:, new], seen = a[:, new], seen | new
    return out, seen


def bounds_of_photo(path):
    b = np.array([rasterio.open(f).bounds for f in files(path, (".tif", ".tiff", ".jp2", ".vrt"))])
    return (*b[:, :2].min(0), *b[:, 2:].max(0))


def crs_of_photo(path):
    with rasterio.open(files(path, (".tif", ".tiff", ".jp2", ".vrt"))[0]) as r:
        return r.crs


def cloud(path, bounds):
    """x, y, z and class of the points inside the bounds."""
    out = []
    x0, y0, x1, y1 = bounds
    for f in files(path, (".las", ".laz")):
        if f.name.endswith(".copc.laz") and f.with_name(f.name.replace(".copc", "")).exists():
            continue                                        # the same points twice
        with laspy.open(f) as las:
            lo, hi = las.header.mins, las.header.maxs
            if lo[0] > x1 or hi[0] < x0 or lo[1] > y1 or hi[1] < y0:
                continue
            for chunk in las.chunk_iterator(2_000_000):
                x, y = np.asarray(chunk.x), np.asarray(chunk.y)
                m = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
                out.append(np.column_stack((x[m], y[m], np.asarray(chunk.z)[m], np.asarray(chunk.classification)[m])))
    return np.vstack(out) if out else np.empty((0, 4))


def inside(path, bounds, crs, **which):
    """Rows of a map file that touch the bounds, in the area's projection whatever the file's own is."""
    g = gpd.read_file(path, bbox=gpd.GeoSeries([shapely.box(*bounds)], crs=crs), **which)
    return g if g.crs is None or g.crs == crs else g.to_crs(crs)


def shapes(path, bounds, crs):
    """All areas of a map file as one array."""
    if not path:
        return np.empty(0, object)
    g = inside(path, bounds, crs).geometry
    g = shapely.make_valid(shapely.force_2d(g[g.notna()].values))
    return g[~shapely.is_empty(g)]


def stairs(path, bounds, crs):
    """Ground covered by the staircases and retaining walls of a list that are marked with keep = yes."""
    if not path:
        return np.empty(0, object)
    g = inside(path, bounds, crs)
    out = []
    for row in g[g.geometry.notna()].itertuples(index=False):
        if str(getattr(row, "keep", "yes")).lower() != "yes":
            continue
        lines = shapely.get_parts(shapely.force_2d(row.geometry))
        if getattr(row, "kind", "stairs") == "wall":
            out += list(shapely.buffer(lines, 0.5))
        else:                                        # each line lies across the stairs, so two of them enclose a part of a flight
            out += [shapely.convex_hull(shapely.multilinestrings([a, b])).buffer(0.5) for a, b in zip(lines[:-1], lines[1:])]
            out.append(shapely.buffer(lines[-1], 1.6))         # the platform that the other programs may add at the top
    return np.array(out, object)


def terrain_map(paths, bounds, crs):
    """{kind: areas} from MTK files, whatever the year of the file."""
    out = {k: [] for k in MTK}
    for path in paths:
        for layer, kind in pyogrio.list_layers(path):
            if not kind or "Point" in kind or "Line" in kind or layer == "layer_styles":
                continue
            fields = [str(f) for f in pyogrio.read_info(path, layer=layer)["fields"]]
            attribute = next((f for f in fields if f.lower() in ("luokka", "kohdeluokka")), None)
            named = next((k for k, v in MTK_LAYERS.items() if v == layer.lower()), None)
            if attribute is None and named is None:
                continue
            wanted = "" if attribute is None else f'"{attribute}" IN ({",".join(str(c) for v in MTK.values() for c in v)})'
            g = inside(path, bounds, crs, layer=layer, where=wanted or None)
            if g.empty:
                continue
            classes = g[attribute].astype(int).values if attribute else None
            for k, numbers in MTK.items():
                here = np.isin(classes, numbers) if attribute else np.full(len(g), k == named)
                out[k] += [p for p in shapely.make_valid(shapely.force_2d(g.geometry.values[here])) if p.geom_type in ("Polygon", "MultiPolygon")]
    log.info("map: %s", ", ".join(f"{len(v)} {k}" for k, v in out.items() if v) or "nothing")
    return out


def map_things(paths, bounds, crs):
    """{kind: shapes} of what Maastotietokanta draws as lines, points and small areas. Nothing that is underground."""
    out = {k: [] for k in MTK_THINGS}
    wanted = ",".join(str(c) for numbers, _ in MTK_THINGS.values() for c in numbers)
    for path in paths:
        for layer, kind in pyogrio.list_layers(path):
            fields = {str(f).lower(): str(f) for f in pyogrio.read_info(path, layer=layer)["fields"]} if kind and layer != "layer_styles" else {}
            attribute = fields.get("luokka") or fields.get("kohdeluokka")
            if attribute is None:
                continue
            g = inside(path, bounds, crs, layer=layer, where=f'"{attribute}" IN ({wanted})')
            level = fields.get("versuh") or fields.get("vertikaalisuhde")
            if level and len(g):
                g = g[~(pd.to_numeric(g[level], errors="coerce") < 0)]
            for shape, c in zip(shapely.force_2d(g.geometry.values), g[attribute].astype(int) if len(g) else ()):
                for k, (numbers, form) in MTK_THINGS.items():
                    if c in numbers:
                        out[k] += [p for p in shapely.get_parts(shape) if p.geom_type == form]
    return out


def read_gltf(path):
    """Triangles of a tile, n x 3 x 3, in the tile's own coordinates (y up), one array per material."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    blob = Path(path).with_name(d["buffers"][0]["uri"]).read_bytes()

    def values(n):
        a = d["accessors"][n]
        v = d["bufferViews"][a["bufferView"]]
        kind, width = {5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]], {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        size = np.dtype(kind).itemsize * width
        start, step = v.get("byteOffset", 0) + a.get("byteOffset", 0), v.get("byteStride") or size
        raw = np.lib.stride_tricks.as_strided(np.frombuffer(blob, "u1", offset=start), (a["count"], size), (step, 1)) if step != size else \
            np.frombuffer(blob, "u1", a["count"] * size, start)
        out = np.frombuffer(raw.tobytes(), kind)
        return out.reshape(-1, width) if width > 1 else out

    out = {}
    for p in d["meshes"][0]["primitives"]:
        name = d["materials"][p["material"]]["name"]
        out[name] = values(p["attributes"]["POSITION"])[values(p["indices"]).astype(int)].astype(float).reshape(-1, 3, 3)
    return out


class Terrain:
    """roader's ground in map coordinates: the triangles of a tile, what is paved, and heights anywhere."""

    def __init__(self, folder, grid):
        self.dir, self.grid = Path(folder), grid
        manifest = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        if not grid.fits(manifest):
            raise SystemExit(f"landcoverer: the tiles in {self.dir} are on another grid than the area file. Run roader first, with the same area file")
        self.tiles = manifest["tiles"]
        self.kept = {}

    def has(self, key):
        return self.grid.name(key) in self.tiles

    def triangles(self, key, kinds):
        """Triangles of a tile in map coordinates (east, north, height)."""
        out = []
        entry = self.tiles.get(self.grid.name(key), {}).get("files", {})
        for kind in kinds:
            if kind in entry and (self.dir / entry[kind]).exists():
                if (key, kind) not in self.kept:
                    t = np.concatenate(list(read_gltf(self.dir / entry[kind]).values()))
                    x, y = self.grid.middle(key)
                    self.kept[key, kind] = np.stack((t[..., 0] + x, y - t[..., 2], t[..., 1]), -1)
                out.append(self.kept[key, kind])
        return np.concatenate(out) if out else np.empty((0, 3, 3))

    def flat(self, t):
        """Only what one can stand on: no kerb faces, no undersides."""
        a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        return t[a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] > 1e-5]

    def paved(self, raster):
        """Cells with a road, a path, a parking area or a kerb, from the tiles that exist."""
        many = [self.flat(self.triangles(tuple(map(int, name.split("_"))), ("paved", "unpaved", "structures"))) for name in self.tiles]
        return raster.paint(shapely.polygons(np.concatenate([t[..., :2] for t in many]))) if any(map(len, many)) else np.zeros(raster.shape, bool)

    def height(self, key, points, base):
        """Heights at points from the surface that is drawn there. `base` answers where the tile has no triangle."""
        from scipy.interpolate import LinearNDInterpolator
        t = self.flat(self.triangles(key, ("terrain", "paved", "unpaved")))
        if not len(t):
            return base(points)
        v = np.unique(t.reshape(-1, 3).round(3), axis=0)
        z = LinearNDInterpolator(v[:, :2] - self.grid.middle(key), v[:, 2])(points - self.grid.middle(key))
        gap = np.isnan(z)
        z[gap] = base(points[gap])
        return z


class Ground:
    """Ground heights from the point cloud on 1 m cells, for places outside roader's tiles."""

    def __init__(self, points, raster):
        self.raster = raster
        r, c, ok = raster.cells(points)
        total = np.bincount(r[ok] * raster.shape[1] + c[ok], points[ok, 2], raster.shape[0] * raster.shape[1]).reshape(raster.shape)
        n = raster.count(points)
        z = np.where(n > 0, total / np.maximum(n, 1), 0)
        near = ndimage.distance_transform_edt(n == 0, return_distances=False, return_indices=True)
        self.z = ndimage.gaussian_filter(z[tuple(near)], 1.0).astype("f4")

    def __call__(self, xy):
        r, c, _ = self.raster.cells(xy)
        return self.z[np.clip(r, 0, self.raster.shape[0] - 1), np.clip(c, 0, self.raster.shape[1] - 1)].astype(float)
