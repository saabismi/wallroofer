"""Joins oblique photos without leaves into one colour map, for landcoverer's `autumn` setting.

    python landcoverer/tools/make_leafless_map.py CONFIG CAMERAS PHOTO_FOLDER OUTPUT.tif

CONFIG is a landcoverer config file: the point cloud, the area and roader's tiles are read from it. CAMERAS says where each
photo was taken, like examples/oblique_2008_cameras.json. Every cell is seen on the surface, so on the tops of the trees and
not on the ground under them; what hides behind trees and houses in all photos stays empty. The colours are evened out
between the photos with the asphalt as grey. The map is only for reading, nothing in it ends up in a texture.
"""
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from landcoverer import cli, project, sources  # noqa: E402
from landcoverer.grid import Raster  # noqa: E402

GREY = 95.0             # how bright sunny asphalt becomes
EDGE = 6                # pixels left out at the edges of a photo
STEPS = (3, 5, 7, 10, 13, 17, 22, 28, 36, 48, 64)       # metres towards the camera where something could stand in the way


def surface(points, raster, soil_class):
    """East, north and height of what a photo sees on each cell."""
    ground = sources.Ground(points[points[:, 3] == soil_class], raster).z
    seen = points[points[:, 3] != 7]
    r, c, ok = raster.cells(seen)
    top = np.full(raster.shape[0] * raster.shape[1], -999.0, "f4")
    np.maximum.at(top, r[ok] * raster.shape[1] + c[ok], seen[ok, 2])
    high = top.reshape(raster.shape) - ground
    high[(high < 1) | (high > 60)] = 0
    high = ndimage.grey_closing(high, size=(3, 3))
    return ground + 0.85 * high


def view(photo, camera, lens, surface, raster):
    """The photo on the cells it sees: a window, colours, which cells are really visible, and the distance."""
    place, turn = np.array(camera["place"]), np.array(camera["rotation"])
    h, w = raster.shape
    x = (raster.x0 + 0.5 + np.arange(w)) - place[0]
    y = (raster.y1 - 0.5 - np.arange(h)) - place[1]
    z = surface - place[2]
    far = turn[2, 0] * x[None] + turn[2, 1] * y[:, None] + turn[2, 2] * z
    u, v = ((turn[i, 0] * x[None] + turn[i, 1] * y[:, None] + turn[i, 2] * z) / np.maximum(far, 1) for i in (0, 1))
    half = np.array((lens["width"], lens["height"])) / 2
    inside = (far > 1) & (np.abs(u) < 1.1 * half[0] / lens["focal"]) & (np.abs(v) < 1.1 * half[1] / lens["focal"])
    if inside.sum() < 2000:
        return None
    rows, cols = np.flatnonzero(inside.any(1)), np.flatnonzero(inside.any(0))
    window = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    u, v, far, inside = u[window], v[window], far[window], inside[window]
    bend = lens["focal"] * (1 + lens["bend"] * (u**2 + v**2))
    u, v = u * bend + half[0], v * bend + half[1]
    inside &= (u > EDGE) & (v > EDGE) & (u < lens["width"] - EDGE) & (v < lens["height"] - EDGE)
    r, c = np.nonzero(inside)
    dx, dy, dz = -x[c + window[1].start], -y[r + window[0].start], -z[window][r, c]
    flat = np.hypot(dx, dy)
    free = np.ones(len(r), bool)
    own = surface[window][r, c]
    for d in STEPS:
        i = np.clip(np.round(r + window[0].start - dy / flat * d).astype(int), 0, h - 1)
        j = np.clip(np.round(c + window[1].start + dx / flat * d).astype(int), 0, w - 1)
        free &= surface[i, j] < own + d * dz / flat + 1.5
    r, c = r[free], c[free]
    colours = np.column_stack([ndimage.map_coordinates(photo[..., k], (v[r, c], u[r, c]), order=1) for k in range(3)])
    return r + window[0].start, c + window[1].start, colours.astype("f4"), far[r, c]


def gains(views, shape, grey):
    """How much to brighten each photo and colour, so that neighbours agree and asphalt is grey."""
    step, small = 6, []
    size = (shape[0] // step + 1, shape[1] // step + 1)
    for r, c, colours, _ in views:
        ok = (colours.max(1) < 235) & (colours.max(1) > 25)
        cell = (r[ok] // step) * size[1] + c[ok] // step
        n = np.bincount(cell, minlength=size[0] * size[1])
        small.append((n > 12, np.column_stack([np.bincount(cell, colours[ok, k], size[0] * size[1]) for k in range(3)]) / np.maximum(n, 1)[:, None]))
    out = np.zeros((len(views), 3))
    for k in range(3):
        a, b = np.eye(len(views)) * 0.1, np.zeros(len(views))
        for i, (r, c, colours, _) in enumerate(views):
            road = colours[grey[r, c]]
            if len(road) > 800:                                   # the sunny part of the roads
                total = road.sum(1)
                lo, hi = np.percentile(total, (60, 90))
                a[i, i] += 1500
                b[i] += 1500 * np.log(GREY / np.median(road[(total > lo) & (total < hi), k]))
            for j in range(i + 1, len(views)):
                both = small[i][0] & small[j][0]
                if both.sum() >= 150:
                    weight = min(both.sum(), 3000)
                    more = np.median(np.log(small[i][1][both, k] + 1) - np.log(small[j][1][both, k] + 1))
                    a[i, i] += weight
                    a[j, j] += weight
                    a[i, j] -= weight
                    a[j, i] -= weight
                    b[i] -= weight * more
                    b[j] += weight * more
        out[:, k] = np.linalg.solve(a, b)
    return np.exp(out)


def main(config, cameras, folder, output):
    s = cli.settings(["-c", config, "unused"], check=("pointcloud", "orthophoto", "terrain_tiles"))
    grid, _ = project.open_area(s, sources.crs_of_photo(s["orthophoto"]), sources.bounds_of_photo(s["orthophoto"]))
    raster = Raster(sources.bounds_of_photo(s["orthophoto"]), 1.0)
    points = sources.cloud(s["pointcloud"], raster.bounds)
    top = surface(points, raster, s["grnd_class"])
    grey = sources.Terrain(s["terrain_tiles"], grid).paved(raster)
    lens = json.loads(Path(cameras).read_text(encoding="utf-8"))
    views = []
    for name, camera in lens["photos"].items():
        found = view(np.asarray(Image.open(Path(folder) / name).convert("RGB"), "f4"), camera, lens, top, raster)
        if found and len(found[0]):
            views.append(found)
    if not views:
        sys.exit("none of the photos shows the area")
    total, weight = np.zeros((*raster.shape, 3), "f4"), np.zeros(raster.shape, "f4")
    for (r, c, colours, far), gain in zip(views, gains(views, raster.shape, grey)):
        near = (1000 / far)**6                                    # the nearest photo counts most
        total[r, c] += colours * gain * near[:, None]
        weight[r, c] += near
    out = np.where(weight[..., None] > 0, np.clip(total / np.maximum(weight, 1e-9)[..., None], 1, 255), 0).astype("u1")
    with rasterio.open(output, "w", driver="GTiff", height=raster.shape[0], width=raster.shape[1], count=3, dtype="uint8", crs=f"EPSG:{grid.epsg}", transform=raster.transform,
                       nodata=0, compress="deflate", predictor=2, tiled=True) as f:
        f.write(np.moveaxis(out, 2, 0))
    print(f"{len(views)} photos, {(weight > 0).mean():.0%} of the area: {output}")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
