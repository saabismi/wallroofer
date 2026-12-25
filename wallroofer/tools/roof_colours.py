"""Read the roof colours of buildings from an orthophoto and choose a roof material for each.

    python wallroofer/tools/roof_colours.py photo.tif footprints.gpkg buildings-folder --points points.laz --camera E N H [--camera ...] --sun 165 50

Without --write it only prints the table. With --write it adds `parts.0.roof.material` and `sloped_material` to the building
files, but never to a building whose file already changes something by hand, and never where the colour is unclear.

An orthophoto is corrected for the ground only, so a tall building leans away from the point below the aeroplane. --camera gives
that point and the flying height for every picture the photo was made of; a roof is read where the nearest one shows it. The point
cloud tells how high each spot of the roof is, and which spots are in the shadow of something taller (--sun: bearing and height of
the sun in degrees).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import shapely
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wallroofer import cli, site  # noqa: E402

CAST, SHADE = 1.09, 76     # greys of the photo are a little green: red is multiplied by this. A darker roof than this is in the shade
CELL = 1.0                # metres in one cell of the height map for the shadows
INSIDE = 1.0              # the outermost metre of a roof is left out: parapets, and small errors in the map
LEAST = 12, 0.25          # points in the sun, and their share, that a roof needs
SIDES, NEIGHBOURS = 5, 80.0     # buildings of the same class within this distance that can lend their material, and how many are asked
# class: material on a flat roof, on a sloping one
MATERIALS = {
    "dark": ("felt_black", "metal_dark_grey"), "grey": ("gravel_grey", "felt_grey"), "brown": ("gravel_brown", "felt_brown"),
    "light": ("gravel_light", "membrane_grey"), "white": ("membrane_white", "metal_white"), "red": ("felt_red", "tile_red"),
    "blue": ("metal_blue_grey", "metal_blue_grey"), "green": ("copper_green", "copper_green")}


def photo(path):
    """The picture, and the map coordinates of its upper left corner and the size of a pixel."""
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(path)
    scale, tie = im.tag_v2[33550], im.tag_v2[33922]
    return np.asarray(im.convert("RGB")), np.array((tie[3], tie[4])), float(scale[0])


def shadows(points, sun, reach=90):
    """Function that tells which points are in the shadow of something higher."""
    low = points[:, :2].min(0)
    size = np.ceil((points[:, :2].max(0) - low) / CELL).astype(int) + 1
    top = np.full(size, -np.inf, np.float32)
    at = ((points[:, :2] - low) / CELL).astype(int)
    np.maximum.at(top, (at[:, 0], at[:, 1]), points[:, 2])
    way, rise = np.array((np.sin(np.radians(sun[0])), np.cos(np.radians(sun[0])))), np.tan(np.radians(sun[1]))

    def dark(xyz):
        out = np.zeros(len(xyz), bool)
        for d in np.arange(2.0, reach, CELL):
            q = np.floor((xyz[:, :2] + way * d - low) / CELL).astype(int)
            on = ((q >= 0) & (q < size)).all(1)                                # nothing is known beyond the points
            out[on] |= top[q[on, 0], q[on, 1]] > xyz[on, 2] + d * rise + 0.3
        return out
    return dark


def lean(place, height, cameras):
    """How far from its place on the map a spot that high is in the photo."""
    camera = min(cameras, key=lambda c: np.hypot(place[0] - c[0], place[1] - c[1]))
    return (np.asarray(place)[:2] - camera[:2]) * (height / camera[2])[:, None]


def kind(rgb):
    """The class of a roof colour, "hidden" when it is too dark for any roof in the sun, or None between two classes."""
    r, g, b = float(rgb[0]) * CAST, float(rgb[1]), float(rgb[2])
    light = (r + g + b) / 3
    warm = (r - b) / light if light else 0
    if light < SHADE:
        return "hidden"
    if r - g > 32 and warm > 0.35:
        return "red"
    if light >= 192:
        return "white"
    if g - r > 8 and light > 90:
        return "blue" if b > g - 12 else "green"
    if warm > 0.24 and r > g + 4 and light < 165:
        return "brown"
    return next((name for name, start, end in (("dark", 0, 114), ("grey", 117, 166), ("light", 169, 192)) if start <= light < end), None)


def read(footprint, inside, ground, picture, corner, pixel, cameras, dark):
    """Median colour of the sunny part of a roof, the number of sunny points and their share; None without points."""
    p = inside(footprint.buffer(-INSIDE))
    if len(p) < LEAST[0]:
        return None
    p = cli.one_per_cell(p, 0.5)
    sunny = p[~dark(p)]
    share = len(sunny) / len(p)
    if len(sunny) < LEAST[0]:
        return np.zeros(3), len(sunny), share
    seen = sunny[:, :2] + lean(footprint.centroid.coords[0], np.maximum(0, sunny[:, 2] - ground), cameras)
    at = ((seen - corner) / (pixel, -pixel)).astype(int)
    ok = (at >= 0).all(1) & (at[:, 0] < picture.shape[1]) & (at[:, 1] < picture.shape[0])
    colours = picture[at[ok, 1], at[ok, 0]].astype(float)
    leaves = (colours[:, 1] > colours[:, 0] + 8) & (colours[:, 1] > colours[:, 2] + 14)        # a tree over the roof
    if leaves.mean() < 0.75:
        colours = colours[~leaves]
    if not len(colours):
        return np.zeros(3), 0, 0.0
    light = colours.mean(1)                                     # the brighter half without its brightest points: trees throw shadows too
    low, high = np.percentile(light, (50, 90))
    return np.median(colours[(light >= low) & (light <= high)], 0), len(colours), len(colours) / len(p)


def classes(roofs, places, uses):
    """Class of every roof and where it comes from: its own colour, its neighbours of the same use, or None."""
    own = [kind(r[0]) if r is not None and r[1] >= LEAST[0] and r[2] >= LEAST[1] else None for r in roofs]
    hidden = [r is None or r[1] < LEAST[0] or r[2] < LEAST[1] or name == "hidden" for r, name in zip(roofs, own)]
    own = [None if name == "hidden" else name for name in own]
    tree, out = cKDTree(places), []
    for n, name in enumerate(own):
        if name or not hidden[n]:
            out.append((name, "its own roof" if name else "unclear"))
            continue
        away, near = tree.query(places[n], k=min(4 * SIDES, len(places)))
        like = [own[i] for d, i in zip(np.atleast_1d(away), np.atleast_1d(near)) if i != n and d < NEIGHBOURS and uses[i] == uses[n] and own[i]][:SIDES]
        best = max(set(like), key=like.count) if like else None
        out.append((best, "its neighbours") if best and like.count(best) >= max(2, 0.7 * len(like)) else (None, "hidden"))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("photo"), p.add_argument("footprints"), p.add_argument("buildings", type=Path)
    p.add_argument("--points", nargs="+", required=True, help="point cloud files or folders")
    p.add_argument("--camera", nargs=3, type=float, action="append", required=True, metavar=("E", "N", "H"))
    p.add_argument("--sun", nargs=2, type=float, required=True, metavar=("BEARING", "HEIGHT"))
    p.add_argument("--use-source"), p.add_argument("--use-attribute", default="LUOKKA")
    p.add_argument("--where", help="WHERE clause that selects footprints, for example \"origin <> 'own'\"")
    p.add_argument("--source", default="orthophoto", help="written into the building files, for example \"orthophoto 2005\"")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    picture, corner, pixel = photo(a.photo)
    layer = cli.read_layer(a.footprints, **({"where": a.where} if a.where else {}))
    layer["geometry"] = [cli.clean(g) for g in layer.geometry]
    layer = layer[layer.geometry.notna()]
    inside_photo = shapely.box(corner[0], corner[1] - picture.shape[0] * pixel, corner[0] + picture.shape[1] * pixel, corner[1])
    shapes = [g for g in layer.geometry if inside_photo.contains(g)]
    ids = ["E{:.0f}_N{:.0f}".format(*np.floor(g.representative_point().coords[0])) for g in shapes]
    cloud = cli.read_points(cli.las_files(a.points), shapely.union_all([shapely.box(*g.bounds) for g in shapes]).buffer(90).bounds, {2, 6}, 2)
    building, ground = cli.Points(cloud[6]), cloud[2]
    tree, dark, cameras = cKDTree(ground[:, :2]), shadows(cloud[6], a.sun), np.array(a.camera)
    uses = cli.use_classes(shapes, cli.read_layer(a.use_source, layer.crs), a.use_attribute) if a.use_source else [""] * len(shapes)
    places = np.array([g.centroid.coords[0] for g in shapes])
    levels = np.median(ground[tree.query(places, 8)[1], 2], 1)
    roofs = [read(g, building.inside, z, picture, corner, pixel, cameras, dark) for g, z in zip(shapes, levels)]
    count, written = {}, 0
    for i, use, place, roof, (name, why) in zip(ids, uses, places, roofs, classes(roofs, places, uses)):
        rgb = "-" if roof is None else "{:.0f} {:.0f} {:.0f}".format(*roof[0])
        print(i, use, f"{place[0]:.0f} {place[1]:.0f}", "|", rgb, "|", "-" if roof is None else f"{roof[1]} {roof[2]:.2f}", "|", name, "|", why)
        count[name, why] = count.get((name, why), 0) + 1
        file = a.buildings / f"{i}.json"
        spec = json.loads(file.read_text(encoding="utf-8")) if file.exists() else dict(id=i, style=None, overrides={})
        if not (a.write and name) or site.by_hand(spec):
            continue
        flat, sloping = MATERIALS[name]
        spec["overrides"] = {"parts.0.roof.material": flat, "parts.0.roof.sloped_material": sloping}
        spec["source"] = f"roof material: {a.source}, {why}"
        cli.save({file: json.dumps(spec, indent=1, ensure_ascii=False)})
        written += 1
    print({f"{name or 'left to the style'} ({why})": n for (name, why), n in sorted(count.items(), key=lambda q: -q[1])}, file=sys.stderr)
    print(f"{written} files written" if a.write else "nothing written: --write is missing", file=sys.stderr)


if __name__ == "__main__":
    main()
