"""Find where buildings have doors from a base map: canopies, entrance steps, ramps and loading docks that touch a wall.

    python wallroofer/tools/door_spots.py FOOTPRINTS OUT.gpkg STRUCTURES... [--skip-origin own]

STRUCTURES are GML files of the city of Espoo's base map (kantakartta) from its WFS, types kanta:Rakennelma and kanta:Rakenne:
https://kartat.espoo.fi/teklaogcweb/wfs.ashx (City of Espoo, CC BY 4.0). FOOTPRINTS is the footprint file that wallroofer
is run with. The result goes to door-source in the .toml file.

kanta:Kevyenliikenteenvayla may be given too: a footpath whose two edges end at the same wall leads to a door.

A small canopy or a flight of steps at a wall is a door. A canopy over a terrace is not, and neither is a large one, such as a
carport. Two signs of the same door count as one, with more weight. The map is of today: a canopy may be newer than the model.
"""
import argparse
import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely
from pyproj import Transformer
from shapely.geometry import LineString, Point, Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wallroofer import cli  # noqa: E402

TOUCH = 0.4             # a thing this close to a wall belongs to it
SMALL = 1.0, 30.0       # area of a canopy over a door, square metres
WIDEST = 9.0            # and its longest side along the wall
STEP = 0.35             # half the distance between the lines of one flight of steps
SAME = 2.2              # signs this close together show the same door
PATH, PATH_END = (0.8, 5.0), 1.2     # width of a footpath to a door, and how close to the wall it ends
KINDS = {"katos": 1.0, "porras": 1.0, "luiska": 0.7, "lastauslaituri": 0.7}
ATTRIBUTE = {"Rakennelma": "kayttotarkoitus", "Rakenne": "tyyppi"}


def paths(files, crs):
    """Edge lines of footpaths in the GML files."""
    out = []
    for file in files:
        text = Path(file).read_text(encoding="utf-8")
        if "<kanta:Kevyenliikenteenvayla " not in text:
            continue
        turn = Transformer.from_crs(int(re.search(r'srsName="[^"]*?(\d{4,5})"', text)[1]), crs, always_xy=True)
        for body in re.findall(r"<gml:LineString\b(.*?)</gml:LineString>", text, re.S):
            size = int((re.findall(r'srsDimension="(\d)"', body) or ["2"])[0])
            values = np.array(" ".join(re.findall(r"<gml:pos(?:List)?[^>]*>([^<]*)", body)).split(), float).reshape(-1, size)
            out.append(np.column_stack(turn.transform(values[:, 0], values[:, 1])))
    return out


def path_ends(lines, shapes, tree):
    """(building, point on its outline) where both edges of a footpath end at one wall."""
    out, at_wall = [], {}
    for xy in lines:
        if np.hypot(*(xy[0] - xy[-1])) < 0.05:
            continue
        for q in (Point(xy[0]), Point(xy[-1])):
            i = min(tree.query(q.buffer(PATH_END)), key=lambda i: shapes[i].exterior.distance(q), default=None)
            if i is not None and shapes[i].exterior.distance(q) <= PATH_END:
                at_wall.setdefault(int(i), set()).add(round(shapes[i].exterior.project(q), 2))
    for i, places in at_wall.items():
        ring, places = shapes[i].exterior, sorted(places)
        k = 0
        while k + 1 < len(places):
            a, b = places[k], places[k + 1]
            straight = ring.interpolate(a).distance(ring.interpolate(b)) > 0.98 * (b - a)
            if PATH[0] <= b - a <= PATH[1] and straight:
                out.append((i, ring.interpolate((a + b) / 2)))
                k += 1
            k += 1
    return out


def structures(files, crs):
    """(kind, geometry) of the things in the GML files that matter here."""
    out = []
    for file in files:
        text = Path(file).read_text(encoding="utf-8")
        code = re.search(r'srsName="[^"]*?(\d{4,5})"', text)
        turn = Transformer.from_crs(int(code[1]), crs, always_xy=True)
        for member in re.findall(r"<gml:featureMember>(.*?)</gml:featureMember>", text, re.S):
            kind = next((m[1] for a in ATTRIBUTE.values() if (m := re.search(f"<kanta:{a}>([^<]*)", member))), None)
            if kind not in KINDS and kind != "terassi":
                continue
            for body in re.findall(r"<gml:(?:LineString|Curve|Polygon|Surface)\b(.*?)</gml:(?:LineString|Curve|Polygon|Surface)>", member, re.S):
                size = int((re.findall(r'srsDimension="(\d)"', body) or ["2"])[0])
                values = np.array(" ".join(re.findall(r"<gml:pos(?:List)?[^>]*>([^<]*)", body)).split(), float).reshape(-1, size)
                xy = np.column_stack(turn.transform(values[:, 0], values[:, 1]))
                if len(xy) > 1:
                    out.append((kind, xy))
    return out


def shape_of(xy):
    """An area where the line can be closed, else the line."""
    if len(xy) > 3 or np.hypot(*(xy[0] - xy[-1])) < 0.05 and len(xy) > 2:
        area = shapely.make_valid(Polygon(xy))
        if area.area > 0.5:
            return area
    return LineString(xy)


def contact(shape, wall):
    """Where a thing touches the outline of a building: (point on the outline, width along it, how far it reaches out), or None."""
    near = wall.intersection(shape.buffer(TOUCH, cap_style="flat", join_style="mitre"))
    near = max(shapely.get_parts(near), key=lambda g: g.length, default=None) if not near.is_empty else None
    if near is None or near.length < 0.5:
        return None
    middle = near.interpolate(0.5, normalized=True)
    points = shapely.get_coordinates(shape)
    return middle, max(near.length - 2 * TOUCH, 0.5), float(max(wall.distance(Point(q)) for q in points))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("footprints", type=Path), p.add_argument("out", type=Path), p.add_argument("structures", nargs="+", type=Path)
    p.add_argument("--skip-origin", nargs="*", default=["own"], help="leave out buildings with these values of the footprint attribute origin")
    a = p.parse_args()
    source = gpd.read_file(a.footprints)
    source["geometry"] = [cli.clean(g) for g in source.geometry]
    source = source[source.geometry.notna()].reset_index(drop=True)
    names = cli.building_ids(source)
    skipped = source["origin"].isin(a.skip_origin) if "origin" in source else np.zeros(len(source), bool)
    tree, everything = shapely.STRtree(source.geometry.values), structures(a.structures, source.crs)
    shapes = [(kind, shape_of(xy)) for kind, xy in everything]
    drawn = [g for kind, g in shapes if kind == "porras"]       # steps are drawn line by line
    shapes = [(kind, g) for kind, g in shapes if kind != "porras"] + [("porras", g.convex_hull) for g in shapely.get_parts(
        shapely.union_all([g.buffer(STEP) for g in drawn])).tolist() for g in [g.buffer(0.01 - STEP)] if g.area > 0.5]
    terraces = shapely.STRtree([g for kind, g in shapes if kind == "terassi"])
    found = []
    for kind, g in shapes:
        if kind == "terassi":
            continue
        best = None
        for i in tree.query(g.buffer(TOUCH)):
            c = contact(g, source.geometry[i].exterior)
            if c and g.intersection(source.geometry[i]).area < 0.7 * max(g.area, 1e-6) or c and g.area == 0:
                best = max(best, (c[1], i, c), key=lambda b: b[0]) if best else (c[1], i, c)
        if best is None or skipped[best[1]]:
            continue
        _, i, (at, width, depth) = best
        if kind == "katos" and (not SMALL[0] <= g.area <= SMALL[1] or width > WIDEST or depth > 6):
            continue
        near = [terraces.geometries[k] for k in terraces.query(at.buffer(1.0))]
        if any(t.distance(at) < 1.0 and (t.area > 6 or t.length > 8) for t in near):
            continue                                            # the yard side
        weight = KINDS[kind] * (1.0 if g.area < 12 else 0.6)
        found.append(dict(building=names[i], source={"katos": "canopy", "porras": "steps", "luiska": "ramp"}.get(kind, "loading dock"), weight=weight,
                          width=round(width, 2) if kind == "katos" else np.nan, depth=round(min(depth, 4.0), 2) if kind == "katos" else np.nan, geometry=at))
    for i, at in path_ends(paths(a.structures, source.crs), list(source.geometry), tree):
        if not skipped[i]:
            found.append(dict(building=names[i], source="footpath", weight=1.0, width=np.nan, depth=np.nan, geometry=at))
    merged = []
    for q in sorted(found, key=lambda q: (q["building"], q["source"] != "canopy", q["geometry"].x)):
        same = next((m for m in merged if m["building"] == q["building"] and m["geometry"].distance(q["geometry"]) < SAME), None)
        if same:
            same["weight"] += q["weight"]
            same["source"] = " and ".join(sorted({*same["source"].split(" and "), q["source"]}))
        else:
            merged.append(dict(q))
    for q in merged:
        q["source"] = f"base map: {q['source']}"
        q["confidence"] = 0.7 if q["weight"] > 1.2 else 0.5
    out = gpd.GeoDataFrame(merged, crs=source.crs)
    out.to_file(a.out, layer="doors", driver="GPKG")
    print(f"{len(out)} doors on {out.building.nunique()} buildings; {out.source.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
