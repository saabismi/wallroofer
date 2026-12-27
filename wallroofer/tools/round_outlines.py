"""Give buildings with curved walls their real outlines: the arcs of the city's base map instead of straight lines.

python wallroofer/tools/round_outlines.py FOOTPRINTS.gpkg REGISTER.gml OUT.gpkg

FOOTPRINTS is the result of footprints_2004.py and REGISTER.gml the same base map as GML 3.2 or 3.1, straight from the
city's WFS service. Most programs keep only the three points that define an arc, which cuts the curve off. Footprints of
origin `own` are left exactly as they are. The column `wallroofer_id` gets every building's id from before the change, so
that building files still belong to the same buildings.
"""
import argparse
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wallroofer import cli  # noqa: E402

FLAT = 0.15             # how far a straight wall piece may be from the curve, metres
SAME = 0.9              # share of both outlines that must overlap when they are the same building


def name(element):
    return element.tag.split("}")[-1]


def arc(p, q, r):
    """Points along the circle from p through q to r, without p."""
    p, q, r = (np.asarray(v, float) for v in (p, q, r))
    a, b = q - p, r - p
    cross = a[0] * b[1] - a[1] * b[0]
    if abs(cross) < 1e-6 * max(1.0, float(b @ b)):
        return [q, r]                                           # on one line
    centre = p + np.array((b[1] * (a @ a) - a[1] * (b @ b), a[0] * (b @ b) - b[0] * (a @ a))) / (2 * cross)
    radius = float(np.hypot(*(p - centre)))
    start, end = (math.atan2(*(v - centre)[::-1]) for v in (p, r))
    turn = (end - start) % (2 * math.pi) if cross > 0 else -((start - end) % (2 * math.pi))
    n = max(2, math.ceil(abs(turn) / (2 * math.acos(max(0.0, 1 - FLAT / radius)))))
    steps = start + turn * np.arange(1, n) / n
    return [*(centre + radius * np.c_[np.cos(steps), np.sin(steps)]), r]


def ring(element):
    """The corners of one ring, once with its curves and once as the straight lines between the given points."""
    curved, straight = [], []
    for part in element.iter():
        if name(part) not in ("Arc", "ArcString", "LineStringSegment", "LinearRing"):
            continue
        numbers = " ".join(q.text or "" for q in part.iter() if name(q) in ("pos", "posList")).split()
        points = list(np.array(numbers, float).reshape(-1, 2))
        curved += points[:1]
        straight += points
        if name(part).startswith("Arc"):
            for i in range(0, len(points) - 2, 2):
                curved += arc(*points[i:i + 3])
        else:
            curved += points[1:]
    return curved, straight


def outlines(path):
    """The buildings that have arcs: pairs of a curved and a straight polygon."""
    found = []
    for member in ET.parse(path).iter():
        if name(member) not in ("Polygon", "PolygonPatch") or not any(name(e).startswith("Arc") for e in member.iter()):
            continue
        outer = [ring(e) for e in member if name(e) == "exterior"][0]
        inner = [ring(e) for e in member if name(e) == "interior"]
        found.append(tuple(shapely.make_valid(shapely.Polygon(outer[k], [r[k] for r in inner])) for k in (0, 1)))
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("footprints"), p.add_argument("register"), p.add_argument("out")
    a = p.parse_args()
    g = gpd.read_file(a.footprints)
    if cli.ID not in g:
        g[cli.ID] = [cli.building_id(cli.clean(s)) for s in g.geometry]
    tree, shapes, changed = shapely.STRtree(g.geometry.values), list(g.geometry), 0
    for curved, straight in outlines(a.register):
        for i in tree.query(straight, predicate="intersects"):
            common = straight.intersection(g.geometry[i]).area
            if g["origin"][i] != "own" and common > SAME * max(straight.area, g.geometry[i].area) and curved.geom_type == "Polygon":
                others = shapely.union_all([shapes[k] for k in tree.query(curved) if k != i])
                rest = curved if curved.intersection(others).area < 0.01 else curved.difference(others.buffer(0.01, join_style="mitre"))
                shapes[i] = max(shapely.get_parts(rest), key=lambda s: s.area)
                changed += 1
    g["geometry"] = shapes
    g.to_file(a.out, layer="buildings")
    print(f"{changed} of {len(g)} outlines got their curves back")


if __name__ == "__main__":
    main()
