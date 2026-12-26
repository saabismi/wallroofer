"""Join two surveys into one point cloud for wallroofer: building points (class 6) and ground (class 2).

python wallroofer/tools/points_2004.py OUT.laz --new NEW.laz --old OLD.laz --footprints FOOTPRINTS_2004.gpkg

The new survey is used everywhere it reaches. The old one is used for the ground beyond it, and for the roofs of
buildings that the new survey does not reach, has almost no roof points of, or that were gone by then (column `points`:
2013, 2008 or none).
The old survey has no building class, so its roof points are the ones inside a footprint, 2 to 80 m above the ground.
"""
import argparse

import geopandas as gpd
import laspy
import numpy as np
import shapely
from pyproj import CRS
from scipy.spatial import cKDTree

NOISE = 7, 9, 14
REACH = 5.0             # the new survey reaches a place when it has ground this near, metres
FEW = 6                 # a building with fewer new roof points than this uses the old survey, if that has more


def read(path):
    c = laspy.read(path)
    return np.c_[c.x, c.y, c.z], np.asarray(c.classification)


def inside(shapes, xyz):
    """Whether each point is inside one of the shapes, and how many points each shape has."""
    out, count = np.zeros(len(xyz), bool), []
    order = np.argsort(xyz[:, 0], kind="stable")
    x = xyz[order, 0]
    for s in shapes:
        x0, y0, x1, y1 = s.bounds
        i = order[np.searchsorted(x, x0):np.searchsorted(x, x1)]
        i = i[(xyz[i, 1] >= y0) & (xyz[i, 1] <= y1)]
        i = i[shapely.contains_xy(s, xyz[i, 0], xyz[i, 1])]
        out[i] = True
        count.append(len(i))
    return out, np.array(count, int)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    for name in ("--new", "--old", "--footprints"):
        p.add_argument(name, required=True)
    a = p.parse_args()
    new, kind = read(a.new)
    old, was = read(a.old)
    plan = gpd.read_file(a.footprints)
    shapes, wanted = plan.geometry.values, plan["points"].to_numpy(str)
    roofs, ground = new[kind == 6], new[kind == 2]
    reach = cKDTree(ground[:, :2])
    # the new survey does not reach these: no ground near the outline (the middle of a large building is far from any)
    rim, of = shapely.get_coordinates(shapely.segmentize(shapes, REACH), return_index=True)
    nearest = np.full(len(shapes), np.inf)
    np.minimum.at(nearest, of, reach.query(rim)[0])
    beyond = nearest > REACH
    old_ground = old[was == 2]
    level = old_ground[cKDTree(old_ground[:, :2]).query(old[:, :2], workers=4)[1], 2]
    high = (was != 2) & ~np.isin(was, NOISE) & (old[:, 2] - level > 2) & (old[:, 2] - level < 80)
    old_roofs = old[high]
    count, old_count = inside(shapes, roofs)[1], inside(shapes, old_roofs)[1]
    from_old = beyond & (wanted != "none") | (wanted == "2008")
    missed = ~from_old & (wanted != "none") & (count < FEW) & (old_count > count)
    from_old |= missed
    empty = from_old | (wanted == "none")
    roofs = roofs[~inside(shapes[empty], roofs)[0]]
    more = old_roofs[inside(shapes[from_old], old_roofs)[0]]
    far = old_ground[reach.query(old_ground[:, :2], workers=4)[0] > REACH]
    xyz, c, source = np.vstack([roofs, more, ground, far]), np.r_[np.full(len(roofs) + len(more), 6), np.full(len(ground) + len(far), 2)], \
        np.r_[np.full(len(roofs), 3), np.full(len(more), 32), np.full(len(ground), 3), np.full(len(far), 32)]
    head = laspy.LasHeader(point_format=6, version="1.4")
    head.scales, head.offsets = [0.001] * 3, np.floor(xyz.min(0))
    head.add_crs(CRS.from_user_input(plan.crs))
    las = laspy.LasData(head)
    las.x, las.y, las.z = xyz.T
    las.classification, las.user_data = c.astype(np.uint8), source.astype(np.uint8)
    las.write(a.out)
    print(f"{len(roofs)} new and {len(more)} old roof points; {len(ground)} new and {len(far)} old ground points")
    print(f"{from_old.sum()} buildings use the old survey ({beyond.sum()} out of reach, {missed.sum()} without new roof points), {(wanted == 'none').sum()} have no points at all,"
          f" {((count < FEW) & ~empty).sum()} have fewer than {FEW} points in both")


if __name__ == "__main__":
    main()
