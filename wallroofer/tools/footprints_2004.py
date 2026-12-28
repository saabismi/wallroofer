"""Combine building footprints into one file that shows a chosen year.

python wallroofer/tools/footprints_2004.py OUT.gpkg --own OWN.gpkg --register NEW.gpkg --map-2005 A.gpkg --map-2009 B.gpkg --area EXTENT.gpkg...

--own       footprints that are kept exactly as they are (Otaniemi, edited by hand)
--register  the city's base map today: exact outlines and completion years, but no demolished buildings
--map-*     MTK buildings of two years: rougher outlines, also of buildings that are gone now

A building is in the result when it stood in the chosen year:
1. every building of --own;
2. a building of --register that was finished by then, or whose year is unknown and that the 2005 or 2009 map shows;
3. a building of the 2005 map that is not in the register, or that a newer building has replaced.
The column `origin` tells which it was, and `points` which survey can be used for its roof.
"""
import argparse

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

CRS, KEEP = 3067, ["VALMISTUNUTYYYYMMDD", "KAYTTOTARKOITUS_KOODI", "KERROSLUKU"]
SAME = 0.5              # share of a footprint that another one covers when the two are the same building
SMALL = 6.0             # smaller buildings are left out, square metres


def read(path):
    g = gpd.read_file(path).to_crs(CRS)
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    g["geometry"] = shapely.make_valid(shapely.force_2d(g.geometry.values))
    return g.explode(index_parts=False)[lambda q: (q.geom_type == "Polygon") & (q.area > 1)].reset_index(drop=True)


def covered(shapes, others):
    """Share of each shape that the others cover together."""
    others, out = np.asarray(others), np.zeros(len(shapes))
    tree = shapely.STRtree(others)
    for i, s in enumerate(shapes):
        near = tree.query(s, predicate="intersects")
        if len(near):
            out[i] = s.intersection(shapely.union_all(others[near])).area / s.area
    return out


def years(g):
    y = pd.to_numeric(g["VALMISTUNUTYYYYMMDD"].astype(str).str[:4], errors="coerce")
    unknown = (y == 1900) | (g["VALMISTUNUTYYYYMMDD"].astype(str) == "19650101") & g["KAYTTOTARKOITUS_KOODI", "KERROSLUKU"].isna()    # placeholders
    return y.where((y > 1700) & ~unknown)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    for name in ("--own", "--register", "--map-2005", "--map-2009"):
        p.add_argument(name, required=True)
    p.add_argument("--area", nargs="+", required=True)
    p.add_argument("--year", type=int, default=2004)
    a = p.parse_args()
    own, register, m05, m09 = (read(f) for f in (a.own, a.register, a.map_2005, a.map_2009))
    # the extents nearly touch: without the closing there would be a seam between them
    area = shapely.union_all([g for f in a.area for g in gpd.read_file(f).to_crs(CRS).geometry]).buffer(3).buffer(-3)
    new = lambda g: g[shapely.intersects(area, g.geometry.values) & (covered(g.geometry.values, own.geometry.values) < 0.2)]
    register, m05 = new(register).copy(), new(m05).copy()
    y = years(register)
    register["in_2005"] = covered(register.geometry.values, m05.geometry.values)
    register["in_2009"] = covered(register.geometry.values, m09.geometry.values)
    old = (y <= a.year) | (y.isna() & (register[["in_2005", "in_2009"]].max(axis=1) > SAME))
    stands, later = register[old].copy(), register[~old]
    gone = m05[covered(m05.geometry.values, stands.geometry.values) < 0.3].copy()
    gone["replaced"] = covered(gone.geometry.values, later.geometry.values) > 0.1
    gone["in_2009"] = covered(gone.geometry.values, m09.geometry.values)
    shape = shapely.difference(gone.geometry.values, shapely.union_all([*stands.geometry.values, *own.geometry.values]).buffer(0.3))     # no overlaps
    gone["geometry"] = [max(shapely.get_parts(s), key=lambda q: q.area, default=None) for s in shape]
    gone = gone[gone.geometry.notna()]
    stands["origin"] = np.where(y[old].isna(), "register, year unknown", "register")
    gone["origin"] = np.where(gone["replaced"], "map 2005, replaced since", "map 2005, not in the register")
    own["origin"] = "own"
    stands["points"], own["points"] = "2013", "2013"
    gone["points"] = np.where(gone["in_2009"] > SAME, "2008", "none")
    for g in (own, stands, gone):
        for c in KEEP:
            if c not in g:
                g[c] = None
    out = pd.concat([g[[*KEEP, "origin", "points", "geometry"]] for g in (own, stands, gone)], ignore_index=True)
    out = gpd.GeoDataFrame(out[(out.area >= SMALL) | (out.origin == "own")], crs=CRS)
    out.to_file(a.out, layer="buildings")
    print(out.groupby(["origin", "points"]).size().to_string())
    print(len(out), "buildings; left out as finished after", a.year, "or not on either map:", len(later))


if __name__ == "__main__":
    main()
