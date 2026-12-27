"""The canopy of a petrol station: a flat roof on columns with a coloured edge, pump islands under it and a price sign.

The canopy follows its outline in the footprints. Sizes come from `petrol` in the style file, in metres; a building's own
file can change them through `overrides`. The shop beside it is a building of its own, with the style 24_huoltoasema.
A station whose canopy is not in the footprints gets one as an extra of the shop (see extras.py).
"""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points

from . import facades
from .geometry import triangles

KERB = 0.15             # height of a pump island
ISLAND = 1.1            # its width
PUMP = 0.9, 0.5, 1.65   # length, depth and height of a pump
FROM_ROAD = 6.5         # a price sign is at least this far from the middle of a road


class Block:
    """Draws upright boxes in a grid turned to one direction."""

    def __init__(self, face, centre, u):
        self.face, self.c, self.u = face, np.asarray(centre, float), np.asarray(u, float)
        self.v = np.array((-self.u[1], self.u[0]))

    def at(self, a, b):
        return self.c + self.u * a + self.v * b

    def box(self, a0, a1, b0, b1, z0, z1, mat, top=None):
        q = [self.at(a, b) for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))]
        for p, r in zip(q, q[1:] + q[:1]):
            w = float(np.hypot(*(r - p)))
            self.face([(*p, z0), (*r, z0), (*r, z1), (*p, z1)], [(0, z0), (w, z0), (w, z1), (0, z1)], mat)
        self.face([(*p, z1) for p in q], [(a0, b0), (a1, b0), (a1, b1), (a0, b1)], top or mat)
        self.face([(*p, z0) for p in q[::-1]], [(a0, b1), (a1, b1), (a1, b0), (a0, b0)], mat)


def slab(face, outline, under, top, p, beside=None):
    """The canopy itself: ceiling, roof a little below the top of its edge, and the edge with its stripe."""
    for t in triangles(outline):
        face([(*q, top - p["parapet"]) for q in t], t, p["roof"])
        face([(*q, under) for q in t[::-1]], t[::-1], p["ceiling"])
    c = np.asarray(orient(outline).exterior.coords)
    low, high = under + p["stripe"][0], under + p["stripe"][1]
    for a, b in zip(c, c[1:]):
        L = float(np.hypot(*(b - a)))
        if L < 0.02:
            continue
        for z0, z1, mat in ((under, low, p["edge"]), (low, high, p["colour"]), (high, top, p["edge"])):
            if z1 - z0 > 0.01:
                face([(*a, z0), (*b, z0), (*b, z1), (*a, z1)], [(0, z0), (L, z0), (L, z1), (0, z1)], mat)
        face([(*b, top - p["parapet"]), (*a, top - p["parapet"]), (*a, top), (*b, top)], [(0, 0), (L, 0), (L, p["parapet"]), (0, p["parapet"])], p["edge"])


def pumps(face, outline, under, p, level, beside=None):
    """Columns in rows with a pump island around each row. Returns (features, places of the columns).

    level: function that gives the height of the ground. beside: the buildings that carry one side of the canopy, or None.
    """
    c = np.asarray(outline.minimum_rotated_rectangle.exterior.coords)
    sides = [c[1] - c[0], c[2] - c[1]]
    longer = max(sides, key=lambda s: np.hypot(*s))
    u = longer / np.hypot(*longer)
    g = Block(face, np.asarray(outline.minimum_rotated_rectangle.centroid.coords[0]), u)
    L, W = float(np.hypot(*longer)), float(min(np.hypot(*s) for s in sides))
    rows, along = p.get("rows") or max(1, round(W / p["row"])), p.get("columns") or max(2, round(L / p["column"]))
    shift, room = 0.0, W                                        # the lane beside the shop stays free
    if beside is not None:
        gaps = [LineString([g.at(-L / 2 + 0.5, s * W / 2), g.at(L / 2 - 0.5, s * W / 2)]).distance(beside) for s in (-1, 1)]
        if min(gaps) < 1.0:
            shift, room = (1 if gaps[0] < gaps[1] else -1) * p["lane"] / 2, W - p["lane"]
            rows = p.get("rows") or max(1, round(room / p["row"]))
    features, places = [], []
    for r in range(rows):
        b = shift - room / 2 + room * (r + 0.5) / rows
        stops = [-L / 2 + L * (k + 0.5) / along for k in range(along)]
        floor = max(level(*g.at(a, b)) for a in stops)
        g.box(stops[0] - 0.8, stops[-1] + 0.8, b - ISLAND / 2, b + ISLAND / 2, floor - 1.0, floor + KERB, "plinth_concrete")
        for a in stops:
            facades.column(face, g.at(a, b), floor, under, dict(radius=p["radius"], material=p["post"]))
            places.append(g.at(a, b))
            features.append(dict(kind="column", source="assumed", confidence=0.4))
        for a, d in zip(stops, stops[1:]):
            m, z = (a + d) / 2, floor + KERB
            g.box(m - PUMP[0] / 2, m + PUMP[0] / 2, b - PUMP[1] / 2, b + PUMP[1] / 2, z, z + 0.95, p["pump"])
            g.box(m - PUMP[0] / 2 + 0.03, m + PUMP[0] / 2 - 0.03, b - PUMP[1] / 2 + 0.03, b + PUMP[1] / 2 - 0.03, z + 0.95, z + 1.4, "trim_dark")
            g.box(m - PUMP[0] / 2, m + PUMP[0] / 2, b - PUMP[1] / 2, b + PUMP[1] / 2, z + 1.4, z + PUMP[2], p["colour"])
            features.append(dict(kind="pump", source="assumed", confidence=0.4))
    return features, places


def sign(face, at, along, ground, p):
    """A price sign on two posts: the colour of the chain on top and rows of prices under it."""
    g, h = Block(face, at, along), p["sign"]
    for a in (-0.7, 0.62):
        g.box(a, a + 0.08, -0.04, 0.04, ground - 0.5, ground + h, "trim_white")
    g.box(-0.85, 0.85, -0.12, 0.12, ground + h - 0.9, ground + h, p["colour"])
    g.box(-0.85, 0.85, -0.1, 0.1, ground + h - 3.0, ground + h - 0.9, "trim_white")
    for k in range(4):
        z = ground + h - 1.35 - 0.48 * k
        g.box(-0.05, 0.7, -0.11, 0.11, z, z + 0.3, "trim_dark")
        g.box(-0.7, -0.25, -0.11, 0.11, z + 0.05, z + 0.25, p["colour"])


def sign_place(outline, roads, solid):
    """A place for the sign between the canopy and the nearest road, and the direction of its long side, or None."""
    if roads is None or roads.is_empty:
        return None
    a, b = (np.asarray(q.coords[0]) for q in nearest_points(outline, roads))
    gap = float(np.hypot(*(b - a)))
    if gap < FROM_ROAD + 1.5:
        return None
    n = (b - a) / gap
    side = np.array((-n[1], n[0]))
    reach = outline.minimum_rotated_rectangle.length / 8
    for s in (reach, -reach, 0.0):                              # beside the canopy rather than in the middle of the way in
        q = a + n * min(gap - FROM_ROAD, 8.0) + side * s
        if Point(q).distance(solid) > 1.0 and roads.distance(Point(q)) >= FROM_ROAD - 0.5:
            return q, n                                         # its faces look along the road
    return None


def draw(mesh, footprint, cells, ground, below, terrain, base, library, neighbours, roads):
    """Draw the canopy and return the features for the report, and the height of its top above the ground."""
    p = base["petrol"]
    outline = orient(shapely.simplify(footprint, 0.1))
    heights = [float(c.roof.z(*c.polygon.centroid.coords[0])) for c in cells if c.polygon.area > 0.3 * footprint.area]
    top = max(max(heights) if heights else ground + p["height"], ground + p["least"])
    under = top - p["thick"]
    beside = shapely.union_all(neighbours) if neighbours else None
    slab(mesh.face, outline, under, top, p)
    features, _ = pumps(mesh.face, outline, under, p, lambda x, y: float(terrain(x, y)), beside)
    features.append(dict(kind="canopy", height=round(top - ground, 2), source="point cloud" if heights else "assumed", confidence=0.8 if heights else 0.3))
    spot = sign_place(outline, roads, shapely.union_all([outline, *neighbours])) if p.get("sign") else None
    if spot:
        at, along = spot
        sign(mesh.face, at, along, float(terrain(*at)), p)
        features.append(dict(kind="price_sign", source="assumed", confidence=0.3))
    return features, top - ground


def extra(face, item, local, library, sizes):
    """The canopy as an extra: at, bearing (of its long side), length, width and top, metres above the building's ground."""
    p = {**sizes, **{k: v for k, v in item.items() if k in sizes}}
    a = math.radians(item["bearing"])
    u = np.array((math.sin(a), math.cos(a)))
    g = Block(face, local(item["at"]), u)
    L, W = item["length"] / 2, item["width"] / 2
    outline = orient(shapely.Polygon([g.at(*q) for q in ((-L, -W), (L, -W), (L, W), (-L, W))]))
    top = item.get("top", p["height"])
    slab(face, outline, top - p["thick"], top, p)
    pumps(face, outline, top - p["thick"], p, lambda x, y: item.get("bottom", 0.0))
