"""Water towers: a round tank on pillars around a lower building.

Everything follows the footprint, which is the outline of the tank. Sizes come from `water_tower` in the
style file, in metres above the ground; a building's own file can change them through `overrides`.
"""
import math

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import Polygon, box

from .geometry import RECESS, triangles


def draw(mesh, footprint, ground, below, style, front, library):
    """Draw the tower and return the features for the report. front: direction of the entrance."""
    t, wall, roof, trim = style["parts"][0]["water_tower"], style["parts"][0]["wall"], style["parts"][0]["roof"]["material"], \
        style["parts"][0]["roof"]["trim"]
    outline = shapely.geometry.polygon.orient(footprint)
    c = np.array(outline.centroid.coords[0])
    corners = [np.array(p) for p in outline.exterior.coords[:-1]]
    features = []

    def face(pts, uv, mat):
        mesh.face([(float(x), float(y), z + ground) for x, y, z in pts], uv, mat)

    def upright(p, q, z0, z1, mat, holes=()):
        """A wall from p to q, seen from the right side of that direction, with windows and doors set into it."""
        L = float(np.hypot(*(q - p)))
        u = (q - p) / L
        inward = np.array((-u[1], u[0])) * RECESS
        at = lambda s, z, d=0: (*(p + u * s + inward * d), z)
        shape = box(0, z0, L, z1)
        for s0, s1, a, b, texture in holes:
            shape = shape.difference(box(s0, a, s1, b))
            face([at(s0, a, 1), at(s1, a, 1), at(s1, b, 1), at(s0, b, 1)], [(0, 0), (1, 0), (1, 1), (0, 1)], texture)
            for (s, z), (e, y) in (((s0, a), (s1, a)), ((s1, a), (s1, b)), ((s1, b), (s0, b)), ((s0, b), (s0, a))):
                face([at(s, z), at(e, y), at(e, y, 1), at(s, z, 1)], [(0, 0), (1, 0), (1, 0.1), (0, 0.1)], trim)
        for tri in triangles(shape):
            face([at(s, z) for s, z in tri], tri, mat)

    def solid(points, z0, z1, mat, top=None, floor=False):
        """An upright block over a convex outline given anticlockwise."""
        for p, q in zip(points, points[1:] + points[:1]):
            upright(p, q, z0, z1, mat)
        for tri in triangles(Polygon(points)):
            face([(*p, z1) for p in tri], tri, top or mat)
            if floor:
                face([(*p, z0) for p in tri[::-1]], tri[::-1], mat)

    def round_block(radius, z0, z1, mat, top=None):
        solid([c + radius * np.array((math.cos(a), math.sin(a))) for a in np.arange(16) * math.pi / 8], z0, z1, mat, top)

    def rim(points, z, height, width):
        """A low wall around a roof, along the inside of the outline."""
        ring = Polygon(points).difference(Polygon(points).buffer(-width, join_style="mitre"))
        for line, outside in ((ring.exterior, True), (ring.interiors[0], False)):
            edge = [np.array(p) for p in line.coords]
            if line.is_ccw != outside:
                edge = edge[::-1]
            for p, q in zip(edge, edge[1:]):
                upright(p, q, z, z + height, trim)
        for tri in triangles(ring):
            face([(*p, z + height) for p in tri], tri, trim)

    # the tank, its sloping underside and the shaft in the middle
    low, high = t["tank_bottom"], t["tank_top"]
    for p, q in zip(corners, corners[1:] + corners[:1]):
        upright(p, q, low, high, t.get("tank_wall", wall))
    for tri in triangles(outline):
        face([(*p, high) for p in tri], tri, roof)
    rim(corners, high, 0.7, 0.3)
    shaft = t["shaft_radius"]
    inner = [c + (p - c) / np.hypot(*(p - c)) * shaft for p in corners]
    deep = low - t["funnel"]
    for (p, q), (a, b) in zip(zip(corners, corners[1:] + corners[:1]), zip(inner, inner[1:] + inner[:1])):
        w, d = float(np.hypot(*(q - p))), float(np.hypot(*(a - p)))
        face([(*q, low), (*p, low), (*a, deep), (*b, deep)], [(w, 0), (0, 0), (w / 2 - 1, d), (w / 2 + 1, d)], wall)
    solid(inner, 0, deep, wall)

    # pillars at the corners, wider towards the tank, going on as ribs beside its walls
    size, depth = t["pillar"]
    for p in corners:
        out = (p - c) / np.hypot(*(p - c))
        side = np.array((-out[1], out[0]))
        block = lambda half, a, b: [p + out * a - side * half, p + out * b - side * half, p + out * b + side * half, p + out * a + side * half]
        solid(block(size / 2, 0.25 - depth, 0.25), -below, low, wall)
        solid(block(size / 4, -0.1, 0.35), low, high + 0.7, trim, floor=True)
        for s in (-1, 1):                                       # the arch between two pillars
            a, b = (p + side * s * size / 2 + out * k for k in (0.1 - depth, 0.1))
            tip = side * s * t["arch"]
            e, f, down = a + tip - out * 0.2, b + tip - out * 0.2, low - 1.6 * t["arch"]
            uv = [(0, 0), (depth, 0), (depth, 3), (0, 3)]
            slope = [(*a, down), (*b, down), (*f, low), (*e, low)]
            face(slope if s < 0 else slope[::-1], uv, wall)
            for (x, y), flip in (((b, f), s < 0), ((a, e), s > 0)):
                tri, uvs = [(*x, down), (*x, low), (*y, low)], [(0, down), (0, low), (t["arch"], low)]
                face(tri if flip else tri[::-1], uvs if flip else uvs[::-1], wall)

    # the building under the tank
    house = [c + (p - c) * t["house_share"] for p in corners]
    top, storey, sill = t["house_top"], t["storey_h"], 1.1
    levels = np.arange(0.4, top - storey + 0.6, storey)
    walls = list(zip(house, house[1:] + house[:1]))
    outward = lambda w: np.array(((w[1] - w[0])[1], -(w[1] - w[0])[0])) / np.hypot(*(w[1] - w[0]))
    entrance = max(range(len(walls)), key=lambda i: outward(walls[i]) @ front)
    window, door = library.windows[t["window"]], library.doors[t["door"]]
    for i, (p, q) in enumerate(walls):
        L = float(np.hypot(*(q - p)))
        n = max(1, int((L - 0.6) / window[1]))
        rows = levels if (i - entrance) % 3 == 0 else levels[-2:]           # every third side has windows on all storeys
        holes = [(L / 2 + (k - n / 2) * window[1], L / 2 + (k + 1 - n / 2) * window[1], z + sill, z + sill + window[2], window[0])
                 for z in rows for k in range(n) if not (i == entrance and z < 1)]
        features += [dict(kind="window", side=f"wall{i}", s0=h[0], s1=h[1], z0=h[2], z1=h[3], source="assumed", confidence=0.2) for h in holes]
        if i == entrance:
            d = (L / 2 - door[1] / 2, L / 2 + door[1] / 2, 0.05, 0.05 + door[2])
            holes.append((*d, door[0]))
            features.append(dict(kind="door", side=f"wall{i}", s0=d[0], s1=d[1], z0=d[2], z1=d[3], ground=0.0, source="assumed", confidence=0.3))
        upright(p, q, -below, top, t.get("house_wall", wall), holes)
    for tri in triangles(Polygon(house)):
        face([(*p, top) for p in tri], tri, roof)
    rim(house, top, 0.5, 0.3)

    # the stair tower beside the tank
    if t.get("stairs"):
        s = t["stairs"]
        sides = list(zip(corners, corners[1:] + corners[:1]))
        if s.get("bearing") is None:                            # opposite to the entrance
            way = -np.asarray(front, float)
        else:
            way = np.array((math.sin(math.radians(s["bearing"])), math.cos(math.radians(s["bearing"]))))
        p, q = max(sides, key=lambda w: outward(w) @ way)
        out, u, middle = outward((p, q)), (q - p) / np.hypot(*(q - p)), (p + q) / 2
        w, d = s["width"], s["depth"]
        solid([middle - u * w / 2 - out * 0.5, middle - u * w / 2 + out * d, middle + u * w / 2 + out * d, middle + u * w / 2 - out * 0.5],
              -below, high + s["above"], wall, roof)

    # rooms on the roof
    z = high
    for room in t.get("rooms", []):
        if "radius" in room:
            round_block(room["radius"], z, z + room["height"], room["material"], roof)
        else:
            square = affinity.rotate(box(*(c - np.array(room["size"]) / 2), *(c + np.array(room["size"]) / 2)), room.get("turn", 0))
            solid([np.array(p) for p in shapely.geometry.polygon.orient(square).exterior.coords[:-1]], z, z + room["height"], room["material"], roof)
        z += room["height"]
    return features, z
