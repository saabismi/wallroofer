"""Parking garages with an open top deck: one level under the deck and one on it, or more with `levels`.

The deck follows the footprint. Where the ground outside is clearly lower than the deck, the lower level is open
between pillars; elsewhere the wall is solid. Cars drive onto the deck where the ground is level with it. Sizes come
from `parking` in the style file, in metres; a building's own file can change them through `overrides`.

`levels` is the number of storeys under the top deck. From two up, every storey is open all round between its parapet and
the slab above it, also towards a courtyard.
"""
import numpy as np
import shapely
from shapely.geometry import Polygon

from .geometry import triangles


def draw(mesh, footprint, cells, ground, below, terrain, style, roads):
    """Draw the garage and return the features for the report, and the height of the deck above the ground."""
    base = style["parts"][0]
    p, wall, floor, trim = base["parking"], base["wall"], base["roof"]["material"], base["roof"]["trim"]
    outline = shapely.geometry.polygon.orient(shapely.simplify(footprint, 0.2))
    flat = [c for c in cells if c.roof.kind == "flat"]          # cars on the deck look like small sloping roofs
    if flat:
        c = max(flat, key=lambda c: c.polygon.area)
        deck = float(c.roof.z(*c.polygon.centroid.coords[0]))
    else:
        deck = ground + p["deck"]
    under, bottom = deck - p["slab"], ground - below
    levels, edges = p.get("levels", 1), []
    for ring in [outline.exterior, *(outline.interiors if levels > 1 else [])]:
        corners = [np.array(q) for q in ring.coords]
        for a, b in zip(corners, corners[1:]):
            L = float(np.hypot(*(b - a)))
            u = (b - a) / L
            edges.append(dict(a=a, u=u, L=L, out=np.array((u[1], -u[0]))))
    at = lambda e, s, d=0.0: e["a"] + e["u"] * s - e["out"] * d       # s along the edge, d inwards from it
    outside = lambda e, s: float(terrain(*at(e, s, -1.0)))

    def block(e, s0, s1, d0, d1, z0, z1, mat):
        """An upright block along an edge."""
        if s1 - s0 < 0.02 or z1 - z0 < 0.02:
            return
        q = [at(e, s0, d0), at(e, s1, d0), at(e, s1, d1), at(e, s0, d1)]
        for a, b in zip(q, q[1:] + q[:1]):
            w = float(np.hypot(*(b - a)))
            mesh.face([(*a, z0), (*b, z0), (*b, z1), (*a, z1)], [(0, z0), (w, z0), (w, z1), (0, z1)], mat)
        uv = [(s0, d0), (s1, d0), (s1, d1), (s0, d1)]
        mesh.face([(*c, z1) for c in q], uv, mat)
        mesh.face([(*c, z0) for c in q[::-1]], uv[::-1], mat)

    for t in triangles(outline):
        mesh.face([(*c, deck) for c in t], t, floor)

    # the way onto the deck: where the ground is level with it, nearest to a road
    ways = [(abs(outside(e, s) - deck), roads.distance(shapely.Point(at(e, s))) if roads is not None else 0.0, k, s)
            for k, e in enumerate(edges) if e["L"] > p["gate"] + 2 for s in np.arange(p["gate"] / 2 + 1, e["L"] - p["gate"] / 2 - 0.9, 1.0)]
    level = [w for w in ways if w[0] < 0.4]
    gate = min(level, key=lambda w: w[1]) if level else None       # otherwise the ramp is taken to be inside
    features = []
    storeys = [ground + (deck - ground) * k / levels for k in range(levels + 1)]       # floors, the top deck last
    for k, e in enumerate(edges if levels > 1 else ()):
        L = e["L"]
        wide = L > 2
        block(e, 0, L, 0, 0.2, bottom, ground + p["parapet"] if wide else under, wall)
        for floor, above in zip(storeys, storeys[1:]):
            if not wide:                                        # a corner or a stair tower
                continue
            if floor > ground:
                block(e, 0, L, 0, 0.2, floor - p["slab"], floor + p["parapet"], wall)
            low, high = floor + p["parapet"], above - p["slab"]
            block(e, 0, L, p["depth"], p["depth"] + 0.1, floor, high, p["inside"])
            for z, flip in ((floor, 1), (high, -1)):            # a strip of the floor and of the ceiling
                q = [(0.0, 0.2), (0.0, p["depth"]), (L, p["depth"]), (L, 0.2)][::-flip]
                mesh.face([(*at(e, s, d), z) for s, d in q], q, p["inside"])
            n = max(1, round(L / p["bay"]))
            for i in range(n + 1):
                s = min(max(i * L / n - p["pillar"] / 2, 0), L - p["pillar"])
                block(e, s, s + p["pillar"], 0.2, 0.2 + p["pillar"], floor, high, wall)
            features.append(dict(kind="opening", side=f"wall{k}", s0=0.0, s1=L, z0=low - ground, z1=high - ground, source="assumed", confidence=0.4))
    for k, e in enumerate(edges):
        n = max(1, round(e["L"] / p["bay"])) if levels == 1 else 0
        width, half = e["L"] / max(n, 1), p["pillar"] / 2
        lows = [outside(e, (i + 0.5) * width) for i in range(n)]
        open_bays = [under - z >= p["headroom"] and width > 2 for z in lows]
        lowest = min((i for i in range(n) if open_bays[i]), key=lambda i: lows[i], default=None)
        for i in range(n):
            s0, s1 = i * width, (i + 1) * width
            if not open_bays[i]:
                block(e, s0, s1, 0, 0.25, bottom, under, wall)
                continue
            depth, z = p["depth"], lows[i]
            sill = 0.0 if i == lowest else p["sill"]            # the lowest bay is the way in
            block(e, s0, s0 + half, 0, p["pillar"], bottom, under, wall)
            block(e, s1 - half, s1, 0, p["pillar"], bottom, under, wall)
            block(e, s0 + half, s1 - half, 0.05, 0.2, bottom, z + sill, wall)
            block(e, s0, s1, depth, depth + 0.1, bottom, under, p["inside"])
            block(e, s0, s1, 0.2, depth, z - 0.2, z, p["inside"])
            mesh.face([(*at(e, s, d), under) for s, d in ((s0, depth), (s1, depth), (s1, 0), (s0, 0))],
                      [(s0, depth), (s1, depth), (s1, 0), (s0, 0)], p["inside"])
            for before, s in ((i == 0 or not open_bays[i - 1], s0), (i == n - 1 or not open_bays[i + 1], s1 - 0.1)):
                if before:                                      # the end of a row of open bays
                    block(e, s, s + 0.1, 0.2, depth, bottom, under, p["inside"])
            features.append(dict(kind="opening", side=f"wall{k}", s0=s0 + half, s1=s1 - half, z0=z + sill - ground, z1=under - ground,
                                 source="assumed", confidence=0.4))
        block(e, 0, e["L"], 0, 0.3, under, deck, trim)          # the edge of the slab
        gap = [(0, e["L"])]
        if gate and gate[2] == k:
            gap = [(0, gate[3] - p["gate"] / 2), (gate[3] + p["gate"] / 2, e["L"])]
            features.append(dict(kind="door", side=f"wall{k}", s0=gap[0][1], s1=gap[1][0], z0=deck - ground, z1=deck - ground + p["parapet"],
                                 ground=0.0, source="assumed", confidence=0.3))
        for s0, s1 in gap:
            block(e, s0, s1, 0, 0.2, deck, deck + p["parapet"], wall)
    return features, deck - ground
