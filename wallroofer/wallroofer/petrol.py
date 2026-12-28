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
    usual = [[0, p["stripe"][0], p["edge"]], [*p["stripe"], p["colour"]], [p["stripe"][1], p["thick"], p["edge"]]]
    for z0, z1, mat, *out in p.get("bands") or usual:           # a band with a fourth number stands out from the edge
        band(face, orient(outline.buffer(out[0], join_style="mitre") if out else outline), under + z0, under + z1, mat, bool(out))
    c = np.asarray(orient(outline).exterior.coords)
    for a, b in zip(c, c[1:]):
        L = float(np.hypot(*(b - a)))
        if L > 0.02:
            face([(*b, top - p["parapet"]), (*a, top - p["parapet"]), (*a, top), (*b, top)], [(0, 0), (L, 0), (L, p["parapet"]), (0, p["parapet"])], p["edge"])


def band(face, outline, z0, z1, mat, ledges=False):
    """A strip round the outline, with its upper and lower side if it stands out."""
    c = np.asarray(outline.exterior.coords)
    for a, b in zip(c, c[1:]):
        L = float(np.hypot(*(b - a)))
        if L > 0.02 and z1 - z0 > 0.01:
            face([(*a, z0), (*b, z0), (*b, z1), (*a, z1)], [(0, z0), (L, z0), (L, z1), (0, z1)], mat)
    if ledges:
        rim = shapely.difference(outline, outline.buffer(-0.35, join_style="mitre"))
        for t in triangles(rim):
            face([(*q, z1) for q in t], t, mat)
            face([(*q, z0) for q in t[::-1]], t[::-1], mat)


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
            facades.column(face, g.at(a, b), floor, under, dict({"size": p["size"]} if p.get("size") else {"radius": p["radius"]}, material=p["post"]), u)
            places.append(g.at(a, b))
            features.append(dict(kind="column", source="assumed", confidence=0.4))
        spots = [(a + d) / 2 for a, d in zip(stops, stops[1:])]
        if p.get("pump_at"):                                    # pumps beside the columns: distances from each of them
            spots = [a + d for a in stops for d in p["pump_at"]]
        for m in spots:
            pump(g, m, b, floor + KERB, p)
            features.append(dict(kind="pump", source="assumed", confidence=0.4))
    return features, places


def pump(g, a, b, z, p):
    """A pump: a coloured body, a dark front with its displays, a coloured top and the hoses at its ends."""
    L, W, H = PUMP
    low, top = p.get("pump_foot") or p["pump"], p.get("pump_top") or p["colour"]
    g.box(a - L / 2, a + L / 2, b - W / 2, b + W / 2, z, z + 0.45, low)
    g.box(a - L / 2, a + L / 2, b - W / 2, b + W / 2, z + 0.45, z + 0.95, p["pump"])
    g.box(a - L / 2 + 0.03, a + L / 2 - 0.03, b - W / 2 + 0.03, b + W / 2 - 0.03, z + 0.95, z + 1.4, "trim_dark")
    g.box(a - L / 2, a + L / 2, b - W / 2, b + W / 2, z + 1.4, z + H, top)
    for s in (-1, 1):
        for q in (-0.12, 0.12):
            x = a + s * (L / 2 + 0.05)
            g.box(x - 0.04, x + 0.04, b + q - 0.04, b + q + 0.04, z + 0.55, z + 1.25, "trim_dark")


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
    for q in p.get("sign_on_edge") or ():                       # the name on the edge of the canopy
        board(mesh.face, dict(q, at=None), None, library, under - ground, ground, outline)
        features.append(dict(kind="sign", source="set by hand", confidence=1.0))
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


def board(face, item, local, library, bottom=None, ground=0.0, outline=None):
    """A sign with the same picture on both sides, such as a price pylon.

    at, bearing (the way its front looks), material; width and height if not those of the material; bottom, the height of its
    lower edge; depth, sides (material of its edges), base ([how far it reaches out, height] of a concrete foot),
    legs (how high it stands on two legs, and their material), one_sided, back (material of the other side, if its picture differs),
    shape (one of SHAPES: the sign is cut to that outline) and round_top (material of a round top edge, with a shape). On the edge of a canopy: side (compass bearing) and along
    (metres from the middle of that side) instead of at and bearing.
    """
    info = library.materials[item["material"]]
    W, H, D = item.get("width", info["width_m"]), item.get("height", info["height_m"]), item.get("depth", 0.3)
    if item.get("at") is None:
        c, best = np.asarray(outline.exterior.coords), None
        a = math.radians(item["side"])
        for p, q in zip(c, c[1:]):
            d = (q - p) / max(float(np.hypot(*(q - p))), 1e-6)
            if best is None or np.array((d[1], -d[0])) @ (math.sin(a), math.cos(a)) > best[0]:
                best = float(np.array((d[1], -d[0])) @ (math.sin(a), math.cos(a))), (p + q) / 2, d
        _, middle, u = best
        at, z = middle + u * item.get("along", 0.0) + np.array((u[1], -u[0])) * (D / 2 + item.get("out", 0.0)), ground + bottom + item.get("bottom", 0.0)
    else:
        a = math.radians(item["bearing"])
        at, u, z = local(item["at"]), np.array((math.cos(a), -math.sin(a))), ground + item.get("bottom", 0.0)
    g, sides, legs = Block(face, at, u), item.get("sides", "trim_dark"), item.get("legs")
    if legs:
        for s in (-1, 1):
            x = s * (W / 2 - 0.09)
            g.box(x - 0.09, x + 0.09, -D / 2, D / 2, z - 0.4, z + legs[0], legs[1])
        z += legs[0]
    if item.get("base"):
        out, high = item["base"]
        g.box(-W / 2 - out, W / 2 + out, -D / 2 - out, D / 2 + out, z - 0.6, z + high, "plinth_concrete")
        z += high
    front = 1 if item.get("at") is None else -1
    pictures = {front: item["material"], -front: item.get("back", item["material"])}
    if item.get("shape"):
        if front < 0:                                           # so that the outline runs from left to right in front
            g, pictures = Block(face, at, -u), {1: pictures[-1], -1: pictures[1]}
        shaped(face, g, SHAPES[item["shape"]](W, H), W, H, D, z, sides, pictures, item.get("round_top"))
        return
    g.box(-W / 2, W / 2, -D / 2, D / 2, z, z + H, sides)
    for s in (front,) if item.get("one_sided") else (1, -1):
        p, q = g.at(-s * W / 2, -s * (D / 2 + 0.012)), g.at(s * W / 2, -s * (D / 2 + 0.012))
        face([(*p, z), (*q, z), (*q, z + H), (*p, z + H)], [(0, 0), (1, 0), (1, 1), (0, 1)], pictures[s])


def arc(x, z, r, a, b, n=9):
    return [(x + r * math.cos(t), z + r * math.sin(t)) for t in np.radians(np.linspace(a, b, n))]


def neste_pylon(W, H):
    """The outline of Neste Oil's tall pylon: round on the left, with a step down on the right."""
    k = W / 1.7
    r = 0.73 * k
    return [(0, 0), (W, 0), (W, H - 0.27 * k), (1.46 * k, H - 0.27 * k), (1.46 * k, H), *arc(r, H - r, r, 90, 180, 17)]


def portal(W, H, leg=0.06, board=0.42):
    """A low board on two narrow legs that are one with it. The board takes this share of the height."""
    x, top, r = leg * W, H * (1 - board), 0.09 * W
    return [(0, 0), (x, 0), *arc(x + r, top - r, r, 180, 90), *arc(W - x - r, top - r, r, 90, 0), (W - x, 0), (W, 0), (W, H), (0, H)]


# The outlines a sign can have besides a plain box: points from its left lower corner, counter-clockwise, for a width and height.
SHAPES = {"neste_pylon": neste_pylon, "portal": portal, "low_portal": lambda W, H: portal(W, H, 0.09, 0.82)}


def shaped(face, g, ring, W, H, D, z, sides, pictures, round_top=None):
    """A sign cut to an outline, with its pictures on both sides. round_top: material of a top edge that is round from front to back."""
    r = D / 2 if round_top else 0.0
    ring = [(x - W / 2, min(h, H - r)) for x, h in ring]
    for t in triangles(orient(shapely.Polygon(ring))):
        for s in (1, -1):
            q = t if s > 0 else t[::-1]                         # the other side is seen from the other way
            face([(*g.at(x, -s * D / 2), z + h) for x, h in q], [(0.5 + s * x / W, h / H) for x, h in q], pictures[s])
    for (x0, h0), (x1, h1) in zip(ring, ring[1:] + ring[:1]):
        if round_top and min(h0, h1) >= H - r:
            continue
        L = math.dist((x0, h0), (x1, h1))
        face([(*g.at(x0, -D / 2), z + h0), (*g.at(x0, D / 2), z + h0), (*g.at(x1, D / 2), z + h1), (*g.at(x1, -D / 2), z + h1)],
             [(0, 0), (D, 0), (D, L), (0, L)], sides)
    if round_top:
        bow = arc(0, H - r, r, 180, 0, 9)
        for (v0, h0), (v1, h1) in zip(bow, bow[1:]):
            face([(*g.at(-W / 2, v0), z + h0), (*g.at(W / 2, v0), z + h0), (*g.at(W / 2, v1), z + h1), (*g.at(-W / 2, v1), z + h1)],
                 [(0, 0), (W, 0), (W, 0.1), (0, 0.1)], round_top)
        for x, q in ((W / 2, bow[::-1]), (-W / 2, bow)):
            face([(*g.at(x, v), z + h) for v, h in q], q, sides)


# Letters as strokes on a grid 1 wide and 1.2 high from their left lower corner, in the way of Neste's old and new names.
LETTERS = {"N": [(0, 0, 0, 1.2), (0, 1.2, 1, 1.2), (1, 0, 1, 1.2)], "E": [(0, 0, 0, 1.2), (0, 0, 1, 0), (0, 0.6, 0.9, 0.6), (0, 1.2, 1, 1.2)],
           "S": [(0, 0, 1, 0), (1, 0, 1, 0.6), (0, 0.6, 1, 0.6), (0, 0.6, 0, 1.2), (0, 1.2, 1, 1.2)], "T": [(0.5, 0, 0.5, 1.2), (0, 1.2, 1, 1.2)],
           "O": [(0, 0, 0, 1.2), (1, 0, 1, 1.2), (0, 0, 1, 0), (0, 1.2, 1, 1.2)], "I": [(0.1, 0, 0.1, 1.2)], "L": [(0, 0, 0, 1.2), (0, 0, 0.9, 0)]}


def letters(face, item, local):
    """Upright letters on a frame, such as a name on a roof: at (the middle), bearing (the way they look), text, height, bottom, material."""
    a = math.radians(item["bearing"])
    g, k, z = Block(face, local(item["at"]), (-math.cos(a), math.sin(a))), item["height"] / 1.4, item["bottom"]
    steps = [0.75 if c in " I" else 1.5 for c in item["text"]]
    x, t, d = -(sum(steps) - 0.5) * k / 2, 0.11 * k, item.get("depth", 0.12) / 2
    ends = x, -x
    for c, w in zip(item["text"], steps):
        for x0, z0, x1, z1 in LETTERS.get(c, ()):
            g.box(x + x0 * k - t, x + x1 * k + t, -d, d, z + (z0 + 0.1) * k - t, z + (z1 + 0.1) * k + t, item.get("material", "trim_white"))
        x += w * k
    for h in (0.25, 0.95):                                      # the frame behind them
        g.box(ends[0], ends[1], d + 0.03, d + 0.07, z + h * k, z + h * k + 0.05, "trim_dark")
    for q in np.linspace(ends[0] + 0.2, ends[1] - 0.2, 4):
        g.box(q - 0.03, q + 0.03, d + 0.03, d + 0.09, z - 0.3, z + 1.2 * k, "trim_dark")


def concrete_canopy(face, item, local):
    """A canopy cast in concrete whose underside comes down in steps from the long sides to the columns and curves up at both ends.

    outline: corners of the roof. bearing: of the long axis, which goes through its middle. top, edge (thickness of the thin rim), roof, material.
    steps: [distance from the long side, height of its underside], from the edge inwards. ends: length of the curved ends.
    columns: along (from the middle), across, radius. light: material of the light tubes along the steps. bottom: height of the ground.
    """
    outline = orient(shapely.Polygon([local(q) for q in item["outline"]]))
    a = math.radians(item["bearing"])
    g = Block(face, np.asarray(outline.centroid.coords[0]), (math.sin(a), math.cos(a)))
    own = lambda q: (float((np.asarray(q) - g.c) @ g.u), float((np.asarray(q) - g.c) @ g.v))
    flat = orient(shapely.Polygon([own(q) for q in outline.exterior.coords]))
    top, rim, mat = item["top"], item["top"] - item["edge"], item.get("material", "concrete_light")
    P = lambda s, d, z: (*g.at(s, d), z)
    for t in triangles(flat):
        face([P(*q, top) for q in t], t, item["roof"])
        face([P(*q, rim) for q in t[::-1]], t[::-1], mat)
    c = list(flat.exterior.coords)
    for p, q in zip(c, c[1:]):
        L = math.dist(p, q)
        face([P(*p, rim), P(*q, rim), P(*q, top), P(*p, top)], [(0, 0), (L, 0), (L, top - rim), (0, top - rim)], item.get("trim", "trim_dark"))
    s0, d0, s1, d1 = flat.buffer(-0.3, join_style="mitre").bounds
    half = min(-d0, d1) + 0.3
    lowest = item["steps"][-1][1]
    E, wide = item["ends"], half - item["steps"][0][0] * 0.35   # the curved ends are a bit wider than the upper step

    def across(s):
        """How far the underside reaches at a distance along the axis, inside the rim."""
        cut = flat.buffer(-0.3, join_style="mitre").intersection(LineString([(s, -99), (s, 99)]))
        lo, hi = (cut.bounds[1], cut.bounds[3]) if not cut.is_empty else (0.0, 0.0)
        return max(lo, -wide), min(hi, wide)
    above = rim
    for k, (inset, z) in enumerate(item["steps"]):              # the stepped middle
        w = half - inset
        g.box(s0 + E, s1 - E, -w, w, z, above + 0.02, mat)
        if item.get("light"):
            for d in (-1, 1):
                y = d * (w + 0.07)
                g.box(s0 + E + 0.3, s1 - E - 0.3, y - 0.05, y + 0.05, above - 0.17, above - 0.07, item["light"])
        above = z
    rise = [(E * (1 - math.cos(v)), lowest + (rim - lowest) * (1 - math.sin(v))) for v in np.linspace(math.pi / 2, 0, 9)]
    for way, end in ((-1, s0), (1, s1)):
        line = [(end - way * x, z) for x, z in rise]            # from the lowest step up to the tip
        for (p, z0), (q, z1) in zip(line, line[1:]):
            (a0, a1), (b0, b1) = across(p), across(q)
            L = math.hypot(q - p, z1 - z0)
            pts, uv = [P(p, a0, z0), P(p, a1, z0), P(q, b1, z1), P(q, b0, z1)], [(a0, 0), (a1, 0), (b1, L), (b0, L)]
            face(*((pts, uv) if way < 0 else (pts[::-1], uv[::-1])), mat)
            for d, a, b in ((-1, a0, b0), (1, a1, b1)):         # its sides, up to the rim
                pts, uv = [P(p, a, z0), P(q, b, z1), P(q, b, rim), P(p, a, rim)], [(p, z0), (q, z1), (q, rim), (p, rim)]
                face(*((pts[::-1], uv[::-1]) if (d > 0) == (way > 0) else (pts, uv)), mat)
        x = end - way * E                                       # and the wall towards the steps
        lo, hi = across(x)
        q, uv = [P(x, lo, lowest), P(x, hi, lowest), P(x, hi, rim), P(x, lo, rim)], [(0, 0), (hi - lo, 0), (hi - lo, rim - lowest), (0, rim - lowest)]
        face(*((q[::-1], uv[::-1]) if way < 0 else (q, uv)), mat)
    ground = item.get("bottom", 0.0)
    pillars = item["columns"]
    p = {**item["sizes"], **item.get("pumps", {})}
    for s in pillars["along"]:
        reach = max(abs(d) for d in pillars["across"])
        g.box(s - 0.75, s + 0.75, -reach - 1.2, reach + 1.2, ground - 0.8, ground + KERB, "plinth_concrete")
        for d in pillars["across"]:
            facades.column(face, g.at(s, d), ground, lowest, dict(radius=pillars["radius"], material=mat), g.u)
        turned = Block(face, g.at(s, 0), g.v)
        for d in item.get("pump_at", (0.0,)):
            pump(turned, d, 0.0, ground + KERB, p)
