"""Build one real building: a footprint with fitted roof parts, dressed in a style."""
import json
import math
import zlib
from dataclasses import replace

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import split, unary_union

from . import domes, doors, facades, parking, petrol, tower
from .geometry import CORNER, LOGGIA_H, LOGGIA_W, PIPE_END, PIPE_R, Mesh, Part, tidy_log, triangles
from .roofs import SKIRT, Cell, Roof, axes, cuts, divide, fit, fit_one, quality

PARAPET = 0.35
SPOT, SPOT_WALL = 2.5, 1.6      # a door on the map is this close to its wall at most, and the wall at least this long
INNER = 6.0               # a door in a recess can be given at the edge of the building, this far from its wall
ROAD_CLEAR, LEAST_CLEAR = 4.5, 2.5   # metres over a road inside a building; with less than the second one there is no opening
UNDER_ROOF = 0.4         # between the ceiling of such an opening and the roof
PILLAR = 0.35            # radius of the pillars in it
BALCONY_APART = 7.5      # columns of balconies on one side are at least this far apart, but for the two at one stairwell
FLATS = 8.0               # a wall this long gets its windows by stairwells
ROW_HOUSE = 3             # styles with a door in every third bay or closer have one for each home
ABOVE_ROOF = 0.3          # a window this much above a lower roof beside it
ROOM = 1.5                # a window needs a room this deep behind it
SLIVER = 0.5             # smallest piece of a roof part worth keeping, square metres
NARROW = 1.5              # a piece of the footprint narrower than this has no room inside, only wall
TOUCH, SHARED_WALL = 0.1, 1.0      # buildings this close, along this much wall, are connected
SPLIT = 1.5               # half the width that a part with its own material needs at least
SHARED_EAVE = 8.0         # it shares the eave of a wall in line with its end, up to this far away
LOW_STEP = 1.0            # a lower step than this between two sloping roofs is sheet metal, not wall
LOWEST_EAVE = 2.2         # roofs measured lower than this above the ground are lifted to it
ROAD_REACH = 80           # roads and highways further than this do not affect the entrance
SHORTEST_FRONT = 3.0      # a short wall needs this length to get the entrance
LONG = 20, 2.2            # a long building: at least this many metres, and this many times its width
HIGH_STOREY, SURELY = 4.0, 4   # a low use class does not limit a building this many storeys high, unless they are as high as in a hall
MORE_STEPS = 12           # steps added at the foot of a stair where the ground falls away, at most
SAME_DOOR = 2.5         # metres; a door of the map or the rules this close to the one at the top of outdoor stairs is the same door
HIGH_DOOR = 1.8         # metres above the ground: from here there can be another door below the one at the top of the stairs
MOST_STEPS = 0.9          # a door further than this above its usual height is moved down instead of getting steps
LEAST_PLINTH = 0.3        # visible concrete under a wall that continues down a slope
ABOVE_DOOR = 0.25         # wall between a door and a window above it
TALL_PLINTH = 1.1         # a plinth this tall gets basement windows
LOW_WINDOW = 0.6          # their height
BELOW_FLOOR = 0.2         # wall between them and the floor above
BASEMENT_DOOR = 1.9       # a door to the basement is at least this high
STEEP_SHED = 100, 15      # a building up to this area with a steeper shed roof gets the roof of its style
PORCH_WIDTH = 4.8         # a closed porch (kuisti) of a detached house is narrower than this,
PORCH_DOOR = 1.7          # its door needs a wall this long
PORCH_AREA = 3, 16        # and this big, square metres
ONE_ROOF = 0.55, 30       # share of points within 0.3 m, and slope, that one gable over the whole house needs
TREE = 0.7, 20           # a part far too high for its style is a tree over the roof with a smaller share of points within 0.3 m, or fewer points
READ = {"parts.0.roof.material", "parts.0.roof.sloped_material"}      # what tools/roof_colours.py writes, with a "source"
KNOWN = 0.82, 1.4, 1.1   # a known number of floors is used when a storey is this many times as high as in the style; the third: at most
BASEMENT, CELLAR = 1.0, 0.8     # with it: highest plinth, and how much more room a storey below the lowest one needs
LOW_CLASSES = "42211", "42221", "42231", "42241", "42251", "42261"      # one or two storeys
TOUCH = 0.2               # walls closer than this to another building are shared walls


def rectangle(centre, u, length, width):
    """Rectangle centred on a point with its long side along u."""
    c, u = np.asarray(centre), np.asarray(u)
    v = np.array([-u[1], u[0]])
    return Polygon([c + u * a * length / 2 + v * b * width / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def only_areas(shape):
    """The polygons of a shape. Overlays can leave stray lines and points, and the next overlay would refuse those."""
    return shapely.MultiPolygon([g for g in shapely.get_parts(shape) if g.geom_type == "Polygon"])


def pieces(shape):
    """The shape with coordinates rounded to a millimetre, so that neighbouring shapes meet exactly.

    Very narrow necks close, which can leave more than one polygon. Slivers are left out.
    """
    try:
        shape = shapely.set_precision(shape, 0.001)
    except shapely.GEOSException:                               # round without repairing first
        shape = shapely.make_valid(shapely.set_precision(shape, 0.001, mode="pointwise"))
    found = [without_spikes(p) for p in shapely.get_parts(shape) if p.geom_type == "Polygon"]
    found = sorted((p for p in found if not p.is_empty), key=lambda p: -p.area)
    return found[:1] + [p for p in found[1:] if p.area >= SLIVER]


def free_of_grid(shape):
    """The same shape without its rounding grid. A buffer of a shape on a grid can come out empty."""
    return shapely.set_precision(shape, 0, mode="pointwise")


def without_spikes(polygon):
    """Leave out needles about a centimetre wide. Along another part they would hide its outer wall."""
    smooth = free_of_grid(polygon).buffer(-0.01, join_style="mitre").buffer(0.01, join_style="mitre")
    if polygon.hausdorff_distance(smooth) < 0.05:
        return polygon
    parts = shapely.get_parts(shapely.set_precision(smooth, 0.001))
    return max(parts, key=lambda p: p.area) if len(parts) else Polygon()


def tidy(shape):
    """The largest of the pieces."""
    return pieces(shape)[0]


def narrow_pieces(polygon):
    """The footprint without its narrow pieces, and those pieces, such as an end wall that continues past the front."""
    half, polygon = NARROW / 2, free_of_grid(polygon)
    body = polygon.buffer(-half, join_style="mitre").buffer(half - 0.01, join_style="mitre").intersection(polygon)
    body = body.buffer(0.01, join_style="mitre").intersection(polygon)      # the detour keeps slivers of the pieces out
    body = unary_union([g for g in shapely.get_parts(body) if g.geom_type == "Polygon"])
    rest = polygon.difference(body.buffer(0.02, join_style="mitre"))
    return body, [p for p in shapely.get_parts(rest) if p.geom_type == "Polygon" and p.area > 0.02]


def roof_outline(polygon, overhang, whole=False):
    """Roof area in plan with overhangs.

    A narrow piece gets no overhang of its own. If a wall of the body stands in line with its end,
    the roof continues straight from that wall to the piece. whole: a narrow building by itself.
    """
    body, narrow = narrow_pieces(polygon)
    if body.is_empty:
        return polygon.buffer(overhang if whole else 0, join_style="mitre")
    if not narrow:
        return polygon.buffer(overhang, join_style="mitre")
    walls = [(p, (q - p) / np.hypot(*(q - p)), float(np.hypot(*(q - p))))
             for g in shapely.get_parts(body) for ring in rings(g) for p, q in zip(ring[:-1], ring[1:]) if np.hypot(*(q - p)) >= NARROW]
    covered = [body]
    for piece in narrow:
        corners, best = np.asarray(piece.exterior.coords), None
        root = piece.buffer(0.05, join_style="mitre").intersection(body).centroid
        if root.is_empty:
            continue
        points_to = np.array(piece.centroid.coords[0]) - root.coords[0]
        points_to = points_to / (np.hypot(*points_to) or 1)
        for p, u, L in walls:
            out = np.array([u[1], -u[0]])
            if out @ points_to < 0.9:
                continue
            along, ahead = (corners - p) @ u, (corners - p) @ out
            gap = max(along.min() - L, -along.max())        # sideways from the wall to the piece
            if abs(ahead.max()) > max(0.3, overhang) or not -0.1 < gap < SHARED_EAVE:
                continue
            a, b = (L - 0.1, along.max()) if along.min() > L / 2 else (along.min(), 0.1)
            bay = Polygon([p + u * s + out * d for s, d in ((a, ahead.min() - 0.1), (b, ahead.min() - 0.1), (b, 0), (a, 0))])
            if best is None or gap < best[0]:
                best = gap, bay
        if best:
            covered.append(best[1])
    return unary_union([unary_union(covered).buffer(overhang, join_style="mitre"), polygon])


def split_porch(footprint):
    """The footprint without its closed porch (kuisti), and the porch or None."""
    whole, half = free_of_grid(footprint), PORCH_WIDTH / 2
    body = whole.buffer(-half, join_style="mitre").buffer(half, join_style="mitre").intersection(whole)
    if body.is_empty:
        return footprint, None
    found = [p for g in shapely.get_parts(whole.difference(body)) if g.geom_type == "Polygon" for p in [without_spikes(g)]
             if not p.is_empty and PORCH_AREA[0] <= p.area <= PORCH_AREA[1]]
    if not found:
        return footprint, None
    porch = max(found, key=lambda p: p.area)
    box_ = np.asarray(porch.minimum_rotated_rectangle.exterior.coords)
    if min(np.hypot(*(box_[1] - box_[0])), np.hypot(*(box_[2] - box_[1]))) < NARROW:
        return footprint, None
    porch = tidy(porch)
    return tidy(shapely.difference(footprint, porch, grid_size=0.001)), porch


def without_tree_tops(cells, ground, highest):
    """The roof parts of a low building when some were fitted to trees over it: those get a flat roof at the eave of the others.

    highest: height above the ground that no such building reaches. Without any other part the list is empty.
    """
    tree = [c.median - ground > highest and not c.fit.get("by_hand") and (c.fit["within_30cm"] < TREE[0] or c.fit["points"] < TREE[1]) for c in cells]
    good = [c for c, t in zip(cells, tree) if not t]
    if not good:
        return []
    main = max(good, key=lambda c: c.polygon.area)
    eave = float(main.roof.z(*np.vstack(rings(main.polygon)).T).min())
    return [replace(c, roof=Roof("flat", eave), points=None, median=eave, fit=dict(c.fit, tree=True)) if t else c for c, t in zip(cells, tree)]


def measured(cells, area):
    """Roof points of the fitted parts inside an area."""
    found = [c.points + [*c.polygon.centroid.coords[0], 0] for c in cells if c.points is not None]
    points = np.vstack([np.empty((0, 3)), *found])
    return points[shapely.contains_xy(area, *points[:, :2].T)]


def one_gable(body, cells, whole=False):
    """One gable over the body of a house, from the points of all its fitted parts, or [] if they do not suit it.

    A few points on a small house are easily split into two gables with slightly different heights.
    If the body is not a rectangle and `whole` is not set, the gable covers the best piece cut off along its walls, and the rest is fitted again.
    """
    points = measured(cells, body)
    centre = np.array(body.centroid.coords[0])

    def gable(shape, ridges=(True, False)):
        """The gable over a shape and how many points agree, or None."""
        p = points[shapely.contains_xy(shape, *points[:, :2].T)] - [*centre, 0]
        if len(p) < 8:
            return None
        plan, best = shapely.transform(shape, lambda c: c - centre), None
        for middle in ridges:                               # rather with the ridge in the middle
            fitted = fit_one(p[:, :2], p[:, 2], plan, 1.0, middle)
            if not fitted or fitted[1].kind != "gable" or fitted[1].pitch < ONE_ROOF[1]:
                continue
            share = quality(p[:, :2], p[:, 2], fitted[1])
            if share["within_30cm"] >= ONE_ROOF[0] and (not best or share["within_30cm"] > best.fit["within_30cm"] + 0.15):
                best = Cell(shape, np.arange(len(p)), fitted[1].moved(*centre), fitted[0], float(np.median(p[:, 2])), share)
        return best

    if whole or body.area >= 0.9 * body.minimum_rotated_rectangle.area:
        found = gable(body)
        return [found] if found else []
    best = []
    for lines, extra in cuts(body):
        shapes = sorted((tidy(g) for g in divide(body, lines)), key=lambda g: -g.area)
        if extra or len(shapes) < 2 or shapes[0].area < 0.6 * body.area:
            continue
        main = gable(shapes[0], (True,))
        rest = [fit(g, points[shapely.contains_xy(g, *points[:, :2].T)]) for g in shapes[1:]]
        if main and all(rest) and (not best or len(main.index) * main.fit["within_30cm"] > len(best[0].index) * best[0].fit["within_30cm"]):
            best = [main, *(c for r in rest for c in r)]
    return best


def porch_roof(porch, body, eave, part):
    """Gable over a closed porch, its ridge towards the house. The eave is never above the one of the house."""
    r, n = part["roof"], None
    for w in find_walls(porch, [(body, True)]):
        if w["shared"] and (n is None or w["L"] > n[0]):
            n = w["L"], w["u"]
    v = n[1] if n else axes(porch)[0]
    t = np.asarray(porch.exterior.coords) @ v
    slope = math.tan(math.radians(r["pitch"]))
    eave = max(LOWEST_EAVE, min(part["plinth"] + part["storey_h"], eave)) + r["thickness"]
    return Roof("gable", eave + slope * np.ptp(t) / 2, -slope, tuple(map(float, v)), float(t.min() + t.max()) / 2)


def rings(polygon):
    polygon = orient(polygon)
    return [np.asarray(r.coords) for r in [polygon.exterior, *polygon.interiors]]


def find_walls(polygon, neighbours):
    """Walls of a part, cut where another part or building begins or ends.

    neighbours: (polygon, part or None). Returns dicts with p, u, L and the
    touching neighbour, if any.
    """
    out = []
    for ring in rings(polygon):
        for p, q in zip(ring[:-1], ring[1:]):
            L = float(np.hypot(*(q - p)))
            if L < 0.02:
                continue
            u = (q - p) / L
            spans = []
            for other, part in neighbours:
                hit = LineString([p, q]).intersection(other.buffer(TOUCH if part is None else 0.02))
                for g in getattr(hit, "geoms", [hit]):
                    if g.geom_type == "LineString" and g.length > 0.4:
                        s = sorted((np.asarray(g.coords) - p) @ u)
                        spans.append((max(0, s[0]), min(L, s[-1]), part))
            stops = sorted({0.0, L, *(round(x, 3) for s in spans for x in s[:2] if 0.3 < x < L - 0.3)})
            for a, b in zip(stops[:-1], stops[1:]):
                mid = (a + b) / 2
                hit = [s for s in spans if s[0] <= mid <= s[1]]
                out.append(dict(p=p + u * a, u=u, L=b - a, shared=bool(hit),
                                part=next((s[2] for s in hit if s[2] is not None), None)))
    return out


def outward(wall):
    return np.array([wall["u"][1], -wall["u"][0]])


class SitePart(Part):
    """One part of a real building. x and y are metres from the tile centre, z from the ground."""
    columns = None              # places of the balcony columns so far, outside Otaniemi
    falling_ground = False      # True: steps at a door go on down to where the ground is

    def __init__(self, spec, polygon, roof, base, mesh, log, library, terrain):
        self.terrain = terrain                                  # ground height at x, y
        self.s, self.mesh, self.log, self.lib = spec, mesh, log, library
        self.polygon, self.fit, self.base_z = polygon, roof, base
        self.r = spec["roof"]
        self.flat = roof.kind == "flat"
        corners = np.vstack(rings(polygon))
        self.H = float(roof.z(*corners.T).min()) - (0 if self.flat else self.r["thickness"])
        self.highest = float(roof.z(*corners.T).max())
        if roof.kind in ("gable", "hip", "arch") or roof.kind == "mansard" and roof.inner != "shed":
            self.highest = roof.a
        self.top = self.H + (PARAPET if self.flat else 0)
        self.walls = {}
        self.porch = False                                      # a closed porch (kuisti) with the entrance
        self.passages = ()
        self.building = [self]                                  # all parts of the building
        self.under_domes = Polygon()
        self.tall = 0.0                                         # how much higher the ground floor is than the others
        self.missed = []                                        # openings from its file that had no room

    def world(self, x, y, z):
        return x, y, z + self.base_z

    def highest_at(self, spots):
        """The highest point of the roof at some points, with the parapet of a flat one."""
        return max(float(self.fit.z(*q)) for q in spots) + (PARAPET if self.flat else 0)

    def has_room(self, name, a, b, z):
        """True if there is a room behind a wall between two points along it: the building is deep enough at that height."""
        lines = [LineString([self.at(name, k, 0, -out)[:2] for out in (0.05, ROOM)]) for k in np.linspace(a, b, 5)]
        for line in lines:                                      # one is enough: rooms in sharp corners are fine
            left = line.difference(self.polygon)
            for part in self.building:
                if left.length > 0.05 and part is not self and part.polygon.intersects(left):
                    behind = left.intersection(part.polygon)
                    if part.under(*behind.centroid.coords[0]) > z:
                        left = left.difference(part.polygon)
            if left.length <= 0.05:
                return True
        return False

    def floor(self, k):
        return self.s["plinth"] + k * self.s["storey_h"] + (self.tall if k > 0 else 0.0)

    def storey_at(self, z):
        """The number of the storey at a height."""
        s = self.s
        k = math.floor((z - s["plinth"]) / s["storey_h"])
        return k if not self.tall or k < 0 else 0 if z < self.floor(1) else math.floor((z - self.tall - s["plinth"]) / s["storey_h"])

    def level(self, k):
        """What the style or the building's file says about one floor only."""
        for item in self.s.get("levels") or []:
            if k in facades.floors_of(item, self.s["storeys"]):
                return item
        return {}

    def side(self, name):
        w = self.walls[name]
        return w["p"], w["u"], w["L"]

    def under(self, x, y):
        return self.top if self.flat else float(self.fit.z(x, y)) - self.r["thickness"]

    def profile(self, name):
        w = self.walls[name]
        if w["part"] is not None:                               # hidden behind a taller part
            spots = [w["p"] + w["u"] * w["L"] * k for k in (0, 0.25, 0.5, 0.75, 1)]
            if all(float(w["part"].fit.z(*q)) >= self.fit.z(*q) - 0.01 for q in spots):
                return []
        L, stops = w["L"], {0.0, w["L"]}
        line = LineString([w["p"], w["p"] + w["u"] * L])
        for face, _ in self.fit.faces():                        # the wall top bends where roof planes meet
            hit = line.intersection(face)
            if hit.geom_type == "LineString" and hit.length > 1e-3:
                stops |= {round(float((np.array(c) - w["p"]) @ w["u"]), 4) for c in hit.coords}
        stops = sorted((min(L, max(0.0, s)) for s in stops), reverse=True)
        stops = [s for i, s in enumerate(stops) if i == 0 or stops[i - 1] - s > 1e-3]
        top = [(s, self.under(*self.at(name, s, 0)[:2])) for s in stops]
        shape = Polygon([(0, -99), (L, -99)] + top).intersection(box(-1, w["bottom"], L + 1, 999))
        for area, height in self.passages:
            gap = line.intersection(area.buffer(0.02, join_style="mitre"))
            inner = shapely.transform(line, lambda c: c - outward(w) * 0.3).intersection(area)
            if not inner.buffer(0.7).covers(gap):               # where the outline only runs along the wall, the wall stays
                gap = inner
            for g in getattr(gap, "geoms", [gap]):
                if g.geom_type == "LineString" and g.length > 0.1:
                    a, b = sorted(float((np.array(c) - w["p"]) @ w["u"]) for c in (g.coords[0], g.coords[-1]))
                    shape = shape.difference(box(a if a > 0.05 else -1, -100, b if b < L - 0.05 else L + 1, height))
        if shape.geom_type != "Polygon" or shape.area < 0.05:
            return []
        return list(shape.exterior.coords)[:-1]

    def facade(self, name):
        return self.walls[name].get("material", self.s["wall"])

    def stripes(self, name):
        return self.walls[name].get("stripes", self.s.get("stripes"))

    def flashing(self, name):
        w = self.walls[name]
        if self.flat or w["part"] is None or w["part"].fit.kind == "flat":
            return None
        spots = [w["p"] + w["u"] * w["L"] * k for k in (0.02, 0.25, 0.5, 0.75, 0.98)]
        return self.r["trim"] if max(self.under(*q) - float(w["part"].fit.z(*q)) for q in spots) < LOW_STEP else None

    # -- slopes -----------------------------------------------------------
    def cells(self, name):
        """The wall in pieces of about 3 m: ground height beside it, and extra storeys that fit under the usual ones."""
        w, s = self.walls[name], self.s
        if "cells" not in w:
            L = w["L"]
            stops = np.linspace(0, L, max(1, round(L / 3)) + 1)
            cells = []
            for a, b in zip(stops[:-1], stops[1:]):
                spots = [self.at(name, k, 0, 1.0) for k in (a, (a + b) / 2, b)] + [self.at(name, (a + b) / 2, 0, 0.1)]
                ground = max(max(self.terrain(x, y) - self.base_z for x, y, _ in spots), 0.4 - s["below"])
                room = s["plinth"] - ground - LEAST_PLINTH - s.get("cellar", 0)
                cells.append(dict(a=float(a), b=float(b), ground=ground, lower=max(0, int(room / s["storey_h"]))))
            spare = lambda c, n: s["plinth"] - n * s["storey_h"] - LEAST_PLINTH - c["ground"]
            for i, c in enumerate(cells):                       # no single deep piece between shallower ones
                beside = [q["lower"] for q in cells[max(0, i - 1):i] + cells[i + 1:i + 2]]
                if beside:
                    c["lower"] = min(c["lower"], max(beside))
                if len(beside) == 2 and spare(c, min(beside)) > -0.6:
                    c["lower"] = max(c["lower"], min(beside))   # nor a shallow one over a small bump
            w["cells"] = cells
        return w["cells"]

    def base(self, name):
        cells, s = self.cells(name), self.s
        L = self.walls[name]["L"]
        boxes = [box(c["a"] if c["a"] > 0 else -1, -99, c["b"] if c["b"] < L else L + 1,
                     s["plinth"] - c["lower"] * s["storey_h"]) for c in cells]
        return unary_union(boxes), max(c["lower"] for c in cells)

    # -- openings ---------------------------------------------------------
    def rows(self, name):
        """The rows of the building's own facades on a wall: (stretch, where the wall begins on it, row, its floors)."""
        for stretch, at in self.walls[name].get("stretches", ()):
            for row in facades.rows(stretch.item, self.lib.windows):
                yield stretch, at, row, facades.floors_of(row, self.s["storeys"])

    def given(self, name, k, c):
        """True if the building's file tells what is on floor k at a place along a wall."""
        return any(row["own"] and k in on and -0.01 <= at + c <= stretch.length + 0.01 for stretch, at, row, on in self.rows(name))

    def more_steps(self, name, s, n, ground, rise):
        if not self.falling_ground or rise < 0.05:
            return 0
        for k in range(MORE_STEPS + 1):                         # the ground just in front of the lowest step
            x, y, _ = self.at(name, s, 0, 1.0 + 0.3 * (n + k - 1) + 0.15)
            if ground + rise * (1 - k) - (self.terrain(x, y) - self.base_z) <= max(rise, 0.18) + 0.05:
                return k
        return MORE_STEPS

    def threshold(self, name, kind, centre, width):
        """Height of a door on the lowest storey at a place, of the ground there, and True if the door goes down below the floor."""
        s = self.s
        near = [c for c in self.cells(name) if c["a"] < centre + width / 2 - 0.01 and c["b"] > centre - width / 2 + 0.01]
        storey = -min(c["lower"] for c in near) * s["storey_h"]
        spots = [self.at(name, centre + a, 0, out) for a in (-width / 2, 0, width / 2) for out in (0.1, 1.0)]
        ground = max(max(self.terrain(x, y) - self.base_z for x, y, _ in spots), 0.4 - s["below"])
        drive = (kind.startswith("garage") or kind == "dock")
        z = storey + (0.03 if drive else s["plinth"])
        moved = storey + min(0.0, s["plinth"]) - ground > (0.1 if drive else MOST_STEPS)    # a small difference is left to the steps
        return z - (storey - ground) if moved else max(z, ground + 0.05), ground, moved

    def placed(self, name):
        """Doors and windows at places that are known: first the doors, then those of the building's own facades."""
        s, w, found = self.s, self.walls[name], []
        if not w.get("doors") and not w.get("stair_doors") and not w.get("stretches"):
            return found
        outline = self.profile(name)
        if len(outline) < 3:
            return found
        wall = Polygon(outline).buffer(1e-4, join_style="mitre")

        def add(shape, o):
            if not wall.contains(shape) or any(shape.intersection(q).area > 1e-3 for q, _ in found):
                self.missed.append(dict(kind=o["kind"], side=name, s0=o["s0"], z0=o["z0"]))
                return
            found.append((shape, dict(o, side=name)))
        for d in (*w.get("stair_doors", ()), *w.get("doors", ())):
            tex, width, height = self.lib.doors[d["type"]][:3]
            width = min(d.get("width", width), w["L"] - 0.1)
            c = min(max(d["s"], width / 2 + 0.05), w["L"] - width / 2 - 0.05)
            z, ground, _ = self.threshold(name, d["type"], c, width)
            if "level" in d:
                z = d["level"] - self.base_z if d.get("on_stairs") else max(d["level"] - self.base_z, ground + 0.02)
            if d.get("on_stairs"):                              # the staircase or its platform is what one steps out on
                ground = z
            top = min((q[1] for q in outline if q[1] > 0.5), default=0)
            height = max(1.8, min(d.get("height", height), top - z - 0.08))
            add(box(c - width / 2, z, c + width / 2, z + height), dict(
                kind="door", texture=self.lib.opening_texture(tex, s), s0=c - width / 2, s1=c + width / 2, z0=z, z1=z + height, ground=round(min(ground, z), 2),
                source=d.get("source", "set by hand"), confidence=d.get("confidence", 1.0), **({"canopy": d["canopy"]} if d.get("canopy") else {})))
        for stretch, at, row, on in self.rows(name):
            for o in row["openings"]:
                kind = o["type"]
                tex, width, height, sill = self.lib.windows[kind][:4] if kind in self.lib.windows else (
                    s["wall"], LOGGIA_W, LOGGIA_H, 0.0) if kind == "recessed_balcony" else (*self.lib.doors["balcony"], 0.02)
                sill, height = o.get("sill", sill), o.get("height", height)
                for a, b in facades.pieces(o, width):
                    a, b = a * stretch.scale - at, b * stretch.scale - at
                    lo, hi = max(a, 0.0), min(b, w["L"])
                    if kind not in self.lib.windows:                # a balcony is not cut at a bend
                        if not 0 <= (a + b) / 2 < w["L"]:
                            continue
                        lo, hi = max(a, 0.02), min(b, w["L"] - 0.02)
                    if hi - lo < 0.02:
                        continue
                    for k in sorted(on):
                        z = self.floor(k) + sill
                        item = dict(kind="window" if kind in self.lib.windows else "loggia" if kind == "recessed_balcony" else "balcony_door",
                                    texture=self.lib.opening_texture(o.get("texture", tex), s) if kind != "recessed_balcony" else tex,
                                    s0=lo, s1=hi, z0=z, z1=z + height, source="set by hand", confidence=1.0)
                        if o.get("parapet"):
                            item["parapet"] = o["parapet"]
                        if item["kind"] == "window" and (lo > a + 1e-6 or hi < b - 1e-6):
                            item["share"] = (lo - a) / (b - a) if lo > a + 1e-6 else 0, (hi - a) / (b - a) if hi < b - 1e-6 else 1
                        add(box(lo, z, hi, z + height), item)
        return found

    def painted(self, name, pieces):
        s, L, over = self.s, self.walls[name]["L"], []
        for item in s.get("levels") or []:
            if item.get("wall"):
                over += [(box(-1, self.floor(k) if k else -99, L + 1, self.floor(k + 1)), item["wall"]) for k in facades.floors_of(item, s["storeys"])]
        for stretch, at, row, on in self.rows(name):
            for k in on:
                if row.get("wall"):
                    over.append((box(-at, self.floor(k), stretch.length - at, self.floor(k + 1)), row["wall"]))
                over += [(box(o["from"] * stretch.scale - at, self.floor(k) + o.get("bottom", 0.0), o["to"] * stretch.scale - at,
                              self.floor(k) + o["top"] if "top" in o else self.floor(k + 1)), o["material"]) for o in row["sections"]]
        for shape, material in over:
            under = shapely.union_all([p.intersection(shape) for p, mat, _ in pieces if mat != "plinth_concrete" or shape.bounds[1] > s["plinth"] - 0.01])
            pieces = [(p.difference(shape) if mat != "plinth_concrete" or shape.bounds[1] > s["plinth"] - 0.01 else p, mat, left)
                      for p, mat, left in pieces] + [(under, material, 0.0)]
        return pieces

    def openings(self, name):
        placed = self.placed(name)
        return [o for _, o in placed] + self.usual_openings(name, placed)

    def usual_openings(self, name, placed):
        """Doors and windows by the rules of the style, where the building's file or a known door doesn't say otherwise."""
        s, w = self.s, self.walls[name]
        win, site = w.get("windows", s.get("windows")), s["site"]
        long = w["long"] or bool(w.get("windows") or w.get("balconies")) and w["L"] >= 3       # windows chosen for this wall
        over = w["part"].highest_at if w.get("above") else None     # a lower part of the building stands in front
        if (w["shared"] and not over) or w["L"] < 1.6:
            return []
        if win and "others" in win and w["role"] not in win["sides"]:
            win = win["others"]                                 # another kind of windows on the other sides
        outline = self.profile(name)
        if len(outline) < 3:
            return []
        L, wall, found = w["L"], Polygon(outline).buffer(-0.04, join_style="mitre"), list(placed)
        corner = CORNER if L > 4 else 0.3
        bands = bool(win and win.get("band"))                   # windows side by side in one long strip on every storey

        def add(kind, spec, centre, z, confidence):
            tex, width, height = spec[:3]
            tex = self.lib.opening_texture(tex, s) if kind != "loggia" else tex
            a, b = centre - width / 2, centre + width / 2
            if kind == "door":                                  # a little lower under a low eave
                height = max(1.8, min(height, min((q[1] for q in outline if q[1] > 0.5), default=0) - z - 0.08))
            shape = box(a, z, b, z + height)
            if over and (kind != "window" or z < over(self.at(name, k, 0)[:2] for k in np.linspace(a, b, 5)) + ABOVE_ROOF):
                return False
            if a < corner - 0.01 or b > L - corner + 0.01 or not wall.contains(shape) \
                    or any(shape.intersects(o[0].buffer(-0.05 if kind == "window" == o[1]["kind"] and bands else 0.05)) for o in found):
                return False
            if kind != "door" and not self.has_room(name, a, b, z + height):
                return False
            found.append((shape, dict(kind=kind, side=name, texture=tex, s0=a, s1=b, z0=z, z1=z + height,
                                      source="assumed", confidence=confidence)))
            return True

        cells, plinth = self.cells(name), self.base(name)[0]

        def under(a, b):
            """The cells of the wall between two points along it."""
            return [c for c in cells if c["a"] < b - 0.01 and c["b"] > a + 0.01]

        def add_window(t, centre, z, confidence=0.3):
            near = under(centre - t[1] / 2, centre + t[1] / 2)
            if z < max(c["ground"] for c in near) + 0.15 \
                    or plinth.intersects(box(centre - t[1] / 2, z, centre + t[1] / 2, z + t[2])):
                return False
            storey = self.floor(self.storey_at(z))
            low = min(z - ABOVE_DOOR, storey if s.get("under_window") else z)       # with the panel below it
            if any(o["kind"] == "door" and o["s0"] < centre + t[1] / 2 and o["s1"] > centre - t[1] / 2
                   and o["z0"] < z and o["z1"] > low for _, o in found):
                return False
            return add("window", t, centre, z, confidence)

        def add_door(kind, centre, confidence=0.3):
            """A door on the lowest storey at that place. If the ground is still far below, the door goes down to it.

            Returns True if a window may be above the door on the same storey.
            """
            z, ground, moved = self.threshold(name, kind, centre, self.lib.doors[kind][1])
            if add("door", self.lib.doors[kind], centre, z, confidence):
                found[-1][1]["ground"] = round(min(ground, z), 2)
                return moved
            return False

        def add_basement_doors(kind, centres):
            """Doors to the basement, all at one floor level at the ground, with their tops in line with the basement windows."""
            tex, width, height = self.lib.doors[kind][:3]
            ground = max(self.terrain(*self.at(name, c + a, 0, 0.1)[:2]) - self.base_z for c in centres for a in (-width / 2, 0, width / 2))
            z = max(ground + 0.02, s["plinth"] - BELOW_FLOOR - height, 0.1 - s["below"])
            height = max(BASEMENT_DOOR, min(height, s["plinth"] - BELOW_FLOOR - z))
            for c in centres:
                if add("door", (tex, width, height), c, z, 0.4):
                    found[-1][1]["ground"] = round(z, 2)        # no steps

        if w.get("axes") is not None and win:
            self.by_stairwell(name, win, found, add_window, add_door, add)
            return [o for _, o in found[len(placed):]]
        doors, balconies = [], []
        rule = None if over else site.get("entrance") if w["role"] == "front" else site.get("back_doors") if w["role"] == "back" else None
        if rule and not (w["main"] or (rule.get("every") and L >= 8)):
            rule = None
        kinds = self.lib.windows
        fits = [kinds[p] for p in win["pattern"] if kinds[p][1] <= L - 2 * corner] if win else []
        door = self.lib.doors[rule["type"]] if rule else None
        if rule and door[1] > L - 2 * corner and rule.get("small"):
            rule = dict(type=rule["small"])
            door = self.lib.doors[rule["type"]]
        bays = []
        if rule and not win:                                    # a wall without windows can still have a door
            bays = [L / 2] if door[1] <= L - 2 * corner else []
        elif bands and w["L"] > 2 * corner + 1:
            n = max(1, round((L - 2 * corner) / win["bay"]))
            step = (L - 2 * corner) / n
            bays = [corner + (i + 0.5) * step for i in range(n)]
            fits = [(kinds[p][0], step, *kinds[p][2:]) for p in win["pattern"]]
        elif win and (long or rule):
            widest = max([f[1] for f in fits] + ([door[1]] if door else []) + [0.6])
            room = L - 2 * corner - widest
            n = max(1, int(room / win["bay"] + 1e-6) + 1) if room >= 0 else 0
            step = min(room / (n - 1), win["bay"] * 1.25) if n > 1 else 0
            bays = [L / 2 + (i - (n - 1) / 2) * step for i in range(n)]
        n = len(bays)
        if rule and n:
            if rule.get("bays"):                                # places chosen by hand, counted from 0
                doors = [(i, rule["type"]) for i in rule["bays"] if i < n]
            elif rule.get("every"):
                doors = [(i, rule["type"]) for i in range(min(rule["first"], n - 1), n, rule["every"])]
                if rule.get("last") and L < rule["last_if_shorter_than"] and n > 1:
                    doors[-1] = (n - 1, rule["last"])
            else:
                doors = [((n - 1) // 2, rule["type"])]
        if rule and rule.get("basement"):
            add_basement_doors(rule["type"], [bays[i] for i, _ in doors])
            doors = []
        doors = dict(doors)
        if w.get("no_doors"):                                   # the building's doors are known
            doors = {}
        elif w.get("doors"):                                    # a known door takes the place of the nearest one by rule
            apart = 0.6 * (rule or {}).get("every", 1) * (bays[1] - bays[0] if n > 1 else L)
            doors = {i: kind for i, kind in doors.items() if all(abs(bays[i] - d["s"]) > apart for d in w["doors"])}
        doors = {i: kind for i, kind in doors.items() if all(d["high"] or abs(bays[i] - d["s"]) > SAME_DOOR for d in w.get("stair_doors", ()))}
        b = w.get("balconies", site.get("balconies") if w["role"] == "back" and w["long"] and L >= 8 else None)
        if b and s["storeys"] > 1:                          # bays: places chosen by hand, from the left end or, below zero, from the right
            balconies = [i % n for i in b["bays"] if -n <= i < n] if "bays" in b else list(range(b["first"], n, b["every"]))
        recessed = s.get("balconies", {}).get("recessed")
        lower = lambda c: min(q["lower"] for q in under(c - 0.3, c + 0.3))
        sides = win and w["role"] in win.get("sides", ["front", "back", "side"])
        ends = win.get("ends", s.get("ends", 0)) if fits and not long and not rule and not bands else 0
        while ends and L / (ends + 1) < fits[0][1] + 0.4:
            ends -= 1
        ends = [L * (i + 1) / (ends + 1) for i in range(ends)]
        alone = w.get("wing") and door                          # the door alone, in the middle
        alone = alone and not w.get("no_doors")
        if alone:
            add_door(rule["type"], L / 2, 0.4)
        for k in range(-max(c["lower"] for c in cells), s["storeys"]):
            floor = self.floor(k)
            if alone and k == -lower(L / 2):
                continue
            own = self.level(k)
            if "windows" in own:                                # this floor has windows of its own
                for i, c in enumerate(bays):
                    if k == -lower(c) and i in doors:
                        add_door(doors[i], c)
                if own["windows"] and (long or w["L"] >= 6):
                    other = own["windows"]
                    kinds_ = [kinds[p] for p in other["pattern"] if kinds[p][1] <= L - 2 * corner]
                    room = L - 2 * corner - max([f[1] for f in kinds_] + [0.6])
                    count = max(1, int(room / other["bay"] + 1e-6) + 1) if room >= 0 and kinds_ else 0
                    step = min(room / (count - 1), other["bay"] * 1.25) if count > 1 else 0
                    for i in range(count):
                        c = L / 2 + (i - (count - 1) / 2) * step
                        if k >= -lower(c) and not self.given(name, k, c):
                            t = kinds_[i % len(kinds_)]
                            add_window(t, c, floor + other.get("sill", t[3]))
                continue
            for i, c in enumerate(bays):
                if k < -lower(c):
                    continue
                if k == -lower(c) and i in doors and not alone:
                    if not add_door(doors[i], c) and not s.get("keep_windows"):
                        continue
                if self.given(name, k, c):
                    continue
                if i in balconies and recessed and L >= 2 * corner + LOGGIA_W:     # a balcony is wider than a window: keep it off the corner
                    c = min(max(c, corner + LOGGIA_W / 2), L - corner - LOGGIA_W / 2)
                if i in balconies and "every" in b and not self.balcony_fits(name, c):
                    balconies = [j for j in balconies if j != i]
                if i in balconies and recessed and floor > max(q["ground"] for q in under(c - 1, c + 1)) \
                        and add("loggia", (s["wall"], LOGGIA_W, LOGGIA_H), c, floor, 0.2) and self.balcony_at(name, c):
                    continue
                if i in balconies and not recessed and k > -lower(c) \
                        and add("balcony_door", self.lib.doors["balcony"], c, floor + 0.02, 0.2) and self.balcony_at(name, c):
                    continue
                if fits and (long or bands) and sides:
                    t = fits[i % len(fits)]
                    add_window(t, c, floor + win.get("sill", t[3]))
            for c in ends:
                if self.given(name, k, c):
                    continue
                add_window(fits[0], c, floor + win.get("sill", fits[0][3]))
        places = [(c, fits[i % len(fits)]) for i, c in enumerate(bays)] if fits and long and sides else [(c, fits[0]) for c in ends]
        for c, t in places if not alone else []:                # low windows high up in a tall plinth
            near = under(c - t[1] / 2, c + t[1] / 2)
            top = s["plinth"] - max(q["lower"] for q in near) * s["storey_h"]
            if t[4] and top - max(q["ground"] for q in near) >= TALL_PLINTH:
                add("basement_window", (t[4], t[1], LOW_WINDOW), c, top - BELOW_FLOOR - LOW_WINDOW, 0.2)
        if s.get("attic") and (not w["long"] or w.get("gable_end")) and not alone and self.fit.kind == "gable":
            t = kinds[s["attic"]]
            ridge = [q for q in outline if q[1] == max(p[1] for p in outline)]
            for aside in (0, 0.4, -0.4, 0.8, -0.8, 1.2, -1.2):  # a porch or a wing can cover the middle
                if add("window", t, ridge[0][0] + aside, self.floor(s["storeys"]) + t[3], 0.2):
                    break
        found = [o for _, o in found[len(placed):]]
        return joined(found) if bands else found

    def balcony_fits(self, name, c, pair=None):
        """Whether a balcony column can be here: a flat has one, so the next one on the same side of the building is some way off.
        pair: the stairwell of the column; the flats on both sides of it may have theirs side by side."""
        if self.columns is None:
            return True
        w = self.walls[name]
        spot, n, pair = w["p"] + w["u"] * c, outward(w), None if pair is None else round(pair, 1)
        for q, m, other in self.columns:
            d = np.hypot(*(spot - q))
            if n @ m > 0.7 and 0.1 < d < BALCONY_APART and (pair is None or other != pair):
                return False
        return True

    def balcony_at(self, name, c, pair=None):
        """Remember a balcony that was built."""
        spot = self.walls[name]["p"] + self.walls[name]["u"] * c
        if self.columns is not None and all(np.hypot(*(spot - q)) > 0.1 for q, _, _ in self.columns):
            self.columns.append((spot, outward(self.walls[name]), None if pair is None else round(pair, 1)))
        return True

    def by_stairwell(self, name, win, found, add_window, add_door, add):
        """The openings of a block of flats: the same flats on both sides of every stairwell, whose windows are between the floors."""
        s, w, kinds = self.s, self.walls[name], self.lib.windows
        plan, axes, L, corner = s["rhythm"], sorted(w["axes"]), w["L"], CORNER
        pattern = win["pattern"]
        names = dict(main=pattern[0], second=pattern[1 % len(pattern)])
        recessed = (s.get("balconies") or {}).get("recessed")
        lower = lambda c: min(q["lower"] for q in self.cells(name) if q["a"] <= c + 0.3 and q["b"] >= c - 0.3)
        for s_ in w["axis_doors"]:
            add_door(s["site"]["entrance"]["type"], s_)
        row = []
        for i, axis in enumerate(axes):
            for way, limit in ((-1, (axes[i - 1] + axis) / 2 if i else corner), (1, (axes[i + 1] + axis) / 2 if i + 1 < len(axes) else L - corner)):
                room = (limit - axis) * way
                wide = lambda kind: LOGGIA_W if kind == "balcony" else kinds[names.get(kind, kind)][1]
                items = [(kind, off) for kind, off in plan["balcony" if w["yard"] else "front"] if off + wide(kind) / 2 <= room * 1.1]
                if items:
                    k = min(1.12, max(0.9, room / (items[-1][1] + wide(items[-1][0]) / 2 + 0.5)))
                    row += [(kind, axis + way * off * k, i) for kind, off in items]
        doorway = {round(c, 2): max([o["z1"] for _, o in found if o["kind"] == "door" and o["s0"] - 0.5 < c < o["s1"] + 0.5], default=None) for c in axes}
        for k in range(-max(c["lower"] for c in self.cells(name)), s["storeys"]):
            floor = self.floor(k)
            for c in axes if not w["yard"] or w["role"] == "front" else ():
                t = kinds[plan["stairs"]]                       # over the door and up to the last landing
                top = doorway[round(c, 2)]
                if corner < c < L - corner and k + 1 < s["storeys"] and top is not None and not self.given(name, k, c):
                    z = max(floor + t[3], top + ABOVE_DOOR + 0.1)
                    if z < floor + s["storey_h"]:
                        add("window", t, c, z, 0.3)
            for kind, c, pair in row:
                if not corner < c < L - corner or k < -lower(c) or self.given(name, k, c):
                    continue
                if kind == "balcony":
                    if recessed and L >= 2 * corner + LOGGIA_W:         # wider than a window: keep it off the corner
                        c = min(max(c, corner + LOGGIA_W / 2), L - corner - LOGGIA_W / 2)
                    if not self.balcony_fits(name, c, pair):
                        kind = "main"
                if kind == "balcony":
                    ground = max(q["ground"] for q in self.cells(name) if q["a"] <= c + 1 and q["b"] >= c - 1)
                    if recessed and floor > ground and add("loggia", (s["wall"], LOGGIA_W, LOGGIA_H), c, floor, 0.3) and self.balcony_at(name, c, pair):
                        continue
                    if not recessed and k > -lower(c) and add("balcony_door", self.lib.doors["balcony"], c, floor + 0.02, 0.3) and self.balcony_at(name, c, pair):
                        continue
                    kind = "main"
                t = kinds[names.get(kind, kind)]
                add_window(t, c, floor + (t[3] if kind == "small" else win.get("sill", t[3])))
        for kind, c, _ in row:                                  # low windows high up in a tall plinth
            t = kinds[names.get(kind, "small")] if kind != "balcony" else kinds[names["main"]]
            near = [q for q in self.cells(name) if q["a"] < c + t[1] / 2 - 0.01 and q["b"] > c - t[1] / 2 + 0.01]
            if near and kind != "small" and t[4]:
                top = s["plinth"] - max(q["lower"] for q in near) * s["storey_h"]
                if top - max(q["ground"] for q in near) >= TALL_PLINTH:
                    add("basement_window", (t[4], t[1], LOW_WINDOW), c, top - BELOW_FLOOR - LOW_WINDOW, 0.2)

    # -- roof -------------------------------------------------------------
    def extrude(self, polygon, z0, z1, side, top):
        """Vertical prism; z0 may be a function of x and y."""
        low = z0 if callable(z0) else lambda x, y: z0
        for t in triangles(polygon):
            self.mesh.face([self.world(x, y, z1) for x, y in t], t, top)
        for ring in rings(polygon):
            for p, q in zip(ring[:-1], ring[1:]):
                L = float(np.hypot(*(q - p)))
                if L > 1e-4:
                    self.mesh.face([self.world(*p, low(*p)), self.world(*q, low(*q)), self.world(*q, z1), self.world(*p, z1)],
                                   [(0, 0), (L, 0), (L, z1 - low(*q)), (0, z1 - low(*p))], side)

    def cover(self, blocked, taken, others):
        """Roof area in plan: the part, its overhang, and any run into a taller roof beside it."""
        area = roof_outline(self.polygon, self.r["overhang"], len(others) == 1)
        area = shapely.difference(area, unary_union(blocked + taken), grid_size=0.001)
        area = only_areas(shapely.union(only_areas(area), self.polygon, grid_size=0.001))
        if self.fit.kind == "gable":
            along = np.array([-self.fit.across[1], self.fit.across[0]])
            for w in self.walls.values():
                n = outward(w)
                other = w["part"]
                if other is None or abs(n @ along) < 0.9 or other.fit.kind != "gable":
                    continue
                mid = w["p"] + w["u"] * w["L"] / 2
                start = mid - np.array(self.fit.across) * float(self.fit.t(*mid))
                for d in np.arange(0.25, 12, 0.25):
                    x, y = start + n * d
                    if not other.polygon.contains(shapely.Point(x, y)):
                        break
                    if other.fit.z(x, y) >= self.fit.a:
                        corners = [w["p"], w["p"] + w["u"] * w["L"]]
                        run = Polygon([*corners, corners[1] + n * d, corners[0] + n * d])
                        area = only_areas(shapely.union(area, run.buffer(0.01, join_style="mitre"), grid_size=0.001))
                        break
        pieces = [g for g in getattr(area, "geoms", [area]) if g.geom_type == "Polygon" and g.intersects(self.polygon)]
        return max(pieces, key=lambda g: g.area)

    def build_roof(self, blocked, taken, others):
        r, f = self.r, self.fit
        if self.flat:
            for t in triangles(self.polygon):
                self.mesh.face([self.world(x, y, self.H) for x, y in t], t, r["material"])
            ring = self.polygon.buffer(0.04, join_style="mitre").difference(self.polygon.buffer(-0.3, join_style="mitre"))
            hidden = [LineString([w["p"], w["p"] + w["u"] * w["L"]]).buffer(0.32, cap_style="flat")
                      for w in self.walls.values() if w["part"] is not None and all(
                          w["part"].fit.z(*(w["p"] + w["u"] * w["L"] * k)) > self.H for k in (0.02, 0.5, 0.98))]
            # it stands 4 cm out over a neighbour too: flush with the wall below, the two would flicker
            blocked = [b.buffer(-0.04, join_style="mitre") for b in blocked]
            ring = shapely.difference(ring, unary_union(hidden + blocked + [self.under_domes]), grid_size=0.001)
            for g in getattr(ring, "geoms", [ring]):
                if g.geom_type == "Polygon" and g.area > 0.02:
                    self.extrude(g, self.top - PARAPET - 0.01, self.top + 0.05, r["trim"], r["trim"])
            return self.polygon
        area = self.cover(blocked, taken, others).simplify(0.01)
        self.deep = area.buffer(-self.r["overhang"] - 0.3, join_style="mitre")      # not near an eave: no pipes there
        thick, stretch = r["thickness"], math.hypot(1, f.b)
        height = lambda p: float(f.z(*p))
        for face, up in f.faces():
            level = np.array([-up[1], up[0]])                   # along the eaves
            if f.kind == "mansard":                             # each skirt has its own slope
                middle = np.array(face.representative_point().coords[0])
                stretch = math.hypot(1, (height(middle + up * 1e-3) - height(middle)) / 1e-3)
            uv = lambda p: (float(np.dot(p, level)), stretch * float(np.dot(p, up)))
            if f.kind == "arch":
                uv = lambda p: (float(np.dot(p, level)), float(f.length(f.t(*p))))
            piece = area.intersection(face)
            for g in getattr(piece, "geoms", [piece]):
                if g.geom_type != "Polygon" or g.area < 1e-4:
                    continue
                for t in triangles(g):
                    curved = [(*(-2 * f.b * float(f.t(*p)) * np.array(f.across)), 1.0) for p in t] if f.kind == "arch" else None
                    self.mesh.face([self.world(*p, height(p)) for p in t], [uv(p) for p in t], r["material"], curved)
                    self.mesh.face([self.world(*p, height(p) - thick) for p in t[::-1]], [uv(p) for p in t[::-1]], r["trim"])
                for ring in rings(g):
                    for p, q in zip(ring[:-1], ring[1:]):
                        L = float(np.hypot(*(q - p)))
                        if L < 1e-3 or area.boundary.distance(shapely.Point((p + q) / 2)) > 1e-3:
                            continue                            # a ridge, not an edge
                        self.mesh.face([self.world(*p, height(p) - thick), self.world(*q, height(q) - thick),
                                        self.world(*q, height(q)), self.world(*p, height(p))],
                                       [(0, 0), (L, 0), (L, thick), (0, thick)], r["trim"])
        return area

    def pipes(self):
        """A pipe at both ends of every outside wall under a low eave; flat roofs drain inside."""
        if self.flat or not self.s.get("pipes", True):
            return
        for name, w in self.walls.items():
            mid = w["p"] + w["u"] * w["L"] / 2
            ends = [self.under(*(w["p"] + w["u"] * s)) for s in (0, w["L"])]
            level = abs(ends[0] - ends[1]) < 0.1 and w["long"]
            if self.fit.kind == "hip" and abs(w["u"] @ np.array(self.fit.along)) < 0.7:
                continue                                    # one pipe per corner is enough
            if w["shared"] or not level or w["L"] < 3 or self.under(*mid) > self.H + 0.3:
                continue
            for s in (0.25, w["L"] - 0.25):
                x, y, _ = self.at(name, s, 0, PIPE_R + 0.03)
                if self.deep.contains(shapely.Point(x, y)) or any(a.distance(shapely.Point(x, y)) < 0.2 for a, _ in self.passages):
                    continue
                ring = [(x + PIPE_R * math.cos(k * math.pi / 4), y + PIPE_R * math.sin(k * math.pi / 4)) for k in range(9)]
                top = self.under(x, y)
                end = max(min(0.0, self.terrain(x, y) - self.base_z), -self.s["below"]) + PIPE_END
                for p, q in zip(ring, ring[1:]):
                    self.quad([(*p, end), (*q, end), (*q, top), (*p, top)], "drainpipe_metal")
                self.log.append(dict(kind="drainpipe", side=name, s0=s, source="rule", confidence=0.5))

    def details(self, main):
        s = self.s
        self.balconies()
        front = next((n for n, w in self.walls.items() if w["main"] and w["role"] == "front"), None)
        doors = [o for o in self.log if o["kind"] == "door" and o["side"] == front and o.get("source") != "stairs"]
        if doors and (s.get("canopy") or s.get("porch")) and not doors[0].get("canopy") and doors[0]["z1"] + 0.4 < self.H:
            self.door_roof(doors[0])
        for o in self.log:                                      # canopies that a map shows over doors
            if o["kind"] == "door" and o.get("canopy"):
                self.door_roof(o)
        if front and self.flat:
            self.shop_front(front)
        if main and s.get("chimney") and self.fit.kind in ("gable", "hip"):
            c = np.array(self.polygon.centroid.coords[0])
            c = c - np.array(self.fit.across) * float(self.fit.t(*c))
            u = (-self.fit.across[1], self.fit.across[0])
            if self.polygon.contains(rectangle(c, u, 1.2, 1.0)):
                top = self.fit.a + 0.9
                self.extrude(rectangle(c, u, 0.9, 0.6), lambda x, y: self.under(x, y), top, s["chimney"]["material"], "trim_dark")
                self.extrude(rectangle(c, u, 1.04, 0.74), top, top + 0.08, "trim_dark", "trim_dark")
                self.log.append(dict(kind="chimney", source="assumed", confidence=0.2))
        if s.get("lift_rooms") and self.flat and s["storeys"] >= 4:
            q = s["lift_rooms"]
            for o in [o for o in self.log if o["kind"] == "door" and self.walls[o["side"]]["role"] == "front"]:
                w = self.walls[o["side"]]
                c = w["p"] + w["u"] * (o["s0"] + o["s1"]) / 2 - outward(w) * (q["setback"] + q["d"] / 2)
                shape = rectangle(c, w["u"], q["w"], q["d"])
                if self.polygon.buffer(-0.3).contains(shape) and not self.under_domes.intersects(shape):
                    self.extrude(shape, self.H, self.H + q["h"], s["wall"], s["roof"]["material"])
                    self.log.append(dict(kind="lift_room", source="assumed", confidence=0.3))


def joined(openings):
    """Windows that touch each other as one long window; repeat: how many times its picture is repeated."""
    out = []
    for o in sorted(openings, key=lambda o: (o["kind"] != "window", o["z0"], o["s0"])):
        last = out[-1] if out else None
        if last and o["kind"] == last["kind"] == "window" and o["texture"] == last["texture"] \
                and abs(o["z0"] - last["z0"]) < 0.01 and abs(o["s0"] - last["s1"]) < 0.02:
            last.update(s1=o["s1"], repeat=last["repeat"] + 1)
        else:
            out.append(dict(o, repeat=1) if o["kind"] == "window" else o)
    return out


def choose_style(rules, facts):
    """First rule whose conditions all hold."""
    for rule in rules:
        ok = True
        for key, value in rule["when"].items():
            if key == "class_starts":
                ok &= any(facts["use_class"].startswith(v) for v in value)
            elif key.startswith("min_"):
                ok &= facts[key[4:]] >= value
            elif key.startswith("max_"):
                ok &= facts[key[4:]] < value
            else:
                raise ValueError(f"style_rules.json: unknown condition {key}")
        if ok:
            return rule
    raise ValueError("style_rules.json: no rule matched; add one with an empty \"when\"")


def choose(footprint, cells, ground, use_class, spec, rules, outside=False, year=None):
    """Style of a building, written to its specification, and the facts and the rule behind it.

    outside: not in the area whose own footprints the usual rules were made for.
    year: when it was built, if known; the year in the specification goes first.
    """
    main = max(cells, key=lambda c: c.polygon.area) if cells else None
    eave = float(main.roof.z(*np.vstack(rings(main.polygon)).T).min()) - ground if main else 0
    # a low hall can be the largest part of a tall building, so the average height counts as well
    average = sum((float(c.roof.z(*c.polygon.centroid.coords[0])) - ground) * c.polygon.area for c in cells) / footprint.area
    facts = dict(use_class=use_class, outside=int(outside), year=spec.get("year") or year or 0, length=longest(footprint), area=footprint.area,
                 roundness=4 * math.pi * footprint.area / footprint.length ** 2, measured=int(bool(cells)),
                 pitch=main.roof.pitch if main else 0, height=eave, storeys=max(1, int(eave / 3 + 0.2), int(average / 3)))
    rule = choose_style(rules, facts)
    if spec.get("style") in (None, spec.get("suggested_style")):
        spec["style"] = rule["style"]                       # not changed by hand: follow the rules
    spec["suggested_style"] = rule["style"]
    return facts, rule


def usual_wall(spec, style, rule):
    """Wall material of a building by its style. A rule can give several, and a building then always gets the same one of them."""
    wall = style["parts"][0]["wall"]
    if "walls" not in rule or spec["style"] != rule["style"] or "parts.0.wall" in spec.get("overrides", {}):
        return wall
    return rule["walls"][zlib.crc32(spec["id"].encode()) % len(rule["walls"])]


def one_colour(part):
    """A wall of painted planks has no bands or gables of planks in another colour."""
    kind = part["wall"].split("_")[0]
    if kind == "planks" and (part.get("band") or {}).get("material", "").startswith(kind):
        part.pop("band")
    if kind == "planks" and (part.get("gable_wall") or "").startswith(kind) and part["gable_wall"].split("_")[2:] != part["wall"].split("_")[2:]:
        part["gable_wall"] = part["wall"]


def overlay(shape, outline):
    """The parts of a shape inside and outside an outline that may run almost along the shape's own edges."""
    shape, outline = shapely.make_valid(shape), shapely.make_valid(outline)
    for grid in (None, 0.01, 0.05):
        try:
            return [shapely.MultiPolygon(pieces(cut(shape, outline, grid_size=grid))) for cut in (shapely.intersection, shapely.difference)]
        except shapely.GEOSException as e:
            error = e
    raise error


def cut_areas(cell, areas):
    """A flat roof part cut where another material begins, unless that would leave a narrow strip."""
    out = [cell.polygon]
    if cell.roof.kind != "flat":
        return out
    for a in areas:
        if "facing" in a:
            continue
        for p in list(out):
            inside, rest = overlay(p, a["outline"])
            if min(inside.buffer(-SPLIT).area, rest.buffer(-SPLIT).area) > 0:
                out.remove(p)
                out += [inside, rest]
    return out


def by_hand(spec):
    """Whether somebody has changed a building's specification."""
    changed = set(spec.get("overrides") or ()) - (READ if "source" in spec else set())
    return bool(changed or any(spec.get(k) for k in ("outline", "extras", "roofs", "passages", "areas", "year", "purpose", "floors")) or not spec.get("use_points", True)
                or spec.get("style") not in (None, spec.get("suggested_style")))


def connected(shapes):
    """For each footprint the others it shares a wall with."""
    links = [[] for _ in shapes]
    for a, b in shapely.STRtree(shapes).query(shapes, predicate="dwithin", distance=TOUCH).T.tolist():
        if a < b and shapes[a].buffer(TOUCH).intersection(shapes[b].boundary).length >= SHARED_WALL:
            links[a].append(b)
            links[b].append(a)
    return links


def spread(starts, links):
    """Everything connected to the starting buildings, step by step: {building: the start it was reached from}."""
    source, line = {k: k for k in starts}, list(starts)
    for k in line:
        for n in links[k]:
            if n not in source:
                source[n] = source[k]
                line.append(n)
    return source


def shared_walls(links, walls, areas, own):
    """Walls that buildings take from the ones they are connected to: {building: (material, source building)}.

    The buildings in own have a reason for their wall: they keep it, and those joined to them follow.
    In a group without any, all follow the largest building.
    """
    order = sorted(range(len(links)), key=lambda k: -areas[k])
    source = spread([k for k in order if k in own], links)
    for k in order:
        if k not in source:
            source.update(spread([k], links))
    return {k: (walls[s], s) for k, s in source.items() if walls[s] != walls[k]}


def most_storeys(use_class, style, height):
    """The most storeys that the use class allows, or None. A building far too high for its class has more of them all the same."""
    if use_class not in LOW_CLASSES or style["storey_h"] < HIGH_STOREY and height - style["plinth"] >= SURELY * style["storey_h"]:
        return None
    return 2


def known_storey(style, heights, floors):
    """Height of one storey in a building whose number of floors is known, or None if its walls are far too low or high for that number.

    heights: (height of the eave, area) of its roof parts. A small part above the others does not count.
    """
    if not floors or not heights:
        return None
    total = sum(a for _, a in heights)
    each = (max(h for h, a in heights if a >= min(0.2 * total, max(q for _, q in heights))) - style["plinth"]) / floors
    return each if KNOWN[0] * style["storey_h"] <= each <= KNOWN[1] * style["storey_h"] else None


def count_known(style, height, each):
    """Plinth, number of storeys and their height under an eave, when the register tells how high a storey is at most.

    What is left over is a basement that shows, or else wall above the top windows. It never becomes one more floor.
    """
    n = max(1, int((height - style["plinth"]) / each + 0.25))
    storey = min((height - style["plinth"]) / n, KNOWN[2] * style["storey_h"])
    spare = height - style["plinth"] - n * storey
    return style["plinth"] + min(spare, max(0.0, BASEMENT - style["plinth"])), n, storey


def storeys(style, height, limit):
    """Number of storeys and their height that fit under an eave."""
    room = max(1.8, height - style["plinth"])
    n = max(1, int(room / style["storey_h"] + 0.15))
    n = min(n, limit) if limit else n
    each = style["storey_h"]
    if n != limit and room - n * each > 0.6 and room / (n + 1) >= 0.88 * each:
        n += 1                                              # rather a slightly lower storey more than a bare strip
    return n, min(room / n, 1.35 * each)


def longest(polygon):
    c = np.asarray(polygon.minimum_rotated_rectangle.exterior.coords)
    return max(np.hypot(*(c[1] - c[0])), np.hypot(*(c[2] - c[1])))


def default_roof(polygon, part, front):
    """Roof from the style alone, for buildings without enough points."""
    r = part["roof"]
    eave = part["plinth"] + part["storeys"] * part["storey_h"] + part.get("knee", 0)
    if r["type"] == "flat":
        return Roof("flat", eave)
    slope = math.tan(math.radians(r["pitch"]))
    u, v = axes(polygon)
    c = np.vstack(rings(polygon))
    if r["type"] == "gable":
        v = min((u, v), key=lambda d: np.ptp(c @ d))
        t = c @ v
        return Roof("gable", eave + r["thickness"] + slope * np.ptp(t) / 2, -slope, tuple(v), (t.min() + t.max()) / 2)
    if r["type"] == "arch":                                 # over the shorter side; the pitch is from the eave to the top
        v = min((u, v), key=lambda d: np.ptp(c @ d))
        t = c @ v
        half = np.ptp(t) / 2
        return Roof("arch", eave + r["thickness"] + slope * half, -slope / half, tuple(v), (t.min() + t.max()) / 2, half=half)
    if r["type"] == "hip":                                  # on a square the four sides meet in one point
        v = min((u, v), key=lambda d: np.ptp(c @ d))
        t, s = c @ v, c @ np.array((-v[1], v[0]))
        return Roof("hip", eave + r["thickness"] + slope * np.ptp(t) / 2, -slope, tuple(v), (t.min() + t.max()) / 2,
                    (s.min() + s.max()) / 2, (np.ptp(s) - np.ptp(t)) / 2)
    v = np.asarray(front if r.get("high_side") == "front" else -np.asarray(front))
    return Roof("shed", eave + r["thickness"], slope, tuple(v), float((c @ v).min()))


def chosen_roof(footprint, usual, fitted):
    """A roof shape chosen by hand, at the height where the fitted roof parts are."""
    x0, y0, x1, y1 = footprint.bounds
    x, y = (g.ravel() for g in np.meshgrid(np.linspace(x0, x1, 40), np.linspace(y0, y1, 40)))
    lift = [roof.z(x[m], y[m]) - usual.z(x[m], y[m]) for polygon, roof in fitted
            for m in [shapely.contains_xy(polygon, x, y)]]
    return usual.moved(0, 0, float(np.median(np.concatenate(lift))))


def faces(spot, n, highways, roads):
    """Is the nearest highway in front of a wall, within 60 degrees of straight ahead, with no smaller road between?"""
    if highways is None:
        return False
    way = shapely.shortest_line(shapely.Point(spot), highways)
    if roads is not None and way.intersects(roads):
        return False
    (x0, y0), (x1, y1) = way.coords
    away = math.hypot(x1 - x0, y1 - y0)
    return bool(away < ROAD_REACH and (x1 - x0) * n[0] + (y1 - y0) * n[1] >= 0.5 * away)


def entrance_wings(polygon, walls):
    """End walls of small wings on the long sides of a long, narrow building.

    A wing stands out from the line of the long side, and the long side continues on both sides of it.
    """
    u = max(walls, key=lambda w: w["L"])["u"]
    s = np.array([(w["p"] + w["u"] * k) @ u for w in walls for k in (0, w["L"])])
    length, sides = np.ptp(s), []
    for n in (np.array([u[1], -u[0]]), np.array([-u[1], u[0]])):
        side = [(float(w["p"] @ n), w) for w in walls if outward(w) @ n > 0.98]
        if not side:
            return []
        sides.append((max((t for t, _ in side), key=lambda t: sum(w["L"] for q, w in side if abs(q - t) < 0.5)), n, side))
    width = max(sides[0][0] + sides[1][0], polygon.area / length)   # between the lines of the long sides
    if length < LONG[0] or length < LONG[1] * width:
        return []
    found = []
    for line, n, side in sides:
        beyond = polygon.intersection(rectangle(u * s.mean() + n * (line + 0.5 + 500), n, 1000, 1000))
        for wing in getattr(beyond, "geoms", [beyond]):
            if wing.is_empty or wing.geom_type != "Polygon":
                continue
            corners = np.asarray(wing.exterior.coords)
            along, out = corners @ u, float((corners @ n).max())
            if np.ptp(along) <= 0.35 * length and along.min() > s.min() + 1 and along.max() < s.max() - 1 \
                    and 1.5 <= out - line <= 0.6 * width:
                found += [w for t, w in side if out - t < 0.5 and w["L"] >= SHORTEST_FRONT
                          and wing.distance(shapely.Point(w["p"] + w["u"] * w["L"] / 2)) < 0.01]
    return found


def front_wall(polygon, neighbours, roads, highways=None, porch=None, facing=None, closed=()):
    """The wall that most likely has the entrance.

    A closed porch always has it, in the wall that suits it best by the rules below.
    facing: the wall must face this way, if any free wall does, whatever the roads are like.
    closed: parts of the building without doors.
    A long building with a small wing on a long side has it in the wing. Otherwise the wall is free,
    long and near a road. Highways do not count as roads. A wall with a highway in front and no smaller
    road between them is used only if every free wall is like that.
    """
    everything = find_walls(polygon, [])
    walls = [w for w in find_walls(polygon, neighbours) if not w["shared"]] or everything
    for w in walls:
        w["middle"] = w["p"] + w["u"] * w["L"] / 2
        w["spot"] = w["middle"] + outward(w) * 2
        w["highway"] = faces(w["spot"], outward(w), highways, roads)
        w["wing"] = False
    walls = [w for w in walls if not any(c.distance(Point(w["middle"])) < 0.05 for c in closed)] or walls
    for wing in entrance_wings(polygon, everything):
        for w in walls:
            w["wing"] |= wall_distance(wing, w["middle"]) < 0.01 and w["L"] >= SHORTEST_FRONT
    if porch is not None:
        walls = [w for w in walls if w["L"] >= PORCH_DOOR and porch.distance(shapely.Point(w["middle"])) < 0.01] or walls
    if facing is not None:
        walls = [w for w in walls if outward(w) @ facing > 0.9 and w["L"] >= PORCH_DOOR] or walls
    longest_wall = max(w["L"] for w in walls)
    usable = [w for w in walls if w["L"] >= 0.5 * longest_wall or w["wing"]]
    if all(w["highway"] for w in usable):                   # rather a short wall than the highway side
        usable = [w for w in walls if w["L"] >= SHORTEST_FRONT and not w["highway"]] or usable

    def score(w):
        away = roads.distance(shapely.Point(w["spot"])) if roads is not None else 0
        return w["highway"], not w["wing"], min(away, 60) - 0.7 * w["L"]
    return min(usable, key=score)


def uphill(cells, footprint):
    """Direction in which a one-sided roof rises, or None. A few points are enough for the direction."""
    if not cells:
        return None
    main = max(cells, key=lambda c: c.polygon.area)
    if main.roof.kind == "shed":
        return np.array(main.roof.across) * math.copysign(1, main.roof.b)
    points = measured(cells, footprint)
    if main.roof.kind != "flat" or not 6 <= len(points) < 20:
        return None
    best = None
    for v in axes(footprint):
        t = points[:, :2] @ v
        t = t - t.mean()
        pairs = [(b - a) / (q - p) for p, a in zip(t, points[:, 2]) for q, b in zip(t, points[:, 2]) if q - p > 1]
        slope = float(np.median(pairs)) if pairs else 0.0   # the middle one of all slopes: single wrong points do not matter
        if best is None or abs(slope) > abs(best[0]):
            best = slope, v
    return best[1] * math.copysign(1, best[0]) if abs(best[0]) >= math.tan(math.radians(4)) else None


def wall_distance(w, point):
    return LineString([w["p"], w["p"] + w["u"] * w["L"]]).distance(shapely.Point(point))


def road_passages(items, parts, ground):
    """Openings for the roads that run inside a building: ([(outline, height)], what the report says about them).

    The ceiling is as high above the highest place of the road as asked, or as the lowest roof over it lets it be."""
    out, notes = [], []
    for q in items:
        over = [p.H for p in parts if p.polygon.intersection(q["area"]).area > 1]
        floor, top = q["floor"] - ground, q.get("top", q["floor"]) - ground
        height = min([top + q["clear"]] + [h - UNDER_ROOF for h in over])
        fits = height - top >= LEAST_CLEAR
        notes.append(dict(name=q["name"], clear=round(height - top, 2) if fits else 0, wanted=q["clear"]))
        if fits:
            out.append((q["area"], height, floor, q["pillars"]))
    return out, notes


def passage(mesh, area, height, footprint, ground, below, wall):
    """Ceiling and side walls of an opening through a building."""
    for g in pieces(shapely.intersection(footprint, area, grid_size=0.001)):
        for t in triangles(g):
            mesh.face([(x, y, ground + height) for x, y in t[::-1]], t[::-1], "plinth_concrete")
        for ring in rings(g):
            for p, q in zip(ring[:-1], ring[1:]):
                L = float(np.hypot(*(q - p)))
                if L < 0.05 or footprint.boundary.distance(shapely.Point((p + q) / 2)) < 0.03:
                    continue                                    # the open ends
                mesh.face([(*q, ground - below), (*p, ground - below), (*p, ground + height), (*q, ground + height)],
                          [(0, -below), (L, -below), (L, height), (0, height)], wall)


def useful_spots(spots, style, footprint, neighbours):
    """The places where a map shows a door, if the style can use them. Garage doors and closed porches have rules of their own."""
    entrance = style["site"].get("entrance")
    if not entrance or style["parts"][0].get("one_roof") or entrance["type"].startswith(("garage", "dock")):
        return []
    walls = [(None, w) for w in find_walls(footprint, [(n, None) for n in neighbours]) if not w["shared"]]
    found = []
    for q in spots:
        near = facades.nearest(walls, q["at"], SPOT)
        if near and near[1]["L"] >= SPOT_WALL:
            found.append(dict(q, wall=near[1]))
    return found


def busiest_side(spots, footprint, neighbours):
    """The direction in which most of the doors on the map are, or None."""
    if not spots:
        return None
    sides = [outward(q["wall"]) for q in spots]
    return max(sides, key=lambda n: (sum(q.get("weight", 1.0) for q, m in zip(spots, sides) if n @ m > 0.9), n[0], n[1]))


def behind(area, height, item, near, footprint, parts, front, terrain):
    """The walls behind a recess, as a part of their own without a roof."""
    s = json.loads(json.dumps(near.s))
    count = item.get("floors", 1)
    s.update(plinth=0.15, storeys=count, wall=item.get("wall", s["wall"]), band=None, stripes=None, attic=None)
    s.pop("gable_wall", None)
    levels = s.pop("levels", None)
    if "windows" in item:
        s["windows"] = item["windows"]
    elif levels and "windows" in levels[0] and 0 in facades.floors_of(levels[0], near.s["storeys"]):
        s["windows"] = levels[0]["windows"]
    s["site"] = dict(s["site"], balconies=None)
    inner = max(pieces(footprint.difference(area)), key=lambda g: g.area)
    part = SitePart(s, inner, Roof("flat", height - PARAPET), near.base_z, near.mesh, [], near.lib, terrain)
    part.building = [part]
    free, lowest = [w for p in parts for w in p.walls.values() if not w["shared"]], []
    for i, w in enumerate(find_walls(inner, [])):
        middle = Point(w["p"] + w["u"] * w["L"] / 2)
        if area.distance(middle) > 0.02 or footprint.exterior.distance(middle) < 0.05:
            continue
        facing = float(outward(w) @ front)
        w.update(role="front" if facing > 0.7 else "back" if facing < -0.7 else "side", main=False, long=w["L"] >= 3, bottom=-s["below"])
        for a in free:                                          # the entrance moves in with its wall
            if a["main"] and outward(a) @ outward(w) > 0.9 and area.distance(Point(a["p"] + a["u"] * a["L"] / 2)) < 0.05 and w["L"] >= 3:
                w["main"], a["main"] = True, False
        part.walls[f"inner{i}"] = w
        lowest += [float(terrain(*(w["p"] + w["u"] * k + outward(w) * 0.3))) - near.base_z for k in np.linspace(0, w["L"], 5)]
    # the wall comes down to the ground on a slope, without a basement of its own, and its windows are right under the ceiling
    s["plinth"] = item.get("plinth", max(min(lowest, default=0.0), 0.4 - s["below"]) + 0.15)
    s["storey_h"], s["cellar"] = (height - s["plinth"]) / count, 99
    if s["windows"] and count == 1 and "sill" not in s["windows"]:
        s["windows"] = dict(s["windows"], sill=max(0.3, s["storey_h"] - 0.35 - max(near.lib.windows[p][2] for p in s["windows"]["pattern"])))
    for k in item.get("facades", ()):
        q = facades.Stretch(k, inner)
        for w in part.walls.values():
            at = q.place(w)
            if at is not None:
                w.setdefault("stretches", []).append((q, at))
    return part


def fit_doors(items, by_hand, parts, inside, style, library):
    """Give every door with a known place to the wall nearest to it."""
    rule, back = style["site"].get("entrance") or {}, style["site"].get("back_doors") or {}
    walls = [(p, w) for p in parts for w in p.walls.values() if not w["shared"]]
    inner = [(p, w) for p in inside for w in p.walls.values()]
    front, usual = [], rule.get("type") or "steel"
    for d in items:
        near = facades.nearest(inner, d["at"], INNER) if inner else None
        near = near or facades.nearest([q for q in walls if q[1]["L"] >= 0.8], d["at"])
        if not near:
            continue
        _, w, s = near
        kind = d.get("type") or (usual if w["role"] == "front" or not back else back["type"])
        w.setdefault("doors", []).append(dict(d, s=s, type=kind))
        if w["role"] == "front":
            front.append(w)
    if by_hand or front and (not rule.get("every") or rule["every"] > ROW_HOUSE):
        for _, w in walls + inner:
            if by_hand or w["role"] == "front":
                w["no_doors"] = True


def stair_doors(items, parts, inside, style, library, terrain):
    """A door at the top of every outdoor staircase that ends at a wall, at the height of the stairs or their platform."""
    walls = [(p, w) for p in parts + inside for w in p.walls.values() if not w["shared"] and w["L"] >= 0.9]
    usual = (style["site"].get("entrance") or {}).get("type") or "steel"
    for d in items:
        near = facades.nearest(walls, d["at"])
        if not near:
            continue
        _, w, s = near
        known = [q for q in w.get("doors", ()) if q.get("source", "set by hand") == "set by hand" and abs(q["s"] - s) < SAME_DOOR and "level" not in q]
        if known:                                               # the building's file says where it is along the wall
            known[0].update(level=d["level"], on_stairs=True)
            continue
        kind = "steel" if usual.startswith(("garage", "dock")) or library.doors[usual][1] > d["width"] else usual
        spot = w["p"] + w["u"] * s + outward(w) * 1.0
        w.setdefault("stair_doors", []).append(dict(d, s=s, type=kind, on_stairs=True, high=d["level"] - float(terrain(*spot)) > HIGH_DOOR))


def find_stairwells(parts, by_hand=False):
    """Where the stairwells of a block of flats are: at the known doors of its front, and evenly where there are none.
    by_hand: the doors come from the building's file, so none are added."""
    walls = [(p, w) for p in parts for w in p.walls.values() if not w["shared"] and w["long"] and w["L"] >= FLATS and w["role"] in ("front", "back")
             and p.s.get("rhythm") and p.s.get("windows") and not p.s["windows"].get("band") and p.s["storeys"] > 1 and "windows" not in w
             and "bays" not in (w.get("balconies") or {})]
    front = [w for _, w in walls if w["role"] == "front"]
    if not front:
        return
    base = max(front, key=lambda w: w["L"])
    front = [w for w in front if w["u"] @ base["u"] > 0.95]
    along = lambda q: float((np.asarray(q) - base["p"]) @ base["u"])
    known = sorted(along(w["p"] + w["u"] * d["s"]) for w in front for d in w.get("doors", ()))
    low, high = min(along(w["p"]) for w in front), max(along(w["p"] + w["u"] * w["L"]) for w in front)
    each = next(p.s["rhythm"]["spacing"] for p, w in walls)
    if known:                                                   # doors that the map doesn't show, far from the known ones
        n, m = max(0, round((known[0] - low) / each - 0.5)), max(0, round((high - known[-1]) / each - 0.5))
        added = [known[0] - each * (i + 1) for i in range(n)] + [known[-1] + each * (i + 1) for i in range(m)]
        for a, b in zip(known, known[1:]):
            count = max(1, round((b - a) / each)) if b - a > 1.6 * each else 1
            added += [a + (b - a) * i / count for i in range(1, count)]
        known = [q for i, q in enumerate(known) if not i or q - known[i - 1] > 9]     # two doors to one stairwell
    else:
        n = max(1, round((high - low) / each))
        added = [low + (high - low) * (i + 0.5) / n for i in range(n)]
    axes = [base["p"] + base["u"] * t for t in known + added]
    seen = [w for _, w in walls if (w.get("balconies") or {}).get("every")]
    for p, w in walls:
        if abs(w["u"] @ base["u"]) < 0.95:
            continue
        w["axes"] = [float((q - w["p"]) @ w["u"]) for q in axes]
        w["axis_doors"] = [s for s in w["axes"][len(known):] if CORNER + 1 < s < w["L"] - CORNER - 1] if w["role"] == "front" and not by_hand else []
        usual = w["role"] == "back" and p.s["site"].get("balconies") and "balconies" not in w
        w["yard"] = bool((w.get("balconies") or {}).get("every")) if seen else bool(usual)
        w["no_doors"] = True


def build(footprint, cells, ground, below, terrain, use_class, neighbours, roads, highways, spec, library, rules, passages=(), wall=None, areas=(),
          known=None, on_top=(), outside=False, floors=None, given=None):
    """Geometry and report for one building. All plan coordinates are metres from the tile centre.

    cells: fitted roof parts with absolute heights. ground: height of the ground beside the
    building; below: how far the walls continue under it. terrain: function
    that gives the ground height at x, y. spec: the building's specification.
    roads, highways: lines near the building, or None.
    passages: (outline, height) of openings that go through the building at ground level.
    wall: material of a building it is connected to, used instead of the style's.
    areas: dicts with an outline and the wall or roof material, windows or stripes of the parts inside it, or,
    with facing (two compass bearings, clockwise), those of the walls there that face that way.
    openings=False leaves the parts inside without windows and doors.
    known: (year, where it comes from, purpose code) from the footprints, or None; they choose the doors.
    outside: see choose.
    floors: number of floors in the building register, or None; "floors" in the specification goes first.
    given: facades, recesses and doors of the building's file, door_spots, where a map shows a door (see facades.py),
    and stair_doors, where outdoor stairs end at a wall,
    with their coordinates from the tile centre.
    on_top: domes (see domes.py) that stand on the flat roofs, with absolute heights.
    """
    footprint, given = tidy(footprint), given or {}
    cells = [replace(c, polygon=p) for c in cells for q in cut_areas(c, areas) for p in pieces(q)]
    neighbours = [tidy(n) for n in neighbours]
    closed = [a["outline"] for a in areas if a.get("openings") is False and "facing" not in a]
    entrance = front_wall(footprint, [(n, None) for n in neighbours], roads, highways, closed=closed)
    front = outward(entrance)
    facts, rule = choose(footprint, cells, ground, use_class, spec, rules, outside, known and known[0])
    style = library.resolve(spec)
    age = doors.furnish(style, spec, known, library.door_rules)
    base = style["parts"][0]
    low = [d["at"] for d in given.get("stair_doors", ()) if d["level"] - float(terrain(*d["at"])) <= HIGH_DOOR]
    given["door_spots"] = [d for d in given.get("door_spots", ()) if all(math.dist(d["at"][:2], q) > SAME_DOOR for q in low)]     # the same door
    shown = [] if given.get("doors") or closed else useful_spots(given.get("door_spots", ()), style, footprint, neighbours)
    towards = busiest_side(shown, footprint, neighbours)
    if towards is not None:                                 # the front is where the map shows doors
        entrance = front_wall(footprint, [(n, None) for n in neighbours], roads, highways, facing=towards)
        front = outward(entrance)
    base["wall"] = wall or usual_wall(spec, style, rule)
    one_colour(base)
    if "highest" in base:
        cells = without_tree_tops(cells, ground, base["highest"])
    if "water_tower" in base or "parking" in base or "petrol" in base:
        mesh = Mesh()
        if "petrol" in base:
            features, eave = petrol.draw(mesh, footprint, cells, ground, below, terrain, base, library, neighbours, roads)
            top, measured_roof = eave, bool(cells)
        elif "parking" in base:
            features, eave = parking.draw(mesh, footprint, cells, ground, below, terrain, style, roads)
            top, measured_roof = eave + base["parking"]["parapet"], bool(cells)
        else:
            features, top = tower.draw(mesh, footprint, ground, below, style, front, library)
            eave, measured_roof = base["water_tower"]["tank_top"], False
        return mesh, dict(
            id=spec["id"], style=spec["style"], style_reason=rule["why"] if spec["style"] == rule["style"] else "set by hand",
            style_confidence=rule["confidence"] if spec["style"] == rule["style"] else 1.0, use_class=use_class or None, wall=base["wall"],
            area=round(footprint.area, 1), length=round(facts["length"], 1), ground=round(ground, 2),
            roof_source="shape set by hand, height from the point cloud" if measured_roof else "assumed from the style", roofs_lifted=0, **dict(age, door=None),
            entrance=dict(bearing=round(math.degrees(math.atan2(*front))) % 360, in_wing=False, faces_highway=entrance["highway"]),
            parts=[dict(shape=footprint, roof="flat", pitch=0.0, eave=round(eave, 2), top=round(top, 2),
                        storeys=base["parking"].get("levels", 1) + 1 if "parking" in base else base.get("storeys", 1), area=round(footprint.area, 1),
                        features=tidy_log(features))])
    roof_by_hand = "parts.0.roof.type" in spec.get("overrides", {})
    if base["roof"].get("high_side") == "front" and base["roof"]["type"] == "shed":
        high = uphill(cells, footprint)                     # a garage has its doors under the high eave: the roof decides
        if high is not None:
            entrance = front_wall(footprint, [(n, None) for n in neighbours], roads, highways, facing=high)
            front = outward(entrance)
        spots = [entrance["p"] + entrance["u"] * entrance["L"] * k + front for k in (0, 0.25, 0.5, 0.75, 1)]
        down = min(max(0.0, ground - max(terrain(*q) for q in spots)), max(0.0, below - 0.5))
        ground, below = ground - down, below - down         # the floor is level with the yard in front of the doors
    porch, porch_part, door_in_porch = None, None, False
    if base.get("one_roof") and not roof_by_hand:           # a detached house: one gable, and the door in the porch
        body, porch = split_porch(footprint)
        points = measured(cells, porch) if porch is not None else []
        joined = one_gable(footprint, cells, True) if len(points) >= 4 else []
        if joined and np.mean(np.abs(points[:, 2] - joined[0].roof.z(*points[:, :2].T)) < 0.3) >= 0.7:
            body, whole = footprint, joined                 # the points show that the roof continues over the porch
        else:
            joined, whole = [], one_gable(body, cells)
        if porch is not None and not whole and cells:       # the porch still gets its own roof
            cells = [replace(c, polygon=p) for c in cells for p in pieces(shapely.difference(c.polygon, porch, grid_size=0.001))]
        cells = whole or cells
        if porch is not None:
            door_in_porch = True
            porch_part = style["parts"][base["porch_part"]]
            entrance = front_wall(footprint, [(n, None) for n in neighbours], roads, highways, porch)
            front = outward(entrance)
        if joined:
            porch = None                                    # no roof of its own, only the door
        if cells:                                           # on a slope the full storey sits where the eave says
            c = max(cells, key=lambda c: c.polygon.area)
            eave = float(c.roof.z(*np.vstack(rings(c.polygon)).T).min()) - base["roof"]["thickness"] - ground
            down = min(max(0.0, base["plinth"] + base["storey_h"] - eave), max(0.0, below - 0.5))
            ground, below = ground - down, below - down
    house = body if porch is not None else footprint
    roofs = [(c.polygon, c.roof.moved(0, 0, -ground)) for c in cells] \
        or [(house, default_roof(house, base, front))]
    steep = footprint.area <= STEEP_SHED[0] and any(c.roof.kind == "shed" and c.roof.pitch > STEEP_SHED[1] for c in cells)
    if roof_by_hand and cells:
        roofs = [(footprint, chosen_roof(footprint, default_roof(footprint, base, front), roofs))]
    lifted = 0
    for i, (polygon, roof) in enumerate(roofs):             # a roof on the ground is a ground error or a canopy
        lowest = float(roof.z(*np.vstack(rings(polygon)).T).min())
        if lowest < LOWEST_EAVE and not (i < len(cells) and cells[i].fit.get("by_hand")):
            roofs[i] = polygon, roof.moved(0, 0, LOWEST_EAVE - lowest)
            lifted += 1
    few = not roof_by_hand and (steep or len(cells) == 1 and cells[0].fit["points"] < 20 and footprint.area < 80
                           and base["roof"]["type"] != "flat")
    if few:                                                 # enough points for the height, not for the shape
        middle = footprint.centroid.coords[0]
        flat, usual = Roof("flat", max(cells, key=lambda c: len(c.index)).median - ground), default_roof(footprint, base, front)
        usual = usual.moved(0, 0, flat.a - float(usual.z(*middle)))
        lowest = float(usual.z(*np.vstack(rings(footprint)).T).min())
        roofs = [(footprint, usual.moved(0, 0, max(0.0, LOWEST_EAVE - lowest)))]
        lifted = int(lowest < LOWEST_EAVE)
    mesh, parts = Mesh(), []
    eaves = [(float(r.z(*np.vstack(rings(p)).T).min()) - base["roof"]["thickness"] * (r.kind != "flat"), p.area) for p, r in roofs]
    each = None if base.get("one_roof") else known_storey(base, eaves, spec.get("floors") or floors)
    for polygon, roof in roofs:
        s = json.loads(json.dumps(base))
        s.update(site=style["site"], below=below)
        s["roof"]["type"] = roof.kind
        if roof.kind != "flat":                             # felt lies on flat roofs, sheet metal on sloping ones
            s["roof"]["material"] = s["roof"].get("sloped_material", s["roof"]["material"])
        for a in areas:                                     # materials of this part of the building only
            if "facing" not in a and overlay(polygon, a["outline"])[0].area > polygon.area / 2:
                s["wall"], s["roof"]["material"] = a.get("wall", s["wall"]), a.get("roof", s["roof"]["material"])
                s.update({k: a[k] for k in ("windows", "stripes") if k in a})
                one_colour(s)
                if a.get("openings") is False:              # no windows, doors or balconies
                    s.update(windows=None, attic=None, site=dict(s["site"], entrance=None, back_doors=None, balconies=None), closed=True)
        s["roof"]["overhang"] = SKIRT["over"] if roof.kind == "mansard" else min(s["roof"]["overhang"], 0.1 * longest(polygon))
        part = SitePart(s, polygon, roof, ground, mesh, [], library, terrain)
        s["plinth"] = min(s["plinth"], max(0.05, part.H - 2.0))
        if each:
            s["plinth"], s["storeys"], s["storey_h"] = count_known(s, part.H, each)
            s["cellar"] = CELLAR
        else:
            s["storeys"], s["storey_h"] = storeys(s, part.H, most_storeys(use_class, s, part.H))
        if base.get("one_roof"):                            # one full storey, the next one is inside the roof
            s["storeys"], s["storey_h"] = base["storeys"], min(base["storey_h"], (part.H - s["plinth"]) / base["storeys"])
        first = next((q["height"] for q in s.get("levels") or [] if q.get("height") and 0 in facades.floors_of(q, s["storeys"])), None)
        if first and s["storeys"] > 1:                      # a ground floor of another height
            s["storey_h"] = (part.H - s["plinth"] - first) / (s["storeys"] - 1)
            part.tall = first - s["storey_h"]
        part.passages = passages
        parts.append(part)
    if porch is not None:
        near = max(parts, key=lambda p: p.polygon.area)
        s = {**json.loads(json.dumps(porch_part)), "wall": base["wall"], "site": style["site"], "below": below}
        if "gable_wall" in base:
            s["gable_wall"] = base["gable_wall"]
        s["roof"].update(material=base["roof"]["material"], trim=base["roof"]["trim"])
        part = SitePart(s, porch, porch_roof(porch, near.polygon, near.H, s), ground, mesh, [], library, terrain)
        s["storey_h"] = part.H - s["plinth"]
        part.porch = True
        parts.append(part)
    for part in parts:
        near = [(p.polygon, p) for p in parts if p is not part] + [(n, None) for n in neighbours]
        for i, w in enumerate(find_walls(part.polygon, near)):
            facing = float(outward(w) @ front)
            w.update(role="front" if facing > 0.7 else "back" if facing < -0.7 else "side", main=False)
            other = w["part"]
            w["bottom"] = -below
            if other is not None:
                spots = [w["p"] + w["u"] * w["L"] * k for k in (0.02, 0.25, 0.5, 0.75, 0.98)]
                w["bottom"] = max(-below, min(float(other.fit.z(*q)) for q in spots) - 0.4)
            bearing, middle = math.degrees(math.atan2(*outward(w))), Point(w["p"] + w["u"] * w["L"] / 2)
            for a in areas:
                if "facing" in a and (bearing - a["facing"][0]) % 360 <= (a["facing"][1] - a["facing"][0]) % 360 \
                        and a["outline"].distance(middle) < 0.1:
                    w.update({new: a[k] for k, new in (("wall", "material"), ("stripes", "stripes"), ("windows", "windows"), ("balconies", "balconies")) if k in a})
                    if part.s.get("closed"):
                        w.pop("balconies", None)
                        w.pop("windows", None)
            part.walls[f"wall{i}"] = w
    free = [w for p in parts for w in p.walls.values() if not w["shared"]]
    open_walls = [w for p in parts if not p.s.get("closed") for w in p.walls.values() if not w["shared"]]
    for role in ("front", "back"):
        same = [w for w in open_walls if w["role"] == role]
        if role == "front" and door_in_porch and same:
            min(same, key=lambda w: wall_distance(w, entrance["middle"])).update(main=True, wing=True)
        elif role == "front" and entrance["wing"] and same:
            min(same, key=lambda w: wall_distance(w, entrance["middle"])).update(main=True, wing=True)
        elif same:
            max(same, key=lambda w: w["L"])["main"] = True
    size = max((w["L"] for w in free), default=0)
    main_wall = max(free, key=lambda w: w["L"])["u"] if free else None
    room = 2.8 if outside and "rhythm" in base else 3
    for w in free:                                          # the rest are short ends
        w["long"] = w["L"] >= max(0.6 * size, 3) or w["L"] >= 14 or (w["L"] >= room and abs(w["u"] @ main_wall) > 0.95)
    if base.get("one_roof"):                                # on a nearly square house the gable ends are long too
        for p in parts:
            for w in p.walls.values():
                w["gable_end"] = p.fit.kind == "gable" and w["L"] >= 3 and abs(outward(w) @ np.array(p.fit.along)) > 0.9
    for w in (w for p in parts for w in p.walls.values() if w["shared"]):
        w["long"] = False                                   # above a lower part there can be windows, but not in small houses
        if w["part"] is not None and not base.get("one_roof"):
            w.update(above=True, long=w["L"] >= max(0.6 * size, 3) or w["L"] >= 14 or (w["L"] >= 3 and main_wall is not None and abs(w["u"] @ main_wall) > 0.95))
    shape = max(parts, key=lambda p: p.polygon.area)
    inside, hollows = [], []
    for item in given.get("recesses", ()):                  # the lowest floors stand back, behind columns
        area, edge = facades.recess(item, footprint)
        height = item.get("height") or shape.floor(item.get("floors", 1)) - 0.2
        hollows.append((item, area, edge, height))
        inside.append(behind(area, height, item, shape, footprint, parts, front, terrain))
    own = [(area, height) for _, area, _, height in hollows]
    for part in parts:
        part.passages = [*part.passages, *own]
    stretches = [facades.Stretch(item, footprint) for item in given.get("facades", ())]
    for part in parts:
        for w in part.walls.values():
            if not w["shared"]:
                w["stretches"] = [(q, at) for q in stretches for at in [q.place(w)] if at is not None]
    tunnels, notes = road_passages(given.get("passages", ()), [p for p in parts if not p.porch], ground)
    for part in parts + inside:
        part.passages = [*part.passages, *((area, height) for area, height, _, _ in tunnels)]
    for area, height, floor, pillars in tunnels:
        deep = max(below, 1 - floor)
        passage(mesh, area, height, footprint, ground, deep, "concrete_smooth")
        for q in pillars:
            facades.column(mesh.face, q["at"], ground + floor - 1, ground + height, dict(radius=q["radius"], material="concrete_smooth"))
    fit_doors(given.get("doors") or shown, bool(given.get("doors")), parts, inside, style, library)
    if outside:
        columns = []                                            # of balconies, over the whole building
        for p in parts:
            p.falling_ground = p.light_balconies = True
            p.columns = columns
        find_stairwells(parts, bool(given.get("doors")))
    stair_doors(given.get("stair_doors", ()), parts, inside, style, library, terrain)
    for area, height in passages:
        passage(mesh, area, height, footprint, ground, below, base["wall"])
    on_top = [d.moved(0, 0, -ground) for d in on_top]
    for part in parts:
        part.building, part.under_domes = parts, unary_union([d.outline for d in on_top])
    taken = []
    biggest = max(parts, key=lambda p: p.polygon.area)
    for part in sorted(parts, key=lambda p: -p.highest):
        for name in part.walls:
            part.wall(name)
        blocked = [p.polygon for p in parts if p is not part and p.highest > part.H - 0.3 and not p.porch] + neighbours
        taken.append(part.build_roof(blocked, taken, parts))
        part.pipes()
        part.details(part is biggest)
    for (item, area, edge, height), part in zip(hollows, inside):
        for name in part.walls:
            part.wall(name)
        features = [dict(kind="recess", depth=item["depth"], height=round(height, 2), source="set by hand", confidence=1.0)]
        for g in pieces(shapely.intersection(footprint, area, grid_size=0.001)):
            for t in triangles(g):
                mesh.face([(x, y, ground + height) for x, y in t[::-1]], t[::-1], item.get("ceiling", "trim_white"))
        columns = item.get("columns")
        if columns:
            for q in columns.get("at") or facades.column_places(edge, columns.get("every", 5.0), columns.get("inset", 0.4)):
                facades.column(mesh.face, q, ground - below, ground + height, columns)
                features.append(dict(kind="column", source="set by hand", confidence=1.0))
        shape.log += part.log + features
    for part in parts + inside:                             # where the doors are, for stairs, paths and the map
        for o in part.log:
            if o["kind"] == "door" and o["side"] in part.walls:
                w, c = part.walls[o["side"]], (o["s0"] + o["s1"]) / 2
                o.update(at=[round(float(v), 2) for v in w["p"] + w["u"] * c], bearing=round(facades.compass(outward(w))), level=round(o["z0"] + ground, 2))
    for d in on_top:
        under = [p for p in parts if p.polygon.intersection(d.outline).area > 0.5]
        foot = min([p.H if p.flat else float(min(p.fit.z(*q) for q in d.ring(1.0))) for p in under] + [d.base])
        domes.draw(mesh, d, foot - 0.05, max(under or parts, key=lambda p: p.polygon.intersection(d.outline).area).r["material"], ground)
    missed = [o for p in parts + inside for o in p.missed]
    report = dict(
        id=spec["id"], style=spec["style"], style_reason=rule["why"] if spec["style"] == rule["style"] else "set by hand",
        style_confidence=rule["confidence"] if spec["style"] == rule["style"] else 1.0, use_class=use_class or None, wall=base["wall"],
        area=round(footprint.area, 1), length=round(facts["length"], 1), ground=round(ground, 2),
        roof_source="shape set by hand, height from the point cloud" if roof_by_hand and cells else
        "height from the point cloud, shape from the style" if few else
        "point cloud" if cells else "assumed from the style",
        roofs_lifted=lifted, **age,
        entrance=dict(bearing=round(math.degrees(math.atan2(*front))) % 360, in_wing=entrance["wing"] or door_in_porch,
                      faces_highway=entrance["highway"]),
        parts=[dict(shape=p.polygon, roof=p.fit.kind, pitch=round(p.fit.pitch, 1), eave=round(p.H, 2), top=round(p.highest, 2),
                    storeys=p.s["storeys"], area=round(p.polygon.area, 1), **(cells[i].fit if i < len(cells) else {}),
                    **(dict(porch=True) if p.porch else {}),
                    features=tidy_log([{k: v for k, v in o.items() if k != "texture"} for o in p.log]))
               for i, p in enumerate(parts)])
    if notes:
        report["passages"] = notes
    if missed:
        report["no_room"] = tidy_log(missed)
    if on_top:
        report["domes"] = [dict(length=round(2 * d.half[0], 1), width=round(2 * d.half[1], 1), base=round(d.base, 2), height=round(d.height, 2),
                                **(d.fit or {})) for d in on_top]
    return mesh, report
