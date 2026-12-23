"""Build one real building: a footprint with fitted roof parts, dressed in a style."""
import json
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import split, unary_union

from .geometry import CORNER, LOGGIA_H, LOGGIA_W, PIPE_END, PIPE_R, Mesh, Part, tidy_log, triangles
from .roofs import Roof, axes

PARAPET = 0.35
LOWEST_EAVE = 2.2         # roofs measured lower than this above the ground are lifted to it
ROAD_REACH = 80           # roads and highways further than this do not affect the entrance
SHORTEST_FRONT = 3.0      # a short wall needs this length to get the entrance
LONG = 20, 2.2            # a long building: at least this many metres, and this many times its width
MOST_STEPS = 0.9          # a door further than this above its usual height is moved down instead of getting steps
LEAST_PLINTH = 0.3        # visible concrete under a wall that continues down a slope
ABOVE_DOOR = 0.25         # wall between a door and a window above it
TALL_PLINTH = 1.1         # a plinth this tall gets basement windows
LOW_WINDOW = 0.6          # their height
STEEP_SHED = 100, 15      # a building up to this area with a steeper shed roof gets the roof of its style
TOUCH = 0.2               # walls closer than this to another building are shared walls


def rectangle(centre, u, length, width):
    """Rectangle centred on a point with its long side along u."""
    c, u = np.asarray(centre), np.asarray(u)
    v = np.array([-u[1], u[0]])
    return Polygon([c + u * a * length / 2 + v * b * width / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def tidy(shape):
    """Round coordinates to a millimetre, so that neighbouring shapes meet exactly."""
    try:
        return shapely.set_precision(shape, 0.001)
    except shapely.GEOSException:                               # very narrow necks; round without repairing first
        parts = shapely.get_parts(shapely.make_valid(shapely.set_precision(shape, 0.001, mode="pointwise")))
        return max((p for p in parts if p.geom_type == "Polygon"), key=lambda p: p.area)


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

    def __init__(self, spec, polygon, roof, base, mesh, log, library, terrain):
        self.terrain = terrain                                  # ground height at x, y
        self.s, self.mesh, self.log, self.lib = spec, mesh, log, library
        self.polygon, self.fit, self.base_z = polygon, roof, base
        self.r = spec["roof"]
        self.flat = roof.kind == "flat"
        corners = np.vstack(rings(polygon))
        self.H = float(roof.z(*corners.T).min()) - (0 if self.flat else self.r["thickness"])
        self.highest = float(roof.z(*corners.T).max())
        if roof.kind in ("gable", "hip"):
            self.highest = roof.a
        self.top = self.H + (PARAPET if self.flat else 0)
        self.walls = {}

    def world(self, x, y, z):
        return x, y, z + self.base_z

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
        if shape.geom_type != "Polygon" or shape.area < 0.05:
            return []
        return list(shape.exterior.coords)[:-1]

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
                room = s["plinth"] - ground - LEAST_PLINTH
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
    def openings(self, name):
        s, w = self.s, self.walls[name]
        win, site = s.get("windows"), s["site"]
        if w["shared"] or w["L"] < 1.6:
            return []
        if win and "others" in win and w["role"] not in win["sides"]:
            win = win["others"]                                 # another kind of windows on the other sides
        outline = self.profile(name)
        if len(outline) < 3:
            return []
        L, wall, found = w["L"], Polygon(outline).buffer(-0.04, join_style="mitre"), []
        corner = CORNER if L > 4 else 0.3

        def add(kind, spec, centre, z, confidence):
            tex, width, height = spec[:3]
            tex = self.lib.opening_texture(tex, s) if kind != "loggia" else tex
            a, b = centre - width / 2, centre + width / 2
            if kind == "door":                                  # a little lower under a low eave
                height = max(1.8, min(height, min((q[1] for q in outline if q[1] > 0.5), default=0) - z - 0.08))
            shape = box(a, z, b, z + height)
            if a < corner - 0.01 or b > L - corner + 0.01 or not wall.contains(shape) \
                    or any(shape.intersects(o[0].buffer(0.05)) for o in found):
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
            storey = s["plinth"] + math.floor((z - s["plinth"]) / s["storey_h"]) * s["storey_h"]
            low = min(z - ABOVE_DOOR, storey if s.get("under_window") else z)       # with the panel below it
            if any(o["kind"] == "door" and o["s0"] < centre + t[1] / 2 and o["s1"] > centre - t[1] / 2
                   and o["z0"] < z and o["z1"] > low for _, o in found):
                return False
            return add("window", t, centre, z, confidence)

        def add_door(kind, centre, confidence=0.3):
            """A door on the lowest storey at that place. If the ground is still far below, the door goes down to it.

            Returns True if a window may be above the door on the same storey.
            """
            width = self.lib.doors[kind][1]
            near = under(centre - width / 2, centre + width / 2)
            storey = -min(c["lower"] for c in near) * s["storey_h"]
            spots = [self.at(name, centre + a, 0, out) for a in (-width / 2, 0, width / 2) for out in (0.1, 1.0)]
            ground = max(max(self.terrain(x, y) - self.base_z for x, y, _ in spots), 0.4 - s["below"])
            z = storey + (0.03 if kind in ("garage", "dock") else s["plinth"])
            moved = storey - ground > MOST_STEPS                # a small difference is left to the steps
            z = z - (storey - ground) if moved else max(z, ground + 0.05)
            if add("door", self.lib.doors[kind], centre, z, confidence):
                found[-1][1]["ground"] = round(min(ground, z), 2)
                return moved
            return False

        doors, balconies = [], []
        rule = site.get("entrance") if w["role"] == "front" else site.get("back_doors") if w["role"] == "back" else None
        if rule and not (w["main"] or (rule.get("every") and L >= 8)):
            rule = None
        kinds = self.lib.windows
        fits = [kinds[p] for p in win["pattern"] if kinds[p][1] <= L - 2 * corner] if win else []
        door = self.lib.doors[rule["type"]] if rule else None
        if rule and door[1] > L - 2 * corner and rule.get("small"):
            rule = dict(type=rule["small"])
            door = self.lib.doors[rule["type"]]
        bays = []
        if win and (w["long"] or rule):
            widest = max([f[1] for f in fits] + ([door[1]] if door else []) + [0.6])
            room = L - 2 * corner - widest
            n = max(1, int(room / win["bay"] + 1e-6) + 1) if room >= 0 else 0
            step = min(room / (n - 1), win["bay"] * 1.25) if n > 1 else 0
            bays = [L / 2 + (i - (n - 1) / 2) * step for i in range(n)]
        n = len(bays)
        if rule and n:
            if rule.get("every"):
                doors = [(i, rule["type"]) for i in range(min(rule["first"], n - 1), n, rule["every"])]
                if rule.get("last") and L < rule["last_if_shorter_than"] and n > 1:
                    doors[-1] = (n - 1, rule["last"])
            else:
                doors = [((n - 1) // 2, rule["type"])]
        doors = dict(doors)
        b = site.get("balconies")
        if b and w["role"] == "back" and w["long"] and L >= 8 and s["storeys"] > 1:
            balconies = list(range(b["first"], n, b["every"]))
        recessed = s.get("balconies", {}).get("recessed")
        lower = lambda c: min(q["lower"] for q in under(c - 0.3, c + 0.3))
        sides = win and w["role"] in win.get("sides", ["front", "back", "side"])
        ends = win.get("ends", s.get("ends", 0)) if fits and not w["long"] and not rule else 0
        while ends and L / (ends + 1) < fits[0][1] + 0.4:
            ends -= 1
        ends = [L * (i + 1) / (ends + 1) for i in range(ends)]
        alone = w.get("wing") and door                          # the door alone, in the middle
        if alone:
            add_door(rule["type"], L / 2, 0.4)
        for k in range(-max(c["lower"] for c in cells), s["storeys"]):
            floor = s["plinth"] + k * s["storey_h"]
            if alone and k == -lower(L / 2):
                continue
            for i, c in enumerate(bays):
                if k < -lower(c):
                    continue
                if k == -lower(c) and i in doors and not alone:
                    if not add_door(doors[i], c) and not s.get("keep_windows"):
                        continue
                if i in balconies and recessed and floor > max(q["ground"] for q in under(c - 1, c + 1)) \
                        and add("loggia", (s["wall"], LOGGIA_W, LOGGIA_H), c, floor, 0.2):
                    continue
                if i in balconies and not recessed and k > -lower(c) \
                        and add("balcony_door", self.lib.doors["balcony"], c, floor + 0.02, 0.2):
                    continue
                if fits and w["long"] and sides:
                    t = fits[i % len(fits)]
                    add_window(t, c, floor + win.get("sill", t[3]))
            for c in ends:
                add_window(fits[0], c, floor + win.get("sill", fits[0][3]))
        places = [(c, fits[i % len(fits)]) for i, c in enumerate(bays)] if fits and w["long"] and sides else [(c, fits[0]) for c in ends]
        for c, t in places if not alone else []:                # low windows high up in a tall plinth
            near = under(c - t[1] / 2, c + t[1] / 2)
            top = s["plinth"] - max(q["lower"] for q in near) * s["storey_h"]
            if t[4] and top - max(q["ground"] for q in near) >= TALL_PLINTH:
                add("basement_window", (t[4], t[1], LOW_WINDOW), c, top - 0.2 - LOW_WINDOW, 0.2)
        if s.get("attic") and not w["long"] and self.fit.kind == "gable":
            t = kinds[s["attic"]]
            ridge = [q for q in outline if q[1] == max(p[1] for p in outline)]
            add("window", t, ridge[0][0], s["plinth"] + s["storeys"] * s["storey_h"] + t[3], 0.2)
        return [o for _, o in found]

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
        area = self.polygon.buffer(self.r["overhang"], join_style="mitre")
        area = shapely.difference(area, unary_union(blocked + taken), grid_size=0.001)
        area = shapely.union(area, self.polygon, grid_size=0.001)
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
                        area = shapely.union(area, run.buffer(0.01, join_style="mitre"), grid_size=0.001)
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
            ring = shapely.difference(ring, unary_union(hidden + blocked), grid_size=0.001)
            for g in getattr(ring, "geoms", [ring]):
                if g.geom_type == "Polygon" and g.area > 0.02:
                    self.extrude(g, self.top - PARAPET - 0.01, self.top + 0.05, r["trim"], r["trim"])
            return self.polygon
        area = self.cover(blocked, taken, others).simplify(0.01)
        thick, stretch = r["thickness"], math.hypot(1, f.b)
        height = lambda p: float(f.z(*p))
        for face, up in f.faces():
            level = np.array([-up[1], up[0]])                   # along the eaves
            uv = lambda p: (float(np.dot(p, level)), stretch * float(np.dot(p, up)))
            piece = area.intersection(face)
            for g in getattr(piece, "geoms", [piece]):
                if g.geom_type != "Polygon" or g.area < 1e-4:
                    continue
                for t in triangles(g):
                    self.mesh.face([self.world(*p, height(p)) for p in t], [uv(p) for p in t], r["material"])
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
        doors = [o for o in self.log if o["kind"] == "door" and o["side"] == front]
        if doors and (s.get("canopy") or s.get("porch")) and doors[0]["z1"] + 0.4 < self.H:
            self.door_roof(doors[0])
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
                if self.polygon.buffer(-0.3).contains(shape):
                    self.extrude(shape, self.H, self.H + q["h"], s["wall"], s["roof"]["material"])
                    self.log.append(dict(kind="lift_room", source="assumed", confidence=0.3))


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


def front_wall(polygon, neighbours, roads, highways=None):
    """The wall that most likely has the entrance.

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
    for wing in entrance_wings(polygon, everything):
        for w in walls:
            w["wing"] |= wall_distance(wing, w["middle"]) < 0.01 and w["L"] >= SHORTEST_FRONT
    longest_wall = max(w["L"] for w in walls)
    usable = [w for w in walls if w["L"] >= 0.5 * longest_wall or w["wing"]]
    if all(w["highway"] for w in usable):                   # rather a short wall than the highway side
        usable = [w for w in walls if w["L"] >= SHORTEST_FRONT and not w["highway"]] or usable

    def score(w):
        away = roads.distance(shapely.Point(w["spot"])) if roads is not None else 0
        return w["highway"], not w["wing"], min(away, 60) - 0.7 * w["L"]
    return min(usable, key=score)


def wall_distance(w, point):
    return LineString([w["p"], w["p"] + w["u"] * w["L"]]).distance(shapely.Point(point))


def build(footprint, cells, ground, below, terrain, use_class, neighbours, roads, highways, spec, library, rules):
    """Geometry and report for one building. All plan coordinates are metres from the tile centre.

    cells: fitted roof parts with absolute heights. ground: height of the ground beside the
    building; below: how far the walls continue under it. terrain: function
    that gives the ground height at x, y. spec: the building's specification.
    roads, highways: lines near the building, or None.
    """
    footprint = tidy(footprint)
    neighbours = [tidy(n) for n in neighbours]
    entrance = front_wall(footprint, [(n, None) for n in neighbours], roads, highways)
    front = outward(entrance)
    main = max(cells, key=lambda c: c.polygon.area) if cells else None
    eave = float(main.roof.z(*np.vstack(rings(main.polygon)).T).min()) - ground if main else 0
    facts = dict(use_class=use_class, length=longest(footprint), area=footprint.area,
                 pitch=main.roof.pitch if main else 0, height=eave, storeys=max(1, int(eave / 3 + 0.2)) if main else 1)
    rule = choose_style(rules, facts)
    if spec.get("style") in (None, spec.get("suggested_style")):
        spec["style"] = rule["style"]                       # not changed by hand: follow the rules
    spec["suggested_style"] = rule["style"]
    style = library.resolve(spec)
    base = style["parts"][0]
    roofs = [(tidy(c.polygon), c.roof.moved(0, 0, -ground)) for c in cells] \
        or [(footprint, default_roof(footprint, base, front))]
    by_hand = "parts.0.roof.type" in spec.get("overrides", {})
    steep = footprint.area <= STEEP_SHED[0] and any(c.roof.kind == "shed" and c.roof.pitch > STEEP_SHED[1] for c in cells)
    if by_hand and cells:
        roofs = [(footprint, chosen_roof(footprint, default_roof(footprint, base, front), roofs))]
    lifted = 0
    for i, (polygon, roof) in enumerate(roofs):             # a roof on the ground is a ground error or a canopy
        lowest = float(roof.z(*np.vstack(rings(polygon)).T).min())
        if lowest < LOWEST_EAVE:
            roofs[i] = polygon, roof.moved(0, 0, LOWEST_EAVE - lowest)
            lifted += 1
    few = not by_hand and (steep or len(cells) == 1 and cells[0].fit["points"] < 20 and footprint.area < 80
                           and base["roof"]["type"] != "flat")
    if few:                                                 # enough points for the height, not for the shape
        middle = footprint.centroid.coords[0]
        flat, usual = Roof("flat", max(cells, key=lambda c: len(c.index)).median - ground), default_roof(footprint, base, front)
        roofs = [(footprint, usual.moved(0, 0, flat.a - float(usual.z(*middle))))]
    limit = 2 if use_class in ("42211", "42221", "42231", "42241", "42251", "42261") else None
    mesh, parts = Mesh(), []
    for polygon, roof in roofs:
        s = json.loads(json.dumps(base))
        s.update(site=style["site"], below=below)
        s["roof"]["type"] = roof.kind
        s["roof"]["overhang"] = min(s["roof"]["overhang"], 0.1 * longest(polygon))
        part = SitePart(s, polygon, roof, ground, mesh, [], library, terrain)
        s["plinth"] = min(s["plinth"], max(0.05, part.H - 2.0))
        s["storeys"], s["storey_h"] = storeys(s, part.H, limit)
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
            part.walls[f"wall{i}"] = w
    free = [w for p in parts for w in p.walls.values() if not w["shared"]]
    for role in ("front", "back"):
        same = [w for w in free if w["role"] == role]
        if role == "front" and entrance["wing"] and same:
            min(same, key=lambda w: wall_distance(w, entrance["middle"])).update(main=True, wing=True)
        elif same:
            max(same, key=lambda w: w["L"])["main"] = True
    size = max((w["L"] for w in free), default=0)
    main_wall = max(free, key=lambda w: w["L"])["u"] if free else None
    for w in free:                                          # the rest are short ends
        w["long"] = w["L"] >= max(0.6 * size, 3) or w["L"] >= 14 or (w["L"] >= 3 and abs(w["u"] @ main_wall) > 0.95)
    for w in (w for p in parts for w in p.walls.values() if w["shared"]):
        w["long"] = False
    taken = []
    biggest = max(parts, key=lambda p: p.polygon.area)
    for part in sorted(parts, key=lambda p: -p.highest):
        for name in part.walls:
            part.wall(name)
        blocked = [p.polygon for p in parts if p is not part and p.highest > part.H - 0.3] + neighbours
        taken.append(part.build_roof(blocked, taken, parts))
        part.pipes()
        part.details(part is biggest)
    report = dict(
        id=spec["id"], style=spec["style"], style_reason=rule["why"] if spec["style"] == rule["style"] else "set by hand",
        style_confidence=rule["confidence"] if spec["style"] == rule["style"] else 1.0, use_class=use_class or None,
        area=round(footprint.area, 1), length=round(facts["length"], 1), ground=round(ground, 2),
        roof_source="shape set by hand, height from the point cloud" if by_hand and cells else
        "height from the point cloud, shape from the style" if few else
        "point cloud" if cells else "assumed from the style",
        roofs_lifted=lifted,
        entrance=dict(bearing=round(math.degrees(math.atan2(*front))) % 360, in_wing=entrance["wing"],
                      faces_highway=entrance["highway"]),
        parts=[dict(shape=p.polygon, roof=p.fit.kind, pitch=round(p.fit.pitch, 1), eave=round(p.H, 2), top=round(p.highest, 2),
                    storeys=p.s["storeys"], area=round(p.polygon.area, 1), **(cells[i].fit if cells else {}),
                    features=tidy_log([{k: v for k, v in o.items() if k != "texture"} for o in p.log]))
               for i, p in enumerate(parts)])
    return mesh, report
