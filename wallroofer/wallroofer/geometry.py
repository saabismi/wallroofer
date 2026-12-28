"""Turn one building style into geometry: walls, openings, roof and details.

All sizes are metres. `Part` builds a rectangular volume exactly as described by
a style; `site.SitePart` reuses it for real footprints and fitted roofs.
"""
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

RECESS = 0.1          # window and door depth behind the wall surface
CORNER = 0.8          # no opening closer than this to a corner
PIPE_R, PIPE_END = 0.05, 0.2
NO_POSTS = 1.6        # a canopy on the map that reaches out less than this hangs on the wall
LOGGIA_W, LOGGIA_H, LOGGIA_D = 2.9, 2.45, 1.4   # recessed balcony


class Library:
    """Styles, window and door types and textures from one folder."""

    def __init__(self, folder):
        self.dir = folder
        kinds = json.loads((folder / "openings.json").read_text(encoding="utf-8"))
        self.windows = {k: (v["texture"], v["width"], v["height"], v["sill"], v.get("low")) for k, v in kinds["windows"].items()}
        self.doors = {k: (v["texture"], v["width"], v["height"]) for k, v in kinds["doors"].items()}
        self.by_wall = kinds["textures_by_wall"]
        rules = folder / "door_rules.json"                  # an older library of your own may not have them
        self.door_rules = json.loads((rules if rules.exists() else Path(__file__).parent / "data" / rules.name).read_text(encoding="utf-8"))
        self.materials = json.loads((folder / "textures" / "materials.json").read_text(encoding="utf-8"))
        self.styles = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in sorted((folder / "styles").glob("*.json"))}

    def texture(self, name):
        """Path of a texture; one in human/ replaces the generated one of the same name."""
        p = self.dir / "textures" / "human" / f"{name}.png"
        return p if p.exists() else self.dir / "textures" / "generated" / f"{name}.png"

    def opening_texture(self, name, part):
        """Window and door texture for a part: some walls, such as red planks, always have white frames.

        The part's own frames (white, brown, dark, red or blue) win over that for windows.
        """
        if part.get("frames") and name.startswith("window_"):
            return f"{name.rsplit('_', 1)[0]}_{part['frames']}"
        if not part.get("frames_by_wall", True):
            return name
        return self.by_wall.get(part["wall"], {}).get(name, name)

    def resolve(self, spec):
        """A building's full description: its style with the building's overrides applied."""
        style = json.loads(json.dumps(self.styles[spec["style"]]))
        for path, value in spec.get("overrides", {}).items():
            *keys, last = [int(k) if k.isdigit() else k for k in path.split(".")]
            node = style
            for k in keys:
                node = node[k]
            node[last] = value
        return dict(style, id=spec["id"], id_of_style=spec["style"])


def triangles(polygon):
    """Triangles of a polygon with holes, counter-clockwise."""
    for g in shapely.get_parts(shapely.constrained_delaunay_triangles(polygon)):
        yield list(shapely.geometry.polygon.orient(g).exterior.coords)[:3]


def unit(v):
    return v / np.linalg.norm(v)


class Mesh:
    """Faces grouped by material name; UVs are given in metres. n: normals at the corners of a curved surface, or None."""

    def __init__(self):
        self.v, self.f, self.uv, self.m, self.n = [], [], [], [], []

    def face(self, pts, uvs, mat, normals=None):
        i = len(self.v)
        self.v += [tuple(p) for p in pts]
        self.f.append(tuple(range(i, i + len(pts))))
        self.uv.append(uvs)
        self.m.append(mat)
        self.n.append(normals)


class Part:
    """One rectangular volume. Local axes: a runs along the ridge, b across it."""

    light_balconies = False     # True: recessed balconies are white inside, with a panel and a rail in front

    def __init__(self, spec, mesh, log, library):
        self.s, self.mesh, self.log, self.lib = spec, mesh, log, library
        self.turned = spec.get("ridge", "x") == "y"
        self.A, self.B = (spec["d"], spec["w"]) if self.turned else (spec["w"], spec["d"])
        self.H = spec["plinth"] + spec["storeys"] * spec["storey_h"] + spec.get("knee", 0)
        self.r = spec["roof"]
        self.tan = math.tan(math.radians(self.r["pitch"]))
        self.flat = self.r["type"] == "flat"
        self.top = self.H + (0.35 if self.flat else 0)      # flat roofs get a low parapet

    def world(self, a, b, z):
        s = self.s
        return (s["x"] + self.B - b, s["y"] + a, z) if self.turned else (s["x"] + a, s["y"] + b, z)

    def run(self, b):
        """Distance from the low eave of a shed roof; "high_side" says where it is tallest."""
        return self.B - b if self.r.get("high_side", "back") == "front" else b

    def under(self, a, b):
        """Height of the underside of the roof above a point."""
        k = self.r["type"]
        if k == "gable":
            return self.H + self.tan * min(b, self.B - b)
        if k == "hip":
            return self.H + self.tan * min(b, self.B - b, a, self.A - a)
        if k == "shed":
            return self.H + self.tan * self.run(b)
        return self.top

    def quad(self, pts, mat, uv=None):
        p = np.asarray(pts, float)
        w, h = np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[-1] - p[0])
        self.mesh.face([self.world(*q) for q in pts], uv or [(0, 0), (w, 0), (w, h), (0, h)], mat)

    def box(self, a0, a1, b0, b1, z0, z1, mat, top=None):
        self.quad([(a0, b0, z0), (a1, b0, z0), (a1, b0, z1), (a0, b0, z1)], mat)
        self.quad([(a1, b0, z0), (a1, b1, z0), (a1, b1, z1), (a1, b0, z1)], mat)
        self.quad([(a1, b1, z0), (a0, b1, z0), (a0, b1, z1), (a1, b1, z1)], mat)
        self.quad([(a0, b1, z0), (a0, b0, z0), (a0, b0, z1), (a0, b1, z1)], mat)
        self.quad([(a0, b0, z1), (a1, b0, z1), (a1, b1, z1), (a0, b1, z1)], top or mat)
        self.quad([(a0, b1, z0), (a1, b1, z0), (a1, b0, z0), (a0, b0, z0)], mat)

    def side(self, name):
        """Origin, direction and length of a wall, seen from outside, left to right."""
        A, B = self.A, self.B
        return {"front": ((0, 0), (1, 0), A), "right": ((A, 0), (0, 1), B),
                "back": ((A, B), (-1, 0), A), "left": ((0, B), (0, -1), B)}[name]

    def at(self, name, s, z, out=0.0):
        (a, b), (da, db), _ = self.side(name)
        return (a + da * s + db * out, b + db * s - da * out, z)

    # -- openings ---------------------------------------------------------
    def floor(self, k):
        """Height of a floor; 0 is the ground floor."""
        return self.s["plinth"] + k * self.s["storey_h"]

    def storey_at(self, z):
        return math.floor((z - self.s["plinth"]) / self.s["storey_h"])

    def openings(self, name):
        s, long_wall = self.s, name in ("front", "back")
        L, corner = self.side(name)[2], s.get("corner", CORNER)
        win = s.get("windows")
        res = []

        def add(kind, spec, centre, z, source_conf):
            tex, w, h = spec[:3]
            tex = self.lib.opening_texture(tex, s) if kind != "loggia" else tex
            o = dict(kind=kind, side=name, texture=tex, s0=centre - w / 2, s1=centre + w / 2, z0=z, z1=z + h)
            if o["s0"] < corner - 0.01 or o["s1"] > L - corner + 0.01:
                raise ValueError(f"{name}: {tex} too close to a corner")
            if o["z1"] < s.get("blocked", {}).get(name, 0):
                return
            o.update(source="assumed", confidence=source_conf)
            res.append(o)

        if long_wall and win:
            pat = [self.lib.windows[p] for p in win["pattern"]]
            doors = s.get("doors", {}).get(name, [])
            fill = doors if isinstance(doors, dict) else None       # a door in every bay
            widest = max([p[1] for p in pat] + [self.lib.doors[d][1] for d in ([fill["fill"]] if fill else [d for _, d in doors])])
            n = max(1, int((L - 2 * corner - widest) / win["bay"] + 1e-6) + 1)
            step = min((L - 2 * corner - widest) / max(1, n - 1), win["bay"] * 1.25) if n > 1 else 0
            bays = [L / 2 + (i - (n - 1) / 2) * step for i in range(n)]
            if fill:
                doors = [(i, fill["fill"]) for i in range(n)]
                if fill.get("last") and L < fill["last_if_shorter_than"]:
                    doors[-1] = (n - 1, fill["last"])
            doors = dict(doors)
            balc = s.get("balconies")
            recessed = bool(balc and balc.get("recessed"))
            balc = balc["bays"] if balc and balc["side"] == name else []
            skip = s.get("skip_bays", {}).get(name, [])
            if any(i >= n for i in list(doors) + list(balc)):
                raise ValueError(f"{name}: bay outside 0..{n - 1}")
            for k in range(s["storeys"]):
                floor = s["plinth"] + k * s["storey_h"]
                for i, c in enumerate(bays):
                    if k == 0 and i in skip:
                        continue
                    if k == 0 and i in doors:
                        add("door", self.lib.doors[doors[i]], c, 0.03 if doors[i] in ("garage", "dock") else floor, 0.4)
                        if not s.get("keep_windows"):
                            continue
                    if i in balc and recessed:
                        add("loggia", (s["wall"], LOGGIA_W, LOGGIA_H), c, floor, 0.3)
                    elif i in balc and k > 0:
                        add("balcony_door", self.lib.doors["balcony"], c, floor + 0.02, 0.3)
                    elif name in win.get("sides", ["front", "back"]):
                        t = pat[i % len(pat)]
                        add("window", t, c, floor + win.get("sill", t[3]), 0.4)
        elif not long_wall:
            n = s.get("ends", 0)
            if n and win:
                t = self.lib.windows[win["pattern"][0]]
                for k in range(s["storeys"]):
                    for i in range(n):
                        add("window", t, L * (i + 1) / (n + 1), s["plinth"] + k * s["storey_h"] + t[3], 0.3)
            if s.get("attic"):
                t = self.lib.windows[s["attic"]]
                add("window", t, L / 2, s["plinth"] + s["storeys"] * s["storey_h"] + t[3], 0.3)
            for kind, t, where in s.get("end_openings", {}).get(name, []):   # placed by share of the width
                spec = self.lib.doors[t] if kind == "door" else self.lib.windows[t]
                add(kind, spec, L * where, s["plinth"] + (0 if kind == "door" else spec[3]), 0.4)
        for i, p in enumerate(res):
            for q in res[:i]:
                if p["s0"] < q["s1"] and q["s0"] < p["s1"] and p["z0"] < q["z1"] and q["z0"] < p["z1"]:
                    raise ValueError(f"{name}: openings overlap: {p} {q}")
        return res

    # -- walls ------------------------------------------------------------
    def base(self, name):
        """The plinth as a shape on the wall, and how many storeys the wall goes down below the lowest usual one."""
        return box(-1, -99, self.side(name)[2] + 1, self.s["plinth"]), 0

    def facade(self, name):
        """Material of one wall."""
        return self.s["wall"]

    def stripes(self, name):
        """Upright stripes of another material on one wall, or None."""
        return self.s.get("stripes")

    def striped(self, name, layers):
        """The wall with its stripes as pieces of their own: (shape, material, left end of a stripe or 0)."""
        s, L = self.stripes(name), self.side(name)[2]
        n = round((L - s["gap"]) / (s["width"] + s["gap"])) if s else 0
        if n < 1 or n * s["width"] > L - 0.4:                   # no room for a whole stripe
            return [(*q, 0.0) for q in layers]
        gap = (L - n * s["width"]) / (n + 1)                    # as many as fit, the same distance from each other and the corners
        lefts = [gap + i * (s["width"] + gap) for i in range(n)]
        boxes = [box(a, s.get("low", -99), a + s["width"], s.get("high", 999)) for a in lefts]
        out = []
        for piece, mat in layers:
            if mat != self.facade(name):                        # not the plinth
                out.append((piece, mat, 0.0))
                continue
            out.append((piece.difference(unary_union(boxes)), mat, 0.0))
            out += [(piece.intersection(b), s["material"], a) for a, b in zip(lefts, boxes)]
        return out

    def painted(self, name, pieces):
        """The pieces of a wall after sections of other materials have taken their place."""
        return pieces

    def bands(self, wall, lower=0):
        """Wall materials by height, bottom up."""
        s, z = self.s, self.s["plinth"] - lower * self.s["storey_h"]
        out, band = [], s.get("band")
        for k in range(-lower, s["storeys"] if band else -lower):
            f = self.floor(k)
            out += [(z, f + band["low"], wall), (max(z, f + band["low"]), f + band["high"], band["material"])]
            z = f + band["high"]
        eave = self.H if "gable_wall" in s else 999
        out += [(z, eave, wall), (eave, 999, s.get("gable_wall"))]
        return [b for b in out if b[1] - b[0] > 1e-6]

    def profile(self, name):
        """Outline of a wall seen from outside: (distance along it, height)."""
        L = self.side(name)[2]
        stops = [L, L / 2, 0] if self.r["type"] == "gable" and name in ("left", "right") else [L, 0]
        return [(0, 0), (L, 0)] + [(s, self.under(*self.at(name, s, 0)[:2])) for s in stops]

    def wall(self, name):
        _, _, L = self.side(name)
        outline = self.profile(name)
        if len(outline) < 3:
            return
        shape = Polygon(outline)
        ops = self.openings(name)
        for o in ops:
            if not shape.contains(box(o["s0"], o["z0"], o["s1"], o["z1"])):
                raise ValueError(f"{name}: opening outside the wall: {o}")
            shape = shape.difference(box(o["s0"], o["z0"], o["s1"], o["z1"]))
        plinth, lower = self.base(name)
        flashing = self.flashing(name)
        layers = [(shape.intersection(plinth), "plinth_concrete")] if not flashing else [(shape, flashing)]
        if not flashing:
            layers += [(shape.intersection(box(-1, z0, L + 1, z1)).difference(plinth), mat) for z0, z1, mat in self.bands(self.facade(name), lower)]
        if self.s.get("under_window"):                          # coloured panel from the sill to the floor
            s = self.s
            floor = lambda z: self.floor(self.storey_at(z))
            panels = unary_union([box(o["s0"], floor(o["z0"]), o["s1"], o["z0"]) for o in ops if o["kind"] == "window"])
            if not shape.buffer(0.001).contains(panels):        # over an opening for a road
                panels = shape.intersection(panels)
            layers = [(p.difference(panels), mat) for p, mat in layers] + [(panels, s["under_window"])]
        for piece, mat, left in self.painted(name, self.striped(name, layers)):
            for poly in getattr(piece, "geoms", [piece]):
                if poly.geom_type != "Polygon" or poly.is_empty:
                    continue
                for t in triangles(poly):
                    self.mesh.face([self.world(*self.at(name, x, z)) for x, z in t],
                                   [(x - left, z - self.s["plinth"]) for x, z in t], mat)
        for o in ops:
            self.opening(name, o)
        self.log += ops

    def flashing(self, name):
        """The material of a wall that is only a low step between two roofs, or None for a real wall."""
        return None

    def opening(self, name, o):
        P = lambda s, z, d: self.at(name, s, z, -d)
        s0, s1, z0, z1, r = o["s0"], o["s1"], o["z0"], o["z1"], RECESS
        if o["kind"] == "loggia":
            return self.loggia(name, o)
        n = o.get("repeat", 1)                                  # a long strip of windows
        u0, u1 = o.get("share", (0, n))                         # one that goes round a bend is drawn in pieces
        full = [(u0, 0), (u1, 0), (u1, 1), (u0, 1)]
        self.quad([P(s0, z0, r), P(s1, z0, r), P(s1, z1, r), P(s0, z1, r)], o["texture"], full)
        lining = next((f"trim_{c}" for c in ("dark", "red", "blue") if o["texture"].endswith(f"_{c}") or c == "dark" and c in o["texture"]), "trim_white")
        self.quad([P(s0, z0, 0), P(s1, z0, 0), P(s1, z0, r), P(s0, z0, r)], lining)
        self.quad([P(s0, z1, r), P(s1, z1, r), P(s1, z1, 0), P(s0, z1, 0)], lining)
        if u0 == 0:
            self.quad([P(s0, z0, 0), P(s0, z0, r), P(s0, z1, r), P(s0, z1, 0)], lining)
        if u1 == n:
            self.quad([P(s1, z0, r), P(s1, z0, 0), P(s1, z1, 0), P(s1, z1, r)], lining)
        ground = o.get("ground", 0.0)
        if o["kind"] == "door" and z0 - ground > 0.2:
            n = max(1, round((z0 - ground) / 0.18))             # a landing and steps down from it
            rise = (z0 - ground - 0.03) / n
            for i in range(n + self.more_steps(name, (s0 + s1) / 2, n, ground, rise)):
                self.outside_box(name, s0 - 0.2, s1 + 0.2, 0 if i == 0 else 0.7 + 0.3 * i, 1.0 + 0.3 * i,
                                 -self.s.get("below", 0), ground + rise * (n - i), "plinth_concrete")

    def more_steps(self, name, s, n, ground, rise):
        """How many steps to add at the foot of a stair whose ground falls away in front of it."""
        return 0

    def loggia(self, name, o):
        """Recessed balcony: an open room in the wall with a door at the back and a parapet."""
        P = lambda s, z, d: self.at(name, s, z, -d)
        s0, s1, z0, z1, r, wall = o["s0"], o["s1"], o["z0"], o["z1"], LOGGIA_D, self.facade(name)
        if self.light_balconies and not o.get("parapet"):
            return self.light_loggia(name, o)
        tex, w, h = self.lib.doors["balcony"]
        a, b, c = (s0 + s1 - w) / 2, (s0 + s1 + w) / 2, z0 + h
        self.quad([P(a, z0, r), P(b, z0, r), P(b, c, r), P(a, c, r)], tex, [(0, 0), (1, 0), (1, 1), (0, 1)])
        for p, q, lo, hi in ((s0, a, z0, c), (b, s1, z0, c), (s0, s1, c, z1)):
            self.quad([P(p, lo, r), P(q, lo, r), P(q, hi, r), P(p, hi, r)], wall)
        self.quad([P(s0, z0, 0), P(s1, z0, 0), P(s1, z0, r), P(s0, z0, r)], "plinth_concrete")
        self.quad([P(s0, z1, r), P(s1, z1, r), P(s1, z1, 0), P(s0, z1, 0)], "trim_white")
        self.quad([P(s0, z0, 0), P(s0, z0, r), P(s0, z1, r), P(s0, z1, 0)], wall)
        self.quad([P(s1, z0, r), P(s1, z0, 0), P(s1, z1, 0), P(s1, z1, r)], wall)
        material, height = o.get("parapet") or ("render_white", 1.0)
        self.outside_box(name, s0, s1, -0.1, 0, z0, z0 + height, material)

    def light_loggia(self, name, o):
        """A recessed balcony that can't be taken for a dark window: white inside, a door and a window at the back,
        a panel in front of the wall and a round rail over it."""
        P = lambda s, z, d: self.at(name, s, z, -d)
        s0, s1, z0, z1, r, wall = o["s0"], o["s1"], o["z0"], o["z1"], LOGGIA_D, self.facade(name)
        inside = "render_white"
        self.quad([P(s0, z0, r), P(s1, z0, r), P(s1, z1, r), P(s0, z1, r)], inside)
        self.quad([P(s0, z0, 0), P(s1, z0, 0), P(s1, z0, r), P(s0, z0, r)], "plinth_concrete")
        self.quad([P(s0, z1, r), P(s1, z1, r), P(s1, z1, 0), P(s0, z1, 0)], "trim_white")
        self.quad([P(s0, z0, 0), P(s0, z0, r), P(s0, z1, r), P(s0, z1, 0)], inside)
        self.quad([P(s1, z0, r), P(s1, z0, 0), P(s1, z1, 0), P(s1, z1, r)], inside)
        m, d = (s0 + s1) / 2, r - 0.03
        for tex, a, b, lo, hi in (("door_glass_white", m - 1.1, m - 0.2, 0.05, 2.1), ("window_single_white", m, m + 1.2, 0.85, 2.1)):
            self.quad([P(a, z0 + lo, d), P(b, z0 + lo, d), P(b, z0 + hi, d), P(a, z0 + hi, d)], tex, [(0, 0), (1, 0), (1, 1), (0, 1)])
        light = any(k in wall for k in ("white", "beige", "light"))
        self.outside_box(name, s0 + 0.02, s1 - 0.02, 0.03, 0.08, z0 + 0.06, z0 + 0.9, "panel_grey" if light else "render_white")
        ring = [(0.05 + 0.025 * math.cos(k * math.pi / 3), z0 + 1.05 + 0.025 * math.sin(k * math.pi / 3)) for k in range(7)]
        for (d0, h0), (d1, h1) in zip(ring, ring[1:]):
            self.quad([P(s0, h0, -d0), P(s0, h1, -d1), P(s1, h1, -d1), P(s1, h0, -d0)], "railing_light")

    def outside_box(self, name, s0, s1, d0, d1, z0, z1, mat, top=None):
        """A box against a wall: s along it, d outwards from it (negative is inside)."""
        c = [self.at(name, s, 0, d)[:2] for s, d in ((s0, d1), (s1, d1), (s1, d0), (s0, d0))]
        for p, q in zip(c, c[1:] + c[:1]):
            self.quad([(*p, z0), (*q, z0), (*q, z1), (*p, z1)], mat)
        self.quad([(*p, z1) for p in c], top or mat)
        self.quad([(*p, z0) for p in c[::-1]], mat)

    # -- roof -------------------------------------------------------------
    def roof(self):
        r, A, B, o = self.r, self.A, self.B, self.r["overhang"]
        t = r["thickness"]
        if self.flat:
            z, e = self.H, 0.3
            self.mesh.face([self.world(*p) for p in ((0, 0, z), (A, 0, z), (A, B, z), (0, B, z))],
                           [(0, 0), (A, 0), (A, B), (0, B)], r["material"])
            for a0, a1, b0, b1 in ((-.04, A + .04, -.04, e), (-.04, A + .04, B - e, B + .04),
                                   (-.04, e, e, B - e), (A - e, A + .04, e, B - e)):
                self.box(a0, a1, b0, b1, self.top - 0.36, self.top + 0.05, r["trim"])
            return
        h = lambda a, b: self.H + t + self.tan * {
            "gable": min(b, B - b), "shed": self.run(b), "hip": min(b, B - b, a, A - a)}[r["type"]]
        a0, a1, b0, b1, m = -o, A + r.get("extend_end", o), -o, B + o, B / 2
        if r["type"] == "gable":
            polys = [[(a0, b0), (a1, b0), (a1, m), (a0, m)], [(a1, b1), (a0, b1), (a0, m), (a1, m)]]
        elif r["type"] == "shed":
            polys = [[(a0, b0), (a1, b0), (a1, b1), (a0, b1)]]
            if r.get("high_side") == "front":               # start from the low eave
                polys = [[(a1, b1), (a0, b1), (a0, b0), (a1, b0)]]
        else:
            polys = [[(a0, b0), (a1, b0), (A - m, m), (m, m)], [(a1, b1), (a0, b1), (m, m), (A - m, m)],
                     [(a1, b0), (a1, b1), (A - m, m)], [(a0, b1), (a0, b0), (m, m)]]
        edges = defaultdict(list)
        for poly in polys:
            p = [np.array((a, b, h(a, b))) for a, b in poly]
            u = unit(p[1] - p[0])                               # along the eaves
            v = np.cross(unit(np.cross(u, p[2] - p[1])), u)     # up the slope
            uv = [((q - p[0]) @ u, (q - p[0]) @ v) for q in p]
            self.mesh.face([self.world(*q) for q in p], uv, r["material"])
            low = [q - np.array((0, 0, t)) for q in p]
            self.mesh.face([self.world(*q) for q in low[::-1]], uv[::-1], r["trim"])
            for q, w in zip(poly, poly[1:] + poly[:1]):
                edges[frozenset((q, w))].append((q, w))
        for (e, *more) in edges.values():
            if not more:
                (q, w) = e
                self.quad([(*q, h(*q) - t), (*w, h(*w) - t), (*w, h(*w)), (*q, h(*q))], r["trim"])

    def pipes(self):
        """A pipe at each end of the walls that carry the eaves; flat roofs drain inside."""
        if self.flat or not self.s.get("pipes", True):
            return
        low = ["back"] if self.r.get("high_side") == "front" else ["front"]
        for name in low if self.r["type"] == "shed" else ["front", "back"]:
            L = self.side(name)[2]
            for s in (0.25, L - 0.25):
                a, b, _ = self.at(name, s, 0, PIPE_R + 0.03)
                ring = [(a + PIPE_R * math.cos(k * math.pi / 4), b + PIPE_R * math.sin(k * math.pi / 4)) for k in range(9)]
                top = self.H - self.tan * (PIPE_R + 0.03)
                for p, q in zip(ring, ring[1:]):
                    self.quad([(*p, PIPE_END), (*q, PIPE_END), (*q, top), (*p, top)], "drainpipe_metal")
                self.log.append(dict(kind="drainpipe", side=name, s0=s, source="rule", confidence=0.5))

    def balconies(self):
        s = self.s
        for o in [x for x in self.log if x.get("kind") == "balcony_door"]:
            c, z = (o["s0"] + o["s1"]) / 2, o["z0"] - 0.02
            a, b, d = c - 1.45, c + 1.45, 1.5
            wall = "panel_white" if "panel" in s["wall"] else "render_white"
            self.outside_box(o["side"], a, b, 0, d, z - 0.18, z, "plinth_concrete")
            self.outside_box(o["side"], a, b, d - 0.08, d, z, z + 1.0, wall)
            for e in (a, b - 0.08):
                self.outside_box(o["side"], e, e + 0.08, 0, d - 0.08, z, z + 1.0, wall)

    def door_roof(self, door):
        """A canopy on posts (wide) or a small porch roof above a door."""
        s, side = self.s, door["side"]
        w, d = door.get("canopy") or ((s["canopy"], 2.0) if s.get("canopy") else (2.0, 1.3))
        c, z = (door["s0"] + door["s1"]) / 2, door["z1"] + 0.15
        self.outside_box(side, c - w / 2, c + w / 2, 0, d, z, z + 0.18, s["roof"]["trim"], "felt_black")
        for e in (c - w / 2 + 0.1, c + w / 2 - 0.2) if d > NO_POSTS or not door.get("canopy") else ():
            self.outside_box(side, e, e + 0.1, d - 0.15, d - 0.05, -s.get("below", 0), z, s["roof"]["trim"])

    def shop_front(self, side):
        s, L = self.s, self.side(side)[2]
        if s.get("fascia"):
            mat, h = s["fascia"]
            self.outside_box(side, -0.06, L + 0.06, 0, 0.12, self.top - h, self.top + 0.06, mat)
        if s.get("awning") and self.H > 3.3:
            self.outside_box(side, 0.5, L - 0.5, 0, s["awning"], 3.0, 3.2, "trim_white", "felt_black")

    def lift_rooms(self):
        """A lift machinery room above every staircase door."""
        q = self.s["lift_rooms"]
        for o in [x for x in self.log if x.get("kind") == "door" and x["side"] == q["side"]]:
            c = (o["s0"] + o["s1"]) / 2
            self.outside_box(q["side"], c - q["w"] / 2, c + q["w"] / 2, -q["setback"] - q["d"], -q["setback"],
                             self.H, self.H + q["h"], self.s["wall"], self.s["roof"]["material"])

    def extras(self):
        s = self.s
        self.balconies()
        doors = [o for o in self.log if o.get("kind") == "door" and o["side"] == "front"]
        if s.get("canopy") or s.get("porch"):
            self.door_roof(doors[0])
        self.shop_front("front")
        if s.get("chimney"):
            (fa, fb), mat = s["chimney"]["at"], s["chimney"]["material"]
            a, b = fa * self.A, fb * self.B
            top = self.under(self.A / 2, self.B / 2) + 1.0
            self.box(a - .45, a + .45, b - .3, b + .3, self.under(a, b) - 0.3, top, mat)
            self.box(a - .52, a + .52, b - .37, b + .37, top, top + 0.08, "trim_dark")
        if s.get("lift_rooms"):
            self.lift_rooms()
        if s.get("penthouse"):
            a, b, w, d, h = s["penthouse"]
            self.box(a, a + w, b, b + d, self.H, self.H + h, "metal_sheet_grey", s["roof"]["material"])

    def build(self):
        for name in ("front", "right", "back", "left"):
            self.wall(name)
        self.roof()
        self.pipes()
        self.extras()


def tidy_log(log):
    """Generated features with rounded sizes, ready for a report."""
    return [{k: round(float(v), 2) if isinstance(v, (float, np.floating)) else v for k, v in o.items()} for o in log]
