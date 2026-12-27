"""Outdoor stairs from a shared list: steps, landings, retaining walls and handrails.

roader and wallroofer have the same copy of this file and read the same list. roader draws the stairs with builder "path"
and shapes the ground under all of them; wallroofer draws those with builder "building".
"""
import json
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely

log = logging.getLogger(__name__)
STEP = 0.16             # metres; usual height of one step
RAIL = "railing_light"
RADIUS, POST = 0.021, 0.019         # metres; round tubes of the handrail and of its posts
HAND, SAFE = 0.9, 1.05              # metres; height of a handrail and of a railing at an open drop
INSET = 0.08            # metres from the edge of the stairs to a rail
FEW = 4                 # so many steps need no handrail
WIDE, VERY_WIDE = 3.0, 8.0          # metres; handrails on both sides, one in the middle
DROP = 0.7              # metres; from this drop beside the stairs a full railing is needed
OPEN = 2.5              # metres above the ground: from here the stairs stand free and have an underside
SINK = 0.05             # metres that the ground stays below the steps
LIP = 0.3               # metres; depth of the top step
WALL = 0.25             # metres; thickness of a retaining wall
NEAR = 5.0              # metres to the nearest ground point: farther away the height of the ground is not known
GROUND = ("auto", "shape", "leave")
RAILS = ("auto", "none", "left", "right", "both", "middle")
KINDS = ("stairs", "wall")


class Stairs:
    """One staircase. flights: arrays (lines, 2, 3) of cross lines from the bottom to the top, the left end first, looking up."""

    def __init__(self, id, flights, builder="path", handrail="auto", material="concrete", step=STEP, ground="auto"):
        self.id, self.builder, self.handrail, self.material, self.step = id, builder, handrail, material, step
        self.free = None if ground == "auto" else ground == "leave"          # see `settle`
        self.flights = [upward(np.asarray(f, float)) for f in flights]
        self.landings = self.between()
        flats = [p + (0, 0, -SINK) for p in self.landings]
        self.ramps = surfaces([np.vstack(q) for f in self.flights for q in zip(f[:-1], f[1:])] + self.landings)
        self.bed = surfaces([p for f in self.flights for p in self.under(f)] + flats)
        self.area = shapely.union_all([g for g, _ in self.bed])

    def under(self, f):
        """Corners of the ground under a flight: it touches no step from below, and comes up again behind the top one."""
        f = f.copy()
        z, rise = f[0, :, 2].mean(), f[-1, :, 2].mean() - f[0, :, 2].mean()
        n = count(rise, self.step)
        top = f[-1].copy()
        f[..., 2] = z + (f[..., 2] - z) * max((n - 1) / n - SINK / max(rise, 0.1), 0)
        slopes = [np.vstack(q) for q in zip(f[:-1], f[1:])] if n > 1 else []       # a single step has only its riser and its top
        return slopes + [np.vstack((f[-1], top + ahead(f) * LIP - (0, 0, 0.02)))]

    def between(self):
        """Corners of the flat pieces that join the top of one flight to the bottom of another."""
        out = []
        for n, a in enumerate(self.flights):
            for m, b in enumerate(self.flights):
                top, foot = a[-1], b[0]
                if n == m or abs(top[:, 2].mean() - foot[:, 2].mean()) > 0.3:
                    continue
                gap = shapely.LineString(top[:, :2]).distance(shapely.LineString(foot[:, :2]))
                if 0.05 < gap < 8 and ahead(a) @ (foot.mean(0) - top.mean(0)) > 0:
                    out.append(np.vstack((top, foot)))
        return out

    def height(self, at):
        """Height of the slope through the front edges of the steps; NaN beside the stairs."""
        return lowest(self.ramps, at)


class Wall:
    """A retaining wall. line: its top edge (n, 3)."""

    def __init__(self, id, line, builder="path", material="concrete"):
        self.id, self.line, self.builder, self.material = id, np.asarray(line, float), builder, material
        self.course = shapely.LineString(self.line[:, :2])
        self.area = self.course.buffer(WALL / 2, cap_style="flat", join_style="mitre")

    def beside(self, at, away):
        """Positions `away` metres from the middle of the wall, on the side of each point, and the top of the wall there."""
        s = shapely.line_locate_point(self.course, shapely.points(at))
        length = np.r_[0, np.cumsum(np.hypot(*np.diff(self.line[:, :2], axis=0).T))]
        return np.asarray(at) + self.across(at) * away, np.interp(s, length, self.line[:, 2])

    def across(self, at):
        """Directions away from the wall at points beside it."""
        s = shapely.line_locate_point(self.course, shapely.points(at))
        near = shapely.get_coordinates(shapely.line_interpolate_point(self.course, s))
        d = np.asarray(at) - near
        return d / np.maximum(np.hypot(*d.T), 1e-6)[:, None]


def surfaces(pieces):
    """(area, height as a function of the position) of four-cornered pieces."""
    out = [(shapely.convex_hull(shapely.multipoints(p[:, :2])), plane(p)) for p in pieces]
    return [(g, h) for g, h in out if g.geom_type == "Polygon" and g.area > 0.01]


def lowest(pieces, at):
    """The lowest height of the pieces at each point; NaN beside them."""
    out, p = np.full(len(at), np.nan), shapely.points(at)
    for g, h in pieces:
        on = shapely.dwithin(g, p, 0.02)
        out[on] = np.fmin(out[on], h(np.asarray(at)[on]))
    return out


def count(rise, step):
    return max(1, int(round(rise / step)))


def ahead(f):
    """Direction up a flight, one metre long, level."""
    go = np.append(np.subtract(*direction(f)), 0)
    return go / max(np.linalg.norm(go), 1e-9)


def plane(p):
    """A flat surface through the corners of a piece, as a function of the position."""
    middle = p.mean(0)
    fit = np.linalg.lstsq(np.column_stack((p[:, :2] - middle[:2], np.ones(len(p)))), p[:, 2] - middle[2], rcond=None)[0]
    low, high = p[:, 2].min(), p[:, 2].max()
    return lambda at: np.clip((at - middle[:2]) @ fit[:2] + fit[2] + middle[2], low, high)


def direction(f):
    """The middle of the top and of the bottom of a flight."""
    return f[-1].mean(0)[:2], f[0].mean(0)[:2]


def upward(f):
    """The lines from the bottom to the top, each from left to right looking up."""
    if f[-1, :, 2].mean() < f[0, :, 2].mean():
        f = f[::-1]
    go = np.subtract(*direction(f))
    out = f.copy()
    for k, line in enumerate(f):
        across = line[1, :2] - line[0, :2]
        if go[0] * across[1] - go[1] * across[0] > 0:            # the second end lies on the left
            out[k] = line[::-1]
    return out


def read(path, crs=None):
    """The staircases and walls of a list that are marked with keep = yes."""
    g = gpd.read_file(path)
    if crs is not None and g.crs is not None and g.crs != crs:
        g = g.to_crs(crs)
    stairs, walls = [], []
    for n, row in enumerate(g.itertuples(index=False)):
        value = lambda key, usual: usual if (v := getattr(row, key, None)) is None or v != v or v == "" else v
        name = str(value("id", f"row {n + 1}"))
        if row.geometry is None or str(value("keep", "yes")).lower() != "yes":
            continue
        try:
            builder, kind, rail = value("builder", "path"), value("kind", "stairs"), value("handrail", "auto")
            land = value("ground", "auto")
            if builder not in ("path", "building") or kind not in KINDS or rail not in RAILS or land not in GROUND:
                raise ValueError(f"builder is path or building, kind is {' or '.join(KINDS)}, handrail is one of {', '.join(RAILS)}, "
                                 f"ground is one of {', '.join(GROUND)}")
            lines = [shapely.get_coordinates(p, include_z=True) for p in shapely.get_parts(row.geometry)]
            low, high = value("bottom", None), value("top", None)
            if low is not None and high is not None and kind == "stairs":           # drawn by hand, without heights of its own
                for line, z in zip(lines, np.linspace(float(low), float(high), len(lines))):
                    line[:, 2] = z
            if any(np.isnan(p).any() for p in lines) or not lines:
                raise ValueError("a line has no height; give bottom and top")
            if kind == "wall":
                walls += [Wall(name, p, builder, value("material", "concrete")) for p in lines if len(p) > 1]
                continue
            lines = np.array([p[[0, -1]] for p in lines])
            counts = [int(v) for v in str(value("flights", len(lines))).split(",")]
            if sum(counts) != len(lines) or min(counts) < 2:
                raise ValueError(f"flights says {value('flights', '')} but there are {len(lines)} lines; each flight has 2 or more")
            step = float(value("step", STEP))
            if not 0.05 <= step <= 1:
                raise ValueError("step is the height of one step in metres, 0.05 to 1")
            stairs.append(Stairs(name, np.split(lines, np.cumsum(counts)[:-1]), builder, rail, value("material", "concrete"), step, land))
        except (ValueError, TypeError) as e:
            log.warning("stairs %s are left out: %s", name, e)
    return stairs, walls


def steps(f, step=STEP):
    """Front edges of the steps of a flight, (n, 2, 3), at the foot of each riser, and the height of one riser."""
    z = f[..., 2].mean(1)
    rise = z[-1] - z[0]
    n = count(rise, step)
    if n == 1:
        at = np.array([1.0 * (len(f) - 1)])
    else:                                                          # risers stand where the slope reaches their height
        even = np.maximum.accumulate(z + np.arange(len(z)) * 1e-6)
        at = np.interp(z[0] + rise * np.arange(n) / (n - 1), even, np.arange(len(z)))
        at[-1] = len(f) - 1
    k = np.minimum(at.astype(int), len(f) - 2)
    t = (at - k)[:, None, None]
    edge = f[k] * (1 - t) + f[k + 1] * t
    edge[..., 2] = (z[0] + rise * np.arange(n) / n)[:, None]
    return edge, rise / n


class Builder:
    """Collects triangles: add(material, corners (n, 3, 3), normals (n, 3, 3), texture positions (n, 3, 2) in metres)."""

    def __init__(self, add, ground, walls=()):
        self.add, self.ground, self.walls = add, ground, list(walls)

    def face(self, material, *corners):
        """A flat polygon, counterclockwise from outside."""
        p = np.array(corners, float)
        n = sum(np.cross(p[k] - p[0], p[k + 1] - p[0]) for k in range(1, len(p) - 1))
        size = np.linalg.norm(n)
        if size < 1e-6:
            return
        n = n / size
        if abs(n[2]) > 0.7:
            uv = p[:, :2]
        else:
            run = np.array((-n[1], n[0])) / np.hypot(*n[:2])
            uv = np.column_stack((p[:, :2] @ run, p[:, 2]))
        i = np.array([(0, k, k + 1) for k in range(1, len(p) - 1)])
        self.add(material, p[i], np.broadcast_to(n, (len(i), 3, 3)), uv[i])

    def tube(self, line, radius=RADIUS, sides=8):
        """A round tube along a line, with mitred corners and closed ends."""
        p = np.asarray(line, float)
        p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-4]]
        if len(p) < 2:
            return
        d = np.diff(p, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        up = np.array((0, 0, 1.0)) if np.abs(d[:, 2]).max() < 0.99 else np.array((1.0, 0, 0))
        t = np.linspace(0, 2 * np.pi, sides + 1)
        rings, round_ = [], []
        for k in range(len(p)):
            a, b = d[max(k - 1, 0)], d[min(k, len(d) - 1)]
            along = (a + b) / max(np.linalg.norm(a + b), 1e-9)
            s = np.cross(along, up)
            s /= max(np.linalg.norm(s), 1e-9)
            w = np.cross(s, along)
            wide = 1 / max(abs(along @ b), 0.5)                    # keeps the tube round through a bend
            n = np.outer(np.cos(t), s) + np.outer(np.sin(t), w)
            rings.append(p[k] + radius * (np.outer(np.cos(t), s) + wide * np.outer(np.sin(t), w)))
            round_.append(n)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        i, j = np.arange(sides), np.arange(1, sides + 1)
        for k in range(len(d)):
            corner = [(k, i), (k, j), (k + 1, j), (k + 1, i)]
            order = [corner[q] for q in (0, 2, 1, 0, 3, 2)]
            xyz = np.stack([rings[a][b] for a, b in order], 1).reshape(-1, 3, 3)
            nor = np.stack([round_[a][b] for a, b in order], 1).reshape(-1, 3, 3)
            uv = np.stack([np.column_stack((t[b] * radius, np.full(sides, s[a]))) for a, b in order], 1).reshape(-1, 3, 2)
            if np.einsum("ij,ij->", np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), nor[:, 0]) < 0:
                xyz, nor, uv = xyz[:, ::-1], nor[:, ::-1], uv[:, ::-1]
            self.add(RAIL, xyz, nor, uv)
        for ring, middle, out in ((rings[0], p[0], -d[0]), (rings[-1], p[-1], d[-1])):
            xyz = np.stack([np.stack((middle, ring[a], ring[a + 1])) for a in range(sides)])
            if np.cross(xyz[0, 1] - xyz[0, 0], xyz[0, 2] - xyz[0, 0]) @ out < 0:
                xyz = xyz[:, ::-1]
            self.add(RAIL, xyz, np.broadcast_to(out, xyz.shape), np.zeros((sides, 3, 2)))

    def foot(self, corners, z):
        """Height down to which a side reaches: into the ground, or a slab where the stairs stand free."""
        ground = self.ground(np.asarray(corners, float)[:, :2])
        ground = np.where(np.isfinite(ground), ground, z - 0.5)
        return np.where(z - ground > OPEN, z - 0.35, np.minimum(ground, z - SINK) - 0.35)

    def solid(self, material, ring, sides):
        """A flat slab. ring: its corners from above, counterclockwise; sides: which edges get an upright face."""
        ring = np.asarray(ring, float)
        low = np.column_stack((ring[:, :2], self.foot(ring, ring[:, 2])))
        self.face(material, *ring)
        n = len(ring)
        for k in range(n):
            if sides[k]:
                m = (k + 1) % n
                self.face(material, low[k], low[m], ring[m], ring[k])
        if (ring[:, 2] - low[:, 2] < 0.36).all():
            self.face(material, *low[::-1])

    def staircase(self, s):
        for f in s.flights:
            self.flight(s, f)
        for p in s.landings:
            z = p[:2, 2].mean()
            hull = shapely.get_coordinates(shapely.orient_polygons(shapely.convex_hull(shapely.multipoints(p[:, :2]))))[:-1]
            if len(hull) > 2:
                self.solid(s.material, np.column_stack((hull, np.full(len(hull), z))), [True] * len(hull))
        self.rails(s)

    def flight(self, s, f):
        edge, h = steps(f, s.step)
        top = f[-1].copy()
        top[:, 2] = edge[-1, 0, 2] + h
        for k, (left, right) in enumerate(edge):
            up = np.array((0, 0, h))
            if k:
                self.face(s.material, left + up, left, right, right + up)
            if k + 1 < len(edge):
                a, b = edge[k + 1]
                self.solid(s.material, (left + up, right + up, b, a), (k == 0, True, False, True))
        if len(edge) > 1 and any(np.allclose(p[:2], f[-1]) for p in s.landings):
            return
        # the top step ends at the last line: a short lip, so that the ground behind it meets the steps
        lip = ahead(f) * LIP
        self.solid(s.material, (top[0], top[1], top[1] + lip, top[0] + lip), (len(edge) == 1, True, True, True))

    def rails(self, s):
        for f in s.flights:
            edge, h = steps(f, s.step)
            width = np.linalg.norm(f[0, 1, :2] - f[0, 0, :2])
            for side, kind in self.choose(s, f, len(edge), width).items():
                across = edge[:, 1] - edge[:, 0]
                size = np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-9)
                inset = np.minimum(INSET / size, 0.4)
                share = {"left": inset, "right": 1 - inset, "middle": 0.5}[side]
                line = edge[:, 0] + across * share + (0, 0, h)     # on the front edge of each step
                if len(line) == 1:
                    line = np.vstack((line, line + ahead(f) * 0.5))
                self.rail(line, kind)

    def choose(self, s, f, many, width):
        """Which sides get a rail: {side: "hand", "wall" or "safe"}."""
        out, beside, drop = {}, {}, {}
        for q, side in enumerate(("left", "right")):
            line = shapely.LineString(f[:, q, :2])
            across = f[:, q, :2] - f[:, 1 - q, :2]
            across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-9)
            ground = self.ground(f[:, q, :2] + across * 0.6)
            fall = f[:, q, 2] - ground
            drop[side] = float(np.nanmax(fall)) if np.isfinite(fall).any() else 0.0
            beside[side] = any(shapely.intersection(w.course, line.buffer(0.8)).length > 0.5 * line.length for w in self.walls)
        if s.handrail == "none":
            return out
        free = s.free                                              # elsewhere the ground is shaped to meet the stairs
        if s.handrail == "auto":
            if many > FEW:
                if width >= VERY_WIDE:
                    sides = ("middle",)
                elif width > WIDE:
                    sides = ("left", "right")
                elif beside["left"] != beside["right"]:
                    sides = ("left",) if beside["left"] else ("right",)
                else:
                    sides = ("left",) if drop["left"] > drop["right"] + 0.2 else ("right",)
                out = {side: "hand" for side in sides}
            out.update({side: "safe" for side in drop if free and drop[side] > DROP and not beside[side]})
        else:
            sides = ("left", "right") if s.handrail == "both" else (s.handrail,)
            out = {side: "safe" if free and drop.get(side, 0) > DROP else "hand" for side in sides}
        return {side: "wall" if kind == "hand" and beside.get(side) and self.tall(f, side) else kind for side, kind in out.items()}

    def tall(self, f, side):
        """Is the wall beside a flight high enough to carry a handrail?"""
        q = ("left", "right").index(side)
        for w in self.walls:
            d = np.hypot(*(w.line[None, :, :2] - f[:, None, q, :2]).transpose(2, 0, 1))
            if d.min() < 3 and (w.line[d.argmin(1), 2] - f[:, q, 2]).min() > HAND + 0.05:
                return True
        return False

    def rail(self, line, kind):
        """Round tubes along the front edges of the steps: the handrail, and posts or the brackets of a wall."""
        high = SAFE if kind == "safe" else HAND
        bend = [0] + [k for k in range(1, len(line) - 1) if off_line(line, k) > 0.06] + [len(line) - 1]
        bend = [k for n, k in enumerate(bend) if n in (0, len(bend) - 1) or k - bend[n - 1] > 1]
        base = line[bend]
        way = lambda a, b: np.append((b - a)[:2], 0) / max(np.linalg.norm((b - a)[:2]), 1e-9)
        out = np.vstack((base[0] - 0.3 * way(base[0], base[1]), base, base[-1] + 0.3 * way(base[-2], base[-1])))
        up = np.array((0, 0, 1.0))
        self.tube(out + up * high)
        if kind == "safe":
            for part in (0.36, 0.7):
                self.tube(base + up * high * part, POST)
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(base, axis=0), axis=1))]
        many = max(2, int(np.ceil(length[-1] / 1.5)) + 1)
        for s in np.linspace(0, length[-1], many):
            p = np.array([np.interp(s, length, base[:, k]) for k in range(3)])
            if kind == "wall":
                self.tube((p + up * (high - 0.07), p + up * high), 0.010, 6)
            else:
                self.tube((p - up * 0.12, p + up * high), POST)

    def wall(self, w):
        """An upright slab along the top edge, down into the ground on its lower side."""
        p = w.line[np.r_[True, np.hypot(*np.diff(w.line[:, :2], axis=0).T) > 0.02]]
        if len(p) < 2:
            return
        d = np.diff(p[:, :2], axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        a, b = np.vstack((d[:1], d)), np.vstack((d, d[-1:]))
        along = a + b
        along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-6)
        side = np.column_stack((-along[:, 1], along[:, 0])) * (WALL / 2 / np.maximum(np.einsum("ij,ij->i", along, b), 0.5))[:, None]
        left, right = p[:, :2] + side, p[:, :2] - side
        ground = np.fmin(self.ground(p[:, :2] + side * 5), self.ground(p[:, :2] - side * 5))
        low = np.where(np.isfinite(ground), np.minimum(ground, p[:, 2] - 0.1), p[:, 2] - 0.5) - 0.4
        put = lambda xy, z: np.column_stack((xy, z))
        l0, l1, r0, r1 = put(left, low), put(left, p[:, 2]), put(right, low), put(right, p[:, 2])
        for k in range(len(p) - 1):
            self.face(w.material, r0[k], r0[k + 1], r1[k + 1], r1[k])
            self.face(w.material, l0[k + 1], l0[k], l1[k], l1[k + 1])
            self.face(w.material, r1[k], r1[k + 1], l1[k + 1], l1[k])
        self.face(w.material, l0[0], r0[0], r1[0], l1[0])
        self.face(w.material, r0[-1], l0[-1], l1[-1], r1[-1])


def off_line(line, k):
    """How far a point is from the straight line between its neighbours."""
    a, b, p = line[k - 1], line[k + 1], line[k]
    t = np.clip((p - a) @ (b - a) / max((b - a) @ (b - a), 1e-9), 0, 1)
    return np.linalg.norm(p - a - t * (b - a))


def settle(stairs, points, tree):
    """Which staircases stand clear of the ground, such as one up to a balcony? Under the others the ground is shaped to fit.

    points: ground points (n, 3); tree: a search tree of their positions.
    """
    for s in stairs:
        if s.free is None:
            at = np.vstack([f.mean(1) for f in s.flights])
            at = np.vstack((at, (at[1:] + at[:-1]) / 2))
            d, i = tree.query(at[:, :2], k=min(4, len(points)))
            w = 1 / np.maximum(d.reshape(len(at), -1), 0.1) ** 2
            low = (w * points[i.reshape(w.shape), 2]).sum(1) / w.sum(1)
            s.free = bool(np.median(at[:, 2] - low) > 0.9 and d.reshape(len(at), -1)[0, 0] < NEAR)
    return stairs
