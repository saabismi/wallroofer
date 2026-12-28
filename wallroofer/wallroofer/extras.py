"""Things added by hand to one building: chimneys, pipes, blocks and panels from its file in `buildings`.

Plan coordinates in the file are map coordinates. Heights are metres above the building's ground
level, which is `ground` in report.json.
"""
import math

import numpy as np
import shapely
from scipy.interpolate import PchipInterpolator
from shapely.geometry import Point, Polygon

from . import facades, petrol
from .geometry import triangles

SIDES = 16
SECTOR = 7.5            # degrees in one straight piece of an auditorium
EDGE = 0.4              # thickness of its side walls
ROUND = 48              # sides of a drum
ON_ROOF = "drum", "canopy"      # these stand on a roof, which goes on under them


def add(mesh, items, middle, ground, library):
    """Draw the items into a mesh whose origin is the map point `middle` at height zero."""
    draw = dict(chimney=chimney, pipe=pipe, block=block, panel=panel, auditorium=auditorium, drum=drum, canopy=canopy, columns=columns,
                petrol_canopy=petrol_canopy, price_sign=price_sign, sign=sign, letters=letters, concrete_canopy=concrete_canopy)
    for i, item in enumerate(items):
        kind = item.get("kind")
        if kind not in draw:
            raise ValueError(f"extras: item {i + 1} has the kind {kind!r}; use {', '.join(draw)}")
        try:
            draw[kind](lambda pts, uv, mat, normals=None: mesh.face([(x, y, z + ground) for x, y, z in pts], uv, known(mat, library), normals),
                       item, lambda p: np.asarray(p, float) - middle, library)
        except KeyError as e:
            raise ValueError(f"extras: item {i + 1} ({kind}) needs {e}") from e


def instead_of(items):
    """The area in map coordinates where these things stand in the place of the building's own walls and roof, or None."""
    areas = []
    for item in items or []:
        if item.get("kind") == "auditorium":
            stops, _ = sectors(item)
            outer = [(reach(item, a, b), a, b) for a, b in zip(stops, stops[1:])]
            areas += [Polygon([item["at"]] + [np.array(item["at"]) + r * direction(d) for d in (a, b)]) for r, a, b in outer]
    return shapely.union_all(areas, grid_size=0.001) if areas else None


def on_roof(items):
    """The area in map coordinates of the things that stand on the roof, whose points are not points of the roof, or None."""
    areas = []
    for item in items or []:
        if item.get("kind") == "drum":
            areas.append(Point(item["at"]).buffer(item["radius"] + 0.5))
        elif item.get("kind") == "canopy":
            areas.append(Polygon([q for _, _, a, b in canopy_rows(item, np.array(item["at"], float)) for q in (a, b)]).convex_hull.buffer(0.5))
    return shapely.union_all(areas) if areas else None


def compass(degrees):
    return np.array((math.sin(math.radians(degrees)), math.cos(math.radians(degrees))))


def known(material, library):
    if material not in library.materials:
        raise ValueError(f"extras: there is no texture called {material}")
    return material


def chimney(face, item, local, _):
    """A round chimney. rings: [height, radius, material from there up], from the bottom to the top."""
    c, rings = local(item["at"]), item["rings"]
    around = [np.array((math.cos(a), math.sin(a))) for a in np.linspace(0, 2 * math.pi, SIDES + 1)]
    spot = lambda d, z, r: (*(c + d * r), z)
    for (z0, r0, mat), (z1, r1, *_) in zip(rings, rings[1:]):
        for k, (d, e) in enumerate(zip(around, around[1:])):
            w = 2 * math.pi * max(r0, r1) / SIDES
            face([spot(d, z0, r0), spot(e, z0, r0), spot(e, z1, r1), spot(d, z1, r1)],
                 [(k * w, z0), ((k + 1) * w, z0), ((k + 1) * w, z1), (k * w, z1)], mat)
    z, r = rings[-1][:2]
    for d, e in zip(around, around[1:]):                        # a dark mouth
        face([spot(d, z, r), spot(e, z, r), (*c, z)], [tuple(d), tuple(e), (0, 0)], "trim_dark")
    if "strakes" not in item:
        return
    s = item["strakes"]                                         # fins that wind around the top against wind
    for n in range(s.get("count", 3)):
        steps = np.arange(s["from"], z - 0.3, s["turn"] / SIDES)
        for lo, hi in zip(steps, steps[1:]):
            p = []
            for h in (lo, hi):
                a = 2 * math.pi * (h / s["turn"] + n / s.get("count", 3))
                d = np.array((math.cos(a), math.sin(a)))
                radius = np.interp(h, [q[0] for q in rings], [q[1] for q in rings])
                p.append((spot(d, h, radius * 0.97), spot(d, h, radius + s["depth"])))
            quad = [p[0][0], p[0][1], p[1][1], p[1][0]]
            uv = [(0, lo), (s["depth"], lo), (s["depth"], hi), (0, hi)]
            face(quad, uv, s["material"])
            face(quad[::-1], uv[::-1], s["material"])


def direction(degrees):
    return np.array((math.cos(math.radians(degrees)), math.sin(math.radians(degrees))))


def sectors(item):
    """Angles where the straight pieces of an auditorium meet, and its usual outer radius."""
    a, b = item["from"], item["to"]
    fixed = [a] + sorted(q[0] for q in item.get("shorter", []) if a < q[0] < b) + [b]
    stops = [a]
    for p, q in zip(fixed, fixed[1:]):
        stops += list(np.linspace(p, q, max(1, round((q - p) / SECTOR)) + 1)[1:])
    return stops, item["profile"][-1][0]


def reach(item, a, b):
    """Outer radius between two angles. shorter: [angle, radius] applies from `from` up to that angle."""
    return next((r for angle, r in sorted(item.get("shorter", [])) if b <= angle + 1e-6), item["profile"][-1][0])


def auditorium(face, item, local, library):
    """A fan-shaped hall whose roof rises from the middle outwards in curved rows.

    profile: [radius, height, material up to the next point], from the inner edge to the outer one.
    side_top: [radius, height] along the top of the two straight side walls.
    """
    c, stops, low = local(item["at"]), sectors(item)[0], item["bottom"]
    at = lambda d, r, z: (*(c + direction(d) * r), z)
    for a, b in zip(stops, stops[1:]):
        out, line = reach(item, a, b), [list(q) for q in item["profile"]]
        while line[-2][0] >= out:
            line.pop()
        if line[-1][0] > out:
            (r0, z0, *_), (r1, z1, *_) = line[-2:]
            line[-1] = [out, z0 + (z1 - z0) * (out - r0) / (r1 - r0)]
        run = 0.0                                               # along the profile, for the textures
        turn = math.radians(b - a)
        for (r0, z0, mat), (r1, z1, *_) in zip(line, line[1:]):
            step, w = math.hypot(r1 - r0, z1 - z0), turn * (r0 + r1) / 2
            whole = library.materials[known(mat, library)]["group"] == "opening"
            u = math.radians(a) * (r0 + r1) / 2
            uv = [(0, 0), (1, 0), (1, 1), (0, 1)] if whole else [(-u - w, run), (-u, run), (-u, run + step), (-u - w, run + step)]
            face([at(b, r0, z0), at(a, r0, z0), at(a, r1, z1), at(b, r1, z1)], uv, mat)
            run += step
        r, z = line[-1][:2]                                     # the curved outer wall, up to a low edge
        u, w, top = math.radians(a) * r, turn * r, z + 0.15
        face([at(a, r, low), at(b, r, low), at(b, r, top), at(a, r, top)], [(u, low), (u + w, low), (u + w, top), (u, top)], item["material"])
        face([at(b, r - 0.3, z - 0.3), at(a, r - 0.3, z - 0.3), at(a, r - 0.3, top), at(b, r - 0.3, top)],
             [(0, 0), (w, 0), (w, 0.4), (0, 0.4)], item["trim"])
        face([at(a, r - 0.3, top), at(a, r, top), at(b, r, top), at(b, r - 0.3, top)], [(0, 0), (0, 0.3), (w, 0.3), (w, 0)], item["trim"])
        after = [reach(item, *q) for q in zip(stops, stops[1:]) if q[0] == b]
        if after and abs(after[0] - out) > 0.01:                # the roof reaches further on one side: a wall between
            near, far = sorted((out, after[0]))
            z0, z1 = (float(np.interp(q, *zip(*[t[:2] for t in item["profile"][-2:]]))) for q in (near, far))
            pts = [at(b, near, low), at(b, far, low), at(b, far, z1 + 0.15), at(b, near, z0 + 0.15)]
            uv = [(near, low), (far, low), (far, z1), (near, z0)]
            face(pts if after[0] > out else pts[::-1], uv if after[0] > out else uv[::-1], item["material"])
        r, z = line[0][:2]
        if z > low + 0.01:
            w = turn * r
            face([at(b, r, low), at(a, r, low), at(a, r, z), at(b, r, z)], [(0, low), (w, low), (w, z), (0, z)], item["material"])
    tops = item["side_top"]
    for angle, into in ((stops[0], 1), (stops[-1], -1)):
        d, end = direction(angle), reach(item, angle, stops[1]) if into > 0 else item["profile"][-1][0]
        n = np.array((-d[1], d[0])) * into * EDGE               # towards the hall
        radii = [q[0] for q in tops if q[0] < end - 0.01] + [end]
        points = [(r, float(np.interp(r, *zip(*tops)))) for r in radii]
        spot = lambda r, z, k: (*(c + d * r + n * k), z)

        def flat(pts, uv, mat):                                 # the same drawing, mirrored for the other side
            face(pts[::-1] if into < 0 else pts, uv[::-1] if into < 0 else uv, mat)
        for (r0, z0), (r1, z1) in zip(points, points[1:]):
            flat([spot(r0, low, 0), spot(r1, low, 0), spot(r1, z1, 0), spot(r0, z0, 0)],
                 [(r0, low), (r1, low), (r1, z1), (r0, z0)], item["material"])
            flat([spot(r1, low, 1), spot(r0, low, 1), spot(r0, z0, 1), spot(r1, z1, 1)],
                 [(-r1, low), (-r0, low), (-r0, z0), (-r1, z1)], item["material"])
            L = math.hypot(r1 - r0, z1 - z0)
            flat([spot(r0, z0, 0), spot(r1, z1, 0), spot(r1, z1, 1), spot(r0, z0, 1)], [(0, 0), (L, 0), (L, EDGE), (0, EDGE)], item["trim"])
        rim = float(np.interp(end, *zip(*[q[:2] for q in item["profile"][-2:]]))) + 0.15       # the outer wall reaches up to here
        for (r, z), (p, q), foot in ((points[0], (1, 0), low), (points[-1], (0, 1), rim)):
            if z > foot:
                flat([spot(r, foot, p), spot(r, foot, q), spot(r, z, q), spot(r, z, p)],
                     [(0, foot), (EDGE, foot), (EDGE, z), (0, z)], item["material"])


def pipe(face, item, local, _):
    """A round pipe or duct between two points [x, y, height]."""
    ends = [np.array((*local(q[:2]), float(q[2]))) for q in (item["from"], item["to"])]
    along = ends[1] - ends[0]
    L, r = float(np.linalg.norm(along)), item["radius"]
    along = along / L
    side = np.cross(along, (0, 0, 1) if abs(along[2]) < 0.9 else (1, 0, 0))
    side = side / np.linalg.norm(side)
    up = np.cross(side, along)
    around = [side * math.cos(a) + up * math.sin(a) for a in np.linspace(0, 2 * math.pi, SIDES + 1)]
    w = 2 * math.pi * r / SIDES
    for k, (d, e) in enumerate(zip(around, around[1:])):
        face([tuple(ends[0] + e * r), tuple(ends[0] + d * r), tuple(ends[1] + d * r), tuple(ends[1] + e * r)],
             [((k + 1) * w, 0), (k * w, 0), (k * w, L), ((k + 1) * w, L)], item["material"])
        for end, (p, q) in ((ends[0], (d, e)), (ends[1], (e, d))):
            face([tuple(end + p * r), tuple(end + q * r), tuple(end)], [(0, 0), (w, 0), (0, r)], item["material"])


def heights(value, n):
    return [float(v) for v in value] if isinstance(value, list) else [float(value)] * n


def block(face, item, local, _):
    """A solid with vertical sides. top and bottom: one height, or one for each corner (4 corners or a flat slope)."""
    c = [local(p) for p in item["corners"]]
    low, high = heights(item["bottom"], len(c)), heights(item["top"], len(c))
    if len(low) != len(c) or len(high) != len(c):
        raise ValueError("extras: a block needs one height, or as many heights as corners")
    if not Polygon(c).exterior.is_ccw:
        c, low, high = c[::-1], low[::-1], high[::-1]
    n = len(c)
    for i in range(n):
        j, L = (i + 1) % n, float(np.hypot(*(c[(i + 1) % n] - c[i])))
        pts = [((*c[i], low[i]), (0, low[i])), ((*c[j], low[j]), (L, low[j])),
               ((*c[j], high[j]), (L, high[j])), ((*c[i], high[i]), (0, high[i]))]
        pts = [p for k, p in enumerate(pts) if p[0] != pts[k - 1][0]]
        if len(pts) > 2:
            face([p for p, _ in pts], [uv for _, uv in pts], item["material"])
    index = {tuple(np.round(p, 6)): i for i, p in enumerate(c)}
    for t in triangles(Polygon(c)):
        k = [index[tuple(np.round(p, 6))] for p in t]
        face([(*c[i], high[i]) for i in k], t, item.get("roof", item["material"]))
        face([(*c[i], low[i]) for i in k[::-1]], t[::-1], item["material"])


def panel(face, item, local, library):
    """A flat picture on a wall, such as glazing or a door. from is on the left, seen from outside."""
    p, q = local(item["from"]), local(item["to"])
    L = float(np.hypot(*(q - p)))
    u = (q - p) / L
    out = np.array((u[1], -u[0])) * item.get("out", 0.04)
    low, high = heights(item["bottom"], 2), heights(item["top"], 2)
    whole = library.materials[known(item["material"], library)]["group"] == "opening"
    n = max(1, round(L / item["each"])) if "each" in item else 1
    sx = sy = 1.0                                               # stretch a little, so that only whole panes show
    if "panes" in item:
        (w, h), tall = item["panes"], max(high) - min(low)
        sx, sy = max(1, round(L / w)) * w / L, max(1, round(tall / h)) * h / tall
    for i in range(n):
        a, b = i / n, (i + 1) / n
        at = lambda k, z: (*(p + u * L * k + out), z[0] + (z[1] - z[0]) * k)
        pts = [at(a, low), at(b, low), at(b, high), at(a, high)]
        uv = [(0, 0), (1, 0), (1, 1), (0, 1)] if whole else [
            (L * k * sx, (q[2] - min(low)) * sy) for k, q in zip((a, b, b, a), pts)]
        face(pts, uv, item["material"])


def drum(face, item, local, _):
    """A round hall: an upright wall with a flat, sloping, conical or domed roof.

    top: height of the wall in the middle of the roof plane. tilt: compass bearing where the roof rises, and its slope in degrees.
    rise: height of the cone or dome above that plane. slots: upright windows all the way round.
    """
    c, R, low = local(item["at"]), item["radius"], item["bottom"]
    bearing, slope = item.get("tilt", (0, 0))
    up = compass(bearing) * math.tan(math.radians(slope))
    plane = lambda p: item["top"] + float((p - c) @ up)
    angles, slots = {round(a, 6) for a in np.linspace(0, 2 * math.pi, ROUND + 1)}, item.get("slots")
    half = slots["width"] / 2 / R if slots else 0
    middles = [2 * math.pi * (k + 0.5) / slots["count"] for k in range(slots["count"])] if slots else []
    angles |= {round(m + d, 6) for m in middles for d in (-half, half)}
    angles = sorted(angles)
    spot = lambda a, r=R: c + r * np.array((math.cos(a), math.sin(a)))
    for a, b in zip(angles, angles[1:]):
        p, q, normals = spot(a), spot(b), [(*((spot(k) - c) / R), 0.0) for k in (a, b, b, a)]
        glass = any(abs((a + b) / 2 - m) < half for m in middles)
        tops = plane(p), plane(q)
        cut = [low, *([slots["low"], slots["high"]] if glass else []), None]
        for k, (z0, z1) in enumerate(zip(cut, cut[1:])):
            hi = [min(z1, t - 0.3) if z1 is not None else t for t in tops]
            lo = [min(z0, t - 0.3) for t in tops]
            if max(h - g for h, g in zip(hi, lo)) > 0.01:
                face([(*p, lo[0]), (*q, lo[1]), (*q, hi[1]), (*p, hi[0])], [(a * R, lo[0]), (b * R, lo[1]), (b * R, hi[1]), (a * R, hi[0])],
                     slots["material"] if glass and k == 1 else item["material"], normals)
        rim, r = item.get("rim", 0.3), R - 0.25                 # a low edge around the roof
        i, j = spot(a, r), spot(b, r)
        face([(*p, tops[0]), (*q, tops[1]), (*q, tops[1] + rim), (*p, tops[0] + rim)], [(a * R, 0), (b * R, 0), (b * R, rim), (a * R, rim)], item["trim"], normals)
        face([(*j, plane(j)), (*i, plane(i)), (*i, tops[0] + rim), (*j, tops[1] + rim)], [(0, 0), (1, 0), (1, rim), (0, rim)], item["trim"])
        face([(*p, tops[0] + rim), (*q, tops[1] + rim), (*j, tops[1] + rim), (*i, tops[0] + rim)], [(0, 0), (1, 0), (1, 0.25), (0, 0.25)], item["trim"])
    rise, r = item.get("rise", 0.0), R - 0.25
    dome = item.get("shape", "dome") == "dome"
    shares = (0.0, 0.25, 0.5, 0.75, 1.0) if dome and rise else (0.0, 1.0)
    lift = lambda k: rise * (1 - k ** 2 if dome else 1 - k)
    around = np.linspace(0, 2 * math.pi, ROUND + 1)

    def corner(a, k):
        q = spot(a, r * k)
        steep = rise / r * (2 * k if dome else 1)
        n = np.array((math.cos(a) * steep - up[0], math.sin(a) * steep - up[1], 1.0))
        return (*q, plane(q) + lift(k)), tuple(q - c), tuple(n / np.linalg.norm(n))
    for a, b in zip(around, around[1:]):
        for k, m in zip(shares, shares[1:]):
            corners = [corner(a, k), corner(a, m), corner(b, m)] + ([corner(b, k)] if k else [])
            for t in ([corners[:3], [corners[0], *corners[2:]]] if k else [corners]):
                pts, uv, normals = map(list, zip(*t))
                face(pts, uv, item["roof"], normals if rise else None)


def canopy_rows(item, c):
    """Lines across a canopy from one end of its span to the other: (distance along the span, height, left end, right end)."""
    v = compass(item["bearing"])
    u, half = np.array((v[1], -v[0])), item.get("span", 0) / 2
    length = item["length"] if isinstance(item["length"], list) else [item["length"]] * 2
    if "profile" in item:                                       # a smooth curve through the given points
        t, z = np.array(sorted(item["profile"]), float).T
        steps = np.linspace(t[0], t[-1], ROUND + 1)
        heights_ = PchipInterpolator(t, z)(steps)
    else:
        steps = np.linspace(-half, half, SIDES + 1)
        heights_ = item["height"] + item["rise"] * (1 - (steps / half) ** 2)
    far = np.abs(steps).max()
    wide = [np.interp(abs(t), (0, far), length) / 2 for t in steps]
    return [(float(t), float(z), c + v * t - u * w, c + v * t + u * w) for t, z, w in zip(steps, heights_, wide)]


def canopy(face, item, local, _):
    """A thin curved roof on top of a building.

    Its curve runs in the direction `bearing`: an arch from span, height (of its ends) and rise, or a profile of [distance from the
    middle, height]. length: its size across the curve, one number or that of the middle and of the ends.
    walls: upright walls under it that end at the curve: material, bottom, inset, and half, how far from the middle they reach.
    """
    c, thick = local(item["at"]), item.get("thickness", 0.2)
    rows = canopy_rows(item, c)
    v = compass(item["bearing"])
    slopes = np.gradient([q[1] for q in rows], [q[0] for q in rows])
    normals = [np.array((*(-k * v), 1.0)) / math.hypot(1, k) for k in slopes]
    run = np.concatenate([[0], np.cumsum([math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(rows, rows[1:])])])
    side = lambda k, end, drop=0.0: (*rows[k][end], rows[k][1] - drop)
    across = lambda k: float(np.hypot(*(rows[k][3] - rows[k][2])))
    under = item.get("under", item["material"])
    for k in range(len(rows) - 1):
        m = k + 1
        uv = [(-across(k) / 2, run[k]), (across(k) / 2, run[k]), (across(m) / 2, run[m]), (-across(m) / 2, run[m])]
        n = [tuple(normals[i]) for i in (k, k, m, m)]
        top = [side(k, 2), side(k, 3), side(m, 3), side(m, 2)]
        for t in ((0, 1, 2), (0, 2, 3)):
            face([top[i] for i in t], [uv[i] for i in t], item["material"], [n[i] for i in t])
            low = [(*top[i][:2], top[i][2] - thick) for i in t[::-1]]
            face(low, [uv[i] for i in t[::-1]], under, [tuple(-q for q in n[i]) for i in t[::-1]])
        for a, b, end in ((k, m, 3), (m, k, 2)):
            face([side(a, end, thick), side(b, end, thick), side(b, end), side(a, end)], [(run[a], 0), (run[b], 0), (run[b], thick), (run[a], thick)], item["trim"])
    for k, (p, q) in ((0, (2, 3)), (len(rows) - 1, (3, 2))):
        w = across(k)
        face([side(k, p, thick), side(k, q, thick), side(k, q), side(k, p)], [(0, 0), (w, 0), (w, thick), (0, thick)], item["trim"])
    if "walls" not in item:
        return
    w = item["walls"]
    keep = [k for k, q in enumerate(rows) if abs(q[0]) <= w["half"] + 1e-6]
    u = np.array((v[1], -v[0])) * w["inset"]
    at = lambda k, end: rows[k][end] + (u if end == 2 else -u)
    foot, top = w["bottom"], lambda k: rows[k][1] - thick / 2
    for k, m in zip(keep, keep[1:]):
        for a, b, end in ((k, m, 3), (m, k, 2)):
            face([(*at(a, end), foot), (*at(b, end), foot), (*at(b, end), top(b)), (*at(a, end), top(a))],
                 [(rows[a][0], foot), (rows[b][0], foot), (rows[b][0], top(b)), (rows[a][0], top(a))], w["material"])
    for k, p, q in ((keep[0], 2, 3), (keep[-1], 3, 2)):
        L = float(np.hypot(*(at(k, q) - at(k, p))))
        face([(*at(k, p), foot), (*at(k, q), foot), (*at(k, q), top(k)), (*at(k, p), top(k))], [(0, foot), (L, foot), (L, top(k)), (0, top(k))], w["material"])


def columns(face, item, local, library):
    """Columns at given places: at (one place or a list), bottom, top, material, and radius or size (see facades.py)."""
    known(item.get("material", "concrete_smooth"), library)
    a = math.radians(item.get("bearing", 0))
    for q in item["at"] if isinstance(item["at"][0], (list, tuple)) else [item["at"]]:
        facades.column(face, local(q), item["bottom"], item["top"], item, (math.cos(a), -math.sin(a)))


def petrol_canopy(face, item, local, library):
    """The canopy, pumps and columns of a petrol station whose canopy is not in the footprints."""
    petrol.extra(face, item, local, library, library.styles["23_huoltoasema_katos"]["parts"][0]["petrol"])


def price_sign(face, item, local, library):
    """The sign of a petrol station: at, bearing (the way one of its faces looks), and height and colour if not the usual ones."""
    sizes = library.styles["23_huoltoasema_katos"]["parts"][0]["petrol"]
    a = math.radians(item["bearing"])
    petrol.sign(face, local(item["at"]), (math.cos(a), -math.sin(a)), item.get("bottom", 0.0),
                dict(sizes, sign=item.get("height", sizes["sign"]), colour=item.get("colour", sizes["colour"])))


def sign(face, item, local, library):
    """A sign with a picture on both sides, such as a price pylon (see petrol.board)."""
    pictures = {k: known(item[k], library) for k in ("material", "back", "round_top") if k in item}
    petrol.board(face, dict(item, **pictures), local, library)


def letters(face, item, local, _):
    """Upright letters, such as a name on a roof (see petrol.letters)."""
    petrol.letters(face, item, local)


def concrete_canopy(face, item, local, library):
    """A canopy cast in concrete with a stepped underside (see petrol.concrete_canopy)."""
    petrol.concrete_canopy(face, dict(item, sizes=library.styles["23_huoltoasema_katos"]["parts"][0]["petrol"]), local)
