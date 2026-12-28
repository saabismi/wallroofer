"""Things beside roads that are the same everywhere: noise barriers, path barriers, power poles and pylons.

Shapes and sizes follow photos of real ones, but nothing is copied from a photo. A thing is drawn once in a Kit, with x along it,
y to its left and z up, and then placed on the map.
"""
import functools

import numpy as np
import shapely

# noise barrier: a post, a panel with its boards behind the rails, a panel with them in front, and the next post
BAY, POST, OVER = 4.8, 0.16, 0.12
WIDE, GAP, THICK = 0.14, 0.085, 0.028                # a wide board, the gap between two wide ones, thickness
RAILS = (0.10, 0.27, 0.62, 0.95)                     # shares of the height
FOOT = 0.6                                           # metres that it goes into the ground, for slopes


class Kit:
    """Collects flat and round pieces by material."""

    def __init__(self, seed=7):
        self.rows, self.rng = {}, np.random.default_rng(seed)

    def quad(self, material, p, uv):
        self.rows.setdefault(material, []).append((np.array(p, float), np.array(uv, float)))

    def plank(self, material, lo, hi, grain="z", skip=()):
        """A piece of wood between two corners. Each takes its own place in the texture, so that no two boards look the same."""
        (x0, y0, z0), (x1, y1, z1) = lo, hi
        g, off = "xyz".index(grain), self.rng.uniform(0, 2, 2)
        faces = {"-x": [(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)], "+x": [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
                 "-y": [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], "+y": [(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)],
                 "-z": [(x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)], "+z": [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]}
        for name, p in faces.items():
            if name in skip:
                continue
            p = np.array(p)
            flat = [a for a in range(3) if a != "xyz".index(name[1])]
            along = g if g in flat else flat[1]
            across = flat[0] if flat[1] == along else flat[1]
            self.quad(material, p, np.column_stack((p[:, across] + off[0], p[:, along] + off[1])))

    def tube(self, material, path, r, sides=8, caps=True):
        """A round tube along a path; with 4 sides a simple steel beam."""
        path = np.array(path, float)
        t = np.gradient(path, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        side = np.cross(t, (0, 1, 0))
        side[np.linalg.norm(side, axis=1) < 1e-6] = (1, 0, 0)
        side /= np.linalg.norm(side, axis=1)[:, None]
        up = np.cross(side, t)
        a = np.linspace(0, 2 * np.pi, sides + 1)
        rings = path[:, None] + r * (np.cos(a)[None, :, None] * side[:, None] + np.sin(a)[None, :, None] * up[:, None])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        for i in range(len(path) - 1):
            for j in range(sides):
                u = np.array((j, j + 1)) / sides * 2 * np.pi * r
                self.quad(material, [rings[i, j + 1], rings[i, j], rings[i + 1, j], rings[i + 1, j + 1]], [(u[1], s[i]), (u[0], s[i]), (u[0], s[i + 1]), (u[1], s[i + 1])])
        for ring, c, turn in ((rings[0], path[0], 1), (rings[-1], path[-1], -1)) if caps else ():
            for j in range(0, sides, 2):
                self.quad(material, [c, ring[j], ring[j + 1], ring[(j + 2) % sides]][::turn], [(0, 0)] * 4)

    def done(self):
        """{material: corners (n, 4, 3), normals (n, 3), texture positions (n, 4, 2)}"""
        out = {}
        for material, quads in self.rows.items():
            p, uv = (np.stack([q[k] for q in quads]) for k in (0, 1))
            n = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
            size = np.linalg.norm(n, axis=1)
            keep = size > 1e-9
            out[material] = p[keep], n[keep] / size[keep, None], uv[keep]
        return out


def put(mesh, kit, at, way, height, stretch=1.0):
    """Places a finished kit: `at` is where its x = 0 goes, `way` the direction of x."""
    x = np.asarray(way, float) / np.linalg.norm(way)
    turn = np.array(((x[0], x[1], 0), (-x[1], x[0], 0), (0, 0, 1)))
    for material, (p, n, uv) in kit.items():
        k = np.arange(len(p))[:, None] * 4
        mesh.add(material, (p * (stretch, 1, 1) @ turn + (*at, height)).reshape(-1, 3), np.repeat(n @ turn, 4, 0), uv.reshape(-1, 2), (k + (0, 1, 2, 0, 2, 3)).ravel())


# ---- noise barrier
def boards(m, x0, x1, face, z0, z1):
    """Upright boards, every other one on top of its neighbours. `face` is the side (-1 or 1) they are nailed to."""
    n = max(1, round((x1 - x0) / (WIDE + GAP - 0.03)))
    step = (x1 - x0) / n
    y = face * 0.035
    lower, upper = sorted((y, y + face * THICK)), sorted((y + face * THICK, y + face * THICK * 2))
    for i in range(n + 1):
        c, w = x0 + i * step, GAP + 0.01
        m.plank("wood_weathered", (max(x0, c - w / 2), lower[0], z0), (min(x1, c + w / 2), lower[1], z1 - 0.015), skip=("-z", "+z"))
    for i in range(n):                                # the upper boards cover the gaps between them
        c, w = x0 + (i + 0.5) * step, step - GAP + 0.02
        m.plank("wood_weathered", (c - w / 2, upper[0], z0), (c + w / 2, upper[1], z1 - m.rng.uniform(0, 0.018)), skip=("-z",))


@functools.lru_cache
def bay(height, seed):
    """Two panels between two posts. The posts are not part of it, because they reach up to the higher neighbour."""
    m = Kit(seed)
    a, b, c = POST / 2, BAY / 2, BAY - POST / 2
    for r in RAILS:
        z = r * height
        m.plank("wood_weathered", (a, -0.035, z - 0.06), (c, 0.035, z + 0.06), "x", skip=("-x", "+x"))
    boards(m, a, b, 1, -FOOT, height)
    boards(m, b, c, -1, -FOOT, height)
    m.plank("wood_shaded", (b - 0.05, -0.045, -FOOT), (b + 0.05, 0.045, height - 0.01), skip=("-z",))
    m.plank("wood_weathered", (a, -0.035, height), (b, 0.055 + 2 * THICK, height + 0.03), "x")
    m.plank("wood_weathered", (b, -0.055 - 2 * THICK, height), (c, 0.035, height + 0.03), "x")
    return m.done()


def posts(line):
    """Where the posts of a noise barrier stand: at its sharp corners, and evenly between them."""
    c = shapely.get_coordinates(line)
    d = np.diff(c, axis=0)
    turn = np.abs(np.angle(np.exp(1j * np.diff(np.arctan2(d[:, 1], d[:, 0])))))
    cuts = [0, *(np.flatnonzero(turn > 0.45) + 1), len(c) - 1]
    out = [c[:1]]
    for a, b in zip(cuts[:-1], cuts[1:]):
        part = shapely.LineString(c[a:b + 1])
        n = max(1, round(part.length / BAY))
        out.append(shapely.get_coordinates(shapely.line_interpolate_point(part, np.arange(1, n + 1) / n, normalized=True)))
    return np.concatenate(out)


def post(mesh, at, way, low, high, seed=0):
    m = Kit(seed)
    m.plank("wood_weathered", (-POST / 2, -POST / 2, low), (POST / 2, POST / 2, high), skip=("-z",))
    put(mesh, m.done(), at, way, 0.0)


# ---- path barrier
@functools.lru_cache
def path_barrier(width):
    """The hinge post stands at x = width / 2, the gate points to -x, and the other post is at -width / 2."""
    m, r = Kit(), 0.05

    def upright(x, height, bands):
        m.tube("galvanised", [(x, 0, -0.2), (x, 0, height - 0.03)], r, 12, caps=False)
        m.tube("galvanised", [(x, 0, height - 0.03), (x, 0, height)], r * 0.86, 12)
        for material, lo, hi in bands:
            m.tube(material, [(x, 0, lo), (x, 0, hi)], r + 0.002, 12, caps=False)
    x = width / 2
    upright(x, 1.05, [("reflector_red", 0.76, 0.88), ("reflector_yellow", 0.63, 0.76), ("reflector_red", 0.47, 0.63)])
    m.plank("galvanised", (x, -0.05, 0.86), (x + 0.13, 0.05, 1.09))                              # the lock
    upright(-x, 1.0, [("reflector_yellow", 0.80, 0.93), ("reflector_red", 0.68, 0.80), ("reflector_yellow", 0.53, 0.68)])
    long, top, tip, low, r = 1.7, 1.0, 0.86, 0.34, 0.024
    a = np.linspace(np.pi / 2, np.pi * 1.45, 8)
    middle, half = (top + tip) / 2, (top - tip) / 2
    bend = [(x - long + half + half * np.cos(t), 0, middle + half * np.sin(t)) for t in a]
    m.tube("galvanised", [(x - 0.03, 0, top), *bend, (x - 0.03, 0, low)], r)
    end = bend[-1]
    lower = lambda at: end[2] + (low - end[2]) * (at - end[0]) / (x - 0.03 - end[0])
    for k, material in enumerate(("reflector_red", "reflector_yellow")):                          # tape round the tip
        b = end[0] + 0.05 + 0.12 * k
        m.tube(material, [(b, 0, lower(b)), (b + 0.12, 0, lower(b + 0.12))], r + 0.002, caps=False)
        b = bend[0][0] + 0.01 + 0.13 * k
        m.tube(material, [(b, 0, top), (b + 0.13, 0, top)], r + 0.002, caps=False)
    left, right, n, cut = x - 1.42, x - 0.18, 9, x - 1.335                                       # the striped plate; its thin end is cut off at `cut`
    plate = lambda at: min(0.89, lower(at) + 0.105)
    for i in range(n):
        b, c = (left + (right - left) * t / n for t in (i, i + 1))
        b = max(b, cut)
        for y, turn in ((-0.004, 1), (0.004, -1)):
            m.quad("reflector_yellow" if i % 2 else "reflector_red", [(b, y, plate(b)), (c, y, plate(c)), (c, y, 0.90), (b, y, 0.90)][::turn], [(0, 0)] * 4)
    for b in (x - 0.24, x - 0.79, x - 1.29):
        m.tube("galvanised", [(b, 0, 0.87), (b, 0, top)], 0.012, 6, caps=False)
        m.tube("galvanised", [(b, 0, lower(b)), (b, 0, plate(b) + 0.03)], 0.012, 6, caps=False)
    return m.done()


# ---- power lines. x is along the line; `wires` are (metres to the left, metres up from the ground)
def pole_wires(height):
    return [(-0.75, height - 0.18), (0.0, height + 0.12), (0.75, height - 0.18)]


@functools.lru_cache
def pole(height):
    """A wooden pole with one cross-arm and three insulators."""
    m = Kit()
    m.tube("pole_wood", [(0, 0, -0.5), (0, 0, height * 0.5), (0, 0, height)], 0.13, 8)
    m.plank("pole_wood", (-0.06, -0.9, height - 0.5), (0.06, 0.9, height - 0.38), "y")
    for y, z in pole_wires(height):
        m.tube("insulator", [(0, y, height - 0.38 if y else height - 0.02), (0, y, z)], 0.045, 6)
    return m.done()


ARMS = ((0.72, 4.2), (0.84, 5.0), (0.96, 3.6))        # share of the height, metres to each side
INSULATOR = 1.3


def pylon_wires(height):
    return [(s * reach, share * height - INSULATOR) for share, reach in ARMS for s in (-1, 1)] + [(0.0, height)]


@functools.lru_cache
def pylon(height):
    """A very simple steel lattice tower: four legs, crossed struts and three pairs of arms."""
    m = Kit()
    beam = lambda a, b, r: m.tube("lattice_steel", [a, b], r, 4, caps=False)
    half = lambda z: np.interp(z / height, (0, 0.7, 1), (0.085 * height, 0.7, 0.28))
    levels = height * np.array((0, 0.2, 0.37, 0.5, 0.61, 0.70, 0.84, 0.96, 1.0))
    corner = lambda k, z: (half(z) * (1, -1, -1, 1)[k % 4], half(z) * (1, 1, -1, -1)[k % 4], z)
    for n, (a, b) in enumerate(zip(levels[:-1], levels[1:])):
        for k in range(4):
            beam(corner(k, a - (0.4 if n == 0 else 0)), corner(k, b), 0.09)
            beam(corner(k, b), corner(k + 1, b), 0.045)
            beam(corner(k, a), corner(k + 1, b), 0.045)
            beam(corner(k + 1, a), corner(k, b), 0.045)
    for share, reach in ARMS:
        z, w = share * height, half(share * height)
        for s in (-1, 1):
            tip = (0, s * reach, z)
            for x in (-w, w):
                beam((x, s * w, z), tip, 0.06)
                beam((x, s * w, z + 1.1 if share < 0.9 else height), tip, 0.045)
            m.tube("insulator", [tip, (0, s * reach, z - INSULATOR)], 0.09, 6)
    return m.done()


def wire(mesh, a, b, inside, sag=0.025, r=0.018):
    """A hanging wire between two points (east, north, height)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    long = np.linalg.norm(b[:2] - a[:2])
    t = np.linspace(0, 1, max(4, int(long / 9)) + 1)
    p = a + (b - a) * t[:, None]
    p[:, 2] -= 4 * sag * long * t * (1 - t)
    for q, w in zip(p[:-1], p[1:]):
        if inside((q + w) / 2):
            mesh.tube("wire_dark", q, w, r, 3)
