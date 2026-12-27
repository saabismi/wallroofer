"""Place your own model or a scan with control points, and fit its height to the terrain.

The method is the one of misc/georef_model.py in tapio-ota-viewer, without Blender: the model stays
upright, and its rotation, position and height come from all points together. The result is an entry of
models.json, which the viewer's model placer reads.
"""
import cmath
import csv
import logging
import math
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter

from .gltf import load, local_matrix

log = logging.getLogger("wallroofer")
SIGMA_XY, SIGMA_H, SIGMA_H_GROUND = 0.10, 0.10, 0.30    # accuracy of a point when the file does not say, metres
CELL, CLOSE = 0.5, 2.0              # footprint raster; holes smaller than CLOSE are filled, metres
EAVES = 3                           # a roof may reach this many cells over the walls
MAX_SEAM, LIFT = 0.5, 0.05          # largest height correction that is applied; raised to avoid flicker, metres
LOAD_RADIUS = 300.0                 # metres
COMPONENTS = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}


def read_points(path):
    """Control points: id, E, N and optionally H, sigma_xy, sigma_h, and x, y, z in the model."""
    lines = [r for r in Path(path).read_text(encoding="utf-8-sig").splitlines() if r.strip()]
    if not lines:
        sys.exit(f"wallroofer: {path} is empty")
    mark = next((m for m in ";\t" if m in lines[0]), ",")
    points = []
    for n, row in enumerate(csv.DictReader(lines, delimiter=mark), 2):
        row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items() if not isinstance(v, list)}
        if n == 2 and not {"id", "e", "n"} <= set(row):
            sys.exit(f"wallroofer: {path} needs the columns id, E and N; it has {', '.join(row)}")
        if not row["id"]:
            continue
        p = dict(id=row["id"])
        for key in ("e", "n", "h", "sigma_xy", "sigma_h", "x", "y", "z"):
            text = row.get(key, "")
            try:
                p[key] = float(text.replace(",", ".") if mark != "," else text) if text else None
            except ValueError:
                sys.exit(f"wallroofer: {path}, line {n}: {key} is not a number: {text}")
        if p["e"] is None or p["n"] is None:
            sys.exit(f"wallroofer: {path}, line {n}: {p['id']} has no E or N")
        points.append(p)
    if len(points) < 3:
        sys.exit(f"wallroofer: {path} has {len(points)} points; at least 3 are needed")
    return points


def values(doc, blobs, i):
    """The numbers of one accessor."""
    a = doc["accessors"][i]
    if "sparse" in a or "bufferView" not in a:
        raise ValueError("sparse vertex data is not supported")
    view, kind = doc["bufferViews"][a["bufferView"]], np.dtype(COMPONENTS[a["componentType"]])
    n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    start, step = view.get("byteOffset", 0) + a.get("byteOffset", 0), view.get("byteStride") or n * kind.itemsize
    out = np.ndarray((a["count"], n), kind, blobs[view["buffer"]], start, (step, kind.itemsize))
    if a.get("normalized") and kind.kind != "f":
        return np.maximum(out / np.iinfo(kind).max, -1.0)
    return out


def read_model(path):
    """Vertices, triangles and named places of a model, in Blender's axes (x, y, up)."""
    doc, blobs = load(path)
    vertices, triangles, places, count = [], [], {}, 0
    upright = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])

    def visit(i, above):
        nonlocal count
        node = doc["nodes"][i]
        m = above @ local_matrix(node)
        places[node.get("name", "")] = m[:3, 3]
        for p in doc["meshes"][node["mesh"]]["primitives"] if "mesh" in node else ():
            if p.get("mode", 4) != 4:
                continue
            v = values(doc, blobs, p["attributes"]["POSITION"]).astype(float)
            t = values(doc, blobs, p["indices"]).ravel() if "indices" in p else np.arange(len(v))
            vertices.append(v @ m[:3, :3].T + m[:3, 3])
            triangles.append(t.astype(np.int64).reshape(-1, 3) + count)
            count += len(v)
        for c in node.get("children", ()):
            visit(c, m)

    for i in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        visit(i, upright)
    if not vertices:
        raise ValueError("it has no triangles")
    return np.vstack(vertices), np.vstack(triangles), places


def rasterize(vertices, triangles, corner, shape):
    """Lowest height in every cell that a triangle touches, inf elsewhere. The sampling is dense enough to leave no gaps."""
    lowest = np.full(shape, np.inf)
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    longest = np.max([np.linalg.norm((p - q)[:, :2], axis=1) for p, q in ((a, b), (b, c), (c, a))], axis=0)
    steps = np.clip(np.ceil(longest / (CELL * 0.7)).astype(int), 1, 256)
    for n in np.unique(steps):
        u, v = np.array([(i / n, j / n) for i in range(n + 1) for j in range(n + 1 - i)]).T[:, :, None]
        some = np.flatnonzero(steps == n)
        for part in np.array_split(some, max(1, len(some) * len(u) // 400_000)):
            p = a[part][:, None] * (1 - u - v) + b[part][:, None] * u + c[part][:, None] * v
            p = p.reshape(-1, 3)
            i, j = np.floor((p[:, :2] - corner) / CELL).astype(int).T
            np.minimum.at(lowest, (j, i), p[:, 2])
    return lowest


def grow(mask, steps):
    for _ in range(steps):
        new = mask.copy()
        new[1:] |= mask[:-1]
        new[:-1] |= mask[1:]
        new[:, 1:] |= mask[:, :-1]
        new[:, :-1] |= mask[:, 1:]
        mask = new
    return mask


def shrink(mask, steps):
    return ~grow(~np.pad(mask, 1), steps)[1:-1, 1:-1]


class Placement:
    """One model on its control points. First the plan position, then the height once the ground is known."""

    def __init__(self, name, model, points, origin, scale=1.0, fit=True):
        self.name, self.fit = name, fit
        self.file, self.origin, self.points = Path(model), np.asarray(origin, float), read_points(points)
        if self.file.suffix.lower() != ".glb":
            sys.exit(f"wallroofer: own model {name}: export {self.file.name} as a .glb file")
        try:
            vertices, triangles, places = read_model(self.file)
        except (KeyError, IndexError, ValueError) as e:
            sys.exit(f"wallroofer: own model {name}: cannot read {self.file}: {e}")
        for p in self.points:
            given = [p["x"], p["y"], p["z"]]
            if None not in given:
                p["model"] = given
            elif p["id"] in places:
                p["model"] = places[p["id"]].tolist()
            else:
                sys.exit(f"wallroofer: own model {name}: point {p['id']} is not in {self.file.name}. Export the model together "
                         f"with an empty called {p['id']}, or add the columns x, y and z to {points}")
        self.solve(scale)
        turn = self.scale * np.array([[math.cos(self.yaw), -math.sin(self.yaw)], [math.sin(self.yaw), math.cos(self.yaw)]])
        self.cover(np.column_stack((vertices[:, :2] @ turn.T + (self.at.real, self.at.imag), self.scale * vertices[:, 2])), triangles)

    def solve(self, scale):
        """Weighted least squares for the rotation, the position and, if asked for, the scale."""
        model = np.array([complex(*p["model"][:2]) for p in self.points])
        wanted = np.array([complex(p["e"] - self.origin[0], p["n"] - self.origin[1]) for p in self.points])
        w = np.array([(p["sigma_xy"] or SIGMA_XY) ** -2 for p in self.points])
        m0, w0 = (w @ model) / w.sum(), (w @ wanted) / w.sum()
        spread = float(w @ abs(model - m0) ** 2)
        if spread / w.sum() < 0.01:
            sys.exit(f"wallroofer: own model {self.name}: the points are all at the same place in the model")
        turn = np.sum(w * (model - m0).conj() * (wanted - w0))
        self.yaw, self.implied, self.sigma = cmath.phase(turn), abs(turn) / spread, spread ** -0.5
        self.scale = self.implied if scale == "fit" else float(scale)
        spin = self.scale * cmath.exp(1j * self.yaw)
        self.at = w0 - spin * m0
        self.off = abs(spin * model + self.at - wanted)

    def cover(self, vertices, triangles):
        """Raster of the area under the model, and of its lowest heights."""
        pad = CLOSE + 2 * CELL
        self.corner = np.floor((vertices[:, :2].min(0) - pad) / CELL) * CELL
        nx, ny = np.ceil((vertices[:, :2].max(0) + pad - self.corner) / CELL).astype(int) + 1
        steps = round(CLOSE / CELL)
        self.lowest = rasterize(vertices, triangles, self.corner, (ny, nx))
        self.mask = shrink(grow(np.isfinite(self.lowest), steps), steps)
        i, j = np.floor((vertices[:, :2] - self.corner) / CELL).astype(int).T
        self.lowest_vertex = np.full(self.lowest.shape, np.inf)
        np.minimum.at(self.lowest_vertex, (j, i), vertices[:, 2])

    def footprint(self):
        rows = []
        for j, row in enumerate(self.mask):
            edges = np.flatnonzero(np.diff(np.r_[False, row, False].astype(np.int8)))
            if len(edges):
                rows.append([j, edges.reshape(-1, 2).tolist()])
        corner = self.origin + self.corner
        return dict(cell=CELL, origin_e=round(float(corner[0]), 4), origin_n=round(float(corner[1]), 4), rows=rows)

    def settle(self, ground):
        """Height from the points, then a small shift so that the model's edge meets the ground.

        ground gives the terrain height at map coordinates, or nan where it is not known.
        """
        for p in self.points:
            p["source"] = "given" if p["h"] is not None else "dem"
            p["up"] = p["h"] if p["h"] is not None else float(ground(np.array([[p["e"], p["n"]]]))[0])
            if math.isnan(p["up"]):
                sys.exit(f"wallroofer: own model {self.name}: no ground points around {p['id']}; give its height H")
            p["sigma_up"] = p["sigma_h"] or (SIGMA_H if p["h"] is not None else SIGMA_H_GROUND)
        w = np.array([p["sigma_up"] ** -2 for p in self.points])
        rise = np.array([p["up"] - self.scale * p["model"][2] for p in self.points])
        self.height = float(w @ rise / w.sum())
        self.off_h = rise - self.height

        j, i = np.nonzero(self.mask & ~shrink(self.mask, 1) & np.isfinite(self.lowest))
        level = ground(self.origin + self.corner + (np.column_stack((i, j)) + 0.5) * CELL)
        found = self.gap(level, self.lowest_vertex[j, i])   # enough for a scan, which has vertices everywhere
        if found is None:
            found = self.gap(level, self.lowest[j, i])
        if found is not None and found < -MAX_SEAM:         # the edge is high up: under the eaves are the walls
            found = self.gap(level, minimum_filter(self.lowest, 2 * EAVES + 1, mode="nearest")[j, i])
        self.seam = 0.0
        if not self.fit:
            log.info("own model %s: its height comes from the points only", self.name)
        elif found is None:
            log.warning("own model %s: too little of its edge is on known ground, so its height was not fitted to it", self.name)
        elif abs(found) > MAX_SEAM:
            log.warning("own model %s: its edge is %.2f m from the ground, more than %.1f m, so the height was not changed; "
                        "check the heights of the points", self.name, found, MAX_SEAM)
        else:
            self.seam = found
        self.log()

    def gap(self, level, lowest):
        """How far the model's edge has to rise to meet the ground, or None if there is too little to compare."""
        gap = level - lowest - self.height
        gap = gap[np.isfinite(gap)]
        return float(np.median(gap)) if len(gap) >= 10 else None

    def log(self):
        log.info("own model %s: %d points, off by %.2f m in plan and %.2f m in height on average; moved %+.2f m to meet the ground",
                 self.name, len(self.points), self.rms(self.off), self.rms(self.off_h), self.seam)
        for p, xy, h in zip(self.points, self.off, self.off_h):
            bad = xy > 3 * (p["sigma_xy"] or SIGMA_XY) or abs(h) > 3 * p["sigma_up"]
            log.log(logging.WARNING if bad else logging.INFO, "  %s: %.3f m in plan, %+.3f m in height%s", p["id"], xy, h,
                    "  <- more than three times its accuracy, check this point" if bad else "")
        if self.sigma * 50 > 0.2:
            log.warning("own model %s: the points are close together, so the rotation is uncertain", self.name)
        if abs(self.implied - self.scale) > 3 * self.sigma:
            log.warning("own model %s: the points suggest the scale %.4f instead of %.4f", self.name, self.implied, self.scale)

    @staticmethod
    def rms(x):
        return float(np.sqrt(np.mean(np.square(x))))

    def entry(self, earlier):
        """The model's part of models.json. Values edited by hand there are kept."""
        r = lambda v, n=4: round(float(v), n)
        points = [dict(id=p["id"], model=[r(v) for v in p["model"]], E=p["e"], N=p["n"], H=p["h"], h_source=p["source"],
                       sigma_xy=p["sigma_xy"] or SIGMA_XY, sigma_h=p["sigma_up"]) for p in self.points]
        return dict(
            file=f"{self.name}.glb", load_radius=earlier.get("load_radius", LOAD_RADIUS), nudge=earlier.get("nudge", [0.0, 0.0, 0.0]),
            points=points,
            true=dict(origin=[r(self.origin[0] + self.at.real), r(self.origin[1] + self.at.imag), r(self.height)],
                      yaw_deg=r(math.degrees(self.yaw), 6), scale=r(self.scale, 6)),
            fit=dict(dh_seam=r(self.seam), lift=LIFT),
            quality=dict(rms_xy=r(self.rms(self.off)), rms_h=r(self.rms(self.off_h)), yaw_sigma_deg=r(math.degrees(self.sigma / self.scale)),
                         scale_implied=r(self.implied, 6), scale_sigma=r(self.sigma, 6)),
            footprint=self.footprint())
