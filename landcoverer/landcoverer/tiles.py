"""Writes the tiles: plants, modelled things, water and the ground map."""
import json

import numpy as np
import shapely
from PIL import Image
from scipy import ndimage

from . import gltf
from .mesh import Mesh, triangles_of

CLASSES = ("trees", "forest", "undergrowth")


def ground_map(survey, library, features, cell=0.5):
    """The kind of ground as a picture: each pixel is the number of a texture slot. Edges are rounded from the coarser survey."""
    from .grid import Raster
    s, fine = survey, Raster(survey.raster.bounds, cell)
    slots = {n: v["slot"] for n, v in library.ground.items()}
    best, out = np.zeros(fine.shape, "f4"), np.zeros(fine.shape, "u1")
    zoom = np.array(fine.shape) / s.raster.shape
    for slot in slots.values():
        mask = s.kind == slot
        if not mask.any():
            continue
        share = ndimage.zoom(ndimage.gaussian_filter(mask.astype("f4"), 0.6), zoom, order=1, grid_mode=True, mode="nearest")
        better = share > best
        best[better], out[better] = share[better], slot
    for area, name in features.ground():
        if name not in slots:
            raise SystemExit(f"landcoverer: features: there is no ground {name}; use {', '.join(slots)}")
        out[fine.paint([area])] = slots[name]
    return fine, out


def matrices(plants, library, middle, foot):
    """{model: n x 12 numbers} as the viewer reads them: the columns x, y and z of the basis and the place."""
    out = {}
    for species in dict.fromkeys(plants.species):
        rows = np.flatnonzero(plants.species == species)
        models = library.models(species)
        pick = (np.abs(plants.xy[rows] * 7.3).sum(1) * 13).astype(int) % len(models)
        for k, (name, file, _) in enumerate(models):
            i = rows[pick == k]
            if not len(i):
                continue
            tall, wide = library.size(file)
            up = plants.height[i] / tall
            side = np.where(plants.radius[i] > 0, np.clip(plants.radius[i] / wide, 0.72 * up, 1.35 * up), up)
            if species == "hedge":
                side = np.ones(len(i))
            c, s = np.cos(plants.turn[i]) * side, np.sin(plants.turn[i]) * side
            deep = np.where(species == "hedge", plants.radius[i] / 0.5, 1.0)
            o = np.zeros(len(i))
            x, y = (plants.xy[i] - middle).T
            out.setdefault(name, []).append(np.column_stack((c, o, -s, o, up, o, s * deep, o, c * deep, x, foot[i], -y)))
    return {k: np.concatenate(v) for k, v in out.items()}


def as_text(species):
    """The viewer's instance file. Three decimals are millimetres."""
    return {k: [int(x) if x == int(x) else x for x in np.round(v, 3).ravel().tolist()] for k, v in species.items()}


def realized(path, species, library, binary, linked):
    """The plants as real geometry. `linked` keeps one mesh for each model and repeats it with nodes, otherwise everything is one mesh."""
    files = {name: file for models in library.used.values() for name, file, _ in models}
    models, nodes, joined = [], [], {}
    for n, (name, rows) in enumerate(species.items()):
        model = gltf.read(files[name])
        m = np.zeros((len(rows), 4, 4))
        m[:, :3, 0], m[:, :3, 1], m[:, :3, 2], m[:, :3, 3], m[:, 3, 3] = rows[:, :3], rows[:, 3:6], rows[:, 6:9], rows[:, 9:], 1
        if linked:
            models.append(model)
            nodes += [(f"{name}_{i}", n, v) for i, v in enumerate(m)]
            continue
        turn = np.linalg.inv(m[:, :3, :3]).transpose(0, 2, 1)
        for p in model.parts:
            xyz = np.einsum("nij,vj->nvi", m[:, :3, :3], p.positions) + m[:, None, :3, 3]
            normal = np.einsum("nij,vj->nvi", turn, p.normals)
            normal /= np.maximum(np.linalg.norm(normal, axis=2), 1e-9)[..., None]
            index = p.index[None] + np.arange(len(rows))[:, None] * len(p.positions)
            joined.setdefault((p.material.name, p.material.picture), []).append(gltf.Part(
                p.material, xyz.reshape(-1, 3).astype("f4"), normal.reshape(-1, 3).astype("f4"), np.tile(p.uv, (len(rows), 1)), index.ravel()))
    if not linked:
        parts = []
        for same in joined.values():
            start = np.cumsum([0] + [len(p.positions) for p in same[:-1]])
            parts.append(gltf.Part(same[0].material, *(np.concatenate([getattr(p, k) for p in same]) for k in ("positions", "normals", "uv")),
                                   np.concatenate([p.index + s for p, s in zip(same, start)])))
        models, nodes = [gltf.Model(path.stem, parts)], None
    return gltf.write(path, models, nodes, "plant_textures", binary)


class Tiles:
    def __init__(self, folder, grid, library, features, plants, terrain, base, waters, settings, scans=None):
        self.dir, self.grid, self.library, self.features = folder, grid, library, features
        self.plants, self.terrain, self.base, self.waters, self.set, self.scans = plants, terrain, base, waters, settings, scans or {}
        self.keys = np.floor((plants.xy - grid.origin - grid.grid) / grid.size).astype(int) if len(plants.xy) else np.empty((0, 2), int)
        self.ending = ".glb" if settings["format"] == "glb" else ".gltf"

    def write(self, key):
        """Files and boxes for the manifest, the numbers for the log, and the plants in the tile with their feet."""
        name, middle, box = self.grid.name(key), self.grid.middle(key), self.grid.box(key)
        height = lambda at: self.terrain.height(key, np.asarray(at, float).reshape(-1, 2), self.base)
        files, bounds, count = {}, {}, {}
        for old in self.dir.glob(f"{name}_*"):
            old.unlink()
        mine = self.plants[(self.keys == key).all(1)]
        foot = np.maximum(height(mine.xy), mine.base) - 0.03 if len(mine.xy) else np.empty(0)
        under = {scan: area.contains(shapely.points(mine.xy)) if len(mine.xy) else np.empty(0, bool) for scan, area in self.scans.items()}
        free = ~np.any(list(under.values()), 0) if under else np.ones(len(mine.xy), bool)
        swaps = {}
        for kind in CLASSES:
            here = (mine.kind == kind) & free
            if here.any():
                files[kind], bounds[kind] = self.write_plants(f"{name}_{kind}", mine[here], foot[here], middle)
                count[kind] = int(here.sum())
            for scan, inside in under.items():
                here = (mine.kind == kind) & inside
                if here.any():
                    swaps[scan, kind] = mine[here], foot[here]
        ground = self.terrain.flat(self.terrain.triangles(key, ("terrain", "paved", "unpaved")))
        if not len(ground):
            ground = self.from_base(box)
        made = Mesh(self.library, self.grid.origin)
        self.features.build(made, box, ground, height, self.set["water_level"])
        inside = lambda p: box.contains(shapely.Point(p[:2]))
        water = Mesh(self.library, self.grid.origin)
        for c in self.features.cliffs:
            if c.area.intersects(box):
                c.build(made, inside)
        for d in self.features.ditches:
            if d.area.intersects(box):
                d.water(water, inside, self.set["water_level"], height)
        for area, level in self.waters:
            t, _ = triangles_of(np.array([area.intersection(box)]))
            if len(t):
                water.flat("water", t, level)
        for kind, m in (("landcover", made), ("water", water)):
            if m.rows:
                path = self.dir / f"{name}_{kind}{self.ending}"
                bounds[kind] = gltf.write(path, [gltf.Model(f"{name}_{kind}", m.parts(middle))], pictures="landcover_textures", binary=self.ending == ".glb")
                files[kind] = path.name
                count[kind] = sum(len(np.concatenate(r[4])) for r in m.rows.values()) // 3
        return dict(pos=self.grid.position(key), files=files, bounds=bounds), count, mine, foot, swaps

    def write_plants(self, name, plants, foot, middle):
        species = matrices(plants, self.library, middle, foot)
        top = foot + plants.height
        side = np.maximum(plants.radius, plants.height * 0.3)[:, None]
        lo, hi = (plants.xy - side - middle).min(0), (plants.xy + side - middle).max(0)
        box = [round(float(v), 2) for v in (lo[0], foot.min(), -hi[1], hi[0], top.max(), -lo[1])]
        if self.set["plants"] == "instanced":
            path = self.dir / f"{name}.json"
            path.write_text(json.dumps(dict(version=1, **{"class": name.rsplit("_", 1)[1]}, species=as_text(species)), separators=(",", ":")), encoding="utf-8")
        else:
            path = self.dir / f"{name}{self.ending}"
            realized(path, species, self.library, self.ending == ".glb", self.set["plants"] == "linked")
        return path.name, box

    def from_base(self, box):
        """Ground triangles from the point cloud, for tiles that roader has not made."""
        x0, y0, x1, y1 = box.bounds
        n = int(self.grid.size // 2)
        x, y = np.meshgrid(np.linspace(x0, x1, n + 1), np.linspace(y0, y1, n + 1))
        p = np.column_stack((x.ravel(), y.ravel()))
        p = np.column_stack((p, self.base(p)))
        q = np.array([i * (n + 1) + j for i in range(n) for j in range(n)])
        return p[np.concatenate((np.column_stack((q, q + 1, q + n + 2)), np.column_stack((q, q + n + 2, q + n + 1))))]


def save_picture(path, values):
    Image.fromarray(values).save(path)
