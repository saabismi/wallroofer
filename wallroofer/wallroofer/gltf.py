"""Write glTF tiles that share one texture folder, and place ready-made models in them."""
import base64
import itertools
import json
import math
import os
import struct
from pathlib import Path

import numpy as np


TEXTURES = "wallroofer_textures"      # a name of its own, so it never overwrites textures of the viewer


def save(files):
    """Write {path: bytes or text}. An interrupted run leaves the old file or the new one, never half of one."""
    ready = []
    for path, data in files.items():
        new = path.with_name(f"{path.name}.new")
        new.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
        ready.append((new, path))
    for new, path in ready:
        os.replace(new, path)


def y_up(v):
    """Map axes (east, north, up) to glTF axes (x, up, -north)."""
    return np.column_stack((v[:, 0], v[:, 2], -v[:, 1]))


class Gltf:
    def __init__(self, library):
        self.lib, self.bin, self.textures = library, bytearray(), set()
        self.models = []            # (path, index of its first image)
        self.doc = dict(asset=dict(version="2.0", generator="wallroofer"), scene=0, scenes=[dict(nodes=[])], nodes=[],
                        meshes=[], accessors=[], bufferViews=[], materials=[], textures=[], images=[],
                        samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)])

    def accessor(self, array, kind, component, target, bounds=False):
        d = self.doc
        self.bin += bytes(-len(self.bin) % 4)
        raw = array.tobytes()
        d["bufferViews"].append(dict(buffer=0, byteOffset=len(self.bin), byteLength=len(raw), target=target))
        self.bin += raw
        a = dict(bufferView=len(d["bufferViews"]) - 1, componentType=component, count=len(array), type=kind)
        if bounds:
            a.update(min=array.min(0).tolist(), max=array.max(0).tolist())
        d["accessors"].append(a)
        return len(d["accessors"]) - 1

    def material(self, name):
        d = self.doc
        for i, m in enumerate(d["materials"]):
            if m["name"] == name and "extras" not in m:
                return i
        self.textures.add(name)
        d["images"].append(dict(uri=f"{TEXTURES}/{name}.png", name=name))
        d["textures"].append(dict(sampler=0, source=len(d["images"]) - 1))
        d["materials"].append(dict(name=name, pbrMetallicRoughness=dict(
            baseColorTexture=dict(index=len(d["textures"]) - 1), metallicFactor=0,
            roughnessFactor=0.35 if name.startswith("window") else 0.85)))
        return len(d["materials"]) - 1

    def add_mesh(self, name, mesh):
        """One node with one primitive per material. Faces are planar and convex."""
        groups = {}
        for f, uv, mat in zip(mesh.f, mesh.uv, mesh.m):
            groups.setdefault(mat, []).append((f, uv))
        prims = []
        vertices = np.asarray(mesh.v, float)
        for mat in sorted(groups):
            info = self.lib.materials[mat]
            size = (1, 1) if info["group"] == "opening" else (info["width_m"], info["height_m"])
            rows, index = [], []
            for f, uv in groups[mat]:
                p = vertices[list(f)]
                n = np.cross(p[1] - p[0], p[2] - p[0])
                n = n / max(np.linalg.norm(n), 1e-12)
                t = np.asarray(uv, float) / size
                start = len(rows)
                rows += [(*a, *n, u, 1 - v) for a, (u, v) in zip(p, t)]
                index += [start + i for k in range(1, len(f) - 1) for i in (0, k, k + 1)]
            rows = np.round(np.asarray(rows), 5)
            unique, back = np.unique(rows, axis=0, return_inverse=True)
            index = back.reshape(-1)[index].astype("<u4")
            f32 = lambda a: a.astype("<f4")
            prims.append(dict(attributes=dict(
                POSITION=self.accessor(f32(y_up(unique[:, :3])), "VEC3", 5126, 34962, True),
                NORMAL=self.accessor(f32(y_up(unique[:, 3:6])), "VEC3", 5126, 34962),
                TEXCOORD_0=self.accessor(f32(unique[:, 6:]), "VEC2", 5126, 34962)),
                indices=self.accessor(index, "SCALAR", 5125, 34963), material=self.material(mat)))
        self.doc["meshes"].append(dict(name=name, primitives=prims))
        self.doc["nodes"].append(dict(name=name, mesh=len(self.doc["meshes"]) - 1))
        self.doc["scenes"][0]["nodes"].append(len(self.doc["nodes"]) - 1)

    def add_surface(self, name, vertices, groups):
        """One node of untextured triangles. groups: {material name: (linear colour, triangles)}."""
        a, b, c = (vertices[np.vstack([t for _, t in groups.values()])[:, k]] for k in range(3))
        face = np.cross(b - a, c - a)
        normals = np.zeros_like(vertices)
        for k in range(3):
            np.add.at(normals, np.vstack([t for _, t in groups.values()])[:, k], face)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        shared = dict(POSITION=self.accessor(y_up(vertices).astype("<f4"), "VEC3", 5126, 34962, True),
                      NORMAL=self.accessor(y_up(normals).astype("<f4"), "VEC3", 5126, 34962))
        prims = []
        for label, (colour, faces) in groups.items():
            self.doc["materials"].append(dict(name=label, pbrMetallicRoughness=dict(
                baseColorFactor=[*colour, 1], metallicFactor=0, roughnessFactor=1)))
            prims.append(dict(attributes=shared, material=len(self.doc["materials"]) - 1,
                              indices=self.accessor(faces.reshape(-1).astype("<u4"), "SCALAR", 5125, 34963)))
        self.doc["meshes"].append(dict(name=name, primitives=prims))
        self.doc["nodes"].append(dict(name=name, mesh=len(self.doc["meshes"]) - 1))
        self.doc["scenes"][0]["nodes"].append(len(self.doc["nodes"]) - 1)

    def add_model(self, path, name, position, rotation=0.0, scale=1.0):
        """Copy a .glb or .gltf model into this tile under one placed node.

        position is (east, north, up) from the tile centre; rotation is degrees clockwise from north.
        """
        src, blobs = load(path)
        d, base = self.doc, {}
        for key in ("nodes", "meshes", "accessors", "bufferViews", "materials", "textures", "images", "samplers"):
            base[key] = len(d[key])
        starts = []
        for blob in blobs:
            self.bin += bytes(-len(self.bin) % 4)
            starts.append(len(self.bin))
            self.bin += blob
        for v in src.get("bufferViews", []):
            d["bufferViews"].append(dict(v, buffer=0, byteOffset=starts[v["buffer"]] + v.get("byteOffset", 0)))
        for a in src.get("accessors", []):
            d["accessors"].append(shift(a, dict(bufferView=base["bufferViews"])))
        for i, image in enumerate(src.get("images", [])):
            image = shift(image, dict(bufferView=base["bufferViews"]))
            if "uri" in image and not image["uri"].startswith("data:"):
                self.models.append((path.parent / image["uri"], f"{path.stem}_{Path(image['uri']).name}"))
                image["uri"] = f"{TEXTURES}/{self.models[-1][1]}"
            d["images"].append(image)
        d["samplers"] += src.get("samplers", [])
        for t in src.get("textures", []):
            d["textures"].append(shift(t, dict(source=base["images"], sampler=base["samplers"])))
        for m in src.get("materials", []):
            m = shift_textures(m, base["textures"])
            d["materials"].append(dict(m, name=m.get("name", "material"), extras=dict(model=path.name)))
        for m in src.get("meshes", []):
            prims = [dict(shift(p, dict(indices=base["accessors"], material=base["materials"])),
                          attributes={k: v + base["accessors"] for k, v in p["attributes"].items()})
                     for p in m["primitives"]]
            d["meshes"].append(dict(m, primitives=prims))
        for n in src.get("nodes", []):
            n = shift({k: v for k, v in n.items() if k not in ("skin", "camera")}, dict(mesh=base["meshes"]))
            if "children" in n:
                n["children"] = [c + base["nodes"] for c in n["children"]]
            if "mesh" in n and not n.get("name", "").endswith("-col"):
                n["name"] = n.get("name", "model") + "-col"
            d["nodes"].append(n)
        for key in ("extensionsUsed", "extensionsRequired"):
            if src.get(key):
                d[key] = sorted(set(d.get(key, [])) | set(src[key]))
        half = -math.radians(rotation) / 2
        roots = src["scenes"][src.get("scene", 0)]["nodes"]
        d["nodes"].append(dict(name=name, children=[r + base["nodes"] for r in roots],
                               translation=[position[0], position[2], -position[1]],
                               rotation=[0, math.sin(half), 0, math.cos(half)], scale=[scale] * 3))
        d["scenes"][0]["nodes"].append(len(d["nodes"]) - 1)

    def bounds(self):
        """Lowest and highest x, y and z of everything in the file, in glTF axes."""
        def world(i, above):
            n = self.doc["nodes"][i]
            t = above @ local_matrix(n)
            if "mesh" in n:
                for p in self.doc["meshes"][n["mesh"]]["primitives"]:
                    a = self.doc["accessors"][p["attributes"]["POSITION"]]
                    x = np.array(list(itertools.product(*zip(a["min"], a["max"]))))
                    corners.append(x @ t[:3, :3].T + t[:3, 3])
            for c in n.get("children", []):
                world(c, t)
        corners = []
        for i in self.doc["scenes"][0]["nodes"]:
            world(i, np.eye(4))
        x = np.vstack(corners)
        return [round(float(v), 2) for v in (*x.min(0), *x.max(0))]

    def write(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        textures = path.parent / TEXTURES
        textures.mkdir(exist_ok=True)
        for name in self.textures:
            save({textures / f"{name}.png": self.lib.texture(name).read_bytes()})
        for source, name in self.models:
            save({textures / name: Path(source).read_bytes()})
        doc = {k: v for k, v in self.doc.items() if v != []}
        doc["buffers"] = [dict(byteLength=len(self.bin), uri=path.with_suffix(".bin").name)]
        save({path.with_suffix(".bin"): bytes(self.bin), path: json.dumps(doc, separators=(",", ":"))})


def local_matrix(node):
    """The 4 x 4 transform of a glTF node."""
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    x, y, z, w = node.get("rotation", (0, 0, 0, 1))
    m = np.eye(4)
    m[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * node.get("scale", (1, 1, 1))
    m[:3, 3] = node.get("translation", (0, 0, 0))
    return m


def shift(item, offsets):
    return {k: v + offsets[k] if k in offsets else v for k, v in item.items()}


def shift_textures(node, offset):
    """Renumber every texture reference inside a material, extensions included."""
    if isinstance(node, dict):
        return {k: dict(v, index=v["index"] + offset) if k.endswith("Texture") and isinstance(v, dict) and "index" in v
                else shift_textures(v, offset) for k, v in node.items()}
    return [shift_textures(v, offset) for v in node] if isinstance(node, list) else node


def load(path):
    """JSON part and binary buffers of a .glb or .gltf file."""
    raw = path.read_bytes()
    chunk = None
    if raw[:4] == b"glTF":
        size = struct.unpack_from("<I", raw, 12)[0]
        doc = json.loads(raw[20:20 + size])
        if len(raw) > 28 + size:
            chunk = raw[28 + size:28 + size + struct.unpack_from("<I", raw, 20 + size)[0]]
    else:
        doc = json.loads(raw)
    if doc.get("skins") or doc.get("animations"):
        raise ValueError(f"{path.name}: animated models are not supported")
    if "KHR_draco_mesh_compression" in doc.get("extensionsRequired", []) or \
            "EXT_meshopt_compression" in doc.get("extensionsRequired", []):
        raise ValueError(f"{path.name}: export the model without mesh compression")
    blobs = []
    for b in doc.get("buffers", []):
        uri = b.get("uri")
        blobs.append(chunk if uri is None else base64.b64decode(uri.split(",", 1)[1]) if uri.startswith("data:")
                     else (path.parent / uri).read_bytes())
    return doc, blobs
