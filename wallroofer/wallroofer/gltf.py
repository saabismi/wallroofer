"""Write glTF tiles that share one texture folder, and read models."""
import base64
import json
import os
import struct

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
            if m["name"] == name:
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
        for f, uv, mat, normals in zip(mesh.f, mesh.uv, mesh.m, mesh.n):
            groups.setdefault(mat, []).append((f, uv, normals))
        prims = []
        vertices = np.asarray(mesh.v, float)
        for mat in sorted(groups):
            info = self.lib.materials[mat]
            size = (1, 1) if info["group"] == "opening" else (info["width_m"], info["height_m"])
            rows, index = [], []
            for f, uv, normals in groups[mat]:
                p = vertices[list(f)]
                n = np.cross(p[1] - p[0], p[2] - p[0])
                n = n / max(np.linalg.norm(n), 1e-12)
                t = np.asarray(uv, float) / size
                start = len(rows)
                rows += [(*a, *m, u, 1 - v) for a, m, (u, v) in zip(p, normals or [n] * len(f), t)]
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

    def bounds(self):
        """Lowest and highest x, y and z of everything in the file, in glTF axes."""
        found = [self.doc["accessors"][p["attributes"]["POSITION"]] for m in self.doc["meshes"] for p in m["primitives"]]
        low, high = np.min([a["min"] for a in found], axis=0), np.max([a["max"] for a in found], axis=0)
        return [round(float(v), 2) for v in (*low, *high)]

    def write(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        textures = path.parent / TEXTURES
        textures.mkdir(exist_ok=True)
        for name in self.textures:
            save({textures / f"{name}.png": self.lib.texture(name).read_bytes()})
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
