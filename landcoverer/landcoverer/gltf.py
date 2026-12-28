"""Reads plant models and writes glTF, as .gltf with a .bin or as one .glb file."""
import base64
import json
import shutil
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TYPES = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


@dataclass
class Material:
    """One material. Pictures are files; the colour is multiplied with them."""
    name: str
    picture: Path | None = None
    colour: tuple = (1.0, 1.0, 1.0, 1.0)
    roughness: float = 1.0
    metallic: float = 0.0
    cutout: bool = False
    both_sides: bool = False
    normal: Path | None = None
    cutoff: float = 0.5


@dataclass
class Part:
    """Triangles with one material."""
    material: Material
    positions: np.ndarray
    normals: np.ndarray
    uv: np.ndarray
    index: np.ndarray


@dataclass
class Model:
    name: str
    parts: list = field(default_factory=list)

    @property
    def bounds(self):
        p = np.concatenate([q.positions for q in self.parts])
        return p.min(0), p.max(0)


def read(path):
    """The first mesh of a .gltf or .glb file as a Model. Node transforms are left out, as the viewer does."""
    path = Path(path)
    raw = path.read_bytes()
    chunk = None
    if raw[:4] == b"glTF":
        size = struct.unpack_from("<I", raw, 12)[0]
        d, chunk = json.loads(raw[20:20 + size]), raw[28 + size:]
    else:
        d = json.loads(raw)
    blobs = [chunk if "uri" not in b else base64.b64decode(b["uri"].split(",", 1)[1]) if b["uri"].startswith("data:") else path.with_name(b["uri"]).read_bytes() for b in d["buffers"]]

    def values(n):
        a = d["accessors"][n]
        v, kind, width = d["bufferViews"][a["bufferView"]], np.dtype(TYPES[a["componentType"]]), WIDTHS[a["type"]]
        start, step = v.get("byteOffset", 0) + a.get("byteOffset", 0), v.get("byteStride") or kind.itemsize * width
        rows = np.ndarray((a["count"], width), kind, blobs[v["buffer"]], start, (step, kind.itemsize))
        return rows.copy()

    def picture(info):
        if not info:
            return None
        image = d["images"][d["textures"][info["index"]]["source"]]
        if "uri" not in image or image["uri"].startswith("data:"):
            raise SystemExit(f"landcoverer: {path.name}: save the model with its textures as separate files")
        return path.parent / image["uri"].replace("%20", " ")

    materials = []
    for m in d.get("materials", []):
        p = m.get("pbrMetallicRoughness", {})
        materials.append(Material(m.get("name", "material").replace("__tile_export", ""), picture(p.get("baseColorTexture")), tuple(p.get("baseColorFactor", (1, 1, 1, 1))),
                                  p.get("roughnessFactor", 1.0), p.get("metallicFactor", 1.0) if "metallicRoughnessTexture" not in p else 0.0,
                                  m.get("alphaMode", "OPAQUE") != "OPAQUE", m.get("doubleSided", False), picture(m.get("normalTexture")), m.get("alphaCutoff", 0.5)))
    out = Model(path.stem)
    for p in d["meshes"][0]["primitives"]:
        a, xyz = p["attributes"], values(p["attributes"]["POSITION"])
        out.parts.append(Part(materials[p["material"]] if "material" in p else Material("plain"), xyz, values(a["NORMAL"]) if "NORMAL" in a else np.tile([0, 1, 0], (len(xyz), 1)).astype("f4"),
                              values(a["TEXCOORD_0"]) if "TEXCOORD_0" in a else np.zeros((len(xyz), 2), "f4"), values(p["indices"]).ravel().astype("u4")))
    return out


def box_of(path):
    """Lowest and highest corner of a model, from the file's header only."""
    path = Path(path)
    raw = path.read_bytes()
    d = json.loads(raw[20:20 + struct.unpack_from("<I", raw, 12)[0]] if raw[:4] == b"glTF" else raw)
    a = [d["accessors"][p["attributes"]["POSITION"]] for p in d["meshes"][0]["primitives"]]
    return np.min([v["min"] for v in a], 0), np.max([v["max"] for v in a], 0)


def write(path, models, nodes=None, pictures="textures", binary=False):
    """Writes models. `nodes` is a list of (name, model number, 4 x 4 matrix or None); without it each model is one node.

    Pictures are copied to the folder `pictures` beside the file, or packed into a .glb.
    Returns the smallest box around everything: [x0, y0, z0, x1, y1, z1].
    """
    path = Path(path)
    d = dict(asset=dict(version="2.0", generator="landcoverer"), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], accessors=[], bufferViews=[],
             textures=[], images=[], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)], buffers=[])
    blob, known, images = bytearray(), {}, {}

    def view(raw, target=None):
        while len(blob) % 4:
            blob.append(0)
        d["bufferViews"].append(dict(buffer=0, byteOffset=len(blob), byteLength=len(raw), **({"target": target} if target else {})))
        blob.extend(raw)
        return len(d["bufferViews"]) - 1

    def accessor(a, kind, target, limits=False):
        a = np.ascontiguousarray(a, TYPES[kind])
        entry = dict(bufferView=view(a.tobytes(), target), componentType=kind, count=len(a), type={1: "SCALAR", 2: "VEC2", 3: "VEC3"}[a.shape[1] if a.ndim > 1 else 1])
        if limits:
            entry.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        d["accessors"].append(entry)
        return len(d["accessors"]) - 1

    def texture(file):
        if file not in images:
            if binary:
                kind = "image/png" if file.suffix.lower() == ".png" else "image/jpeg"
                d["images"].append(dict(bufferView=view(file.read_bytes()), mimeType=kind, name=file.stem))
            else:
                goal = path.parent / pictures / file.name
                if not goal.exists() or goal.stat().st_size != file.stat().st_size:
                    goal.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(file, goal)
                d["images"].append(dict(uri=f"{pictures}/{file.name}"))
            d["textures"].append(dict(sampler=0, source=len(d["images"]) - 1))
            images[file] = len(d["textures"]) - 1
        return dict(index=images[file])

    def material(m):
        key = m.name, m.picture, m.colour
        if key not in known:
            look = dict(baseColorFactor=[float(v) for v in m.colour], roughnessFactor=m.roughness, metallicFactor=m.metallic)
            if m.picture:
                look["baseColorTexture"] = texture(m.picture)
            entry = dict(name=m.name, pbrMetallicRoughness=look)
            if m.normal:
                entry["normalTexture"] = texture(m.normal)
            if m.cutout:
                entry.update(alphaMode="MASK", alphaCutoff=m.cutoff)
            if m.both_sides:
                entry["doubleSided"] = True
            d["materials"].append(entry)
            known[key] = len(d["materials"]) - 1
        return known[key]

    for model in models:
        parts = []
        for p in model.parts:
            small = len(p.positions) < 65536
            parts.append(dict(attributes=dict(POSITION=accessor(p.positions, 5126, 34962, True), NORMAL=accessor(p.normals, 5126, 34962), TEXCOORD_0=accessor(p.uv, 5126, 34962)),
                              indices=accessor(p.index, 5123 if small else 5125, 34963), material=material(p.material)))
        d["meshes"].append(dict(name=model.name, primitives=parts))
    lo, hi = [], []
    for name, n, matrix in nodes or [(m.name, i, None) for i, m in enumerate(models)]:
        entry = dict(mesh=n, name=name)
        a, b = models[n].bounds
        corners = np.array([[x, y, z, 1] for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])], float)
        if matrix is not None:
            entry["matrix"] = [round(float(v), 6) for v in np.asarray(matrix).T.ravel()]
            corners = corners @ np.asarray(matrix).T
        lo.append(corners[:, :3].min(0)), hi.append(corners[:, :3].max(0))
        d["nodes"].append(entry)
        d["scenes"][0]["nodes"].append(len(d["nodes"]) - 1)
    d["buffers"] = [dict(byteLength=len(blob))]
    d = {k: v for k, v in d.items() if v != []}
    if not images:
        d.pop("samplers")
    path.parent.mkdir(parents=True, exist_ok=True)
    if binary:
        text = json.dumps(d, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 4)
        blob.extend(b"\0" * (-len(blob) % 4))
        path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)) + struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(blob), b"BIN\0") + blob)
    else:
        d["buffers"][0]["uri"] = path.with_suffix(".bin").name
        path.with_suffix(".bin").write_bytes(blob)
        path.write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")
    return [round(float(v), 3) for v in (*np.min(lo, 0), *np.max(hi, 0))]
