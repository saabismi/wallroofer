"""Write glTF tiles that share one texture folder."""
import json
import os

import numpy as np

TEXTURES = "roader_textures"          # a name of its own, so it never overwrites textures of the viewer


def save(files):
    """Write {path: bytes or text}. An interrupted run leaves the old file or the new one, never half of one."""
    ready = []
    for path, data in files.items():
        new = path.with_name(f"{path.name}.new")
        new.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
        ready.append((new, path))
    for new, path in ready:
        os.replace(new, path)


def write(path, name, mesh, library, middle, uv=None):
    """One node with one primitive per material; positions relative to `middle`, y up. Returns the bounds.

    uv: function that gives the texture position of map points, for surfaces that use a map over the whole area.
    """
    blob, doc = bytearray(), dict(
        asset=dict(version="2.0", generator="roader"), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(name=name, mesh=0)],
        accessors=[], bufferViews=[], materials=[], textures=[], images=[], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)])

    def accessor(array, kind, component, target, bounds=False):
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(blob), byteLength=array.nbytes, target=target))
        blob.extend(array.tobytes())
        a = dict(bufferView=len(doc["bufferViews"]) - 1, componentType=component, count=len(array), type=kind)
        if bounds:
            a.update(min=array.min(0).tolist(), max=array.max(0).tolist())
        doc["accessors"].append(a)
        return len(doc["accessors"]) - 1

    prims, low, high = [], [], []
    y_up = lambda v: np.column_stack((v[:, 0], v[:, 2], -v[:, 1])).astype("<f4")
    textures = path.parent / TEXTURES
    textures.mkdir(parents=True, exist_ok=True)
    for material in sorted(mesh.parts):
        info = library.materials[material]
        p, n, t = (np.concatenate([part[k] for part in mesh.parts[material]]) for k in range(3))
        size = np.array((info["width_m"], info["height_m"]), float)
        t = uv(p[:, :2]) if uv else t / size - np.floor(np.array(middle) / size)
        rows = np.round(np.column_stack((p - (*middle, 0), n, t)), 5)
        rows, index = np.unique(rows, axis=0, return_inverse=True)
        position = y_up(rows[:, :3])
        t = rows[:, 6:] if uv else rows[:, 6:] * (1, -1)
        prims.append(dict(attributes=dict(POSITION=accessor(position, "VEC3", 5126, 34962, True),
                                          NORMAL=accessor(y_up(rows[:, 3:6]), "VEC3", 5126, 34962),
                                          TEXCOORD_0=accessor(t.astype("<f4"), "VEC2", 5126, 34962)),
                          indices=accessor(index.reshape(-1).astype("<u4"), "SCALAR", 5125, 34963), material=len(doc["materials"])))
        look = dict(metallicFactor=0, roughnessFactor=info.get("roughness", 0.9))
        if uv:
            look["baseColorFactor"] = [0.16, 0.22, 0.09, 1]         # the viewer puts its own terrain material here
        else:
            save({textures / f"{material}.png": library.texture(material).read_bytes()})
            doc["images"].append(dict(uri=f"{TEXTURES}/{material}.png", name=material))
            doc["textures"].append(dict(sampler=0, source=len(doc["images"]) - 1))
            look["baseColorTexture"] = dict(index=len(doc["textures"]) - 1)
        doc["materials"].append(dict(name=material, pbrMetallicRoughness=look))
        low.append(position.min(0))
        high.append(position.max(0))
    doc["meshes"] = [dict(name=name, primitives=prims)]
    doc["buffers"] = [dict(byteLength=len(blob), uri=path.with_suffix(".bin").name)]
    save({path.with_suffix(".bin"): bytes(blob), path: json.dumps({k: v for k, v in doc.items() if v != []}, separators=(",", ":"))})
    return [round(float(v), 2) for v in (*np.min(low, 0), *np.max(high, 0))]
