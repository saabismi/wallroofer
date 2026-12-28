"""The plant models, materials and ground textures, and which file each one comes from."""
import json
import logging
import shutil
from pathlib import Path

import numpy as np

from . import gltf

log = logging.getLogger("landcoverer")
MODELS, PICTURES = (".gltf", ".glb"), (".png", ".jpg", ".jpeg")


def first(folder, name, endings):
    return next((f for e in endings if (f := folder / f"{name}{e}").exists()), None)


class Library:
    """`human` files win over everything, then come the viewer's own models, then the generated ones."""

    def __init__(self, folder, viewer_species=None, viewer_path="res://tiles/species/"):
        self.dir, self.viewer, self.viewer_path = Path(folder), Path(viewer_species) if viewer_species else None, viewer_path.rstrip("/") + "/"
        load = lambda n: json.loads((self.dir / f"{n}.json").read_text(encoding="utf-8"))
        self.species, self.looks, self.ground = load("species"), load("materials"), load("ground")
        self.materials, self.sizes, self.used = {}, {}, {}

    def picture(self, name):
        for kind in ("human", "generated"):
            f = first(self.dir / "textures" / kind, name, PICTURES)
            if f:
                return f
        raise SystemExit(f"landcoverer: no picture {name} in {self.dir / 'textures'}")

    def material(self, name):
        if name not in self.materials:
            if name not in self.looks:
                raise SystemExit(f"landcoverer: there is no material {name} in materials.json")
            v = self.looks[name]
            self.materials[name] = gltf.Material(name, self.picture(v["picture"]) if "picture" in v else None, (*v.get("colour", (1, 1, 1)), 1.0),
                                                 v.get("roughness", 1.0), 0.0, v.get("cutout", False), v.get("both_sides", False))
        return self.materials[name], self.looks[name].get("width_m", 1.0)

    def models(self, species):
        """[(name in the tiles, file, whether it is the viewer's own)] for a species; one of them is picked for each plant."""
        if species not in self.species:
            raise SystemExit(f"landcoverer: there is no species {species} in species.json")
        if species not in self.used:
            human = self.dir / "models" / "human"
            files = [f for f in [first(human, species, MODELS), *(first(human, f"{species}_{i}", MODELS) for i in range(1, 10))] if f]
            found = [(f.stem, f, False) for f in files]
            if not found and self.viewer:
                found = [(n, f, True) for n in self.species[species].get("viewer", ()) if (f := first(self.viewer, n, MODELS))]
            if not found:
                f = first(self.dir / "models" / "generated", species, MODELS)
                found = [(species, f, False)] if f else []
            if not found:
                raise SystemExit(f"landcoverer: no model for {species}; put {species}.gltf in {human}, or set viewer-species in the config")
            self.used[species] = found
        return self.used[species]

    def size(self, file):
        """Height and crown radius of a model in metres."""
        if file not in self.sizes:
            lo, hi = gltf.box_of(file)
            self.sizes[file] = float(hi[1]), float(np.mean((hi[0] - lo[0], hi[2] - lo[2])) / 2)
        return self.sizes[file]

    def publish(self, folder):
        """Copies the models that are not the viewer's own, and the ground textures. Returns what the manifest says about them."""
        species = {}
        for models in self.used.values():
            for name, file, own in models:
                if own:
                    species[name] = self.viewer_path + file.name
                    continue
                goal = folder / "species"
                goal.mkdir(exist_ok=True)
                d = [file]
                if file.suffix == ".gltf":
                    text = json.loads(file.read_text(encoding="utf-8"))
                    d += [file.parent / v["uri"] for v in (*text.get("buffers", ()), *text.get("images", ())) if not v.get("uri", "data:").startswith("data:")]
                for f in d:
                    to = goal / f.relative_to(file.parent)
                    to.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(f, to)
                species[name] = f"species/{file.name}"
        slots = {}
        for v in self.ground.values():
            if "picture" in v:
                f = self.picture(v["picture"])
                (folder / "ground").mkdir(exist_ok=True)
                shutil.copyfile(f, folder / "ground" / f.name)
                slots[str(v["slot"])] = f"ground/{f.name}"
        return species, slots
