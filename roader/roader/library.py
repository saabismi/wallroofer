"""Styles, surfaces and textures. Everything is looked up when a tile is built, so an edit reaches all roads."""
import copy
import json
from pathlib import Path


class Library:
    def __init__(self, folder):
        self.dir = Path(folder)
        read = lambda p: json.loads(p.read_text(encoding="utf-8"))
        self.materials = read(self.dir / "textures" / "materials.json")
        self.styles = {p.stem: read(p) for p in sorted((self.dir / "styles").glob("*.json"))}
        self.by_class = {str(c): name for name, s in self.styles.items() for c in s.get("classes", [])}

    def texture(self, name):
        """Your own texture if there is one, else the generated one."""
        for folder in ("human", "generated"):
            p = self.dir / "textures" / folder / f"{name}.png"
            if p.exists():
                return p
        raise FileNotFoundError(f"no texture {name}.png in {self.dir / 'textures'}")

    def style(self, name, overrides):
        """A style with the changes of one road, such as {"width": 7, "underpass.shape": "rectangular"}."""
        if name not in self.styles:
            raise ValueError(f"there is no style {name}; the styles are {', '.join(self.styles)}")
        s = copy.deepcopy(self.styles[name])
        for key, value in overrides.items():
            at, *path = [s] + key.split(".")
            for k in path[:-1]:
                at = at.setdefault(k, {})
            at[path[-1]] = value
        for surface in (s.get("surface"), s.get("sidewalk", {}).get("surface"), s.get("kerb", {}).get("surface")):
            if surface not in (None, "from photo") and surface not in self.materials:
                raise ValueError(f"there is no surface {surface}; the surfaces are {', '.join(self.materials)}")
        return s
