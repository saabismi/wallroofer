#!/usr/bin/env python3
"""Write one glTF model per style, to see what an edited style looks like.

Usage: python make_examples.py OUTPUT_DIR [STYLE ...]
"""
import sys
from pathlib import Path

import wallroofer
from wallroofer.geometry import Library, Mesh, Part
from wallroofer.gltf import Gltf


def main():
    out, only = Path(sys.argv[1]), sys.argv[2:]
    library = Library(Path(wallroofer.__file__).parent / "data")
    for name, style in library.styles.items():
        if only and not any(name.startswith(o) for o in only):
            continue
        mesh = Mesh()
        for part in style["parts"]:
            Part(part, mesh, [], library).build()
        doc = Gltf(library)
        doc.add_mesh(f"{name}-col", mesh)
        doc.write(out / f"{name}.gltf")
        print(out / f"{name}.gltf")


if __name__ == "__main__":
    main()
