"""Write walls, styles and other details that were read from photos into the building files.

    python wallroofer/tools/photo_looks.py looks.json buildings-folder [--write]

looks.json is a list of buildings: "id", "materials_from" (which photos), and any of "style", "overrides", "areas" and "roofs",
with the same meaning as in a building file. What the file already has is kept, such as the roof material read from an
orthophoto. A building that somebody has changed by hand is left alone, unless its entry says "replace": true: then the entry
becomes the whole file. Without --write it only tells what it would do.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wallroofer import cli, site  # noqa: E402


def merge(spec, look):
    """The building file with the look added, or None if the file is somebody's own."""
    look = dict(look)
    if look.pop("replace", False):
        return look
    if site.by_hand(spec):
        return None
    out = dict(spec, **{k: v for k, v in look.items() if k != "overrides"})
    out["overrides"] = {**spec.get("overrides", {}), **look.get("overrides", {})}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("looks", type=Path), p.add_argument("buildings", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    files, kept = {}, []
    for look in json.loads(a.looks.read_text(encoding="utf-8")):
        file = a.buildings / f"{look['id']}.json"
        spec = json.loads(file.read_text(encoding="utf-8")) if file.exists() else dict(id=look["id"], style=None, overrides={})
        new = merge(spec, look)
        if new is None:
            kept.append(look["id"])
        elif new != spec:
            files[file] = json.dumps(new, indent=1, ensure_ascii=False)
    if a.write:
        a.buildings.mkdir(parents=True, exist_ok=True)
        cli.save(files)
    print(f"{len(files)} files {'written' if a.write else 'would change; add --write'}, {len(kept)} left as they are because they were changed by hand")
    if kept:
        print("  " + ", ".join(kept))


if __name__ == "__main__":
    main()
