"""Write walls, styles and other details that were read from photos into the building files.

    python wallroofer/tools/photo_looks.py looks.json buildings-folder [--write]

looks.json is a list of buildings: "id", "materials_from" (which photos), and any of "style", "overrides", "areas" and "roofs",
with the same meaning as in a building file. What the file already has is kept, such as the roof material read from an
orthophoto. Buildings with the same "roof_like" are twins: grey and brown roofs are hard to tell apart in the orthophoto,
so all the twins with one of those get the most common of them. A building that somebody has changed by hand is left alone, unless its entry says "replace": true: then the entry
becomes the whole file. Without --write it only tells what it would do.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wallroofer import cli, site  # noqa: E402


ROOF = "parts.0.roof.material", "parts.0.roof.sloped_material"
DULL = {f"{kind}_{shade}" for kind in ("felt", "gravel", "tile", "metal", "membrane") for shade in ("black", "grey", "brown", "dark", "dark_grey")}


def same_roofs(files, groups):
    """Give twins with grey or brown roofs the most common pair of roof materials among them."""
    for members in groups.values():
        found = {f: tuple(files[f].get("overrides", {}).get(k) for k in ROOF) for f in members}
        found = {f: m for f, m in found.items() if all(m) and set(m) <= DULL}
        if len(found) > 1:
            count = Counter(sorted(found.values()))
            for f in found:
                files[f]["overrides"].update(zip(ROOF, count.most_common(1)[0][0]))


def merge(spec, look):
    """The building file with the look added, or None if the file is somebody's own."""
    look = {k: v for k, v in look.items() if k != "roof_like"}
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
    files, old, groups, kept = {}, {}, {}, []
    for look in json.loads(a.looks.read_text(encoding="utf-8")):
        file = a.buildings / f"{look['id']}.json"
        spec = json.loads(file.read_text(encoding="utf-8")) if file.exists() else dict(id=look["id"], style=None, overrides={})
        new = merge(spec, look)
        if new is None:
            kept.append(look["id"])
            continue
        files[file], old[file] = new, json.dumps(spec, indent=1, ensure_ascii=False)
        if "roof_like" in look:
            groups.setdefault(look["roof_like"], []).append(file)
    same_roofs(files, groups)
    files = {f: json.dumps(new, indent=1, ensure_ascii=False) for f, new in files.items()}
    files = {f: text for f, text in files.items() if text != old[f]}
    if a.write:
        a.buildings.mkdir(parents=True, exist_ok=True)
        cli.save(files)
    print(f"{len(files)} files {'written' if a.write else 'would change; add --write'}, {len(kept)} left as they are because they were changed by hand")
    if kept:
        print("  " + ", ".join(kept))


if __name__ == "__main__":
    main()
