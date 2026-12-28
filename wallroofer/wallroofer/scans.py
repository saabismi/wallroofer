"""Scans and own models that cover generated buildings: the viewer hides those buildings while the model shows."""
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import shapely

log = logging.getLogger("wallroofer")
SWAP, REVIEW = 0.5, 0.1             # share of a footprint inside a model: goes with it; is mentioned in the log


class Scan:
    """What one entry of models.json covers, in map coordinates."""

    def __init__(self, name, entry):
        self.name, self.entry = name, entry
        area = entry["footprint"]
        cell, nudge = float(area["cell"]), entry.get("nudge") or [0, 0, 0]
        x, y = float(area["origin_e"]) + nudge[0], float(area["origin_n"]) + nudge[1]
        runs = np.array([(a, j, b, j + 1) for j, row in area["rows"] for a, b in row], float) * cell + (x, y, x, y)
        self.shape = shapely.union_all(shapely.box(*runs.T))
        x0, y0, x1, y1 = self.shape.bounds
        self.middle = np.array([(x0 + x1) / 2, (y0 + y1) / 2])

    @property
    def file(self):
        return "swap_{}_buildings".format(re.sub(r"[^A-Za-z0-9_-]+", "_", self.name).strip("_") or "unnamed")


def read(path, origin):
    """The scans of a models.json. Its map origin has to be the one the tiles use."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    crs = data.get("crs", {})
    if not np.allclose([crs.get("origin_e", np.nan), crs.get("origin_n", np.nan)], origin, atol=1e-6):
        sys.exit(f"wallroofer: the origin in {path} is not the map origin of the tiles ({origin[0]:g}, {origin[1]:g})")
    found = {}
    for name, entry in data.get("models", {}).items():
        if entry.get("footprint", {}).get("rows"):
            found[name] = Scan(name, entry)
        else:
            log.warning("%s: %s has no footprint, so it hides no buildings", path, name)
    return found


def earlier(path):
    """Entries of the own models from the previous run, or nothing. Hand-made changes in them are kept."""
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("models", {})
    except (OSError, ValueError):
        return {}


def covered(shapes, ids, scans):
    """{index of the footprint: name of the model that covers most of it}."""
    out = {}
    for name, scan in scans.items():
        for i in shapely.STRtree(shapes).query(scan.shape, predicate="intersects"):
            share = shapes[i].intersection(scan.shape).area / shapes[i].area
            if share >= SWAP:
                if share > out.get(i, ("", 0))[1]:
                    out[i] = name, share
            elif share >= REVIEW:
                log.info("building %s is only %.0f%% inside %s and stays visible with it", ids[i], 100 * share, name)
    return {int(i): name for i, (name, _) in out.items()}
