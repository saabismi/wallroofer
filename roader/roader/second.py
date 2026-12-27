"""The other half of a divided street that the map draws as one line: found where a crossing goes on beyond the measured road."""
from dataclasses import replace

import numpy as np
import shapely
from scipy import ndimage

from . import marks, shapes
from .edges import runs, steady
from .islands import band

REACH = 18.0            # metres beyond the edge of the road where the crossing may go on
STEP = 0.2              # metres between samples across the road
CLEAR = 6.0             # contrast of the stripes over PART metres that is enough
PART = 2.5
FAR = 70                # metres along the road that the other half is followed, at most
NARROW, WIDE = 2.7, 8.0 # metres, widths a carriageway can have
MEDIAN = 1.0            # metres of the narrowest median
WIDEST = 9.0            # metres of the widest median


def goes_on(chain, detail, x):
    """Stripes in line with a crossing, beyond the edges of its road: (first, last, phase, side, metres further along) or None."""
    e, n, best = chain.edges, len(chain), None
    k = int(round(np.clip(x.at, 0, n - 1)))
    for side, edge in ((1, max(e.shift[k] + e.lane[0, k], x.parts[-1][1])), (-1, max(e.lane[1, k] - e.shift[k], -x.parts[0][0]))):
        across = np.arange(0, REACH + 3, marks.ACROSS) + edge - 2
        along = np.arange(-6, 6.1, 0.5)
        at = x.at + along[:, None] + x.skew * side * across[None]
        if at.min() < 0 or at.max() > n - 1:
            at = np.clip(at, 0, n - 1)
        grey = ndimage.uniform_filter1d(detail.sample(detail.sharp()[0], marks.place(chain, at, np.broadcast_to(side * across, at.shape))), 3, axis=0)
        power = marks.rhythm(grey, 2 * marks.STRIPE) - 0.5 * (marks.rhythm(grey, 0.65) + marks.rhythm(grey, 1.6))
        power = ndimage.uniform_filter1d(np.clip(power, -5, 25), 5, axis=0)
        score = ndimage.uniform_filter1d(power, int(PART / marks.ACROSS), axis=1, mode="constant")
        score[:, across < edge + MEDIAN + PART / 2] = 0
        r, c = np.unravel_index(score.argmax(), score.shape)
        if score[r, c] < CLEAR or best and score[r, c] < best[0]:
            continue
        a, b = next(((a, b) for a, b in runs(ndimage.binary_closing(power[r] > 3, np.ones(9))) if a <= c < b), (c, c + 1))
        if across[a] < edge + 0.6:                                   # the same stripes, not a second row after a median
            continue
        level, u = grey[r, a:b], side * across[a:b]
        turn = np.angle((level - level.mean()) @ np.exp(-1j * np.pi * u / marks.STRIPE))
        best = score[r, c], *sorted((float(u[0]), float(u[-1]))), float(-turn * marks.STRIPE / np.pi), side, float(along[r])
    return best and best[1:]


def follow(chain, photo, k, near, far, side):
    """The carriageway that passes station k between two distances from the line, and the grass before it, station by station.

    Returns stations and its near and far edge, in metres to that side.
    """
    e = chain.edges
    own = e.shift + e.lane[0] if side > 0 else e.lane[1] - e.shift
    x = np.arange(0, far + 6, STEP)
    hard = lambda i: photo.sample(photo.hard, marks.place(chain, i + np.arange(-1, 2)[:, None], np.broadcast_to(side * x, (3, len(x))))).mean(0)
    dark = lambda i: photo.sample(photo.shade, marks.place(chain, float(i), side * x))
    width, rows = far - near, {}
    for way in (1, -1):
        a, b = near, far
        for i in range(k if way > 0 else k - 1, min(k + FAR, len(chain) - 1) if way > 0 else max(k - FAR, 0), way):
            h = ndimage.uniform_filter1d(hard(i), 3)
            hidden = dark(i) > 0.5
            step = np.flatnonzero((h[1:] > 0) & (h[:-1] <= 0) & ~hidden[1:])
            step = x[step][np.abs(x[step] - a) < 1.0] if len(step) else step
            a += np.clip((step[np.abs(step - a).argmin()] - a) if len(step) else 0, -0.35, 0.35)
            drop = np.flatnonzero((h[1:] <= 0) & (h[:-1] > 0) & ~hidden[1:])
            drop = x[drop][np.abs(x[drop] - b) < 1.0] if len(drop) else drop
            b += np.clip((drop[np.abs(drop - b).argmin()] - b) if len(drop) else 0, -0.35, 0.35)
            b = np.clip(b, a + max(NARROW, width - 1.5), a + min(WIDE, width + 1.0))
            soft = (h <= 0) & (x < a - 0.1)
            first = a
            for u in x[::-1][x[::-1] < a]:
                if not soft[int(round(u / STEP))] and u < a - 0.6:
                    break
                first = u
            inside = (x > a) & (x < b) & ~hidden
            if inside.any() and (h[inside] > 0).mean() < 0.5 or a - first < 0.4 and a < own[i] + 0.8:
                break
            rows[i] = a, b
    i = np.array(sorted(rows))
    return (i, *np.array([rows[k] for k in i]).T) if len(i) > 12 else None


def halves(roads, detail, found, lanes):
    """Other halves of divided streets: areas to add to the lanes, medians included, and all crossings with those found here."""
    more, out = [], []
    cars = [(n, c) for n, c in enumerate(roads.chains) if c.kind == "car"]
    lines = shapely.STRtree([shapely.linestrings(c.xy) for _, c in cars]) if cars else None
    for x in found:
        c = roads.chains[x.chain]
        new = goes_on(c, detail, x) if x.source == "photo" else None
        if new:
            first, last, phase, side, shift = new
            centre = marks.place(c, x.at + x.skew * (first + last) / 2, (first + last) / 2)
            others = [cars[i][0] for i in lines.query(shapely.Point(centre), predicate="dwithin", distance=6)]
            ok = all(n == x.chain for n in others) and last - first > NARROW + 0.5 and min(abs(first), abs(last)) - max(side * p for q in x.parts for p in q[:2]) < WIDEST and not lanes.contains(shapely.Point(centre))
            near, far = sorted((abs(first), abs(last)))
            got = follow(c, roads.photo, int(round(np.clip(x.at + x.skew * (first + last) / 2, 0, len(c) - 1))), near - 0.3, max(far + 0.3, near + NARROW), side) if ok else None
            if got:
                i, a, b = got
                a, b = (steady(v, 9, 3) for v in (a, b))
                whole = np.ones(len(i) - 1, bool)
                line = c.edges.shift[i] * side
                more.append(band(c, i, side * np.minimum(line, a), side * b, whole))
                out.append(replace(x, at=x.at + shift, parts=[(first, last, phase)]))
        out.append(x)
    return shapes.polygons(shapely.union_all(more)) if more else shapely.Polygon(), out
