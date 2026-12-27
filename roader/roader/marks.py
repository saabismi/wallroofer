"""What is painted on the roads: zebra crossings and lines, found in a sharp photo and completed with the Finnish rules of 2004.

The rules are from the Finnish Road Administration's guideline Tiemerkinnät (TIEH 2000005-04, in force from 1 March 2004).
"""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import rasterio
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree

from . import shapes
from .edges import best_path, bridge_gaps, runs, steady

ACROSS, ALONG = 0.1, 0.25           # metres between samples of an unrolled road
PIXEL = 0.3                         # metres; a coarser photo can't show the stripes of a crossing
STRIPE = 0.5                        # metres, width of a stripe and of the gap after it
CROSSING = 2.5                      # metres, shortest stripes
LONGEST = 7.5                       # metres; longer stripes are something else
FOUND = 3.5                         # contrast of the stripes, of 255, that makes a crossing
NARROW = 5.7                        # metres; a narrower road gets no centre line
TOWN = dict(dash=(1.0, 3.0), solid=20.0)           # up to 50 km/h in built-up areas
OPEN = dict(dash=(3.0, 9.0), solid=60.0)           # elsewhere
PART, WORN = 3.0, 0.5               # metres of clear stripes that are enough for a crossing, and how much they count then
LINE = 0.1                          # metres, width of all lines
VISIBLE = 2.6                       # how much brighter than the road beside it a line must be on average, of 255
UNSURE = 1.8                        # how much clearer than that on a small street, which may have no lines at all
DASHED = 0.62                       # share of a line that is painted, from which it is a solid line
LANE = 3.5                          # metres, usual width of a lane
TWIN = 38                           # metres to the other carriageway of the same road, at most
PAIR = 9                            # metres between two road lines on the same pavement, at most
APART = 2.4                         # metres between two lines, at least: no lane is narrower
STUB = 60                           # metres; a dead end shorter than this gets no centre line by the rules
SHORTEST = 8                        # metres of a line that is worth painting
CLEAR = 0.5                         # metres kept free before a crossing


class Detail:
    """Brightness in sharp photos. The first is the most trusted, the others help where it shows nothing."""

    def __init__(self, paths):
        self.layers = [self.read(Path(p)) for p in paths]

    @staticmethod
    def read(path):
        """One photo: a file, or a folder with the map sheets (.tif) of the same photo."""
        files = sorted(path.glob("*.tif")) if path.is_dir() else [path]
        if not files:
            raise ValueError(f"{path}: no .tif files in this folder")
        infos = []
        for file in files:
            with rasterio.open(file) as src:
                infos.append((src.bounds, src.transform))
        first = infos[0][1]
        x0, y1 = min(b.left for b, _ in infos), max(b.top for b, _ in infos)
        shape = round((y1 - min(b.bottom for b, _ in infos)) / -first.e), round((max(b.right for b, _ in infos) - x0) / first.a)
        grey = np.zeros(shape, "u1")
        for file, (b, t) in zip(files, infos):
            if abs(t.a - first.a) > 1e-3 * first.a:
                raise ValueError(f"{file}: the sheets of one photo must have the same pixel size")
            r, c = round((y1 - b.top) / -first.e), round((b.left - x0) / first.a)
            with rasterio.open(file) as src:
                bands = [1, 2, 3] if src.count >= 3 else [1]
                for top in range(0, src.height, 1024):
                    w = rasterio.windows.Window(0, top, src.width, min(1024, src.height - top))
                    part = grey[r + top:r + top + w.height, c:c + src.width]
                    part[:] = (src.read(bands, window=w).astype("u2").sum(0) // len(bands))[:part.shape[0], :part.shape[1]]
        return grey, ~rasterio.Affine(first.a, 0, x0, 0, first.e, y1), max(first.a, -first.e), str(path)

    def sharp(self):
        return [k for k, (_, _, pixel, _) in enumerate(self.layers) if pixel <= PIXEL]

    def sample(self, k, xy):
        grey, inverse, _, _ = self.layers[k]
        c, r = inverse * (xy[..., 0], xy[..., 1])
        return ndimage.map_coordinates(grey, (r - 0.5, c - 0.5), output="f4", order=1, mode="constant", cval=0)


class Strip:
    """A road laid out straight: rows are places along it, columns are metres to the left of its map line."""

    def __init__(self, chain, detail, layer, step=ALONG):
        n, self.chain = len(chain), chain
        self.at = np.arange(0, n - 1 + 1e-9, step)
        e = chain.edges
        shift, left, right = (np.interp(self.at, np.arange(n), v) for v in (e.shift, e.lane[0], e.lane[1]))
        self.low, self.high = shift - right, shift + left
        self.across = np.arange(self.low.min() - 1, self.high.max() + 1, ACROSS)
        xy, side = station(chain, self.at)
        self.grey = detail.sample(layer, xy[:, None] + side[:, None] * self.across[None, :, None])
        self.inside = (self.across > self.low[:, None]) & (self.across < self.high[:, None])


def station(chain, at):
    """Place and direction to the left at a distance along the chain, given in stations."""
    n = np.arange(len(chain))
    xy, side = (np.column_stack([np.interp(at, n, v[:, k]) for k in (0, 1)]) for v in (chain.xy, chain.side))
    return xy, side / np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)


def place(chain, at, across):
    """Map points at a distance along the chain and to its left."""
    at, across = np.broadcast_arrays(np.asarray(at, float), np.asarray(across, float))
    xy, side = station(chain, np.clip(at.ravel(), 0, len(chain) - 1))
    return (xy + side * across.ravel()[:, None]).reshape(*at.shape, 2)


# ---- crossings

@dataclass
class Crossing:
    chain: int
    at: float                       # station where it crosses the map line
    skew: float                     # metres along the road for each metre across
    length: float                   # of the stripes
    parts: list                     # (first, last, phase) in metres across, one for each side of an island
    contrast: float
    source: str


def rhythm(grey, period):
    """How strongly each place shows stripes along the road that repeat after `period` metres across it, and their phase."""
    t = np.arange(-20, 21) * ACROSS
    w = np.exp(-0.5 * (t / 0.9) ** 2)
    w /= w.sum()
    wave = w * np.exp(-2j * np.pi * t / period)
    wave -= w * wave.sum()
    return 2 * np.hypot(ndimage.correlate1d(grey, wave.real, axis=1), ndimage.correlate1d(grey, wave.imag, axis=1))


def crossings(number, chain, detail, layer):
    """Zebra crossings of one road in one photo."""
    if len(chain) < 6:
        return []
    s = Strip(chain, detail, layer, 0.5)
    grey = ndimage.uniform_filter1d(s.grey, 3, axis=0)
    power = rhythm(grey, 2 * STRIPE) - 0.5 * (rhythm(grey, 0.65) + rhythm(grey, 1.6))        # not just anything rough
    core = (s.across > s.low[:, None] + 0.5) & (s.across < s.high[:, None] - 0.5)
    lit = np.where(core, np.clip(power, -5, 25), 0)
    score = lit.sum(1) / np.maximum(core.sum(1), 1)
    some = ndimage.uniform_filter1d(lit, int(PART / ACROSS), axis=1, mode="constant").max(1)      # worn off or hidden on one side
    score = np.maximum(score, WORN * some)
    score = ndimage.uniform_filter1d(np.where(core.sum(1) * ACROSS > 1.5, score, 0), 5)
    out = []
    for k in np.flatnonzero((score == ndimage.maximum_filter1d(score, 17)) & (score > FOUND)):
        a, b = max(0, k - 12), min(len(s.at), k + 13)
        part, at = power[a:b], s.at[a:b]
        on = part > max(4.0, 0.4 * np.percentile(part[score[a:b] > 0.6 * score[k]][:, core[k]], 70))
        on = ndimage.binary_opening(on, np.ones((3, 5)))
        label, n = ndimage.label(on, np.ones((3, 3)))
        near = np.unique(label[max(0, k - a - 6):k - a + 7][:, core[k]])
        on = np.isin(label, near[near > 0])
        column = on.sum(0) >= 4
        column &= s.inside[k]
        if column.sum() * ACROSS < 1.5:
            continue
        middle = np.array([at[on[:, c]].mean() for c in np.flatnonzero(column)])
        x = s.across[column]
        skew, start = np.polyfit(x, middle, 1) if np.ptp(x) > 3 else (0.0, float(np.median(middle)))
        skew = float(np.clip(skew, -1, 1))
        start = float(np.median(middle - skew * x))
        length = float(np.median(on[:, column].sum(0)) * 0.5 - 0.5)
        if length > LONGEST:                                   # two solid lines side by side
            continue
        length = float(np.clip(length, CROSSING, 5.0))
        level = grey[np.clip(np.round((start + skew * s.across) / 0.5).astype(int), 0, len(s.at) - 1), np.arange(len(s.across))]
        parts, whole = [], np.flatnonzero(s.inside[k])
        lit = level > 0.7 * np.median(level[column])
        ends = [whole[0], whole[-1] + 1]                       # to the edges, unless the photo clearly shows bare asphalt there
        first, last = np.flatnonzero(column)[[0, -1]]
        if (first - ends[0]) * ACROSS > 1.2 and lit[ends[0]:first].mean() > 0.6:
            ends[0] = first
        if (ends[1] - last) * ACROSS > 1.2 and lit[last:ends[1]].mean() > 0.6:
            ends[1] = last + 1
        groups = [tuple(ends)]
        whole = np.arange(*ends)
        for i, j in runs(~column[whole[0]:whole[-1] + 1]):
            i, j = i + whole[0], j + whole[0]
            if (j - i) * ACROSS >= 1.2 and column[whole[0]:i].sum() * ACROSS > 1.5 and column[j:whole[-1] + 1].sum() * ACROSS > 1.5:
                last = groups.pop()
                groups += [(last[0], i), (j, last[1])]
        if len(groups) > 2:                                    # several gaps are worn paint, one is an island
            groups = [tuple(ends)]
        for i, j in groups:
            x = s.across[i:j]
            turn = np.angle((level[i:j] - level[i:j].mean()) @ np.exp(-1j * np.pi * x / STRIPE))
            parts.append((float(x[0]), float(x[-1]), float(-turn * STRIPE / np.pi)))
        out.append(Crossing(number, start, skew, length, parts, float(score[k]), "photo" if layer == detail.sharp()[0] else "another photo"))
    return out


def stripes(crossing, chain):
    """The painted stripes as polygons."""
    c, out = crossing, []
    for first, last, phase in c.parts:
        n = np.arange(np.ceil((first - 0.3 - phase) / (2 * STRIPE)), np.floor((last + 0.3 - phase) / (2 * STRIPE)) + 1)
        x = phase + 2 * STRIPE * n[:, None] + np.array((-0.5, 0.5, 0.5, -0.5)) * STRIPE
        along = c.at + c.skew * x + np.array((-0.5, -0.5, 0.5, 0.5)) * c.length
        out += list(shapely.polygons(place(chain, along, x))) if len(n) else []
    return out


def footprint(crossing, chain, more=0.0):
    """The whole area of a crossing."""
    c = crossing
    x = np.array((c.parts[0][0], c.parts[-1][1]))
    at = c.at + c.skew * x
    half = c.length / 2 + more
    return shapely.make_valid(shapely.Polygon(place(chain, np.r_[at - half, at[::-1] + half], np.r_[x, x[::-1]])))


# ---- lines

@dataclass
class Track:
    """A line seen in the photo, station by station."""
    across: np.ndarray
    on: np.ndarray
    share: np.ndarray               # painted share of the length around each station


def bright(grey):
    """How much brighter every place is than what lies on both sides of it: finds narrow lines, not edges."""
    middle, side = ndimage.uniform_filter1d(grey, 3, axis=1), ndimage.uniform_filter1d(grey, 4, axis=1)
    beside = np.maximum(np.roll(side, 6, 1), np.roll(side, -6, 1))
    return np.clip(middle - beside, -15, 30)


def tracks(chain, detail, layer, strict=1.0, most=7):
    """The painted lines of a road, best first."""
    s = Strip(chain, detail, layer)
    each = int(round(1 / ALONG))
    line = bright(s.grey)
    line[:, :7] = line[:, -7:] = -15
    level = ndimage.uniform_filter1d(line, 24 * each + 1, axis=0)
    score = np.where((s.across > s.low[:, None] + 0.1) & (s.across < s.high[:, None] - 0.1), level, -15)[::each][:len(chain)]
    n, out = len(score), []
    for _ in range(most):
        if score.max() < strict * VISIBLE:
            break
        path = best_path(np.maximum(score, -3), 1.5, 2)
        good = score[np.arange(n), path] > strict * VISIBLE
        on = bridge_gaps(good, np.zeros(n, bool), 15, 15, 24)
        if not on.any():
            break
        fine = np.clip(np.round(np.interp(np.arange(len(line)) / each, np.arange(n), path)).astype(int), 1, line.shape[1] - 2)
        value = np.max([line[np.arange(len(line)), fine + k] for k in (-1, 0, 1)], 0)
        value = ndimage.uniform_filter1d(value, 3)
        top = ndimage.percentile_filter(value, 85, 32 * each + 1)
        share = ndimage.uniform_filter1d((value > 0.5 * top).astype(float), 16 * each + 1)[::each][:n]
        out.append(Track(s.across[path], on, share))
        for i in np.flatnonzero(on):
            score[i, max(0, path[i] - 10):path[i] + 11] = -15
        rest = ~on
        for i in np.flatnonzero(rest & good):
            score[i, max(0, path[i] - 3):path[i] + 4] = -15
    return out


# ---- everything together

def all_crossings(roads, detail):
    """Zebra crossings of all roads: seen in a photo, or assumed where a footpath crosses a street that no photo shows."""
    cars = [(n, c) for n, c in enumerate(roads.chains) if c.kind == "car"]
    out, areas = [], []

    def add(new):
        for x in sorted(new, key=lambda x: -x.contrast):
            if roads.level[x.chain][int(round(np.clip(x.at, 0, len(roads.chains[x.chain]) - 1)))] < 0:
                continue
            c, kept = roads.chains[x.chain], []
            for part in x.parts:                                   # two road lines may cross the same stripes, each on its side
                area = footprint(replace(x, parts=[part]), c)
                if not any(a.intersects(area) and a.intersection(area).area > 0.25 * min(a.area, area.area) for a in areas):
                    kept.append((part, area))
            if kept:
                out.append(replace(x, parts=[p for p, _ in kept]))
                areas.extend(a for _, a in kept)

    photo = roads.photo

    def hidden(at):
        """Share of a place that the orthophoto shows only in shade or under trees."""
        return ((photo.sample(photo.shade, at) > 0.5) | (photo.sample(photo.covered.view("u1"), at) > 0)).mean()

    def unseen(x):
        c = roads.chains[x.chain]
        return hidden(place(c, x.at + np.linspace(-2, 2, 5)[:, None], np.linspace(x.parts[0][0], x.parts[-1][1], 15)[None]))

    for k in detail.sharp():                       # a tilted photo smears trees and walls: use it only for what the first can't show
        new = [x for n, c in cars for x in crossings(n, c, detail, k)]
        add(new if k == detail.sharp()[0] else [x for x in new if x.contrast > 2 * FOUND and unseen(x) > 0.3])
    foot = [(n, c) for n, c in enumerate(roads.chains) if c.kind == "foot"]
    tree = shapely.STRtree([shapely.linestrings(c.xy) for _, c in foot]) if foot else None
    new = []
    for n, c in cars if foot else ():
        line = shapely.linestrings(c.xy)
        for i in tree.query(line, predicate="intersects"):
            m, f = foot[i]
            for p in shapely.get_parts(line.intersection(tree.geometries[i])):
                if p.geom_type != "Point":
                    continue
                a, b = (int(np.argmin(np.hypot(*(v.xy - (p.x, p.y)).T))) for v in (c, f))
                if not roads.styles[c.line[a]].get("crossings") or roads.level[n][a] or roads.level[m][b] or not 3 < a < len(c) - 4:
                    continue
                e = c.edges
                ahead, along = np.array((f.side[b][1], -f.side[b][0])), np.array((c.side[a][1], -c.side[a][0]))
                over = float(ahead @ c.side[a])
                reach = int(e.outer[:, a].max() / max(abs(over), 0.2)) + 1
                if abs(over) < 0.6 or b < reach or b > len(f) - 1 - reach:                    # it runs along the road, or ends at it
                    continue
                x = np.linspace(e.shift[a] - e.lane[1, a], e.shift[a] + e.lane[0, a], 15)
                at = place(c, a + np.linspace(-2, 2, 5)[:, None], x[None])
                if hidden(at) > 0.5:
                    new.append(Crossing(n, float(a), float(np.clip(ahead @ along / over, -0.7, 0.7)), 3.0, [(float(x[0]), float(x[-1]), float(x.mean()))], 1.0, "assumed: a footpath crosses here"))
    add(new)
    return out


def free_width(chain, lanes, islands):
    """Lane edges at every station with the islands taken out, whether an island splits the road there, and the middle of that island."""
    e, n = chain.edges, len(chain)
    low, high = e.shift - e.lane[1], e.shift + e.lane[0]
    if islands.is_empty or not shapely.dwithin(islands, shapely.linestrings(chain.xy), 20):
        return low, high, np.zeros(n, bool), np.zeros(n)
    x = np.arange(low.min(), high.max() + 0.2, 0.2)
    at = chain.xy[:, None] + chain.side[:, None] * x[None, :, None]
    taken = shapely.contains_xy(islands, at[..., 0], at[..., 1])
    split, core = np.zeros(n, bool), np.zeros(n)
    for k in np.flatnonzero(taken.any(1)):
        own = (x >= low[k]) & (x <= high[k])
        parts = [(a, b) for a, b in runs(own & ~taken[k]) if (b - a) * 0.2 > 2.2]
        if not parts:
            continue
        a, b = min(parts, key=lambda p: max(x[p[0]], -x[p[1] - 1], 0))                       # the part that holds the map line
        low[k], high[k], split[k] = x[a], x[b - 1], len(parts) > 1
        if split[k]:
            gaps = [(p[1], q[0]) for p, q in zip(parts, parts[1:])]
            i, j = min(gaps, key=lambda g: abs(x[g[0]] + x[g[1] - 1]))
            core[k] = (x[i] + x[j - 1]) / 2
    size = min(9, n // 2 * 2 - 1)
    return (ndimage.median_filter(low, size, mode="nearest"), ndimage.median_filter(high, size, mode="nearest"), split, core) if n > 4 else (low, high, split, core)


def strip(chain, first, last, across, width):
    """Pieces of a painted line between two places, short enough to be flat. `across`: its place at every station."""
    cuts = np.linspace(first, last, max(2, int(np.ceil((last - first) / 2)) + 1))
    x = np.interp(cuts, np.arange(len(chain)), across)
    a, b = place(chain, cuts, x - width / 2), place(chain, cuts, x + width / 2)
    return list(shapely.polygons(np.stack((a[:-1], a[1:], b[1:], b[:-1]), 1)))


def even(value, on, middle, bend=0.05, jump=0.5):
    """The longest set of stretches that can be one line along the road: it may not leap from one painted line to another."""
    off, out = value - middle, np.zeros(len(on), bool)
    parts = []
    for a, b in runs(on):
        cuts = a + 1 + np.flatnonzero(np.abs(np.diff(off[a:b])) > jump)
        parts += [(i, j) for i, j in zip([a, *cuts], [*cuts, b]) if j - i > 4]
    if not parts:
        return out
    at = lambda i, j: float(np.median(off[i:j]))
    best, back = [j - i for i, j in parts], [-1] * len(parts)
    for q, (a, b) in enumerate(parts):
        for p in range(q):
            c, d = parts[p]
            if abs(at(a, min(a + 8, b)) - at(max(d - 8, c), d)) < 0.4 + bend * (a - d) and best[p] + b - a > best[q]:
                best[q], back[q] = best[p] + b - a, p
    q = int(np.argmax(best))
    while q >= 0:
        out[slice(*parts[q])] = True
        q = back[q]
    return out


@dataclass
class Line:
    """A line that may be painted along a stretch of a road."""
    chain: int
    on: np.ndarray
    solid: np.ndarray
    across: np.ndarray
    rule: dict
    colours: tuple
    made: bool                      # by the rules, not seen in the photo
    edge: bool = False
    width: float = LINE
    stop: object = None             # where it may not be painted


def contrast(detail, chain, a, b, across):
    """How much brighter a line is than the road beside it, in the first photo."""
    at = np.arange(a, b - 1 + 1e-9, 0.5)
    x = np.interp(at, np.arange(len(chain)), across)[:, None]
    v = detail.sample(detail.sharp()[0], place(chain, at[:, None], x + np.arange(-3, 4)[None] * 0.2))
    return float(np.mean(v[:, 2:5].max(1) - np.maximum(v[:, :2].mean(1), v[:, 5:].mean(1))))


def chosen(lines, roads, detail, rank):
    """The lines that fit together: the clearest come first, and none crosses another or lies too close to it."""
    parts = []
    for v in lines:
        c = roads.chains[v.chain]
        for a, b in runs(v.on):
            if b - a >= SHORTEST:
                parts.append((v, a, b, 0.0 if v.made else contrast(detail, c, a, b, v.across)))
    if not parts:
        return []
    shape = np.array([shapely.linestrings(place(roads.chains[v.chain], np.arange(a, b), v.across[a:b])) for v, a, b, _ in parts])
    order = sorted(range(len(parts)), key=lambda i: (parts[i][0].made, parts[i][0].edge and parts[i][0].made, rank[parts[i][0].chain] if parts[i][0].made else "", -parts[i][3] * min(parts[i][2] - parts[i][1], 80)))
    tree, taken, out = shapely.STRtree(shape), {}, []
    for i in order:
        v, a, b, _ = parts[i]
        near = [taken[j] for j in tree.query(shape[i], predicate="dwithin", distance=APART) if j in taken]
        c, free = roads.chains[v.chain], v.on[a:b].copy()
        at = shapely.points(place(c, np.arange(a, b), v.across[a:b]))
        if v.stop is not None and not v.stop.is_empty:
            shapely.prepare(v.stop)
            free &= ~shapely.dwithin(v.stop, at, 0.1)
        for line, edge in near:
            crossing = shapely.get_coordinates(shapely.intersection(shape[i], line))
            for p in crossing[:20]:                              # beyond another line it would be on the wrong side
                k = int(np.argmin(shapely.distance(at, shapely.Point(p))))
                if k < len(free) - k:
                    free[:k + 1] = False
                else:
                    free[k:] = False
            free &= shapely.distance(line, at) > (1.6 if edge or v.edge else APART)
        for j, k in runs(free):
            if k - j >= SHORTEST:
                on = np.zeros(len(c), bool)
                on[a + j:a + k] = True
                out.append(replace(v, on=on))
                line = shapely.linestrings(place(c, np.arange(a + j, a + k), v.across[a + j:a + k]))
                taken[i] = (line if i not in taken else shapely.union(taken[i][0], line), v.edge)
    return out


def dashes(chain, on, solid, across, rule, colours, width=LINE):
    """A line along the stretches in `on`: solid where `solid`, else dashed. Returns (colour, polygon)."""
    out, (dash, gap) = [], rule["dash"]
    for a, b in runs(on):
        for whole in (True, False):
            for i, j in runs(solid[a:b] == whole):
                i, j = a + i, min(a + j, b - 1)
                if whole and j - i > 1:
                    out += [(colours[0], p) for p in strip(chain, i, j, across, width)]
                for at in np.arange(i + gap / 2, j - 0.3 * dash, dash + gap) if not whole else ():
                    out += [(colours[1], p) for p in strip(chain, at, min(at + dash, j), across, width)]
    return out


def filled(value, on, other, fade=15):
    """Values where they are known, a smooth change between them, and a slow return to `other` beyond the ends."""
    i = np.arange(len(value))
    if not on.any():
        return other.copy()
    off = np.interp(i, i[on], (value - other)[on])
    away = np.maximum(i[on][0] - i, i - i[on][-1])
    return other + off * np.clip(1 - away / fade, 0, 1)


def carriageways(roads, one_way):
    """Stations where the traffic runs one way: roads with a twin beside them, and the ramps that join such roads."""
    cars = [(n, c) for n, c in enumerate(roads.chains) if c.kind == "car"]
    xy, side = np.vstack([c.xy for _, c in cars]), np.vstack([c.side for _, c in cars])
    owner = np.concatenate([np.full(len(c), n) for n, c in cars])
    big = np.concatenate([[bool(roads.styles[i].get("lines", {}).get("open_road")) for i in c.line] for _, c in cars])
    tree, out = cKDTree(xy[big]) if big.any() else None, {}
    for n, c in cars:
        single = one_way.get(id(c), np.zeros(len(c), bool)).copy()
        if tree is not None and roads.styles[c.line[len(c) // 2]].get("lines", {}).get("open_road"):
            twin = np.zeros(len(c), bool)
            for away in range(6, TWIN, 3):
                for sign in (1, -1):
                    d, i = tree.query(c.xy + sign * away * c.side, distance_upper_bound=2.2)
                    ok = np.isfinite(d)
                    i = np.where(ok, i, 0)
                    twin |= ok & (owner[big][i] != n) & (np.abs(np.einsum("ij,ij->i", side[big][i], c.side)) > 0.94)
            if twin.mean() > 0.3:
                single[:] = True
        out[n] = single
    grown = True
    while grown:                                    # a ramp leaves a one-way road, or another ramp, at a small angle
        grown = False
        for n, c in cars:
            if out[n].all() or not roads.styles[c.line[len(c) // 2]].get("lines", {}).get("open_road"):
                continue
            for k in (0, len(c) - 1):
                for m, o in cars:
                    if m == n or not out[m].all():
                        continue
                    d = np.hypot(*(o.xy - c.xy[k]).T)
                    i = int(d.argmin())
                    j = int(np.clip(k, 8, max(len(c) - 9, 8))) if len(c) > 17 else k
                    if d[i] < 2 and abs(float(o.side[i] @ c.side[min(j, len(c) - 1)])) > 0.85:
                        out[n][:] = grown = True
    return out


def pairs(roads):
    """Roads that share one paved strip with another road line, one for each direction. For each road the distance
    from its line to the middle between the two at every station (not a number where it is alone), and the other road."""
    cars = [(n, c) for n, c in enumerate(roads.chains) if c.kind == "car"]
    xy, side = np.vstack([c.xy for _, c in cars]), np.vstack([c.side for _, c in cars])
    owner = np.concatenate([np.full(len(c), n) for n, c in cars])
    tree, out = cKDTree(xy), {}
    for n, c in cars:
        best, other = np.full(len(c), np.nan), np.full(len(c), -1)
        for away in np.arange(2.0, PAIR + 0.1, 1.0):
            for sign in (1, -1):
                d, i = tree.query(c.xy + sign * away * c.side, distance_upper_bound=0.9)
                i = np.where(np.isfinite(d), i, 0)
                ok = np.isfinite(d) & (owner[i] != n) & (np.abs(np.einsum("ij,ij->i", side[i], c.side)) > 0.97) & np.isnan(best)
                best[ok], other[ok] = sign * away / 2, owner[i][ok]
        long = ndimage.binary_opening(ndimage.binary_closing(np.isfinite(best), np.ones(15)), np.ones(30))
        known = np.isfinite(best)
        if long.any() and known.any():
            i = np.arange(len(c))
            out[n] = np.where(long, ndimage.gaussian_filter1d(np.interp(i, i[known], best[known]), 5, mode="nearest"), np.nan), np.unique(other[known & long])
    return out


class Pieces:
    """A large geometry in parts, to work on only those near a road."""

    def __init__(self, g):
        self.parts = [p for p in shapely.get_parts(g) if not p.is_empty]
        self.tree = shapely.STRtree(self.parts)

    def near(self, place):
        return shapely.union_all([self.parts[i] for i in self.tree.query(place)]) if self.parts else shapely.Polygon()


def paint(roads, detail, lanes, islands, one_way, found):
    """All painted areas: a list of (material, zone, polygon), and rows for the report."""
    cars = [(n, c) for n, c in enumerate(roads.chains) if c.kind == "car"]
    rank = {n: str(roads.classes[c.line[len(c) // 2]]) for n, c in cars}
    zones = {-1: "low", 0: "main", 1: "deck"}
    shapely.prepare(lanes)
    split_by = Pieces(islands)
    out, rows, crossed = [], [], {}
    one_way = carriageways(roads, one_way)
    for x in found:
        c = roads.chains[x.chain]
        zone = zones[int(c.zone[int(round(np.clip(x.at, 0, len(c) - 1)))])]
        kept = 0
        area = footprint(x, c)
        here = shapes.around(lanes, area.buffer(1)) if zone == "main" else None                 # islands are no part of the lanes
        for p in stripes(x, c):
            q = p.intersection(here) if zone == "main" else p
            if q.area > 0.6 * p.area:
                out.append(("marking_white", zone, max(shapely.get_parts(q), key=lambda g: g.area)))
                kept += 1
        crossed.setdefault(x.chain, []).append(area)
        if kept < 4:
            del out[len(out) - kept:]
        else:
            rows.append(("zebra crossing", x.source, round(float(np.clip(0.3 + x.contrast / 15, 0.3, 0.95)), 2), area))
    shared, drawn = pairs(roads), set()
    walks = shapely.union_all([a for v in crossed.values() for a in v]).buffer(CLEAR) if crossed else shapely.Polygon()
    nodes = {}
    for n, c in cars:
        for k, node in c.knots:
            nodes.setdefault(node, []).append((n, k))
    owned = {n: roads.outline(c, roads.pieces(c)) for n, c in cars}
    tree_ids = [n for n, _ in cars]
    tree = shapely.STRtree([owned[n] for n in tree_ids])
    lines_of, source_of, marked = [], {}, Pieces(shapely.union_all([islands.buffer(0.25), walks]))
    for n, c in sorted(cars, key=lambda v: (rank[v[0]], -len(v[1]))):
        style = roads.styles[c.line[len(c) // 2]].get("lines")
        asphalt = np.array([roads.surface[i][0] == "asphalt" for i in range(len(roads.styles))])[c.line]
        if not style or len(c) < 15 or asphalt.mean() < 0.5:
            continue
        rule = OPEN if style.get("open_road") else TOWN
        around = shapely.box(*(c.xy.min(0) - 25), *(c.xy.max(0) + 25))
        low, high, split, core = free_width(c, lanes, split_by.near(around))
        size, middle = high - low, (low + high) / 2
        middle = steady(filled(np.where(split, core, middle), split & ~one_way[n], np.interp(np.arange(len(c)), np.flatnonzero(~split), middle[~split]) if (~split).any() else middle, 20), 25, 6)
        single = one_way[n]
        single = ndimage.binary_closing(single, np.ones(31)) | single
        if n in shared and not one_way[n].all():                # two road lines on one pavement: the first of them draws the middle
            between, other = shared[n]
            both = np.isfinite(between) & ~split
            if drawn & set(other):
                single = single | both
            else:
                middle = np.where(both, between, middle)
            drawn.add(n)
        lines = tracks(c, detail, detail.sharp()[0], 1.0 if style["centre"] == "always" else UNSURE)

        # where the road meets others
        solid, joined = np.zeros(len(c), bool), []
        for k, node in c.knots:
            others = [m for m, _ in nodes[node] if m != n]
            if not others:
                continue
            ends = k in (0, len(c) - 1)
            if ends or any(rank[m] <= "12122" for m in others):
                solid[max(0, int(k - rule["solid"] - size[k])):int(k + rule["solid"] + size[k]) + 1] = True
            joined += [m for m in others if ends or rank[m] <= rank[n]]
        beside = [tree_ids[i] for i in tree.query(owned[n], predicate="intersects") if tree_ids[i] != n]
        better = [owned[m] for m in set(joined) | {m for m in beside if rank[m] < rank[n]}]
        kept_free = marked.near(around)
        cut = shapely.union_all([kept_free, *better])
        meets = shapely.union_all([owned[m] for m in {m for k, node in c.knots for m, _ in nodes[node]} - {n}])
        every = shapely.union_all([cut, meets])

        add = lambda on, solid, across, colours, stop, made, edge=False, width=LINE: lines_of.append(
            Line(n, on & asphalt, solid, across, rule, colours, made, edge, width, stop))
        far = lambda t: np.minimum(t.across - low, high - t.across)
        inner = [t for t in lines if np.median(far(t)[t.on]) > 1.6]
        rim = [t for t in lines if np.median(far(t)[t.on]) <= 1.3]
        centre, seen = middle.copy(), np.zeros(len(c), bool)
        share = np.zeros(len(c))
        two = ~single & ~split
        used = {}
        if inner:
            gap = np.array([np.where(t.on, np.abs(t.across - middle), np.inf) for t in inner])
            pick = gap.argmin(0)
            seen = two & (gap.min(0) < 2.2)
            for i, t in enumerate(inner):
                on = seen & (pick == i)
                if on.sum() < 15:
                    seen &= ~on
                    continue
                centre[on], share[on] = t.across[on], t.share[on]
                used[i] = on
            seen = even(centre, seen, middle)
            used = {i: on & seen for i, on in used.items()}
        wide = two & (size > NARROW)
        clear = c.edges.seen & wide
        share_seen = float((seen & wide).sum() / max(clear.sum(), 1))
        always = style["centre"] == "always" or share_seen > 0.25
        stub = len(c) < STUB and any(len(nodes[node]) == 1 for k, node in c.knots if k in (0, len(c) - 1))
        always = always and not (stub and share_seen < 0.6)       # a short dead end is somebody's drive
        draw = wide & (seen | always)
        draw = bridge_gaps(draw, np.ones(len(c), bool), 25, 25, 12)
        across = filled(centre, seen, middle)
        across = np.clip(ndimage.gaussian_filter1d(across, 3, mode="nearest"), low + 1.5, np.maximum(high - 1.5, low + 1.5))
        firm = np.where(seen, share > DASHED, solid)
        firm = ndimage.binary_opening(ndimage.binary_closing(firm, np.ones(9)), np.ones(9))
        real = bridge_gaps(seen, np.zeros(len(c), bool), 3, 3, 10)
        add(draw & real, firm, across, ("marking_yellow", "marking_white"), kept_free, False)     # seen in the photo, so it may go on beside other roads
        add(draw & ~real, firm, across, ("marking_yellow", "marking_white"), cut, True)

        taken = []
        for i, t in enumerate(inner):
            on = t.on & (far(t) > 2.3) & ~used.get(i, np.zeros(len(c), bool))
            on &= ~draw | (np.abs(t.across - across) > 2.2)
            on = bridge_gaps(even(t.across, on, middle), np.zeros(len(c), bool), 6, 6, 15)
            smooth = ndimage.gaussian_filter1d(t.across, 3, mode="nearest")
            taken.append((on, smooth))
            whole = ndimage.median_filter((t.share > DASHED).astype("u1"), min(61 if style.get("open_road") else 21, len(c) // 2 * 2 - 1), mode="nearest") > 0
            add(on, whole, smooth, ("marking_white", "marking_white"), kept_free, False)
        if style["centre"] == "always":                          # one way and wide enough for several lanes, but no line is seen
            count = np.round(ndimage.median_filter(size, min(31, len(c) // 2 * 2 - 1), mode="nearest") / LANE)
            for m in range(2, int(min(count.max(), 5)) + 1):
                on = single & (count == m) & (size > 6.2) & ~np.any([o for o, _ in taken] or [np.zeros(len(c), bool)], 0)
                on = bridge_gaps(on, np.zeros(len(c), bool), 5, 5, 25)
                for j in range(1, m):
                    add(on, solid, steady(low + size * j / m, 25, 6), ("marking_white", "marking_white"), cut, True)
        for s, sign in ((0, 1), (1, -1)):
            side = high if s == 0 else low
            on, x = np.zeros(len(c), bool), side - 0.35 * sign
            for t in rim:
                near = t.on & (np.abs(t.across - side) < 1.3)
                if near.sum() > 20:
                    x, on = np.where(near & ~on, t.across, x), on | near
            if style.get("edge_lines"):
                x, on = filled(x, on, side - 0.35 * sign, 10), np.ones(len(c), bool)
            elif style["centre"] != "always" or share_seen < 0.25:
                continue
            x = ndimage.gaussian_filter1d(x, 3, mode="nearest")
            on = bridge_gaps(on & (size > NARROW - 1.5), np.zeros(len(c), bool), 10, 10, 20)
            add(on, np.ones(len(c), bool), x, ("marking_white", "marking_white"), every, True, True, style.get("edge_width", LINE))

        source_of[n] = "photo" if share_seen > 0.6 else "photo and rules of 2004" if share_seen > 0.25 else "rules of 2004", share_seen
    painted = {}
    for v in chosen(lines_of, roads, detail, rank):
        c = roads.chains[v.chain]
        polygons = dashes(c, v.on, v.solid, v.across, v.rule, v.colours, v.width)
        if not polygons:
            continue
        g = np.array([p for _, p in polygons])
        zone = c.zone[cKDTree(c.xy).query(shapely.get_coordinates(shapely.centroid(g)))[1]]
        free = (zone == 1) | shapely.covers(lanes, g)
        for (k, p), ok, z in zip(polygons, free, zone):
            if ok:
                out.append((k, zones[int(z)], p))
                painted.setdefault(v.chain, []).append(p)
    for n, g in painted.items():
        source, share_seen = source_of[n]
        rows.append(("lines", source, round(float(np.clip(0.3 + 0.5 * share_seen, 0.3, 0.85)), 2), shapely.union_all(g)))
    return out, rows

