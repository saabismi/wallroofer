"""Footpaths that the map leaves out: narrow hard strips across grass in the photo, joined to the roads and paths of the map."""
import heapq

import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree

from .photo import STEP
from .shapes import grown, shrunk

WIDEST = 4.2            # metres of the widest path
LEAST = 12.0            # metres of the shortest path
ALONE = 30.0            # metres from which a path may end on the grass at one end
BESIDE = 3.0            # metres from the middle of a road or path of the map within which nothing new is looked for
YARD = 6.0              # metres from a building; paths that stay this close belong to its yard
FORK = 4.5              # metres between ends of found paths that meet in one place
TOGETHER = 16.0         # metres of path that must hang together
JOIN = 9.0              # metres that an end may be off the next road or path
STRAIGHT = 16.0         # the same straight ahead, where trees or shadow hide the last metres
HIDDEN = 25.0           # the same under trees or in their shadow
MARK = "photo_"         # the names of found paths begin with this
CUT = "_part"           # and what stands in the names of the later pieces of a map line that was cut
GRASS = 0.6             # share of a path that must have grass on both sides
FAINT = -0.35           # how hard the ground of a worn path looks at least, from -1 to 1
AROUND = np.array([(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)])


def skeleton(mask):
    """The mask thinned to lines one pixel wide (Zhang and Suen)."""
    m = np.pad(mask, 1).astype(np.int8)
    at = np.argwhere(m)
    changed = True
    while changed and len(at):
        changed = False
        for odd in (0, 1):
            p = np.stack([m[at[:, 0] + r, at[:, 1] + c] for r, c in AROUND], 1)
            count = p.sum(1)
            steps = ((p == 0) & (np.roll(p, -1, 1) == 1)).sum(1)
            a, b = ((0, 2, 4), (2, 4, 6)) if not odd else ((0, 2, 6), (0, 4, 6))
            drop = (count >= 2) & (count <= 6) & (steps == 1) & (p[:, a].prod(1) == 0) & (p[:, b].prod(1) == 0)
            m[tuple(at[drop].T)] = 0
            at = at[~drop]
            changed |= bool(drop.any())
    return m[1:-1, 1:-1].astype(bool)


def branches(thin):
    """Lines of a skeleton between its ends and forks, as lists of pixels. Lines that meet share their last pixel."""
    pixels = set(map(tuple, np.argwhere(thin).tolist()))
    # straight neighbours first; a diagonal step counts only where no straight way around exists
    near = {}
    for r, c in pixels:
        ways = []
        for dr, dc in AROUND.tolist():
            q = (r + dr, c + dc)
            if q in pixels and (not (dr and dc) or ((r + dr, c) not in pixels and (r, c + dc) not in pixels)):
                ways.append(q)
        near[r, c] = ways
    stops = {p for p, w in near.items() if len(w) != 2}
    out, used = [], set()
    for start in stops:
        for step in near[start]:
            if (start, step) in used:
                continue
            line = [start, step]
            while line[-1] not in stops:
                line.append(next(q for q in near[line[-1]] if q != line[-2]))
            used |= {(line[0], line[1]), (line[-1], line[-2])}
            out.append(line)
    return out


def pruned(lines, least):
    """Without short spurs, and with lines joined where only two of them are left at a fork."""
    lines, ends = {n: list(v) for n, v in enumerate(lines)}, {}
    for n, v in lines.items():
        for e in (0, -1):
            ends.setdefault(v[e], []).append(n)
    short = [(len(v), n) for n, v in lines.items() if len(v) * STEP < least]
    heapq.heapify(short)
    pairs, fresh = list(ends), len(lines)

    def out(n):
        v = lines.pop(n)
        for e in (0, -1):
            ends[v[e]].remove(n)
        return v

    while short or pairs:
        if short:
            _, n = heapq.heappop(short)
            count = [len(ends[lines[n][e]]) for e in (0, -1)] if n in lines else [1, 1]
            if min(count) == 1 and max(count) > 1:
                v = out(n)
                for p in (v[0], v[-1]):                       # what met it there may be a spur or half of a pair now
                    pairs.append(p)
                    for m in ends[p]:
                        if len(lines[m]) * STEP < least:
                            heapq.heappush(short, (len(lines[m]), m))
            continue
        p = pairs.pop()
        if len(ends[p]) != 2 or ends[p][0] == ends[p][1]:
            continue
        first, second = (out(n) for n in list(ends[p]))
        first = first if first[-1] == p else first[::-1]
        second = second if second[0] == p else second[::-1]
        v = lines[fresh] = first + second[1:]
        for e in (0, -1):
            ends[v[e]].append(fresh)
        if len(v) * STEP < least:
            heapq.heappush(short, (len(v), fresh))
        fresh += 1
    return list(lines.values())


def find(photo, lines, avoid, roofs, trees=None):
    """New path lines, and the lines of the map cut where the new ones join them.

    lines: all lines of the map on the ground. avoid: mask of places without paths, such as parking areas. roofs, trees: masks of the buildings and of what is under trees.
    Returns new lines, and {number of a map line: points where it must be cut}.
    """
    known = shapely.STRtree(lines)
    trees = photo.covered if trees is None else trees
    clear = ~trees & ~photo.dark & ~roofs
    hard = (photo.hard > FAINT) & clear & ~avoid
    narrow = hard & ~grown(shrunk(hard, WIDEST / 2), WIDEST / 2 + STEP)
    label, count = ndimage.label(narrow, np.ones((3, 3)))
    narrow = (np.bincount(label.ravel(), minlength=count + 1) * STEP**2 > LEAST)[label] & narrow
    thin = skeleton(narrow)
    r, c = np.nonzero(thin)
    where = lambda p: np.column_stack((photo.origin[0] + (np.asarray(p)[:, 1] + 0.5) * photo.pixel[0], photo.origin[1] - (np.asarray(p)[:, 0] + 0.5) * photo.pixel[1]))
    if len(r):
        near = known.query(shapely.points(where(np.column_stack((r, c)))), predicate="dwithin", distance=BESIDE)[0]
        thin[r[near], c[near]] = False
    good, houses = [], grown(roofs, YARD).astype("f4")
    for v in pruned(branches(thin), 5.0):
        xy = where(v)
        xy = np.vstack((xy[:1], ndimage.gaussian_filter1d(xy, 4, axis=0, mode="nearest")[4:-4:4], xy[-1:]))
        line = shapely.LineString(xy).simplify(0.4)
        if line.length < 5 or line.length > 1.4 * np.hypot(*(xy[-1] - xy[0])) + 5:
            continue
        s = np.arange(1, line.length - 0.5, 1.0)
        p = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
        ahead = shapely.get_coordinates(shapely.line_interpolate_point(line, s + 0.5)) - shapely.get_coordinates(shapely.line_interpolate_point(line, s - 0.5))
        side = np.column_stack((-ahead[:, 1], ahead[:, 0])) / np.maximum(np.hypot(*ahead.T), 1e-6)[:, None]
        soft = [np.min([photo.sample(photo.hard, p + k * d * side) for d in (1.5, 2.0, 2.5, 3.0)], 0) < -0.4 for k in (1, -1)]
        beside_house = photo.sample(houses, p) > 0.3
        if len(s) and (soft[0] & soft[1]).mean() > GRASS and beside_house.mean() < 0.5:
            good.append(line)
    return joined(photo, lines, known, good, np.maximum(photo.shade, trees.astype("f4")))


def joined(photo, lines, known, found, unseen):
    """Connect the ends of the found paths. What reaches neither the map nor another such path is dropped."""
    found, linked = [shapely.get_coordinates(g) for g in found], {}
    corner = lambda n, e: found[n][0 if e == 0 else -1].copy()
    ends = [(n, e) for n in range(len(found)) for e in (0, 1)]
    spots = np.array([corner(n, e) for n, e in ends]) if ends else np.zeros((0, 2))
    cuts = {}
    fork = np.arange(len(ends))
    for i, j in sorted(cKDTree(spots).query_pairs(FORK)) if len(ends) else ():
        if ends[i][0] != ends[j][0]:
            fork[fork == fork[j]] = fork[i]
    for k, (n, e) in enumerate(ends):
        same = np.flatnonzero(fork == fork[k])
        if len(same) > 1:
            found[n][0 if e == 0 else -1] = np.round(spots[same].mean(0), 1)
            linked[n, e] = "path"
            continue
        v = found[n] if e == 1 else found[n][::-1]
        p, back = v[-1], shapely.get_coordinates(shapely.line_interpolate_point(shapely.LineString(v[::-1]), 6.0))[0]
        ahead = (p - back) / max(np.hypot(*(p - back)), 1e-6)
        best = None
        for reach, hidden, straight in ((STRAIGHT, True, True), (JOIN, False, False), (HIDDEN, True, False)):
            for i in known.query(shapely.Point(p), predicate="dwithin", distance=reach):
                hit = lines[i].intersection(shapely.LineString([p, p + reach * ahead]))
                if straight and hit.is_empty:
                    continue
                spot = shapely.get_coordinates(hit if not hit.is_empty else shapely.shortest_line(lines[i], shapely.Point(p)))
                spot = spot[np.hypot(*(spot - p).T).argmin()] if not hit.is_empty else spot[0]
                far = float(np.hypot(*(spot - p)))
                if far > 2 and (spot - p) @ ahead < 0.5 * far or far > reach:
                    continue
                way = p + (spot - p) * np.linspace(0, 1, 12)[:, None]
                if hidden and (photo.sample(unseen, way) > 0.3).mean() < 0.5:
                    continue
                if best is None or far < best[0]:
                    best = far, int(i), spot
            if best:
                break
        if best:
            _, i, spot = best
            tips = shapely.get_coordinates(lines[i])[[0, -1]]
            d = np.hypot(*(tips - spot).T)
            spot = tips[d.argmin()] if d.min() < 3 else np.round(spot, 1)
            if d.min() >= 3:
                cuts.setdefault(i, []).append(spot)
            found[n] = np.vstack((found[n], spot)) if e == 1 else np.vstack((spot, found[n]))
            linked[n, e] = "map"
    # keep what hangs together with the map, and drop loose ends again and again
    keep = set(range(len(found)))
    size = [float(np.hypot(*np.diff(v, axis=0).T).sum()) for v in found]
    while True:
        at = {}
        for n in keep:
            for e in (0, 1):
                at.setdefault(tuple(np.round(corner(n, e), 1)), []).append(n)
        free = lambda n, e: linked.get((n, e)) != "map" and len(at[tuple(np.round(corner(n, e), 1))]) < 2
        drop = {n for n in keep if free(n, 0) + free(n, 1) > (size[n] >= ALONE) or free(n, 0) + free(n, 1) == 0 and size[n] < LEAST * 0.7}
        if not drop:
            break
        keep -= drop
    group = {n: n for n in keep}                                       # paths joined only to each other lead nowhere
    def root(n):
        while group[n] != n:
            n = group[n]
        return n
    for members in at.values() if keep else ():
        for m in members[1:]:
            group[root(m)] = root(members[0])
    touching = {root(n) for n in keep for e in (0, 1) if linked.get((n, e)) == "map"}
    total = {}
    for n in keep:
        total[root(n)] = total.get(root(n), 0) + size[n]
    keep = [n for n in sorted(keep) if root(n) in touching and total[root(n)] > TOGETHER]
    used = {tuple(np.round(corner(n, e), 1)) for n in keep for e in (0, 1)}
    cuts = {i: [p for p in v if tuple(np.round(p, 1)) in used] for i, v in cuts.items()}
    return [shapely.LineString(found[n]) for n in keep], {i: v for i, v in cuts.items() if v}


def cut(line, points):
    """A line in pieces, cut at the points nearest to the given ones; the pieces end exactly there."""
    at = sorted((float(line.project(shapely.Point(p))), tuple(p)) for p in points)
    xy = shapely.get_coordinates(line)
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    out, first, start = [], 0.0, tuple(xy[0])
    for s, p in [*at, (along[-1], tuple(xy[-1]))]:
        if s - first < 0.5:
            continue
        inside = xy[(along > first + 0.05) & (along < s - 0.05)]
        out.append(shapely.LineString([start, *inside, p]))
        first, start = s, p
    return out


def added(network, photo, avoid, roofs, trees):
    """Lines, classes, levels and names of the network with the paths found in the photo, or None if there are none."""
    ground = [i for i, s in enumerate(network.styles) if network.levels[i] == 0]
    kinds = [str(network.classes[i]) for i in ground if network.styles[i]["kind"] == "foot"]
    if not kinds:
        return None
    new, cuts = find(photo, np.array(network.lines)[ground], avoid, roofs, trees)
    if not new:
        return None
    usual = max(sorted(set(kinds)), key=kinds.count)
    cuts = {ground[i]: v for i, v in cuts.items()}
    lines, classes, levels, names = [], [], [], []
    for i, line in enumerate(network.lines):
        for n, part in enumerate(cut(line, cuts[i]) if i in cuts else [line]):
            lines.append(part)
            classes.append(network.classes[i])
            levels.append(network.levels[i])
            names.append(network.ids[i] if n == 0 else f"{network.ids[i]}{CUT}{n + 1}")
    for line in new:
        lines.append(line)
        classes.append(type(network.classes[0])(usual))
        levels.append(0)
        names.append("{}E{:.0f}_N{:.0f}".format(MARK, *np.floor(line.interpolate(0.5, normalized=True).coords[0])))
    return np.array(lines), np.array(classes), np.array(levels), names
