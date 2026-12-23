"""Road lines joined into long chains, smoothed, and cut into stations one metre apart."""
from dataclasses import dataclass

import numpy as np
import shapely

STATION = 1.0           # metres between stations
CORNER = 50             # degrees; a sharper bend is a real corner and stays sharp
DRIFT = 1.0             # metres a smoothed curve may leave the original line
STRAIGHT_ON = 40        # degrees; roads that meet at a smaller angle than this continue as one


@dataclass
class Chain:
    kind: str           # "car" or "foot"
    xy: np.ndarray      # stations
    side: np.ndarray    # unit vector to the left at each station
    line: np.ndarray    # index of the source line at each station
    ends: tuple         # node number at both ends
    knots: list         # (station number, node number) of every node along the chain

    def __len__(self):
        return len(self.xy)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def smooth(points, keep):
    """Curve through the points of a line; `keep` marks points that stay sharp corners."""
    points = np.asarray(points, float)
    if len(points) < 3:
        return points, np.arange(len(points))
    step = np.diff(points, axis=0)
    size = np.linalg.norm(step, axis=1)
    along = step / size[:, None]
    before, after = np.vstack((along[:1], along)), np.vstack((along, along[-1:]))
    lb, la = np.r_[size[0], size], np.r_[size, size[-1]]
    turn = unit(before * la[:, None] + after * lb[:, None])
    turn[0], turn[-1] = along[0], along[-1]
    sharp = np.einsum("ij,ij->i", before, after) < np.cos(np.radians(CORNER))
    sharp |= keep
    out, index = [points[:1]], [0]
    for k in range(len(step)):
        a, b = points[k], points[k + 1]
        ta = along[k] if sharp[k] else turn[k]
        tb = along[k] if sharp[k + 1] else turn[k + 1]
        ma = min(size[k], 2.5 * lb[k]) if not sharp[k] else size[k]
        mb = min(size[k], 2.5 * la[k + 1]) if not sharp[k + 1] else size[k]
        n = max(1, int(np.ceil(size[k] / STATION)))
        t = (np.arange(1, n + 1) / n)[:, None]
        line = a + (b - a) * t
        curve = ((2 * t**3 - 3 * t**2 + 1) * a + (t**3 - 2 * t**2 + t) * ma * ta
                 + (3 * t**2 - 2 * t**3) * b + (t**3 - t**2) * mb * tb)
        off = np.linalg.norm(curve - line, axis=1).max()
        out.append(line + (curve - line) * min(1, DRIFT / max(off, 1e-9)))
        index.append(index[-1] + n)
    return np.vstack(out), np.array(index)


def sides(xy):
    """Unit vector to the left of the direction of travel at each station."""
    d = unit(np.gradient(xy, axis=0) if len(xy) > 2 else np.repeat(xy[-1:] - xy[:1], len(xy), 0))
    return np.column_stack((-d[:, 1], d[:, 0]))


def chains(lines, kinds, classes):
    """Join lines that run straight on through a node. Returns the chains and {node: number of line ends}."""
    nodes, ends = {}, {}
    coords = [shapely.get_coordinates(g) for g in lines]
    for i, c in enumerate(coords):
        for e, p in ((0, c[0]), (1, c[-1])):
            n = nodes.setdefault(tuple(np.round(p, 1)), len(nodes))
            ends.setdefault(n, []).append((i, e))
    where = {v: n for n, vs in ends.items() for v in vs}
    away = lambda v: unit(coords[v[0]][min(1, len(coords[v[0]]) - 1)] - coords[v[0]][0] if v[1] == 0 else coords[v[0]][-2] - coords[v[0]][-1])
    partner = {}
    for n, vs in ends.items():
        pairs = []
        for a in range(len(vs)):
            for b in range(a + 1, len(vs)):
                p, q = vs[a], vs[b]
                if p[0] == q[0] or kinds[p[0]] != kinds[q[0]]:
                    continue
                bend = np.degrees(np.arccos(np.clip(-away(p) @ away(q), -1, 1)))
                if bend < STRAIGHT_ON or len(vs) == 2:
                    pairs.append((classes[p[0]] != classes[q[0]], bend, p, q))
        for _, _, p, q in sorted(pairs):
            if p not in partner and q not in partner:
                partner[p], partner[q] = q, p
    done, out = set(), []
    order = [v for v in where if v not in partner] + list(where)      # open ends first, then loops
    for start in order:
        if start[0] in done:
            continue
        points, owner, knots, keep, v = [], [], [], [], start
        while True:
            i, e = v
            done.add(i)
            c = coords[i] if e == 0 else coords[i][::-1]
            knots.append((len(points) - 1 if points else 0, where[v]))
            fresh = c if not points else c[1:]
            points += list(fresh)
            owner += [i] * (len(c) - 1)
            v = (i, 1 - e)
            nxt = partner.get(v)
            if nxt is None or nxt[0] in done:
                knots.append((len(points) - 1, where[v]))
                break
            v = nxt
        points = np.array(points)
        moved = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 0.05]
        moved[-1] = True
        if moved.sum() < 2:
            continue
        renumber = np.cumsum(moved) - 1
        points, owner = points[moved], np.array(owner)[np.flatnonzero(moved[1:])]
        xy, index = smooth(points, np.zeros(len(points), bool))
        line = np.repeat(owner, np.diff(index))
        knots = [(int(index[renumber[k]]), n) for k, n in knots]
        out.append(Chain(kinds[start[0]], xy, sides(xy), np.r_[line[:1], line], (knots[0][1], knots[-1][1]), knots))
    return out, {n: len(v) for n, v in ends.items()}
