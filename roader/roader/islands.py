"""Traffic islands and medians: where the lines of a road split, and between the two halves of a crossing."""
from dataclasses import replace

import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree

from . import marks, shapes
from .edges import runs, steady

WIDEST = 10.0           # metres; half the width of the largest space between two lines that can be one island
LONG = 4.0              # how much larger than its widest circle a space is, from which it is a median and not a triangle
LANE = 2.75             # metres kept free on both sides of the lines of a road
STEP = 0.25             # metres between samples
CLEARLY = 5.0           # how much paler or greener than the lanes an island must look, of 255
GREEN = 400.0           # greenness in the same units as brightness
GRASS = 0.10            # greenness from which the ground of an island is grass
LEAST = 3.0             # square metres of the smallest island
NOSE = 3.0              # metres that an island reaches beyond a crossing, at least
JOIN = 45               # metres between two islands in a row that belong together
LONELY = 45.0           # square metres; smaller grass that stands alone in a road is mostly a treetop
THROUGH = 8.0           # metres from the end of the stripes to look for an island that people walk through
WIDEST_REFUGE = 6.0     # metres between two crossings in a row, at most
OPEN = 5.0              # metres; half the width of the widest gap between lanes that gets a kerb


def spaces(lines):
    """Areas enclosed by road lines that are narrow enough to be an island."""
    faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(shapely.union_all(lines))))
    if not len(faces):
        return []
    size = np.array([shapely.maximum_inscribed_circle(f, tolerance=0.3).length for f in faces])
    return [(f, float(r)) for f, r in zip(faces, size) if r < WIDEST]


def along(chains, face):
    """The stretch of road beside a space that has the most of another road opposite to it.

    Returns the chain, its stations, the side of the space (1 left, -1 right) and the distance to the opposite road.
    """
    rim, best = shapely.LineString(face.exterior), None
    shapely.prepare(face)
    for n, c in enumerate(chains):
        if c.kind != "car" or not shapely.box(*c.xy.min(0), *c.xy.max(0)).intersects(face):
            continue
        near = shapely.dwithin(rim, shapely.points(c.xy), 1.3)
        for sign in (1, -1):
            inside = near & shapely.contains_xy(face, *(c.xy + sign * 1.8 * c.side).T)
            for a, b in runs(inside):
                if b - a < 8 or best is not None and b - a <= len(best[1]):
                    continue
                k = np.arange(a, b)
                ray = shapely.linestrings(np.stack((c.xy[k] + sign * 1.5 * c.side[k], c.xy[k] + sign * (3 * WIDEST) * c.side[k]), 1))
                cut = shapely.get_parts(shapely.intersection(ray, face), return_index=True)
                far = np.zeros(len(k))
                for g, i in zip(*cut):
                    if g.geom_type == "LineString" and shapely.distance(g, shapely.Point(ray[i].coords[0])) < 0.3:
                        far[i] = g.length + 1.5
                best = n, k, sign, far
    return best


def median(photo, c, k, sign, far, ends):
    """An island between two lines of the same road. The photo gives its width and place, else the lanes do."""
    room = far - 2 * LANE
    ok = room > 0.4
    if ok.sum() < 6:
        return shapely.Polygon(), 0.0
    shift = np.arange(-2.5, 2.6, STEP)
    width = np.arange(1.0, 7.1, STEP)
    x = np.arange(-1.0, 3 * WIDEST, STEP)
    at = c.xy[k][:, None] + sign * c.side[k][:, None] * (x[None, :, None])
    look = [photo.sample(photo.light, at), photo.sample(photo.green, at) * GREEN]
    lit = 1 - np.clip(photo.sample(photo.shade, at), 0, 1)
    total = [np.cumsum(np.pad(v * lit, ((0, 0), (1, 0))), 1) for v in look] + [np.cumsum(np.pad(lit, ((0, 0), (1, 0))), 1)]
    centre = far[:, None, None] / 2 + shift[None, :, None]
    lo, hi = centre - width / 2, centre + width / 2
    to = lambda v: np.clip(np.round((v - x[0]) / STEP).astype(int), 0, len(x))
    rows = np.arange(len(k))[:, None, None]
    span = lambda t, a, b: t[rows, to(b)] - t[rows, to(a)]
    seen = span(total[2], lo - 1.4, hi + 1.4) / ((width + 2.8) / STEP)
    score = np.full(seen.shape, -np.inf)
    for t in total[:2]:
        mean = lambda a, b: span(t, a, b) / np.maximum(span(total[2], a, b), 1e-3)
        inner = np.minimum(mean(lo + 0.2, centre), mean(centre, hi - 0.2))
        score = np.maximum(score, inner - np.maximum(mean(lo - 1.4, lo - 0.3), mean(hi + 0.3, hi + 1.4)))
    score = np.where(seen > 0.6, np.clip(score, -20, 25), 0)
    score = np.where((lo < LANE - 0.8) | (hi > far[:, None, None] - LANE + 0.8), -20, score)
    score = ndimage.uniform_filter1d(score, 13, axis=0, mode="nearest") + 0.4 * width
    flat = score.reshape(len(k), -1)
    best = flat.argmax(1)
    value = flat[np.arange(len(k)), best]
    sure = ok & (value > CLEARLY)
    m, w = shift[best // len(width)], width[best % len(width)]
    i = np.arange(len(k))
    if sure.sum() > 4:
        m, w = np.interp(i, i[sure], m[sure]), np.interp(i, i[sure], w[sure])
        m, w = steady(m, 21, 4), steady(w, 21, 4)
        w = np.minimum(w, far - 2 * (LANE - 0.8))
    else:
        m, w = np.zeros(len(k)), np.clip(room, 0.8, 4.0)
    ok &= w > 0.6
    chain = band(c, k, sign * (far / 2 + m - w / 2), sign * (far / 2 + m + w / 2), ok[1:] & ok[:-1])
    return shapes.polygons(chain.difference(ends)), float(sure.mean())


def band(c, k, inner, outer, mask):
    a, b = c.xy[k] + c.side[k] * inner[:, None], c.xy[k] + c.side[k] * outer[:, None]
    i = np.flatnonzero(mask)
    return shapes.polygons(shapely.union_all(shapely.make_valid(shapely.polygons(np.stack((a[i], a[i + 1], b[i + 1], b[i]), 1))))) if len(i) else shapely.Polygon()


def triangle(photo, face, known):
    """An island in the middle of a triangle of short lines, where the photo shows one or can't show anything."""
    inner = shapes.polygons(face.buffer(-LANE))
    if inner.area < LEAST:
        return inner, 0.0
    where, (core, ring) = photo.cut(inner.buffer(-0.3), face.buffer(-0.3).difference(inner.buffer(0.3)))
    lit = ~photo.dark[where] & ~photo.covered[where]
    if known.intersection(face).area > 0.25 * inner.area:
        return shapely.Polygon(), 1.0
    if min((core & lit).sum() / max(core.sum(), 1), (ring & lit).sum() / max(ring.sum(), 1)) < 0.4:
        return inner, 0.0
    gain = max(v[core & lit].mean() - v[ring & lit].mean() for v in (photo.light[where], photo.green[where] * GREEN))
    return (inner, 0.7) if gain > CLEARLY else (shapely.Polygon(), 0.7)


def refuge(photo, c, crossing):
    """The island between the two halves of a crossing, as far along the road as the photo shows it."""
    out = []
    for (_, a, _), (b, _, _) in zip(crossing.parts, crossing.parts[1:]):
        middle, wide = (a + b) / 2, b - a
        at0 = crossing.at + crossing.skew * middle
        s = np.arange(max(0, at0 - 40), min(len(c) - 1, at0 + 40), 0.5)
        if len(s) < 8:
            continue
        across = lambda lo, hi: marks.place(c, s[:, None], np.linspace(lo, hi, 5)[None])
        half = max(0.3, wide / 2 - 0.3)
        look = lambda v, at: photo.sample(photo.light, at) if v == 0 else photo.sample(photo.green, at) * GREEN
        gain = np.max([look(v, across(middle - half, middle + half)).mean(1)
                       - np.maximum(look(v, across(a - 1.6, a - 0.4)).mean(1), look(v, across(b + 0.4, b + 1.6)).mean(1))
                       for v in (0, 1)], 0)
        gain = ndimage.uniform_filter1d(gain, 5)
        reach = []
        for way in (-1, 1):
            d, miss = crossing.length / 2 + NOSE, 0
            for e in np.arange(crossing.length / 2 + 1, 38, 0.5):
                i = int(round((at0 + way * e - s[0]) / 0.5))
                miss = 0 if 0 <= i < len(s) and gain[i] > CLEARLY else miss + 1
                if miss > 3:
                    break
                if not miss:
                    d = max(d, e)
            reach.append(d)
        k = np.linspace(at0 - reach[0], at0 + reach[1], max(4, int(sum(reach))))
        k = np.clip(k, 0, len(c) - 1)
        ring = np.vstack((marks.place(c, k, a), marks.place(c, k[::-1], b)))
        out.append(shapes.polygons(shapely.make_valid(shapely.Polygon(ring))))
    return out


def drawn(g):
    """Rounded ends and calm sides."""
    out = []
    for p in shapely.get_parts(shapes.polygons(g)):
        r = min(1.0, 0.45 * float(shapely.maximum_inscribed_circle(p, tolerance=0.1).length) * 2)
        p, whole = p.buffer(0.5).buffer(-0.5), p.area
        smooth = p.buffer(-0.9 * r).buffer(0.9 * r)
        calm = p.buffer(-0.35).buffer(0.35)                          # narrow stretches would be lost
        lost = [q for q in shapely.get_parts(calm.difference(smooth)) if q.area > min(2.0, 0.1 * whole)]
        if lost:
            smooth = shapely.union_all([smooth, *lost]).buffer(0.05).buffer(-0.05)
        p = smooth.simplify(0.06)
        out += [q for q in shapely.get_parts(shapes.polygons(p)) if q.area > LEAST]
    return shapes.polygons(shapely.union_all(out)) if out else shapely.Polygon()


def between(roads, found):
    """Islands between two halves of a crossing, also when each lies on its own line of a divided road."""
    ends = []
    for x in found:
        c = roads.chains[x.chain]
        for across, sign in [(p[s], (-1, 1)[s]) for p in x.parts for s in (0, 1)]:
            at = x.at + x.skew * across
            ends.append((marks.place(c, at, across), sign * marks.station(c, np.array([at]))[1][0], x))
    out = []
    if not ends:
        return out
    where = np.array([e[0] for e in ends])
    for i, j in cKDTree(where).query_pairs(WIDEST_REFUGE):
        (p, u, x), (q, v, y) = ends[i], ends[j]
        gap = float(np.hypot(*(q - p)))
        if gap < 1 or u @ v > -0.9 or u @ (q - p) < 0.8 * gap:
            continue
        ahead = np.array((u[1], -u[0]))
        reach = max(x.length, y.length) / 2 + NOSE
        out.append(shapely.Polygon([p + reach * ahead, q + reach * ahead, q - reach * ahead, p - reach * ahead]).buffer(-0.25, join_style="mitre"))
    return out


def straight(roads, areas, found):
    """Long islands redrawn along the road beside them, with even sides and without short gaps."""
    cars = [c for c in roads.chains if c.kind == "car"]
    tree = cKDTree(np.vstack([c.xy for c in cars]))
    owner = np.repeat(np.arange(len(cars)), [len(c) for c in cars])
    crossed = {}
    for x in found:
        crossed.setdefault(id(roads.chains[x.chain]), []).append(x.at)
    bands, out = {}, []
    for g in areas:
        rim = shapely.get_coordinates(shapely.segmentize(g.exterior, 1.0))
        count = np.bincount(owner[tree.query(rim)[1]], minlength=len(cars))
        n = max(np.flatnonzero(count >= 0.3 * count.max()), key=lambda n: len(cars[n]))      # the same road for islands in a row
        c = cars[n]
        a = np.hypot(*(c.xy[:, None] - rim[None]).transpose(2, 0, 1)).argmin(0)
        first, last = a.min(), a.max()
        if last - first < 5 or last - first < 2.5 * g.area / (last - first):
            out.append(g)
            continue
        x = np.arange(-30, 30.1, 0.2)
        k = np.arange(first, last + 1)
        at = c.xy[k][:, None] + c.side[k][:, None] * x[None, :, None]
        shapely.prepare(g)
        on = shapely.contains_xy(g, at[..., 0], at[..., 1])
        ok = on.any(1)
        if ok.sum() < 5:
            out.append(g)
            continue
        low, high = x[on.argmax(1)], x[len(x) - 1 - on[:, ::-1].argmax(1)]
        wide = np.percentile((high - low)[ok], (50, 95))
        if wide[1] > 3.0 and wide[1] > 1.6 * wide[0]:                 # a triangle, not a band
            out.append(g)
            continue
        bands.setdefault(n, []).append((k[ok], low[ok], high[ok], g))
    for n, rows in bands.items():
        c, stops = cars[n], crossed.get(id(cars[n]), []) + [k for k, node in cars[n].knots if roads.ends[node] > 2]
        rows.sort(key=lambda r: r[0][0])
        joined = [list(rows[0])]
        for k, low, high, g in rows[1:]:
            last = joined[-1]
            gap = k[0] - last[0][-1]
            ends = [np.median(v) for v in (low[:9], high[:9], last[1][-9:], last[2][-9:])]
            both = min(ends[1], ends[3]) - max(ends[0], ends[2])
            thin = min(ends[1] - ends[0], ends[3] - ends[2])
            if 0 < gap <= JOIN and both > 0.2 * thin and not any(last[0][-1] - 2 < s < k[0] + 2 for s in stops):
                joined[-1] = [np.r_[last[0], k], np.r_[last[1], low], np.r_[last[2], high], None]
            else:
                joined.append([k, low, high, g])
        for k, low, high, _ in joined:
            i = np.arange(k[0], k[-1] + 1)
            low, high = np.interp(i, k, low), np.interp(i, k, high)
            middle, half = steady((low + high) / 2, 31, 6), np.maximum(steady((high - low) / 2, 31, 6), 0.5)
            out.append(band(c, i, middle - half, middle + half, np.ones(len(i) - 1, bool)))
    return [p for g in out for p in shapely.get_parts(shapes.polygons(g))]


def passable(roads, areas):
    """Those areas in the roads that leave room for a car on one side. The others are treetops over a narrow road."""
    cars = [c for c in roads.chains if c.kind == "car"]
    if not cars or not areas:
        return areas
    tree, out = cKDTree(np.vstack([c.xy for c in cars])), []
    owner = np.repeat(np.arange(len(cars)), [len(c) for c in cars])
    for p in areas:
        rim = shapely.get_coordinates(shapely.segmentize(p.exterior, 1.0))
        c = cars[np.bincount(owner[tree.query(rim)[1]]).argmax()]
        e = c.edges
        at = np.hypot(*(c.xy[:, None] - rim[None]).transpose(2, 0, 1)).argmin(0)
        across = np.einsum("ij,ij->i", rim - c.xy[at], c.side[at])
        k, i = np.unique(at, return_inverse=True)
        first, last = np.full(len(k), np.inf), np.full(len(k), -np.inf)
        np.minimum.at(first, i, across)
        np.maximum.at(last, i, across)
        left, right = e.shift[k] + e.lane[0, k] - last, first - e.shift[k] + e.lane[1, k]
        if max(np.percentile(left, 40), np.percentile(right, 40)) > LANE:
            out.append(p)
    return out


def opened(areas, chains, found):
    """Long islands cut where a crossing goes through them, so that people walk at street level."""
    for x in found:
        c = chains[x.chain]
        for first, last, phase in x.parts:
            way = marks.footprint(replace(x, parts=[(first - THROUGH, last + THROUGH, phase)]), c)
            for p in shapely.get_parts(areas):
                if p.geom_type == "Polygon" and p.intersects(way):
                    sides = [g for g in shapely.get_parts(p.difference(way)) if g.area > 1]
                    if len(sides) > 1 and (p.area > 30 or min(g.area for g in sides) > 8):
                        areas = areas.difference(way)
    return areas


def find(roads, lanes, grass, found):
    """All islands inside the lanes. `grass`: islands seen as grass, `found`: crossings of all roads.

    Returns a list of (polygon, facts); the polygons don't touch each other. Then the stations with one-way traffic of
    each road, and gaps between the lanes that are no islands but part of the road.
    """
    photo, chains = roads.photo, roads.chains
    ground = [i for i, s in enumerate(roads.styles) if s["kind"] == "car" and roads.levels[i] == 0]
    shapely.prepare(lanes)
    holes = [shapely.Polygon(r) for p in shapely.get_parts(lanes) for r in p.interiors]
    holes = [h for h in holes if shapely.maximum_inscribed_circle(h, tolerance=0.3).length < OPEN]
    grass = [p for p in shapely.get_parts(grass) if p.area > LONELY and under_trees(photo, p) < 0.5]
    grass = passable(roads, grass)
    holes, filled = [h for h in holes if raised(photo, h)], [h for h in holes if not raised(photo, h)]
    known = shapes.polygons(shapely.union_all([*grass, *holes]))
    out, one_way = [(p, "photo", 0.8) for p in grass] + [(h, "space between the lanes", 0.7) for h in holes], {}
    lines = np.array(roads.lines)[ground] if ground else np.array([])
    for face, r in spaces(lines) if len(lines) else ():
        if face.area < LONG * np.pi * r**2:
            g, sure = triangle(photo, face, known)
            for c in chains:                             # turning lanes and approaches: what is seen there parts lanes, not directions
                if c.kind == "car":
                    on = shapely.dwithin(shapely.LineString(face.exterior), shapely.points(c.xy), 1.3)
                    if on.any():
                        one_way.setdefault(id(c), np.zeros(len(c), bool))[on] = True
        else:
            best = along(chains, face)
            if best is None:
                continue
            n, k, sign, far = best
            level = far > 0
            for c in chains:                             # both roads carry traffic one way here
                if c.kind == "car":
                    on = shapely.dwithin(shapely.LineString(face.exterior), shapely.points(c.xy), 1.3)
                    if on.sum() > 12:
                        one_way.setdefault(id(c), np.zeros(len(c), bool))[on] = True
            cross = [ends_of(roads, m, chains[n], k) for m in range(len(chains)) if chains[m].kind == "car" and m != n
                     and shapely.dwithin(face, shapely.linestrings(chains[m].xy), 0.5)]
            g, sure = median(photo, chains[n], k[level], sign, far[level], shapely.union_all(cross) if cross else shapely.Polygon())
            if sure > 0.6:                               # the photo shows the width better than the edges of the lanes do
                for h in [h for h in holes if h.intersects(face) and h.intersection(face).area > 0.6 * h.area]:
                    out = [o for o in out if o[0] is not h]
                    holes = [o for o in holes if o is not h]
                    filled.append(h)
        if not g.is_empty:
            out.append((g, "photo" if sure > 0.3 else "the road lines split", round(0.3 + 0.5 * sure, 2)))
    for x in found:
        for g in refuge(photo, chains[x.chain], x):
            out.append((g, "gap in a crossing", 0.8))
    filled = shapes.polygons(shapely.union_all(filled)) if filled else shapely.Polygon()
    out += [(g, "gap in a crossing", 0.8) for g in between(roads, found)]
    if not out:
        return [], one_way, filled
    everything = shapes.polygons(shapely.union_all([g for g, _, _ in out]))
    everything = shapes.polygons(shapely.union_all(straight(roads, shapely.get_parts(everything), found)))
    gaps = shapes.polygons(shapely.union_all(holes)) if holes else shapely.Polygon()
    rest = [p for p in shapely.get_parts(shapes.polygons(gaps.difference(everything))) if p.area > 1 and raised(photo, p)]
    everything = drawn(opened(shapes.polygons(shapely.union_all([everything, *rest])), chains, found))
    filled = shapes.polygons(filled.union(gaps).difference(everything))                 # no grass is left outside the kerbs
    rows = []
    for p in shapely.get_parts(everything):
        touching = [(g.intersection(p).area, why, sure) for g, why, sure in out if g.intersects(p)]
        _, why, sure = max(touching, default=(0, "photo", 0.5))
        rows.append((p, dict(source=why, confidence=sure)))
    return rows, one_way, filled


def ends_of(roads, m, chain, k):
    """The part of another road that crosses the end of a median."""
    c = roads.chains[m]
    d = shapely.distance(shapely.linestrings(chain.xy[k]), shapely.points(c.xy))
    near = d < 3 * WIDEST
    if not near.any():
        return shapely.Polygon()
    i = np.argmin(np.hypot(*(chain.xy[k][:, None] - c.xy[None]).transpose(2, 0, 1)), 0)
    across = near & (np.abs(np.einsum("ij,ij->i", c.side, chain.side[k][i])) < 0.75)
    return roads.outline(c, across[1:] & across[:-1], "lane").buffer(1.0) if (across[1:] & across[:-1]).any() else shapely.Polygon()


def raised(photo, hole):
    """Whether a gap between lanes looks like an island: green or paler than the lanes around it, or not visible."""
    where, (core, ring) = photo.cut(hole.buffer(-0.2) if hole.area > 6 and not hole.buffer(-0.2).is_empty else hole, hole.buffer(2.5).difference(hole.buffer(0.5)))
    lit = ~photo.dark[where] & ~photo.covered[where]
    if (core & lit).sum() < 0.4 * max(core.sum(), 1) or not (ring & lit).any():
        return True
    return max(np.median(v[core & lit]) - np.median(v[ring & lit]) for v in (photo.light[where], photo.green[where] * GREEN)) > CLEARLY


def under_trees(photo, polygon):
    """Share of an area under trees or roofs."""
    where, (mask,) = photo.cut(polygon)
    return float(photo.covered[where][mask].mean()) if mask.any() else 0.0


def paved(photo, polygon):
    """Whether an island is stone or asphalt, or None for grass."""
    where, (mask,) = photo.cut(polygon.buffer(-0.4) if polygon.area > 6 and not polygon.buffer(-0.4).is_empty else polygon)
    clear = mask & ~photo.dark[where]
    return bool(photo.green[where][clear].mean() < GRASS) if clear.sum() > 4 else polygon.area < 60
