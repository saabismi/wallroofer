"""From edges to the areas of lanes, sidewalks, kerbs, footpaths and parking areas."""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import shapely
from rasterio import features
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra

from .photo import STEP

ROWS = 1024             # rows of the photo worked on at a time
ROUND = 5.0             # metres, corner radius where roads meet
PATH_ROUND = (3.0, 1.5, 0.7)      # metres; curves tried where paths meet, the largest that fits is used
PATH_REACH = 5.0        # metres from the meeting place, beyond the width of the path, within which its curves must end
SLIVER = 0.3            # metres; anything narrower than twice this is dropped
LOT_AREA = 150          # square metres of the smallest parking area found from the photo alone
LEAF = 0.09             # greenness of grass and leaves, at least
STRIP_AREA = 15         # square metres of a strip of grass that stays; less than that may be a green car
UNDER = 1.5             # metres to the next ground point, for ground that was measured before a building was there
EVEN = 1.6              # metres; teeth and notches of a lot's outline up to twice this wide are evened out
DRIVE = 2.4             # metres; half the width of a drive between a lot and its road
FARTHEST = 90           # metres of the longest such drive
CELL = 1.2              # metres between the places among which its way is searched
LOT_WIDTH = 2.8         # metres; half the width a parking area has everywhere
APART = 3.0             # metres of ground between a highway and the parking areas and yards beside it
INTO_SHADE = 9.0        # metres that a parking area goes on into a shade that no photo sees through
BESIDE_LOT = 12.0       # metres around wide paved areas where grass strips are looked for


def polygons(g):
    """Only the polygons of a geometry, as one valid geometry."""
    parts = [p for p in shapely.get_parts(shapely.make_valid(g)) if p.geom_type in ("Polygon", "MultiPolygon") and p.area > 0.01]
    return shapely.union_all(parts) if parts else shapely.Polygon()


def parts(g):
    """The parts of a geometry. shapely.get_parts gives one empty polygon for an empty polygon, which has no corners and no size."""
    found = shapely.get_parts(g)
    return found[~shapely.is_empty(found)]


def around(g, place):
    """The part of a large geometry near a small one: quick, and the same as before for everything done inside `place`."""
    x0, y0, x1, y1 = place.bounds
    try:
        return shapely.make_valid(shapely.clip_by_rect(g, x0 - 2, y0 - 2, x1 + 2, y1 + 2))
    except shapely.errors.GEOSException:                 # the quick way fails when a corner is only just inside
        return g.intersection(shapely.box(x0 - 2, y0 - 2, x1 + 2, y1 + 2))


def opened(g, r=SLIVER):
    """Without the parts narrower than 2 r."""
    return polygons(g.buffer(-r, join_style="mitre").buffer(r, join_style="mitre"))


def without_tips(g, r, ways=None, drives=None):
    """Without the spikes and arms narrower than 2 r; corners stay sharp. `ways`: roads, which a narrow place may lead to, `drives`: driveways,
    which are narrow themselves."""
    core = polygons(g.buffer(-r).buffer(r))
    tips = [p for p in shapely.get_parts(polygons(g.difference(core.buffer(0.05)))) if p.area > 0.4 * r * r
            and not (ways is not None and p.intersects(ways)) and not (drives is not None and p.intersection(drives).area > 0.3 * p.area)]
    return opened(polygons(g.difference(shapely.union_all(tips))), 0.5) if tips else g


def ribbon(chain, inner, outer, mask):
    """Area between two offsets from the chain, for the pieces between stations that are in mask (one shorter than the chain)."""
    a, b = chain.xy + chain.side * inner[:, None], chain.xy + chain.side * outer[:, None]
    i = np.flatnonzero(mask)
    if not len(i):
        return shapely.Polygon()
    quads = shapely.polygons(np.stack((a[i], a[i + 1], b[i + 1], b[i]), 1))
    return polygons(shapely.union_all(shapely.make_valid(quads)))


def corners(chain, half, mask):
    """Discs that fill the outside of sharp bends."""
    turn = np.einsum("ij,ij->i", chain.side[:-1], chain.side[1:])
    at = np.flatnonzero((turn < 0.95) & mask)
    middle = chain.xy + chain.side * chain.edges.shift[:, None]
    return shapely.union_all(shapely.buffer(shapely.points(middle[at + 1]), half[at + 1], quad_segs=4)) if len(at) else shapely.Polygon()


def rounded(area, places):
    """Fill the inner corners where roads meet, only inside `places`."""
    if places.is_empty:
        return area
    near = area.intersection(places.buffer(ROUND + 1))
    fill = near.buffer(ROUND).buffer(-ROUND).intersection(places)
    return polygons(area.union(fill))


def soft_corners(area, nodes, radii=PATH_ROUND):
    """What fills the inner corners where paths meet. nodes: (point, half width) of each meeting place.

    A sharp fork gets a smaller curve, so that the ground between its two paths is not paved far from the meeting place.
    """
    parts = shapely.get_parts(polygons(area))
    tree, out = shapely.STRtree(parts), []
    for at, half in nodes:
        place = shapely.Point(at).buffer(half + PATH_REACH)
        near = shapely.union_all(parts[tree.query(place, predicate="intersects")]).intersection(place.buffer(max(radii) + 1))
        left = place
        for r in radii:
            for p in shapely.get_parts(polygons(near.buffer(r).buffer(-r).difference(near).intersection(left))):
                if p.area > 0.02 and p.within(place.buffer(-0.05)):
                    out.append(p)
                    left = left.difference(p.buffer(0.3))
    return polygons(shapely.union_all(out)) if out else shapely.Polygon()


def squared(polygon, tolerance=2.2, bend=14):
    """A drawn-looking version of a traced outline: few corners, and sides along the main direction where they nearly are."""
    ring = shapely.get_coordinates(shapely.Polygon(polygon.exterior).simplify(tolerance).exterior)[:-1]
    if len(ring) < 4:
        return polygon
    step = np.roll(ring, -1, 0) - ring
    size, angle = np.hypot(*step.T), np.degrees(np.arctan2(step[:, 1], step[:, 0]))
    turn = np.exp(4j * np.radians(angle))
    main = np.degrees(np.angle((turn * size**2).sum())) / 4
    off = (angle - main + 45) % 90 - 45
    fixed = np.where(np.abs(off) < bend, angle - off, angle)
    middle, d = ring + step / 2, np.column_stack((np.cos(np.radians(fixed)), np.sin(np.radians(fixed))))
    out = []
    for i in range(len(ring)):
        a, b = i - 1, i
        cross = d[a, 0] * d[b, 1] - d[a, 1] * d[b, 0]
        if abs(cross) < 0.2:
            out.append(ring[i])
            continue
        w = middle[b] - middle[a]
        p = middle[a] + d[a] * (w[0] * d[b, 1] - w[1] * d[b, 0]) / cross
        out.append(p if np.hypot(*(p - ring[i])) < 2.5 * tolerance else ring[i])
    result = polygons(shapely.Polygon(out))
    holes = shapely.union_all([shapely.Polygon(r).simplify(tolerance) for r in polygon.interiors])
    return polygons(result.difference(holes)) if 0.8 < result.area / shapely.Polygon(polygon.exterior).area < 1.25 else polygon.simplify(tolerance)


def disc(r):
    n = int(np.ceil(r / STEP))
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    return np.hypot(x, y) * STEP <= r


def nearer(mask, r):
    """Places within `r` metres of the mask. Worked out in strips side by side, which is much faster for a large area."""
    margin, h = int(r / STEP) + 2, len(mask)
    def strip(top):
        a = max(0, top - margin)
        part = mask[a:top + ROWS + margin]
        near = ndimage.distance_transform_edt(~part) * STEP <= r if part.any() else np.zeros(part.shape, bool)
        return near[top - a:top - a + ROWS]
    if h <= ROWS:
        return strip(0)
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        return np.concatenate(list(pool.map(strip, range(0, h, ROWS))))


def grown(mask, r):
    return nearer(mask, r)


def shrunk(mask, r):
    return ~nearer(~mask, r)


def roofs(known, points, ground):
    """Mask of the buildings: the known footprints, and roofs in the point cloud outside them.

    `ground`: where the cloud has ground points. A roof with ground under it comes from a later scan than the ground, so
    the building is newer than the footprints and the photo, and doesn't count.
    """
    more = grown(points, 1.0) & ~known
    label, count = ndimage.label(more)
    if not count:
        return known
    under = np.bincount(label.ravel(), shrunk(grown(ground, UNDER), UNDER).ravel(), minlength=count + 1) / np.bincount(label.ravel(), minlength=count + 1)
    real = under < 0.5
    real[0] = False
    return known | real[label]


def hedges(photo, built, near):
    """Grass and hedges that are clearly visible, also narrow strips of them: they part a parking area from a road, or its rows.

    `near`: mask of the places that matter; the rest of the lawns and woods is left out, which saves minutes on a large area.
    """
    green = (photo.hard < -0.3) & (photo.green > LEAF) & ~photo.dark & ~built & near
    label, count = ndimage.label(green)
    green = (np.bincount(label.ravel(), minlength=count + 1) * photo.pixel.prod() > STRIP_AREA)[label] & green
    return traced(photo, green, 1.6)


def traced(photo, mask, r):
    """The areas of a mask as polygons with smooth outlines; gaps narrower than 2 r close."""
    g = [shapely.Polygon(v["coordinates"][0], v["coordinates"][1:]) for v, _ in features.shapes(mask.astype("u1"), mask, transform=photo.transform)]
    if not g:
        return shapely.Polygon()
    wide = shapely.union_all(shapely.buffer(shapely.simplify(np.array(g), STEP), r, quad_segs=3))
    return polygons(shapely.union_all(shapely.buffer(shapely.simplify(shapely.get_parts(wide), 1.0), -r, quad_segs=3)))


def tidy(p, r=EVEN):
    """An outline as someone would draw it: no teeth or notches, only a few corners, and no small holes."""
    q = polygons(p.buffer(-r).buffer(2 * r).buffer(-r))
    parts = [shapely.Polygon(g.exterior, [h for h in g.interiors if shapely.Polygon(h).area > 25]) for g in shapely.get_parts(q)]
    return polygons(shapely.simplify(shapely.union_all(parts), 0.7)) if parts else q


def calm(g, beside, free, r=1.5):
    """Areas with calm outlines: few corners, and no slits or teeth, also not between them and the roads and walls next to them.

    `beside`: those roads and buildings, which the areas don't cover. `free`: grass strips and islands that stay.
    """
    if g.is_empty:
        return g
    place = g.buffer(2 * r + 1)
    beside, free = around(beside, place), around(free, place)
    q = shapely.union_all([g, beside]).buffer(r).buffer(-r - 1.0).buffer(1.0)                 # with what is beside it, so that joints stay closed
    q = shapely.simplify(polygons(q.intersection(g.buffer(1.5 * r)).difference(beside)), 0.8)
    return opened(polygons(shapely.union_all([q, q.buffer(0.9).intersection(beside.buffer(0.9)).intersection(q.buffer(0.9))]).difference(shapely.union_all([beside, free]))), 0.8)


def drive(photo, lot, lanes, built, others):
    """The way from a lot to the nearest road, over what looks most like asphalt. Returns (area, share of grass on it), or None.

    `others`: paths and further lots, which a drive may cross.
    """
    place = lot.buffer(FARTHEST)
    x0, y0, x1, y1 = place.bounds
    nx, ny = int((x1 - x0) / CELL) + 1, int((y1 - y0) / CELL) + 1
    x, y = np.meshgrid(x0 + CELL * np.arange(nx), y0 + CELL * np.arange(ny))
    at = np.stack((x, y), -1)
    hard = photo.sample(photo.hard, at)
    unseen = (photo.sample(photo.dark.astype("f4"), at) > 0.5) | (photo.sample(photo.covered.astype("f4"), at) > 0.5)
    here = lambda g: (shapely.prepare(g), shapely.contains_xy(g, x, y))[1]
    cost = np.where(unseen, 2.5, np.where(hard > 0.1, 1.0, 9.0))
    cost[here(around(others, place))] = 1.2
    cost[photo.sample(built.astype("f4"), at) > 0.3] = 60.0
    road, own = here(around(lanes, place)), here(lot)
    cost[own] = 0.3
    if not road.any() or not own.any():
        return None
    number, edges = np.arange(nx * ny).reshape(ny, nx), []
    for a, b, size in ((np.s_[:, :-1], np.s_[:, 1:], 1), (np.s_[:-1], np.s_[1:], 1), (np.s_[:-1, :-1], np.s_[1:, 1:], 2**0.5), (np.s_[:-1, 1:], np.s_[1:, :-1], 2**0.5)):
        edges.append((number[a].ravel(), number[b].ravel(), size * (cost[a] + cost[b]).ravel() / 2))
    i, j, w = (np.concatenate(v) for v in zip(*edges))
    graph = sparse.csr_matrix((w, (i, j)), (nx * ny, nx * ny))
    far, back, _ = dijkstra(graph, directed=False, indices=number[own], min_only=True, return_predecessors=True)
    end = number[road][np.argmin(far[number[road]])]
    if not np.isfinite(far[end]):
        return None
    way = [end]
    while back[way[-1]] >= 0:
        way.append(back[way[-1]])
    xy = np.column_stack((x.ravel()[way], y.ravel()[way]))
    grass = float((cost.ravel()[way] > 5).mean())
    if len(xy) > 4:
        smooth = ndimage.gaussian_filter1d(xy, 3, axis=0, mode="nearest")
        xy = np.vstack((xy[:1], smooth[2:-2], xy[-1:]))
    line = shapely.LineString(xy if len(xy) > 1 else np.vstack((xy, xy + 0.1)))
    return line.buffer(DRIVE), grass


def parking(photo, roads, lanes, built, known):
    """Parking areas and paved yards: open hard surfaces beside a road. Returns a list of (polygon, facts).

    `built`: mask of the buildings. An area counts as beside a road when it touches the lanes, not just a footpath. `known` are areas that the map calls parking; they say where to look, the photo gives the shape.
    """
    road, lane, mapped = (photo.paint(g) for g in (roads, lanes, known.buffer(1)))
    seen = photo.hard > 0.1
    guess = photo.paint(known.buffer(-1)) & (photo.dark | (photo.hard > -0.3)) & ~seen         # tree shadow inside a mapped area
    open_ground = (seen | guess) & ~built
    wide = shrunk(open_ground, LOT_WIDTH)
    open_ground |= photo.dark & ~built & grown(wide, LOT_WIDTH + INTO_SHADE)                    # up to the trees or the wall that cast it
    wide = shrunk(open_ground, LOT_WIDTH)
    strips = photo.strips = hedges(photo, built, grown(wide, LOT_WIDTH + BESIDE_LOT))
    planted = photo.paint(strips)
    closed = shrunk(grown(open_ground, 1.6), 1.6) & ~built & ~planted                    # cars and their shadows
    free = closed & ~road
    free = grown(shrunk(free, LOT_WIDTH), LOT_WIDTH) & free
    label, count = ndimage.label(free)
    area = np.bincount(label.ravel(), minlength=count + 1) * photo.pixel.prod()
    share = np.bincount(label.ravel(), mapped.ravel(), minlength=count + 1) * photo.pixel.prod()
    beside = np.bincount(label.ravel(), grown(lane, 3.5).ravel(), minlength=count + 1) > 4 / STEP
    keep = (area > LOT_AREA) & (beside | (share > 0.3 * area))
    keep[0] = False

    def one(found):
        g, k = found[0], int(found[1])
        p = shapely.Polygon(g["coordinates"][0], [r for r in g["coordinates"][1:] if shapely.Polygon(r).area > 40])
        traced = p
        if share[k] < 0.3 * area[k]:                     # without a map area, only the simple main shape is believable
            p = max(shapely.get_parts(polygons(p.buffer(-4).buffer(4))), key=lambda q: q.area, default=shapely.Polygon())
            if p.area < LOT_AREA:
                return []
        p = squared(tidy(p).simplify(STEP)) if not tidy(p).is_empty else p
        # close the narrow gap that is left between the area and the road
        near = around(roads, p.buffer(5))
        p = polygons(p.union(near.intersection(p.buffer(4))).buffer(1.5).buffer(-1.5).intersection(p.buffer(3)).difference(near))
        p = polygons(p.difference(around(strips, p)))
        r0, r1, c0, c1 = window(photo, traced)
        block = (label[r0:r1, c0:c1] == k)
        visible = float(seen[r0:r1, c0:c1][block].mean())
        p = tidy(p, 1.0)
        p = polygons(p.union(p.buffer(0.6).intersection(near.buffer(0.6))).buffer(-0.4).buffer(0.4).difference(near).difference(around(strips, p)))       # no slit along the road
        return [(q, dict(mapped=float(share[k] / area[k]), visible=visible)) for q in shapely.get_parts(opened(p, 1.0)) if q.area > 0.6 * LOT_AREA]

    areas = features.shapes(np.where(keep[label], label, 0).astype("i4"), keep[label], transform=photo.transform)
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        out = [v for found in pool.map(one, areas) for v in found]
    return reached(photo, out, roads, lanes, built)


def reached(photo, lots, roads, lanes, built):
    """The lots that cars can drive to: those apart from the road get a drive, or are left out if nothing says that they are lots."""
    shapes, facts = [g for g, _ in lots], [f for _, f in lots]
    linked = [g.dwithin(lanes, 0.3) and g.buffer(0.3).intersection(around(lanes, g.buffer(1))).area > 0.3 * 2.5 for g in shapes]
    while not all(linked):                                         # a lot may also be reached through another one
        grown = False
        for i, g in enumerate(shapes):
            if not linked[i] and any(linked[j] and g.dwithin(shapes[j], 0.3) for j in range(len(shapes)) if j != i):
                linked[i] = grown = True
        if not grown:
            break
    out = [(g, f) for g, f, on in zip(shapes, facts, linked) if on]
    apart = sorted(((g, f) for g, f, on in zip(shapes, facts, linked) if not on), key=lambda v: v[0].distance(lanes))
    for g, f in apart:
        place = g.buffer(FARTHEST)
        goal = polygons(shapely.union_all([around(lanes, place), *(q for q, _ in out if q.intersects(place))]))
        found = drive(photo, g, goal, built, roads) if g.distance(goal) < FARTHEST else None
        if found is None or found[1] > (0.6 if f["mapped"] > 0.3 else 0.15):
            continue
        way = polygons(found[0].difference(goal))
        whole = polygons(g.union(way))
        whole = polygons(whole.union(whole.buffer(2.5).buffer(-2.5).intersection(way.buffer(3))).difference(around(roads, whole)))
        out += [(q, dict(f, drive=True)) for q in shapely.get_parts(polygons(whole.simplify(0.3))) if q.area > 8]
    return out


def window(photo, g):
    """Rows and columns of the photo that hold a geometry."""
    (r1, r0), (c0, c1) = photo.pixels(np.array([[g.bounds[0], g.bounds[1]], [g.bounds[2], g.bounds[3]]]))
    h, w = photo.hard.shape
    r0, r1, c0, c1 = int(np.clip(r0, 0, h)), int(np.clip(r1 + 2, 0, h)), int(np.clip(c0, 0, w)), int(np.clip(c1 + 2, 0, w))
    return r0, max(r0, r1), c0, max(c0, c1)                # empty for a place outside the photo
