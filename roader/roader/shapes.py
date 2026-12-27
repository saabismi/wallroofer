"""From edges to the areas of lanes, sidewalks, kerbs, footpaths and parking areas."""
import numpy as np
import shapely
from affine import Affine
from rasterio import features
from scipy import ndimage

from .photo import STEP

ROUND = 5.0             # metres, corner radius where roads meet
SLIVER = 0.3            # metres; anything narrower than twice this is dropped
LOT_AREA = 150          # square metres of the smallest parking area found from the photo alone
LEAF = 0.09             # greenness of grass and leaves, at least
STRIP_AREA = 15         # square metres of a strip of grass that stays; less than that may be a green car
UNDER = 1.5             # metres to the next ground point, for ground that was measured before a building was there
BLOCK, MARGIN = 500, 30  # pixels; the photo is traced in squares of this size, with a margin
LOT_WIDTH = 2.8         # metres; half the width a parking area has everywhere


def polygons(g):
    """Only the polygons of a geometry, as one valid geometry."""
    parts = [p for p in shapely.get_parts(shapely.make_valid(g)) if p.geom_type in ("Polygon", "MultiPolygon") and p.area > 0.01]
    return shapely.union_all(parts) if parts else shapely.Polygon()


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
    return shapely.union_all(shapely.buffer(shapely.points(chain.xy[at + 1]), half[at + 1], quad_segs=4)) if len(at) else shapely.Polygon()


def rounded(area, places):
    """Fill the inner corners where roads meet, only inside `places`."""
    if places.is_empty:
        return area
    near = area.intersection(places.buffer(ROUND + 1))
    fill = near.buffer(ROUND).buffer(-ROUND).intersection(places)
    return polygons(area.union(fill))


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


def grown(mask, r):
    return ndimage.distance_transform_edt(~mask) * STEP <= r


def shrunk(mask, r):
    return ndimage.distance_transform_edt(mask) * STEP > r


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


def hedges(photo, built, places=None):
    """Grass and hedges that are clearly visible, also narrow strips of them: they part a parking area from a road, or its rows.

    A list of polygons, cut along the squares in which the photo is traced. Squares without any of `places` (a mask) are left out.
    """
    green = (photo.hard < -0.3) & (photo.green > LEAF) & ~photo.dark & ~built
    label, count = ndimage.label(green)
    green = (np.bincount(label.ravel(), minlength=count + 1) * photo.pixel.prod() > STRIP_AREA)[label] & green
    (h, w), out = green.shape, []
    for r in range(0, h, BLOCK):                          # in blocks: all the woods of a town are one shape, which takes minutes
        for c in range(0, w, BLOCK):
            top, left = max(0, r - MARGIN), max(0, c - MARGIN)
            part = np.s_[top:r + BLOCK + MARGIN, left:c + BLOCK + MARGIN]
            if places is not None and not places[part].any():
                continue
            cut = green[part]
            place = photo.transform * Affine.translation(left, top)
            g = [shapely.Polygon(v["coordinates"][0], v["coordinates"][1:]) for v, _ in features.shapes(cut.astype("u1"), cut, transform=place)]
            if g:
                here = shapely.box(*sorted_box(photo.transform * (c, r), photo.transform * (min(c + BLOCK, w), min(r + BLOCK, h))))
                whole = shapely.union_all(shapely.make_valid(shapely.buffer(shapely.simplify(shapely.buffer(g, 0.8, quad_segs=2), 1.0), -0.8, quad_segs=2)))
                out += [p for p in shapely.get_parts(whole.intersection(here)) if p.geom_type == "Polygon" and p.area > 0.01]
    return out


def sorted_box(a, b):
    """Bounds of the rectangle between two corners."""
    return min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])


def parking(photo, roads, lanes, built, known):
    """Parking areas and paved yards: open hard surfaces beside a road. Returns a list of (polygon, facts).

    `built`: mask of the buildings. An area counts as beside a road when it touches the lanes, not just a footpath. `known` are areas that the map calls parking; they say where to look, the photo gives the shape.
    """
    road, lane, mapped = (photo.paint(g) for g in (roads, lanes, known.buffer(1)))
    seen = photo.hard > 0.1
    guess = photo.paint(known.buffer(-1)) & (photo.dark | (photo.hard > -0.3)) & ~seen         # tree shadow inside a mapped area
    open_ground = (seen | guess) & ~built
    wide = open_ground & ~road
    strips = hedges(photo, built, shrunk(grown(wide, 1.6), LOT_WIDTH + 1.0))
    beds = shapely.STRtree(strips)
    planted = photo.paint(shapely.multipolygons(strips))
    closed = shrunk(grown(open_ground, 1.6), 1.6) & ~built & ~planted                    # cars and their shadows
    free = closed & ~road
    free = grown(shrunk(free, LOT_WIDTH), LOT_WIDTH) & free
    label, count = ndimage.label(free)
    area = np.bincount(label.ravel(), minlength=count + 1) * photo.pixel.prod()
    share = np.bincount(label.ravel(), mapped.ravel(), minlength=count + 1) * photo.pixel.prod()
    beside = np.bincount(label.ravel(), grown(lane, 3.5).ravel(), minlength=count + 1) > 4 / STEP
    keep = (area > LOT_AREA) & (beside | (share > 0.3 * area))
    keep[0] = False
    out = []
    for g, k in features.shapes(np.where(keep[label], label, 0).astype("i4"), keep[label], transform=photo.transform):
        k = int(k)
        p = shapely.Polygon(g["coordinates"][0], [r for r in g["coordinates"][1:] if shapely.Polygon(r).area > 40])
        traced = p
        if share[k] < 0.3 * area[k]:                     # without a map area, only the simple main shape is believable
            p = max(shapely.get_parts(polygons(p.buffer(-4).buffer(4))), key=lambda q: q.area, default=shapely.Polygon())
            if p.area < LOT_AREA:
                continue
        p = squared(p.simplify(STEP))
        # close the narrow gap that is left between the area and the road
        near = around(roads, p.buffer(5))
        p = polygons(p.union(near.intersection(p.buffer(4))).buffer(1.5).buffer(-1.5).intersection(p.buffer(3)).difference(near))
        p = polygons(p.difference(shapely.union_all([strips[i] for i in beds.query(p)])))
        r0, r1, c0, c1 = window(photo, traced)
        block = (label[r0:r1, c0:c1] == k)
        visible = float(seen[r0:r1, c0:c1][block].mean())
        for q in shapely.get_parts(opened(p, 1.5)):
            if q.area > 0.6 * LOT_AREA:
                out.append((q, dict(mapped=float(share[k] / area[k]), visible=visible)))
    return out


def window(photo, g):
    """Rows and columns of the photo that hold a geometry; none of them where it is outside the photo."""
    (r1, r0), (c0, c1) = photo.pixels(np.array([[g.bounds[0], g.bounds[1]], [g.bounds[2], g.bounds[3]]]))
    h, w = photo.hard.shape
    r0, c0 = min(max(int(r0), 0), h), min(max(int(c0), 0), w)
    return r0, max(min(int(r1) + 2, h), r0), c0, max(min(int(c1) + 2, w), c0)
