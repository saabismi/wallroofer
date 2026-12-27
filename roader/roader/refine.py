"""Shapes that the road lines don't have, read from the photo: grass islands and medians, slip lanes and wide corners."""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import shapely
from rasterio import features
from scipy import ndimage

from . import shapes
from .photo import STEP

ISLAND = 14.0            # square metres of the smallest island
GRASS = 0.135           # greenness of the photo from which an island is grass; oily asphalt in junctions reaches 0.13
WORN = 0.11             # the same for grass along the edge of a road
SIMPLE = 0.62           # share of its hull that a small island fills
THIN = 0.5              # metres; half the width an island must have somewhere
LANE = 1.4              # metres; half the width of the narrowest slip lane
YARD = 6.5              # metres; an area with more than twice this width is a yard, not a lane
EDGE = 40.0             # square metres that grass at the edge of a road must cover to be believed
WIDER = 1.8             # metres; half the width that a road must gain where it only gets wider
AWAY = 8.0              # metres between the two ends of a slip lane, at least
SCRAP = 12.0            # square metres; less grass than this between a curve and a path is paved over
BESIDE = 3.0            # metres that a curve may reach into ground that trees or shade hide
SMOOTH = 2.5            # metres; tongues of a curve narrower than twice this are left out
BEND = 55.0             # metres from a junction where curves are looked for
CLOSE = 14.0            # metres; nodes in the same square of this size share one look at the photo
WIDE_BEND = 22.0        # metres, radius of the widest curve where the photo shows it
TIGHT_BEND = 9.0        # the same where trees or shadow hide the ground
CORNER = 40.0           # metres from a junction where the photo may widen a road


def disc(r):
    n = int(np.ceil(r / STEP))
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    return np.hypot(x, y) * STEP <= r + 1e-6


def crowns(covered):
    """What hides the ground, without lamp posts and wires, which are thin."""
    return ndimage.binary_dilation(ndimage.binary_opening(covered, disc(2.0)), disc(1.5)) & covered


def curved(ring, rounds=2):
    """A drawn-looking line: few corners, each cut twice so that it reads as a bend."""
    p = shapely.get_coordinates(ring)[:-1]
    for _ in range(rounds):
        q = np.roll(p, -1, 0)
        far = np.clip(np.hypot(*(q - p).T), 1e-6, None)[:, None]
        cut = np.minimum(0.25, 2.5 / far)                      # long sides stay straight
        p = np.stack((p + (q - p) * cut, q - (q - p) * cut), 1).reshape(-1, 2)
    return p


def outlines(photo, mask, corner, soft=2.0, tolerance=0.6):
    """Polygons of a mask with calm sides."""
    even = ndimage.gaussian_filter(mask.astype("f4"), soft) > 0.5
    r, c = corner
    move = photo.transform * photo.transform.translation(c, r)
    out = []
    for g, _ in features.shapes(even.astype("u1"), even, transform=move):
        g = shapely.geometry.shape(g).simplify(tolerance)
        if len(g.exterior.coords) > 3:
            out.append(shapely.make_valid(shapely.Polygon(curved(g.exterior), [curved(h) for h in g.interiors if shapely.Polygon(h).area > ISLAND])))
    return shapes.polygons(shapely.union_all(out)) if out else shapely.Polygon()


def refine(photo, lanes, others, nodes, block=2000, margin=150):
    """Islands to cut out of the roads, and paved areas to add to the lanes. The photo is read in blocks to save memory.

    lanes: area of the lanes on the ground. others: areas that are something else, such as footpaths, sidewalks and parking.
    nodes: points where roads meet.
    """
    h, w = photo.hard.shape
    islands, extra = [], []
    lane, other = photo.paint(lanes), photo.paint(others.buffer(0.4))
    near = np.ones((h, w), bool)
    if len(nodes):
        r, c = (np.round(v).astype(int) for v in photo.pixels(nodes))
        ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        near[r[ok], c[ok]] = False
        near = ndimage.distance_transform_edt(near) * STEP < CORNER

    def one(corner):
        r, c = corner
        top, left = max(0, r - margin), max(0, c - margin)
        cut = np.s_[top:r + block + margin, left:c + block + margin]
        if not lane[cut].any():
            return None
        here = shapely.box(*(photo.transform * (c, min(r + block, h))), *(photo.transform * (min(c + block, w), r)))
        return [g.intersection(here) for g in one_block(photo, lane[cut], other[cut], near[cut], cut, (top, left))]

    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        for found in pool.map(one, [(r, c) for r in range(0, h, block) for c in range(0, w, block)]):
            if found:
                islands.append(found[0])
                extra.append(found[1])
    return tuple(shapes.polygons(shapely.union_all(v)) if v else shapely.Polygon() for v in (islands, extra))


def corners(area, r):
    """What rounding the inner corners of each part by a radius adds. Two carriageways that don't meet stay apart."""
    return shapes.polygons(shapely.union_all([p.buffer(r).buffer(-r) for p in shapely.get_parts(area)]).difference(area))


def curves(photo, lanes, others, nodes):
    """What the lanes lack where roads meet: the wide curves of slip lanes and corners, up to the grass that the photo shows."""
    seen, kept = photo.hard > 0, {}
    for x, y in nodes:                                     # one look is enough for nodes close together
        kept.setdefault((x // CLOSE, y // CLOSE), (x, y))

    def one(node):
        place = shapely.Point(node).buffer(BEND)
        r0, r1, c0, c1 = shapes.window(photo, place)
        if r1 - r0 < 3 or c1 - c0 < 3:                     # the map goes on beyond the photo
            return []
        near = shapes.around(lanes, place.buffer(WIDE_BEND)).intersection(place.buffer(WIDE_BEND))
        beside = shapes.around(others, place.buffer(WIDE_BEND))
        full = shapes.polygons(shapely.union_all([shapely.Polygon(p.exterior) for p in shapely.get_parts(shapes.polygons(near))]))
        wide, tight = (shapes.polygons(corners(full, r).intersection(place)) for r in (WIDE_BEND, TIGHT_BEND))
        if wide.is_empty:
            return []
        cut = np.s_[r0:r1, c0:c1]
        room = features.rasterize([wide.union(tight).buffer(4)], (r1 - r0, c1 - c0), transform=photo.transform * photo.transform.translation(c0, r0)) > 0
        hidden = photo.dark[cut] | crowns(photo.covered[cut])
        grass = outlines(photo, ndimage.binary_opening((photo.hard[cut] < -0.1) & ~hidden, disc(THIN)) & room, (r0, c0), 1.2, 0.4)
        paved = outlines(photo, seen[cut] & ~hidden & room, (r0, c0), 1.2, 0.4)
        unseen = outlines(photo, hidden & room, (r0, c0), 1.2, 0.4).intersection(near.buffer(BESIDE))
        more = shapes.polygons(wide.intersection(paved.union(unseen)).union(tight).difference(shapely.union_all([grass, beside])))
        more = shapes.opened(near.union(more), SMOOTH).difference(near)                 # no teeth or thin tongues along the edge
        whole = shapes.polygons(shapely.union_all([full, more]))
        nicks = [p for p in shapely.get_parts(corners(whole, WIDE_BEND)) if p.area < SCRAP]
        more = shapes.polygons(shapely.union_all([more, *nicks]).intersection(place).difference(beside))
        more = [p for p in shapely.get_parts(shapes.opened(more, 0.2)) if p.area > 2]
        around = shapely.union_all([near, beside.intersection(place), *more])
        return more + [h for p in shapely.get_parts(shapes.polygons(around)) for h in map(shapely.Polygon, p.interiors) if h.area < SCRAP and more]

    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        out = [p for found in pool.map(one, kept.values()) for p in found]
    return shapes.polygons(shapely.union_all(out)) if out else shapely.Polygon()


def one_block(photo, lane, other, near, cut, corner):
    hard, hidden = photo.hard[cut], photo.dark[cut] | crowns(photo.covered[cut])
    soft = (hard < -0.1) & ~hidden
    # islands: grass inside the roads
    seed = ndimage.binary_opening(soft & lane, disc(THIN))
    seed = ndimage.binary_fill_holes(ndimage.binary_closing(seed, disc(1.2))) & lane          # bushes and signs on them
    seed |= ndimage.binary_closing(seed | ~lane, disc(2.6)) & lane & hidden                    # trees between the grass and the edge
    label, n = ndimage.label(seed)
    size = np.bincount(label.ravel(), minlength=n + 1) * STEP**2
    rim = np.bincount(label.ravel(), (ndimage.binary_dilation(~lane, disc(0.8)) & seed).ravel(), minlength=n + 1) * STEP**2 > 0.1 * size
    keep = size > np.where(rim, EDGE, ISLAND)
    keep[0] = False
    boxes = ndimage.find_objects(label)
    for k in np.flatnonzero(keep):                         # grass with a simple shape; not the ragged rim of a shadow or a bus
        part = label[boxes[k - 1]] == k
        r, c = np.nonzero(part)
        hull = shapely.convex_hull(shapely.multipoints(np.column_stack((c, r)))).buffer(0.5).area
        if rim[k] and (soft[boxes[k - 1]][part].mean() < 0.6 or near[boxes[k - 1]][part].mean() < 0.5):
            keep[k] = False                                # along a road its measured edge is better than this
            continue
        keep[k] = photo.green[cut][boxes[k - 1]][part].mean() > (WORN if rim[k] else GRASS) and (rim[k] or len(r) > SIMPLE * hull or size[k] > 5 * EDGE)
    islands = outlines(photo, keep[label], corner, 1.2, 0.4)
    # lanes that the map lines leave out
    solid = (hard > 0.3) & ~hidden & ~other
    free = ndimage.binary_opening(solid & ~lane, disc(LANE))
    label, n = ndimage.label(free)
    if not n:
        return islands, shapely.Polygon()
    index = np.arange(n + 1)
    size = np.bincount(label.ravel(), minlength=n + 1) * STEP**2
    deep = np.zeros(n + 1)
    deep[1:] = ndimage.maximum(ndimage.distance_transform_edt(free) * STEP, label, index[1:])
    touch = ndimage.binary_dilation(lane, disc(1.3)) & free
    good = np.zeros(n + 1, bool)
    boxes = ndimage.find_objects(label)
    for k in np.flatnonzero((size > 25) & (deep < YARD)):
        if k == 0:
            continue
        s = boxes[k - 1]
        mine = label[s] == k
        ends, m = ndimage.label(touch[s] & mine, np.ones((3, 3)))
        if not m:
            continue
        contact = np.bincount(ends.ravel())[1:].sum() * STEP / 1.3          # metres along the lanes, roughly
        middle = np.array(ndimage.center_of_mass(ends > 0, ends, np.arange(1, m + 1))) * STEP
        apart = max(np.hypot(*(a - b)) for a in middle for b in middle) if m > 1 else 0
        at_corner = near[s][mine].mean() > 0.5
        good[k] = at_corner and (apart > AWAY or (deep[k] > WIDER and size[k] > 60 and contact > 0.35 * size[k] / deep[k]))
    more = good[label]
    more = (ndimage.binary_closing(more | lane, disc(1.2)) & ~lane & ~soft & ~other) & ndimage.binary_dilation(more, disc(1.5)) | more
    shape = outlines(photo, more | (lane & ndimage.binary_dilation(more, disc(2.5))), corner, 2.5, 0.9)
    return islands, shape
