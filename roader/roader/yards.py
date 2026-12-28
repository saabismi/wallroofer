"""Driveways, private parking and paved yards: how each house is reached from the street, and the paved ground around it."""
import numpy as np
import shapely
from rasterio import features
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra

from . import shapes
from .photo import STEP

HOUSE = 50.0            # square metres of the smallest building that gets a driveway; sheds and garages are reached along the way
REACHED = 9.0           # metres; a house this close to a street, a lot or a driveway needs none of its own
DOOR = 4.0              # the same for a footpath
NEAR = 22.0             # metres around buildings where paved ground belongs to a yard
WIDTH = 3.0             # metres, of a driveway
STEEP = 0.28            # slope of a bank or a cliff that no car drives over
CELL = 1.2              # metres between the places among which its way is searched
FARTHEST = 160.0        # metres of the longest driveway
LAWN = 0.55             # share of clearly visible grass from which no driveway is believable, and a length for which it doesn't matter
SHORT = 14.0
EXIT = 30.0             # metres of paved way that a new exit to the street is worth
TIP = 1.5               # metres; half the width from which a yard's end counts as a spike
AREA = 30.0             # square metres of the smallest paved yard
PAVED = 0.15            # hardness of the photo from which ground counts as paved
COST = dict(paved=1.0, dark=2.0, crown=3.0, grass=6.0, foot=1.6, building=400.0, street=0.02)


def steep(photo):
    """Banks and cliffs. What the photo clearly shows as paved is none, whatever the few points of the lidar say."""
    return (photo.slope > STEEP) & ~((photo.hard > 0.5) & (photo.shade < 0.5))


def paved(photo, houses, built, taken):
    """Paved ground beside buildings that the photo shows clearly, as calm polygons."""
    near = shapes.grown(photo.paint(houses), NEAR)
    room = near & ~built & ~taken & ~steep(photo)
    hard = (photo.hard > np.where(photo.shade > 0.5, 0.35, PAVED)) & ~photo.covered & room
    hard = ndimage.binary_opening(hard | taken, shapes.disc(1.0)) & hard
    wide = shapes.shrunk(hard, shapes.LOT_WIDTH)                                            # a wide yard goes on through the shade of a building, up to its wall
    far = shapes.INTO_SHADE
    hard |= photo.dark & ~photo.covered & room & shapes.grown(wide, shapes.LOT_WIDTH + far) & shapes.grown(built, far)
    hard = shapes.shrunk(shapes.grown(hard, 1.8), 1.8) & room                       # cars, their shadows and single trees
    whole = hard | taken                                                            # a driveway goes on right up to its street or lot
    hard = shapes.grown(shapes.shrunk(whole, 1.3), 1.3) & hard
    label, count = ndimage.label(hard)
    keep = np.bincount(label.ravel(), minlength=count + 1) * photo.pixel.prod() > AREA
    keep[0] = False
    out = []
    for g, _ in features.shapes(hard.astype("u1"), keep[label], transform=photo.transform):
        p = shapes.tidy(shapely.Polygon(g["coordinates"][0], [r for r in g["coordinates"][1:] if shapely.Polygon(r).area > 25]).simplify(STEP), 1.2)
        for q in shapely.get_parts(p):
            q = shapes.squared(q, 1.6)
            out += [v for v in shapely.get_parts(q) if v.area > 0.7 * AREA]
    return out


class Ways:
    """The cheapest ways from houses to the streets."""

    def __init__(self, photo, streets, foot, built):
        x0, y0, x1, y1 = photo.bounds
        self.corner, self.size = np.array((x0, y1)), (int((y1 - y0) / CELL), int((x1 - x0) / CELL))
        self.photo = photo
        ny, nx = self.size
        n = int(round(CELL / STEP))
        def cells(mask):
            """Share of each cell that a mask of the photo covers."""
            part = mask[:ny * n, :nx * n].astype("f4")
            part = np.pad(part, ((0, ny * n - part.shape[0]), (0, nx * n - part.shape[1])))
            return part.reshape(ny, n, nx, n).mean((1, 3))
        hard = photo.hard > PAVED                                      # the photo often shows the ground also in the shade and between branches
        hard, dark, crown = cells(hard), cells(photo.dark & ~photo.covered & ~hard), cells(photo.covered & ~hard)
        grass = np.clip(1 - hard - dark - crown, 0, 1)
        self.lawn = grass > 0.6
        self.cost = COST["paved"] * hard + COST["dark"] * dark + COST["crown"] * crown + COST["grass"] * grass
        self.cost[cells(photo.paint(foot)) > 0.3] = COST["foot"]
        self.cost += COST["building"] * cells(shapes.grown(built, 0.4))
        self.cost += COST["building"] * (cells(steep(photo)) > 0.3)
        self.street = cells(photo.paint(streets)) > 0.5
        self.cost[self.street] = COST["street"]
        self.used = self.street.copy()

    def cell(self, xy):
        d = (np.asarray(xy) - self.corner) * (1, -1) / CELL
        return np.clip(d[..., 1].astype(int), 0, self.size[0] - 1), np.clip(d[..., 0].astype(int), 0, self.size[1] - 1)

    def to(self, place):
        """Cells of the way from a house or a paved yard to the nearest street or driveway, and what it costs."""
        ring = shapely.segmentize(place.exterior, CELL / 2)
        r, c = self.cell(shapely.get_coordinates(ring))
        for reach in (FARTHEST / 4, FARTHEST):                               # most streets are near; a small search is much faster
            way, price = self.look(r, c, reach)
            if way is not None:
                break
        return way, price

    def look(self, r, c, reach):
        m = int(reach / CELL)
        r0, c0 = max(0, r.min() - m), max(0, c.min() - m)
        cut = np.s_[r0:r.max() + m, c0:c.max() + m]
        cost, street = self.cost[cut], self.used[cut]
        number, edges = np.arange(cost.size, dtype="i4").reshape(cost.shape), []
        for a, b, far in ((np.s_[:, :-1], np.s_[:, 1:], 1), (np.s_[:-1], np.s_[1:], 1), (np.s_[:-1, :-1], np.s_[1:, 1:], 2**0.5), (np.s_[:-1, 1:], np.s_[1:, :-1], 2**0.5)):
            edges.append((number[a].ravel(), number[b].ravel(), (far * CELL / 2 * (cost[a] + cost[b])).ravel()))
        i, j, w = (np.concatenate(v) for v in zip(*edges))
        graph = sparse.csr_matrix((w, (i, j)), (cost.size,) * 2)
        far, back, _ = dijkstra(graph, directed=False, indices=np.unique(number[r - r0, c - c0]), min_only=True, return_predecessors=True, limit=reach * COST["dark"])
        ends = number[street]
        if not len(ends) or not np.isfinite(far[ends]).any():
            return None, np.inf
        price = far[ends] + EXIT * self.street[cut][street]                     # rather on from another driveway than a new one from the street
        way = [ends[np.argmin(price)]]
        while back[way[-1]] >= 0:
            way.append(back[way[-1]])
        a, b = np.divmod(np.array(way[::-1]), cost.shape[1])
        return (a + r0) * self.size[1] + b + c0, price.min()

    def places(self, way):
        r, c = np.divmod(way, self.size[1])
        return self.corner + np.column_stack((c + 0.5, -r - 0.5)) * CELL


def driveways(photo, houses, pieces, streets, foot, built):
    """Unbroken driveways from the street to every house and paved yard that has no other way to it. Houses on the same way share it."""
    if streets.is_empty:
        return []
    shapely.prepare(streets)
    shapely.prepare(foot)
    far = [g for g in houses if g.area > HOUSE and not streets.dwithin(g, REACHED) and not foot.dwithin(g, DOOR)]
    far = [shapely.Polygon(g.exterior).buffer(2.5, join_style="mitre") for g in far]
    far += [g for g in pieces if g.area > 2 * AREA and not streets.dwithin(g, 0.3) and not foot.dwithin(g, 0.3)]
    ways = Ways(photo, streets, foot, built)
    far = [g for h in far for g in shapely.get_parts(shapes.polygons(h)) if g.area > 1]
    waiting = {n: ways.to(g)[1] for n, g in enumerate(far)}                   # the nearest first; the next houses go on from its driveway
    out = []
    for n in sorted(waiting, key=waiting.get):
        way, _ = ways.to(far[n])
        if way is None:
            continue
        length = CELL * len(way)
        if length > FARTHEST or length > SHORT and ways.lawn.ravel()[way].mean() > LAWN:
            continue
        ways.used.ravel()[way] = True
        ways.cost.ravel()[way] = COST["street"]
        xy = ways.places(way)
        if len(xy) > 3:
            smooth = ndimage.gaussian_filter1d(xy, 2.0, axis=0, mode="nearest")
            xy = np.vstack((xy[:1], smooth[1:-1], xy[-1:]))
        if len(xy) > 1:
            out.append(shapely.LineString(xy).simplify(0.3))
    return out


def apart(g):
    """A yard, and the wide areas in it one by one: each may have its own surface."""
    wide = [q for q in shapely.get_parts(shapes.opened(g, shapes.LOT_WIDTH)) if q.area > 4 * AREA]
    rest = [q for q in shapely.get_parts(shapes.polygons(g.difference(shapely.union_all(wide)))) if q.area > 0.01] if wide else [g]
    for q in rest:
        near = max(range(len(wide)), key=lambda i: wide[i].buffer(0.1).intersection(q).area) if wide and q.area < 3 * AREA else None
        if near is None:
            wide.append(q)
        else:
            wide[near] = shapes.polygons(shapely.union_all([wide[near], q]))
    return [q for w in wide for q in shapely.get_parts(w) if q.area > 0.01]


def find(photo, houses, plan, built, drawn=None, leave=None, highways=None):
    """Yards as (polygon, facts): paved ground beside houses that a street or a driveway reaches, and the driveways themselves.

    `drawn`: yards drawn by hand, a table with an attribute `surface`; they win over what the photo shows. With the surface none, nothing is paved there.
    The drawn ones may have an attribute `under`: the height in metres of an opening in a building, through which the ground goes on.
    `leave`: places that stay free, such as sports fields and pools.
    `highways`: roads that no driveway joins or crosses.
    """
    zone = lambda *kinds: plan.zone("main", *kinds)
    streets, foot = zone("lane", "lot"), zone("foot", "walk")
    taken = shapely.union_all([streets, foot, plan.islands, plan.zone("low", "lane", "walk", "foot"), plan.decks])
    roofs = shapely.union_all(shapely.buffer(houses, 0.3, join_style="mitre"))
    leave = shapely.Polygon() if leave is None else leave
    if highways is not None and not highways.is_empty:
        beside = shapes.polygons(highways.buffer(shapes.APART))
        streets = shapes.polygons(streets.difference(beside))
        leave = shapes.polygons(leave.union(beside))
    built = built | photo.paint(leave.buffer(1.0))
    houses = [g for g in houses if g.intersects(shapely.box(*photo.bounds))]
    by_hand = []
    if drawn is not None and "under" in drawn:
        through = shapes.polygons(shapely.union_all([shapely.Polygon(), *(shapely.force_2d(g) for g, h in zip(drawn.geometry, drawn["under"]) if h and h > 0)]))
        roofs, built = shapes.polygons(roofs.difference(through)), built & ~photo.paint(through)
    if drawn is not None:
        for g, surface in zip(drawn.geometry, drawn["surface"]):
            by_hand.append((shapes.polygons(shapely.force_2d(g).difference(shapely.union_all([taken, roofs]))), surface))
        taken = shapely.union_all([taken, *(g for g, _ in by_hand)])
    pieces = paved(photo, shapely.union_all(houses), built, photo.paint(taken.buffer(0.4)))
    lines = driveways(photo, houses, pieces, streets, foot, built)
    drives = shapely.union_all([g.buffer(WIDTH / 2) for g in lines]) if lines else shapely.Polygon()
    whole = shapely.union_all([drives, *pieces])
    whole = shapes.polygons(whole.buffer(2.0).buffer(-2.0))                                # round inner corners where a driveway meets a yard
    beside = shapes.polygons(whole.buffer(1.5).intersection(taken.buffer(1.5)))
    whole = shapes.polygons(shapely.union_all([whole, beside]).buffer(-0.7).buffer(0.7).difference(shapely.union_all([taken, roofs, leave])))
    whole = shapes.opened(shapely.simplify(whole, 0.2), 0.8)
    thin = whole.difference(shapes.opened(whole, 1.2).buffer(0.05)).intersection(shapely.union_all([streets, foot]).buffer(2.5))
    whole = shapes.opened(shapes.polygons(whole.difference(thin)), 0.8)                     # no strips along streets and paths
    shapely.prepare(drives)
    ways = shapely.union_all([streets, foot, *(g for g, surface in by_hand if surface != "none")]).buffer(0.3)
    shapely.prepare(ways)
    out = [(g, dict(mapped=0.0, visible=1.0, yard="drawn", drawn=surface)) for g, surface in by_hand if not g.is_empty and surface != "none"]
    passage = drives.buffer(0.6).difference(shapely.union_all(houses)).intersection(shapely.union_all([taken, roofs.buffer(0.7)]))      # a tight place between two houses
    whole = shapes.polygons(shapely.union_all([whole, shapes.polygons(passage.difference(taken))]))
    walls = shapes.polygons(shapely.union_all([taken, roofs]))
    before = [g for g in shapely.get_parts(whole) if g.intersects(ways)]
    whole = shapes.calm(whole, walls, leave if photo.strips is None else leave.union(photo.strips))
    whole = shapes.polygons(shapely.union_all([whole, drives.difference(shapely.union_all([walls, leave]))]))       # nothing breaks a driveway
    cut = [g for g in shapely.get_parts(whole) if not g.intersects(ways) and g.area > 0.5 * AREA]
    necks = [g for g in before if any(g.intersects(q) for q in cut)]                       # a narrow place that led to a yard stays as it was
    whole = shapes.polygons(shapely.union_all([whole, *necks]).difference(shapely.union_all([walls, leave])))
    whole = shapes.without_tips(whole, TIP, ways, drives)
    found = []
    for g in shapely.get_parts(whole):
        if g.area < 0.5 * AREA or not g.intersects(ways):                                  # nothing without a way to it
            continue
        found += apart(g)
    for g in found:
        on = g.intersection(drives).area / g.area if not drives.is_empty else 0
        at = np.random.default_rng(0).uniform(g.bounds[:2], g.bounds[2:], (1500, 2))
        at = at[shapely.contains_xy(g, *at.T)]
        seen = float(((photo.sample(photo.hard, at) > PAVED) & (photo.sample(photo.shade, at) < 0.5)).mean()) if len(at) else 0.0
        out.append((g, dict(mapped=0.0, visible=seen, yard="driveway" if on > 0.5 else "yard")))
    return out
