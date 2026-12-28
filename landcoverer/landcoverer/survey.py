"""What grows and lies where: canopy, evergreen or not, kinds of ground, forest areas and single trees.

The photos are only read here. Nothing in them ends up in the tiles as a picture.
"""
import json
import logging

import numpy as np
import shapely
from rasterio.features import rasterize, shapes as outlines
from scipy import ndimage
from scipy.spatial import cKDTree

from .grid import Raster

log = logging.getLogger("landcoverer")

TREE = 3.0              # metres; lower plants are bushes
TALLEST = 38.0          # metres; higher "plants" are masts and cranes
FOREST = 1500.0         # square metres; smaller groups are single trees
NARROW = 7.0            # metres; half the width of the narrowest forest, so that tree rows stay single trees
EVERGREEN = 0.20        # infrared index of a crown in the leafless photo
WATER = -0.06           # infrared index below which something in the sea is open water
HINT = 45.0             # metres; how far the map's forest symbols reach
SITE = 40              # metres; so far around a newer building trees may have been felled for it
DRY = 0.08              # warmth of dead reeds and uncut grass in the autumn photo
SMALL_BED = 30          # square metres; smaller patches in the sea are boats and buoys
NOT_ROOF = (2, 7, 9, 10)     # classes that are never a roof: ground, noise, water, bridge
GROUND = dict(deciduous=1, conifer=2, worn=3, lawn=4, meadow=5, rock=6, moss=7, sand=8, reeds=9, soil=10, marsh=11)

disk = lambda r: np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r + 0.3
mean = lambda a, r: ndimage.uniform_filter(np.asarray(a, "f4"), 2 * r + 1, mode="nearest")


def grown(mask, r):
    return ndimage.distance_transform_edt(~mask) <= r if mask.any() else mask.copy()


def opened(mask, r):
    return grown(ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] > r, r) & mask


def closed(mask, r):
    return mask | (ndimage.distance_transform_edt(grown(mask, r)) > r)


def large(mask, smallest):
    """The parts of a mask with at least so many cells."""
    parts, n = ndimage.label(mask)
    return (np.bincount(parts.ravel(), minlength=n + 1) * (np.arange(n + 1) > 0) >= smallest)[parts]


def regions(mask, raster, smallest, simple=1.0):
    """Outlines of the parts of a mask."""
    out = [shapely.geometry.shape(g) for g, v in outlines(mask.astype("u1"), mask, 4, raster.transform) if v]
    out = [shapely.make_valid(p.simplify(simple)) for p in out if p.area >= smallest]
    return [q for p in out for q in shapely.get_parts(p) if q.geom_type == "Polygon" and q.area >= smallest]


def smooth_line(p, r=2.0):
    """Rounds the stairs of the cells."""
    q = p.buffer(r).buffer(-2 * r).buffer(r).simplify(0.4)
    return q if q.geom_type == "Polygon" and not q.is_empty else p


def roofs(r, points):
    """Where high points lie in even planes. Points in a tree never do, whatever class the cloud gives them."""
    out = np.zeros(r.shape, bool)
    if len(points) < 50:
        return out
    xy = points[:, :2] - points[:, :2].mean(0)
    distance, near = cKDTree(xy).query(xy, k=14, distance_upper_bound=7, workers=-1)
    whole = np.isfinite(distance).all(1)
    near = near[whole]
    if not len(near):
        return out
    side = xy[near] - xy[near].mean(1, keepdims=True)
    z = points[:, 2][near]
    z = z - z.mean(1, keepdims=True)
    x = np.concatenate([side, np.ones((*z.shape, 1))], 2)
    weight = np.ones_like(z)
    for _ in range(4):                                  # points off the plane count less and less
        m = np.einsum("nki,nk,nkj->nij", x, weight, x) + np.eye(3) * 1e-6
        plane = np.linalg.solve(m, np.einsum("nki,nk,nk->ni", x, weight, z)[..., None])[..., 0]
        off = np.abs(np.einsum("nki,ni->nk", x, plane) - z)
        weight = 1 / (1 + (off / 0.15)**2)
    even = np.zeros(len(points), bool)
    even[whole] = ((off < 0.25).mean(1) >= 0.7) & (np.hypot(*plane[:, :2].T) < 1.2)
    share = mean(r.count(points[even]) > 0, 3) / np.maximum(mean(r.count(points) > 0, 3), 1e-6)
    out = opened(closed((r.count(points) > 0) & (share > 0.4), 2.5), 2)
    parts, n = ndimage.label(out)
    out = (np.bincount(parts.ravel(), minlength=n + 1) * r.cell**2 >= 60)[parts] & out
    return grown(closed(out, 4), 1)


class Survey:
    """All of it is made for the whole area at once, so that neighbouring tiles agree."""

    def __init__(self, bounds, points, photo, infrared, buildings, paved, maps, sea, ground, veg_classes, low_classes, autumn=None, sun=(164, 12.5)):
        self.raster = r = Raster(bounds, 1.0)
        self.maps, self.ground = maps, ground
        self.built = r.paint(shapely.buffer(buildings, 1.0)) if len(buildings) else np.zeros(r.shape, bool)
        self.hard = paved
        self.sea = r.paint(sea) if len(sea) else np.zeros(r.shape, bool)
        self.photo, self.seen = photo
        self.infrared, self.infrared_seen = infrared
        total = self.photo.sum(0) + 1
        self.green = (2 * self.photo[1] - self.photo[0] - self.photo[2]) / total
        self.light = total / 3
        self.warm = (self.photo[0] - self.photo[2]) / total
        n, red = self.infrared[:2]
        self.index = np.where(self.infrared_seen, (n - red) / (n + red + 1), 0)
        self.hint = self.read_hint()
        self.measure(points, veg_classes, low_classes)
        self.autumn(autumn, sun)
        self.coast = ndimage.distance_transform_edt(~self.sea) < 35 if self.sea.any() else np.zeros(r.shape, bool)
        self.water()
        self.forests()
        self.kinds()

    def read_hint(self):
        """What the map says about the trees near a place: from -1, deciduous, to 1, coniferous. It fades out away from the map's
        symbols, because they only stand somewhere in a forest and don't show where it ends."""
        r = self.raster
        total, weight = np.zeros(r.shape, "f4"), np.zeros(r.shape, "f4")
        for name, value in (("conifers", 1), ("deciduous", -1)):
            for p in self.maps.get(name, ()):
                i, j, _ = r.cells(np.array([(p.x, p.y)]))
                reach = int(3 * HINT / r.cell)
                a, b, c, d = max(i[0] - reach, 0), max(i[0] + reach, 0), max(j[0] - reach, 0), max(j[0] + reach, 0)
                y, x = np.ogrid[a:min(b, r.shape[0]), c:min(d, r.shape[1])]
                w = np.exp(-((y - i[0])**2 + (x - j[0])**2) * r.cell**2 / HINT**2)
                total[a:b, c:d] += value * w
                weight[a:b, c:d] += w
        return total / (weight + 0.25)

    # ---- the cloud
    def measure(self, points, veg_classes, low_classes):
        r = self.raster
        height = points[:, 2] - self.ground(points[:, :2])
        kind = points[:, 3]
        stands = ~np.isin(kind, (2, 7, 9)) & (height > 0.7) & (height < 60)
        self.standing = np.column_stack((points[stands, :2], height[stands]))         # everything above the ground, for fences and pylons
        # only the footprints say what is a building. Other roofs in the cloud, which may be newer than the model's year, are
        # neither buildings nor trees: the cloud is not used there, and the photo shows what the place was like
        up = ~np.isin(kind, NOT_ROOF) & (height > 2.5) & (height < 90) & ~r.at(self.built, points[:, :2], False)
        self.ignored = roofs(r, points[up, :3]) & ~self.built
        high = np.isin(kind, veg_classes) & (height > TREE - 0.3) & (height < TALLEST)
        top = r.highest(points[high, :2], height[high])
        walls = self.built | self.ignored
        top[walls] = 0
        # the photo decides: no tree where it shows bright, colourless ground
        bare = (mean(self.green, 1) < 0.09) & (mean(self.light, 1) > 105) & self.seen
        top[bare] = 0
        # what stays within a few metres of a wall is the edge of a roof, not a tree
        near = grown(walls, 3.5)
        top[near & ~grown(closed(top > 0, 1) & ~near, 4)] = 0
        top[near & (mean(self.green, 1) < 0.10) & self.seen & (self.light > 70)] = 0
        self.top = top
        self.canopy = ndimage.grey_closing(top, footprint=disk(2))
        self.canopy[walls] = 0
        self.trees_before()
        smooth = ndimage.gaussian_filter(self.canopy, 0.8)
        self.smooth = np.where(self.canopy > 0, smooth, 0)
        low = np.isin(kind, low_classes) & (height > 0.5) & (height < TREE)
        self.low = r.highest(points[low, :2], height[low])
        self.low[walls | self.hard | grown(self.canopy > 0, 1)] = 0
        self.evergreen = ndimage.percentile_filter(ndimage.gaussian_filter(self.index.astype("f4"), 0.7), 80, footprint=disk(2))

    def autumn(self, photo, sun):
        """What a photo from late autumn tells: leafless trees, dead reeds and cut grass look different there.

        The sun is low, so only what is not in the shade of trees and houses counts.
        """
        r = self.raster
        self.clear = np.zeros(r.shape, bool)
        self.leafy = self.dry = self.late_light = np.zeros(r.shape, "f4")
        if photo is None or not photo[1].any():
            return
        colours, seen = photo
        share = ndimage.gaussian_filter(seen.astype("f4"), 1.2)
        red, green, blue = (ndimage.gaussian_filter(np.where(seen, c, 0), 1.2) / np.maximum(share, 0.05) for c in colours)
        total = red + green + blue + 1
        self.leafy, self.dry, self.late_light = (2 * green - red - blue) / total, (red - blue) / total, total / 3
        high = np.maximum(self.canopy, self.built * 9.0)
        east, north = np.sin(np.radians(sun[0])), np.cos(np.radians(sun[0]))
        shade = np.zeros(r.shape, bool)
        for d in np.arange(4, 70, 3):
            i, j = int(round(-d * north / r.cell)), int(round(d * east / r.cell))
            toward = np.zeros_like(high)                                 # the height of what stands d metres towards the sun
            a, b = (slice(max(0, -k), min(n, n - k)) for k, n in zip((i, j), r.shape))
            c, e = (slice(max(0, k), min(n, n + k)) for k, n in zip((i, j), r.shape))
            toward[a, b] = high[c, e]
            shade |= toward > high + d * np.tan(np.radians(sun[1])) + 2
        self.clear = (share > 0.3) & ~shade
        sure = self.clear & (self.late_light > 30)
        read = 0.15 + 2.5 * self.leafy                                   # on the scale of the infrared index
        self.evergreen = np.where(sure, np.where(self.infrared_seen, 0.35 * self.evergreen + 0.65 * read, read), self.evergreen).astype("f4")

    def trees_before(self):
        """Trees that the photo shows on and around the site of a newer building, where the cloud has them felled already.

        They get the height of the trees around them.
        """
        green, light = mean(self.green, 2), mean(self.light, 2)
        rough = np.sqrt(np.maximum(mean(self.light**2, 3) - mean(self.light, 3)**2, 0))
        trees = self.seen & (green > 0.10) & (light < 72) & (rough > 7)
        parts, n = ndimage.label(self.ignored)
        size, wooded = (np.bincount(parts.ravel(), v.ravel(), n + 1) for v in (self.ignored, self.ignored & trees))
        site = grown(((wooded > 0.15 * size) & (size > 0))[parts] & self.ignored, SITE)
        trees &= site & ~self.built & ~self.hard & ~self.sea & ~grown(self.canopy > 0, 1)
        trees = opened(trees, 2)
        around = self.canopy > TREE
        if not trees.any() or not around.any():
            return
        near = ndimage.gaussian_filter(around.astype("f4"), 15)
        usual = np.where(near > 0.01, ndimage.gaussian_filter(np.where(around, self.canopy, 0).astype("f4"), 15) / np.maximum(near, 0.01), 0)
        crowns = ndimage.gaussian_filter(self.light, 0.8) - ndimage.gaussian_filter(self.light, 5)        # the sunny side of a crown is bright
        trees &= usual > TREE
        self.canopy = np.where(trees, usual * (1 + np.clip(crowns / 100, -0.15, 0.15)), self.canopy)
        self.top = np.where(trees, self.canopy, self.top)

    def water(self):
        """Reeds: plants that stand in the sea or right at its edge."""
        near = grown(self.sea, 12) & ~self.built & ~self.hard & (self.canopy < TREE)
        wet = self.index < WATER if self.infrared_seen.any() else np.zeros(self.raster.shape, bool)
        plain = np.sqrt(np.maximum(mean(self.light**2, 2) - mean(self.light, 2)**2, 0)) < 3.5
        self.open_water = self.sea & (mean(wet, 1) > 0.5 if self.infrared_seen.any() else plain)
        reeds = ~self.open_water & (mean(self.green, 1) > 0.10)
        dead = self.clear & (self.dry > DRY) & (self.late_light > 45)
        blue = self.clear & (self.dry < -0.13) & (self.late_light < 75)          # open water in November
        self.open_water |= self.sea & blue
        reeds = (reeds & ~blue) | dead
        self.reeds = large(opened(near & self.sea & reeds, 1.5), SMALL_BED)
        self.open_water &= ~self.reeds
        self.reeds &= ~grown(self.canopy > TREE, 1)

    # ---- trees
    def forests(self):
        """Closed canopy wider than a row of trees is a forest; everything else is single trees."""
        r = self.raster
        closed_canopy = closed(self.canopy > TREE, 3) & ~self.built & ~self.hard & ~self.sea
        wide = opened(closed_canopy, NARROW)
        park = np.zeros(r.shape, bool)
        if self.maps["park"]:
            park = r.paint(self.maps["park"])
        self.forest = np.zeros(r.shape, bool)
        parts, n = ndimage.label(wide)
        size = np.bincount(parts.ravel(), minlength=n + 1) * r.cell**2
        size[0] = 0
        self.forest = size[parts] >= FOREST
        self.park = park
        # how wild a place is: much canopy around it, little that is built or paved
        cover = mean(self.canopy > TREE, 22)
        tamed = mean(self.built | self.hard, 22)
        self.wild = np.clip((cover - 0.45) / 0.35, 0, 1) * np.clip(1 - (tamed - 0.06) / 0.2, 0, 1) * np.where(park, 0.4, 1)
        self.share = mean(np.where(self.canopy > TREE, self.evergreen > EVERGREEN, 0), 7) / np.maximum(mean(self.canopy > TREE, 7), 0.05)
        # areas that differ in species or undergrowth become areas of their own
        species = np.digitize(ndimage.gaussian_filter(self.share, 6), (0.25, 0.65))
        under = np.digitize(ndimage.gaussian_filter(self.wild, 6), (0.25, 0.7))
        self.areas = []
        for code in range(9):
            part = opened(self.forest & (species * 3 + under == code), 4)
            for p in regions(part, r, 700):
                self.areas.append(smooth_line(p))
        # painted from the last to the first, so that the first one wins where two overlap
        numbered = [(p, n) for n, p in enumerate(self.areas, 1) if not p.is_empty][::-1]
        self.label = rasterize(numbered, r.shape, transform=r.transform, dtype="int32") if numbered else np.zeros(r.shape, "i4")
        done = self.label > 0
        # the slivers between them go to the nearest area
        if done.any():
            distance, near = ndimage.distance_transform_edt(self.label == 0, return_indices=True)
            take = self.forest & (self.label == 0) & (distance < 25)
            self.label[take] = self.label[tuple(near)][take]
        self.forest = self.label > 0

    def tops(self):
        """Every tree top: position, height, crown radius, evergreen index and the forest area it is in (0 for none)."""
        s = self.smooth
        peak = np.zeros(s.shape, bool)
        for low, high, radius in ((TREE, 9, 1), (9, 16, 2), (16, TALLEST, 2)):
            peak |= (s >= low) & (s < high) & (s >= ndimage.maximum_filter(s, footprint=disk(radius)) - 1e-6)
        parts, n = ndimage.label(peak, np.ones((3, 3)))
        if not n:
            return np.empty((0, 2)), *(np.empty(0) for _ in range(4))
        rc = np.array(ndimage.center_of_mass(peak, parts, np.arange(1, n + 1)))
        i = np.round(rc).astype(int)
        high = ndimage.maximum(ndimage.maximum_filter(self.top, 3), parts, np.arange(1, n + 1))
        xy = self.raster.points(*rc.T)
        # the crown: canopy cells that are nearer to this top than to any other
        cells = np.argwhere((self.canopy > TREE) & ~self.forest)
        size = np.zeros(n)
        if len(cells):
            d, k = cKDTree(rc).query(cells, distance_upper_bound=9)
            size = np.bincount(k[np.isfinite(d)], minlength=n + 1)[:n].astype(float)
        return xy, high, np.sqrt(np.maximum(size, 4) / np.pi), self.evergreen[tuple(i.T)], self.label[tuple(i.T)]

    # ---- ground
    def kinds(self):
        """The kind of ground on each cell."""
        r, g = self.raster, GROUND
        out = np.full(r.shape, g["lawn"], "u1")
        green, light = mean(self.green, 1), mean(self.light, 1)
        rough = np.sqrt(np.maximum(mean(self.light**2, 4) - mean(self.light, 4)**2, 0))
        open_ground = (self.canopy < TREE) & ~self.hard & ~self.built
        shade = light < 58
        meadow = r.paint(self.maps["meadow"] + self.maps["field"])
        far = ndimage.distance_transform_edt(~self.built) > 18
        tall_grass = open_ground & ~shade & far & (rough > 9) & (green > 0.13) & (mean(open_ground, 9) > 0.55) & ~self.park
        cut = self.clear & (self.leafy > 0.035) & (self.dry < DRY)                 # lawn is still green in November
        uncut = self.clear & ~self.park & (self.dry > DRY) & (self.late_light > 45) & (green > 0.10)
        tall_grass = (tall_grass & ~cut) | (open_ground & uncut & ~self.sea & (ndimage.distance_transform_edt(~self.built) > 6))
        meadow |= large(opened(closed(tall_grass, 2), 4), 500)
        out[meadow] = g["meadow"]
        worn = open_ground & (green < 0.135) & (light > 82) & self.seen
        out[opened(worn, 1)] = g["worn"]
        rock = r.paint(self.maps["rock"])
        colourless = (green < 0.15) & (light > 74)
        out[rock] = g["moss"]
        out[rock & open_ground & colourless & self.seen] = g["rock"]
        under = self.forest & (self.wild > 0.2)
        uneven = ndimage.gaussian_filter(np.random.default_rng(11).normal(size=r.shape), 4) * 14 * 0.12
        needles = ndimage.gaussian_filter(self.share, 4) + 0.2 * self.hint + uneven > 0.5
        out[under & ~rock] = np.where(needles, g["conifer"], g["deciduous"])[under & ~rock]
        self.marsh = r.paint(self.maps["mire"]) & ~self.built & ~self.hard & ~self.sea
        out[self.marsh] = g["marsh"]
        out[r.paint(self.maps["sand"])] = g["sand"]
        out[grown(self.reeds, 1.5) | (self.sea & ~self.open_water)] = g["reeds"]
        out[self.open_water] = g["sand"]
        self.kind = out
        # what the species of a tree depend on: how rocky it is around it, and how far it is to water or a marsh
        self.stony = ndimage.gaussian_filter((rock | np.isin(out, (g["rock"], g["moss"]))).astype("f4"), 7)
        water = self.sea | self.marsh | r.paint(self.maps["lake"] + self.maps["wide_stream"] + self.maps.get("ditch", []))
        self.to_water = ndimage.distance_transform_edt(~water) * r.cell if water.any() else np.full(r.shape, 1e3)


class Areas:
    """The forest areas with their density and other parameters. Changes made by hand in areas/<id>.json win."""

    def __init__(self, survey, folder):
        self.rows, self.labels = [], survey.label
        r = survey.raster
        self.tops = survey.tops()
        xy, high, _, evergreen, label = self.tops
        for n, p in enumerate(survey.areas, 1):
            cells = survey.label == n
            size = cells.sum() * r.cell**2
            if not size:
                continue
            mine = label == n
            z = high[mine]
            if len(z) < 3:
                continue
            place = p.representative_point()
            conifer = float(survey.share[cells].mean())
            tall = float(np.percentile(z, 80))
            stony = stony_share(survey, cells)
            shore = coast_share(survey, cells)
            row = dict(id="F{:.0f}_N{:.0f}".format(np.floor(place.x), np.floor(place.y)), outline=p, area=float(size), density=round(float(len(z) / size * 100), 2),
                       height=round(tall, 1), conifers=round(conifer, 2), wild=round(float(survey.wild[cells].mean()), 2), rock=round(stony, 2), shore=round(shore, 2),
                       trees=int(len(z)), label=n)
            row.update(self.guess(row), measured_height=row["height"])
            file = folder / f"{row['id']}.json"
            row["overrides"] = json.loads(file.read_text(encoding="utf-8")).get("overrides", {}) if file.exists() else {}
            for k, v in row["overrides"].items():
                if k not in ("density", "species", "undergrowth", "undergrowth_species", "skip", "height"):
                    raise SystemExit(f"landcoverer: {file.name}: there is no setting {k} for a forest area")
                row[k] = v
            self.rows.append(row)
        self.by_label = {row["label"]: row for row in self.rows}
        log.info("%d forest areas, %d single trees", len(self.rows), int((label == 0).sum()))

    @staticmethod
    def guess(row):
        """Species and undergrowth from what was measured."""
        c = row["conifers"]
        pine = min(0.9, 0.45 + 1.2 * row["rock"])
        species = dict(pine=c * pine, spruce=c * (1 - pine))
        alder = min(0.6, row["shore"])
        species.update(birch=(1 - c) * (0.75 - 0.6 * alder), alder=(1 - c) * alder, maple=(1 - c) * 0.1, ash=(1 - c) * 0.15 * (1 - alder / 0.6))
        total = sum(species.values())
        species = {k: round(v / total, 2) for k, v in species.items() if v / total > 0.03}
        wild = row["wild"]
        under = dict(density=round(max(0.0, wild - 0.2) * 14, 1))              # plants on 100 square metres
        plants = dict(deciduous_sapling=0.55 * (1 - c) + 0.15, conifer_sapling=0.6 * c + 0.05, bush=0.3 * (1 - c) + 0.05)
        total = sum(plants.values())
        return dict(species=species, undergrowth=under["density"], undergrowth_species={k: round(v / total, 2) for k, v in plants.items()})


def stony_share(survey, cells):
    return float(np.isin(survey.kind[cells], (GROUND["rock"], GROUND["moss"])).mean())


def coast_share(survey, cells):
    return float(survey.coast[cells].mean())
