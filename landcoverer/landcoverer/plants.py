"""Where every plant stands. All of it is decided for the whole area at once, so that neighbouring tiles agree."""
import zlib
from dataclasses import dataclass

import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree

from .survey import EVERGREEN, GROUND, TREE, grown, mean

BOATS = 150             # m2, smaller patches of reeds beside a pier are moored boats
FILL = 2.9              # trees that stand between the tops one can tell apart
UNDER = dict(deciduous_sapling=(1.5, 5.0), conifer_sapling=(1.0, 3.8), bush=(0.8, 1.9))     # lowest and highest, metres


@dataclass
class Plants:
    """One row for each plant."""
    xy: np.ndarray
    species: np.ndarray
    height: np.ndarray
    radius: np.ndarray          # crown radius in metres, 0 = as the model has it
    turn: np.ndarray            # radians, counterclockwise seen from above
    kind: np.ndarray            # trees, forest or undergrowth
    base: np.ndarray            # lowest height of the foot; plants in water do not start at the bottom
    source: np.ndarray

    @classmethod
    def make(cls, xy, species, height, kind, source, radius=0.0, turn=None, base=-1e9, seed=0):
        n = len(xy)
        full = lambda v, t: np.broadcast_to(np.asarray(v, t), n).copy()
        turn = np.random.default_rng(seed).uniform(0, 2 * np.pi, n) if turn is None else full(turn, float)
        return cls(np.asarray(xy, float).reshape(-1, 2), full(species, object), full(height, float), full(radius, float), turn, full(kind, object), full(base, float), full(source, object))

    @classmethod
    def join(cls, many):
        many = [m for m in many if len(m.xy)]
        return cls(*(np.concatenate([getattr(m, f) for m in many]) for f in cls.__dataclass_fields__)) if many else cls.make(np.empty((0, 2)), "birch", 1, "trees", "")

    def __getitem__(self, keep):
        return Plants(*(getattr(self, f)[keep] for f in self.__dataclass_fields__))


def seed_of(text):
    return zlib.crc32(text.encode())


def spread(cells, raster, density, rng, closest=0.72):
    """Points on the cells, about `density` for each square metre, not too close to each other. `density` can differ by cell."""
    density = np.broadcast_to(np.asarray(density, float), len(cells))
    total = density.sum() * raster.cell**2
    if not len(cells) or total < 0.5:
        return np.empty((0, 2))
    want = int(round(total))
    pick = rng.choice(len(cells), want * 5, p=density / density.sum())
    xy = raster.points(*cells[pick].T) + rng.uniform(-0.5, 0.5, (len(pick), 2)) * raster.cell
    apart = closest / np.sqrt(density[pick])
    size = max(apart.max(), 0.05)
    grid, out = {}, []
    for p, d in zip(xy.tolist(), apart.tolist()):
        i, j = int(p[0] // size), int(p[1] // size)
        if all((p[0] - q[0])**2 + (p[1] - q[1])**2 >= d * d for a in (i - 1, i, i + 1) for b in (j - 1, j, j + 1) for q in grid.get((a, b), ())):
            grid.setdefault((i, j), []).append(p)
            out.append(p)
            if len(out) == want:
                break
    return np.array(out)


def choose_each(names, shares, u):
    """Like `choose`, with own shares for each plant: (plants, names)."""
    v = np.cumsum(shares, 1)
    return np.array(names, object)[np.minimum((u[:, None] * v[:, -1:] > v).sum(1), len(names) - 1)]


def choose(shares, u):
    """Names picked by shares, with `u` between 0 and 1 for each plant."""
    names, v = list(shares), np.cumsum(list(shares.values()), dtype=float)
    return np.array(names, object)[np.minimum(np.searchsorted(v / v[-1], u), len(names) - 1)]


class Planter:
    def __init__(self, survey, areas, features, water_level, settings):
        self.s, self.areas, self.features = survey, areas, features
        self.level, self.amount = water_level, settings
        r = survey.raster
        self.closed = features.paint(r, features.no_plants)             # nothing grows on courts, piers and flower beds by itself
        self.free = ~survey.built & ~survey.hard & ~self.closed

    def all(self):
        drawn = Plants.join(self.features.plants(self.s.raster, spread))
        # drawn by hand, but a path through a flower bed or a stone shore stays free; hedges may stand in a car park
        drawn = drawn[~self.s.raster.at(self.s.hard | self.s.built, drawn.xy, False) | np.isin(drawn.species, ("hedge",))]
        wild = [self.single(), *self.forests(), self.bushes(), self.reeds(), self.meadow()]
        if self.features.ditches:                                                       # narrower than a cell, so the raster misses them
            beds = shapely.union_all([d.bed for d in self.features.ditches])
            shapely.prepare(beds)
            keep = [~shapely.contains_xy(beds, *p.xy.T) for p in wild]
            self.confidence = self.confidence[keep[0]]
            wild = [p[k] for p, k in zip(wild, keep)]
        return Plants.join([*wild, drawn])

    # ---- trees one by one
    def single(self):
        s, r = self.s, self.s.raster
        xy, high, crown, evergreen, label = self.areas.tops
        keep = (label == 0) & (high > TREE)
        no = self.features.paint(r, self.features.no_trees)
        keep &= ~r.at(no, xy, False) & ~r.at(self.closed, xy, False)
        xy, high, crown, evergreen = xy[keep], high[keep], crown[keep], evergreen[keep]
        # a top that hangs over a roof or a lane has its foot beside it
        far, near = ndimage.distance_transform_edt(~(self.free & ~s.open_water), return_indices=True)
        i, j, _ = r.cells(xy)
        moved = far[i, j]
        foot = r.points(near[0][i, j], near[1][i, j])
        xy = np.where((moved > 0)[:, None], foot, xy)
        keep = moved < 5
        order = np.argsort(-high)
        close = cKDTree(xy).query_pairs(2.2, output_type="ndarray") if len(xy) else np.empty((0, 2), int)
        rank = np.empty(len(xy), int)
        rank[order] = np.arange(len(xy))
        for a, b in close[np.argsort(np.minimum(rank[close[:, 0]], rank[close[:, 1]]))] if len(close) else ():
            if keep[a] and keep[b]:
                keep[a if rank[a] > rank[b] else b] = False
        xy, high, crown, evergreen = self.gaps(xy[keep], high[keep], np.clip(crown[keep], 0.11 * high[keep], 0.36 * high[keep]), evergreen[keep], ~(no | self.closed))
        species, sure = self.species(xy, high, crown, evergreen)
        out = Plants.make(xy, species, high, "trees", "single tree", crown, seed=1)
        self.confidence = sure
        return out

    def gaps(self, xy, high, crown, evergreen, allowed):
        """The point cloud is too sparse to show every top. Trees are added where the canopy is wider than the crowns that were found."""
        s, r = self.s, self.s.raster
        canopy = (s.canopy > TREE) & ~s.forest & self.free & allowed & ~s.open_water
        for _ in range(3):
            left = canopy & ~r.paint(shapely.buffer(shapely.points(xy), crown * 0.9)) if len(xy) else canopy
            room = ndimage.distance_transform_edt(left)
            i, j = np.nonzero((room >= 1.9) & (room >= ndimage.maximum_filter(room, 7)))
            new = r.points(i, j)
            keep = np.ones(len(new), bool)
            for a, b in cKDTree(new).query_pairs(3.0) if len(new) else ():
                keep[b] &= not keep[a]
            if not keep.any():
                break
            i, j, new = i[keep], j[keep], new[keep]
            tall = np.maximum(s.canopy[i, j], TREE)
            xy, high, evergreen = np.concatenate((xy, new)), np.concatenate((high, tall)), np.concatenate((evergreen, s.evergreen[i, j]))
            crown = np.concatenate((crown, np.clip(room[i, j] * 1.25, 0.13 * tall, 0.3 * tall)))
        return xy, high, crown, evergreen

    def species(self, xy, high, crown, evergreen):
        """A guess: evergreen from the infrared photo, the rest from size, crown and place. Trees beside each other mostly get the same species."""
        s, r = self.s, self.s.raster
        rng = np.random.default_rng(2)
        block = np.floor(xy / 42).astype(int)
        own = np.array([np.random.default_rng(abs(int(a) * 73856093 ^ int(b) * 19349663)).random() for a, b in block]) if len(xy) else np.empty(0)
        u = np.where(rng.random(len(xy)) < 0.72, own, rng.random(len(xy)))
        out = np.full(len(xy), "birch", object)
        coast = r.at(s.coast, xy, False)
        stony = np.isin(r.at(s.kind, xy), (GROUND["rock"], GROUND["moss"]))
        town = r.at(mean(s.built, 12), xy, 0) > 0.05
        slim = crown / np.maximum(high, 1)
        green = evergreen > EVERGREEN
        light = r.at(mean(s.light, 1), xy, 0)
        out[:] = choose(dict(birch=0.62, maple=0.13, linden=0.13, ash=0.12), u)
        broad = (crown > 3.8) & (high > 10)
        out[broad] = choose(dict(linden=0.42, maple=0.3, oak=0.13, birch=0.15), u)[broad]
        small = high < 7
        out[small] = choose(dict(birch=0.75, ash=0.25), u)[small]
        out[small & town] = choose(dict(apple=0.6, birch=0.4), u)[small & town]
        out[coast] = choose(dict(alder=0.66, birch=0.24, willow=0.1), u)[coast]
        out[green] = np.where(stony | (slim > 0.19) | (light > 82), "pine", "spruce")[green]
        out[green & (high < 5)] = "low_conifer"
        sure = np.where(green, 0.6, 0.35)
        return out, sure

    # ---- forest areas
    def forest_species(self, xy, rng):
        """The species of each tree from what is measured right there, so that kinds of forest change little by little and not at
        the border of an area. The photos taken without leaves count most, the map's forest symbols less."""
        s, r, n = self.s, self.s.raster, len(xy)
        green = (r.at(s.evergreen, xy, 0) - EVERGREEN) / 0.035 + 1.5 * r.at(s.hint, xy, 0)
        conifer = rng.random(n) < 1 / (1 + np.exp(-np.clip(green, -30, 30)))
        pine = np.clip(0.4 + 0.75 * r.at(s.stony, xy, 0) - 0.25 * np.exp(-r.at(s.to_water, xy, 1e3) / 25), 0.1, 0.92)
        out = np.where(rng.random(n) < pine, "pine", "spruce").astype(object)
        alder = 0.62 * np.exp(-r.at(s.to_water, xy, 1e3) / 22)
        rest = 1 - alder
        leafy = choose_each(("birch", "alder", "maple", "ash"), np.column_stack((0.78 * rest, alder, 0.1 * rest, 0.12 * rest)), rng.random(n))
        return np.where(conifer, out, leafy)

    def forests(self):
        s, r = self.s, self.s.raster
        no = self.features.paint(r, self.features.no_trees)
        dry = self.free & ~s.open_water & ~no
        for row in self.areas.rows:
            if row.get("skip"):
                continue
            rng = np.random.default_rng(seed_of(row["id"]))
            cells = np.argwhere((s.label == row["label"]) & dry)
            hand = row["overrides"]
            density = hand["density"] if "density" in hand else float(np.clip(row["density"] * FILL * self.amount["forest_density"], 0.6, 5))
            row["planted_density"] = round(density, 2)
            xy = spread(cells, r, density / 100, rng)
            if len(xy):
                if "species" in hand:
                    species = choose(row["species"], rng.random(len(xy)))
                else:
                    species = self.forest_species(xy, rng)
                    row["species"] = {k: round(float((species == k).mean()), 2) for k in dict.fromkeys(species.tolist())}
                here = r.at(ndimage.maximum_filter(s.smooth, 3), xy, 0) * row["height"] / max(row["measured_height"], 1)
                tall = np.clip(here * rng.uniform(0.86, 1.03, len(xy)), 0.45 * row["height"], 1.15 * row["height"])
                yield Plants.make(xy, species, tall, "forest", row["id"], seed=seed_of(row["id"]) + 1)
            amount = row["undergrowth"] * self.amount["undergrowth"]
            if amount <= 0:
                continue
            wild = np.full(len(cells), 1.0) if "undergrowth" in hand else np.clip(s.wild[tuple(cells.T)] / max(row["wild"], 0.05), 0.1, 1.6)
            xy = spread(cells, r, amount / 100 * wild, rng)
            if len(xy):
                kinds = choose(row["undergrowth_species"], rng.random(len(xy)))
                if "undergrowth_species" not in hand:
                    c = np.clip(r.at(s.share, xy, 0) + 0.2 * r.at(s.hint, xy, 0), 0, 1)
                    kinds = choose_each(("deciduous_sapling", "conifer_sapling", "bush"), np.column_stack((0.55 * (1 - c) + 0.15, 0.6 * c + 0.05, 0.3 * (1 - c) + 0.05)), rng.random(len(xy)))
                lo, hi = np.array([UNDER.get(k, (0.8, 2.0)) for k in kinds]).T
                tall = lo + (hi - lo) * rng.beta(1.3, 2.2, len(xy))
                yield Plants.make(xy, np.where(kinds == "bush", "shrub_green", kinds), tall, "undergrowth", row["id"], seed=seed_of(row["id"]) + 2)

    # ---- low plants
    def bushes(self):
        """Bushes in parks and yards: something low in the point cloud that is green in the photo."""
        s, r = self.s, self.s.raster
        leafy = (mean(s.green, 1) > 0.10) & (mean(s.light, 1) < 105) & self.free & ~grown(s.sea, 3) & ~s.forest
        hit = (s.low > 0.5) & leafy
        i, j = np.nonzero(hit & (s.low >= ndimage.maximum_filter(s.low, 3)))
        rng = np.random.default_rng(3)
        xy = r.points(i, j) + rng.uniform(-0.3, 0.3, (len(i), 2))
        green = s.index[i, j] > 0.17
        tall = np.clip(s.low[i, j] * 1.1, 0.6, 2.6)
        return Plants.make(xy, np.where(green, np.where(tall > 1.7, "juniper", "mountain_pine"), np.where(tall > 0.95, "shrub_green", "shrub_low")), tall, "undergrowth", "bush in the point cloud", seed=4)

    def reeds(self):
        s, r = self.s, self.s.raster
        rng = np.random.default_rng(5)
        drawn = [f.shape for f in self.features.of("ground") if f.get("ground", "lawn") == "reeds"]
        beds = (s.reeds | self.features.paint(r, drawn)) & self.free & (s.canopy < TREE)
        piers = [f.area for f in self.features.of("pier")]
        if piers:
            # reeds lean over what is close to them, and boats at a pier look like small patches of reeds
            patch, n = ndimage.label(s.reeds)
            size = np.bincount(patch.ravel(), minlength=n + 1) * r.cell**2
            near = np.zeros(n + 1, bool)
            near[np.unique(patch[self.features.paint(r, [p.buffer(12) for p in piers])])] = True
            beds &= ~(near & (size < BOATS))[patch] & ~self.features.paint(r, [p.buffer(1.0) for p in piers])
        xy = spread(np.argwhere(beds), r, 0.20 * self.amount["reeds"], rng, 0.6)
        return Plants.make(xy, "reed", rng.uniform(1.7, 2.5, len(xy)), "undergrowth", "reed bed", base=self.level - 0.3, seed=6)

    def meadow(self):
        s, r = self.s, self.s.raster
        rng = np.random.default_rng(7)
        ditch = self.features.paint(r, [d.area for d in self.features.ditches])
        marsh = s.kind == GROUND["marsh"]
        grass = ((s.kind == GROUND["meadow"]) | ditch | marsh) & self.free & (s.canopy < TREE)
        cells = np.argwhere(grass)
        patchy = np.clip(ndimage.gaussian_filter(rng.normal(size=r.shape), 5) * 18 + 1, 0.1, 3)[tuple(cells.T)] if len(cells) else 1.0
        xy = spread(cells, r, 0.05 * self.amount["meadow"] * patchy, rng, 0.5)
        kinds = np.where(rng.random(len(xy)) < np.where(r.at(marsh, xy, False), 0.97, 0.8), "tall_grass", "flowers_meadow")
        kinds = np.where(r.at(marsh, xy, False) & (rng.random(len(xy)) < 0.05), "shrub_green", kinds)                   # willow bushes
        return Plants.make(xy, kinds, np.where(kinds == "shrub_green", 1.5, 1.0) * rng.uniform(0.4, 0.8, len(xy)), "undergrowth", "meadow", seed=8)
