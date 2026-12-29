"""Builds one tile: the ground with everything on it, and the bridges over it."""
import logging
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import shapely
from scipy.spatial import cKDTree

from . import clean, edges, heights, islands, land as mapped, marks, refine, second, shapes, spots, stairs
from .mesh import Mesh, Surface

log = logging.getLogger("roader")

TERRAIN = 1.5           # metres between terrain points
UNDER = 0.35            # metres that ground stays below a bridge
SEA_STEP = 25.0         # metres between points on the flat bottom of the sea
LAND = ("terrain", "sea")
LIFT = 0.012            # metres that paint lies above the road, so that it never flickers
WALL_SIDE = 0.6         # metres from the middle of a retaining wall, where the height of the ground is measured
WIDER = 25.0            # metres around a bridge where it can reach over a lower road under a junction's corner
BEARING = 1.5           # metres of such a deck beside the lower road
MOUTH = 8.0             # metres from where a path meets a road, beyond the width of the path, within which the edge of the road is put in order
TAPER = 2.0             # metres over which ground beside a raised sidewalk comes down again
LOOSE = 150             # square metres of the largest piece of lane without a road in it


class Plan:
    """Areas of the whole region, one geometry per kind and surface. Made once, used by all tiles."""

    def __init__(self, roads, lots, detail=None, flights=((), ()), only=None):
        self.roads = roads
        self.stairs, self.stone_walls = flights
        self.stair_tree, self.wall_tree = (shapely.STRtree([f.area for f in fs]) for fs in flights)
        union = lambda gs: shapes.polygons(shapely.union_all(gs)).simplify(0.05) if gs else shapely.Polygon()
        parts, places, half = {}, [], {}
        for c in roads.chains:
            level = c.zone
            car = c.kind == "car"
            for i in np.unique(c.line[1:]):
                for v in np.unique(level[1:][c.line[1:] == i]):
                    on = (c.line[1:] == i) & (level[1:] == v)
                    zone = {-1: "low", 0: "main", 1: "deck"}[int(v)]
                    kind = "lane" if car else "foot"
                    parts.setdefault((zone, kind, roads.surface[i][0]), []).append(roads.outline(c, on, "lane"))
                    if car:
                        s = roads.styles[i]
                        w = roads.walks(c, on)
                        if not w.is_empty:
                            parts.setdefault((zone, "walk", s["sidewalk"]["surface"], s["kerb"]["surface"], s["kerb"]["width"]), []).append(w)
            if car:
                for k, n in c.knots:
                    if level[k] == 0:
                        half[n] = max(half.get(n, (0, None))[0], float(c.edges.outer[:, k].max())), c.xy[k]
        self.parts = {k: union(v) for k, v in parts.items()}
        for c in roads.chains:
            if c.kind == "car":
                for n in c.ends:
                    if roads.ends[n] > 1 and n in half:
                        places.append(shapely.Point(half[n][1]).buffer(half[n][0] + 7))
        places = shapely.union_all(places) if places else shapely.Polygon()
        self.crossings = marks.all_crossings(roads, detail) if detail else []
        lanes = shapes.polygons(shapely.union_all([g for k, g in self.parts.items() if k[:2] == ("main", "lane")]))
        added, self.crossings = second.halves(roads, detail, self.crossings, lanes) if detail else (shapely.Polygon(), [])
        self.other_halves(added, lots)
        self.from_photo(roads, lots, places)
        log.info("islands and the curves of junctions found")
        # round the corners of junctions
        lanes = shapes.polygons(shapely.union_all([g for k, g in self.parts.items() if k[:2] == ("main", "lane")]))
        walks = shapes.polygons(shapely.union_all([g for k, g in self.parts.items() if k[:2] == ("main", "walk")]))
        smooth = shapes.rounded(lanes, places)
        outer = shapes.rounded(shapes.polygons(lanes.union(walks)), places).difference(smooth)
        fill = {("main", "lane"): smooth.difference(lanes), ("main", "walk"): outer.difference(walks)}
        for (zone, kind), g in fill.items():
            self.fill(zone, kind, g)
        for k in [k for k in self.parts if k[:2] == ("main", "lane")]:      # rounded corners may have grown over an island
            self.parts[k] = shapes.polygons(self.parts[k].difference(self.islands))
        self.mouths()
        self.soft_paths()
        self.lots = {}
        for g, facts in lots:
            self.lots.setdefault(facts["surface"][0], []).append(g)
        self.lots = {k: clean.without_crumbs(union(v)) for k, v in self.lots.items()}
        self.zone = lambda z, *kinds: shapes.polygons(shapely.union_all([g for k, g in self.parts.items() if k[0] == z and k[1] in kinds] + list(
            self.lots.values() if "lot" in kinds else ())))
        self.bridges = [self.bridge(b) for b in roads.bridges]
        self.widen()
        ground = shapes.polygons(self.zone("main", "lane", "walk").difference(shapely.union_all([b["whole"] for b in self.bridges])))
        for n, b in enumerate(self.bridges):                # two carriageways side by side become one bridge
            others = [o["whole"] for m, o in enumerate(self.bridges) if m != n and o["whole"].dwithin(b["whole"], 1.5)]
            b["group"] = shapely.union_all([b["whole"], *others]).buffer(1, join_style="mitre").buffer(-1, join_style="mitre")
            b["beside"] = shapely.union_all([o.buffer(1.5) for o in others] + [shapes.around(ground, b["whole"].buffer(3)).intersection(b["whole"].buffer(3))])
            earlier = [o["whole"] for o in self.bridges[:n] if o["whole"].intersects(b["whole"])]
            if earlier:
                b["deck"] = shapes.polygons(b["whole"].difference(shapely.union_all(earlier)))
        self.decks = shapely.union_all([b["deck"] for b in self.bridges]) if self.bridges else shapely.Polygon()
        self.drops()
        self.marks, self.mark_rows = [], []
        if detail:
            lanes = shapes.polygons(self.zone("main", "lane").union(self.zone("low", "lane")))
            self.marks, self.mark_rows = marks.paint(roads, detail, lanes, self.islands, self.one_way, self.crossings)
            log.info("crossings and lane markings found")
            areas = shapely.get_parts(self.lots.get("asphalt", shapely.Polygon()))
            taken = shapely.union_all([self.zone("main", "lane", "walk", "foot"), self.zone("low", "lane", "walk", "foot"), self.decks])
            layer = next(iter(detail.sharp()), None)
            look = None if layer is None else lambda at: detail.sample(layer, at)
            with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
                rows = list(pool.map(lambda g: self.spots(g, taken, lanes, look) if g.area > spots.LEAST and (only is None or only.intersects(g)) else [], areas))
            log.info("parking spots laid out on %d of %d parking areas", sum(map(bool, rows)), len(areas))
            for row in (row for found in rows for row in found):
                self.marks += [("marking_white", "main", p) for p in row]
                self.mark_rows.append(("parking spots", "shape of the lot", 0.5, shapely.union_all(row)))
            if not self.widened.is_empty:                     # paint on the wider part of a bridge lies on its deck
                split = []
                for k, z, g in self.marks:
                    if z == "main" and g.intersects(self.widened):
                        split += [(k, y, q) for y, h in (("deck", g.intersection(self.widened)), ("main", g.difference(self.widened)))
                                  for q in shapely.get_parts(shapes.polygons(h))]
                    else:
                        split.append((k, z, g))
                self.marks = split
        self.mark_tree = shapely.STRtree([g for _, _, g in self.marks])
        self.shaped, self.shaped_tree = [], shapely.STRtree([])

    def fill(self, zone, kind, g):
        """Give each piece of g to the surface of this kind that it touches most."""
        keys = [k for k in self.parts if k[:2] == (zone, kind)]
        pieces = [(k, p) for k in keys for p in shapely.get_parts(self.parts[k])]
        shapely.prepare([p for _, p in pieces])
        tree, extra = shapely.STRtree([p for _, p in pieces]), {}
        for p in shapely.get_parts(shapes.polygons(g)):
            ring = p.buffer(0.05)
            touch = {}
            for i in tree.query(ring, predicate="intersects"):
                k, q = pieces[i]
                touch[k] = touch.get(k, 0) + shapes.around(q, ring).intersection(ring).area
            if touch and p.area > 0.05:
                extra.setdefault(max(keys, key=lambda k: touch.get(k, -1)), []).append(p.buffer(0.001))
        for k, more in extra.items():
            self.parts[k] = shapes.polygons(shapely.union_all([self.parts[k], *more]))

    def mouths(self):
        """A path ends at the edge of the road. Where it crosses, the road goes on under it, also between two islands, and an island keeps its tip."""
        cars, foot = {}, [k for k in self.parts if k[:2] == ("main", "foot")]
        for c in self.roads.chains:
            if c.kind == "car":
                for k, n in c.knots:
                    if c.zone[k] == 0:
                        cars.setdefault(n, []).append(c.side[k])
        lanes = shapes.polygons(shapely.union_all([g for k, g in self.parts.items() if k[:2] == ("main", "lane")]))
        road, across = shapely.union_all([lanes, self.islands]), []
        shapely.prepare(road)
        for c in self.roads.chains:
            if c.kind != "foot":
                continue
            for k, n in c.knots:
                if n not in cars or c.zone[k] != 0:
                    continue
                far = np.hypot(*(c.xy - c.xy[k]).T) > float(c.edges.outer[:, k].max()) + MOUTH
                far |= (np.abs(c.side @ np.array(cars[n]).T) > 0.8).any(1) | (c.zone != 0)
                far[k] = False
                a, b = (np.flatnonzero(far[:k]).max(initial=-1) + 1, k + np.flatnonzero(far[k:]).min(initial=len(c) - k))
                if b - a > 1:
                    across += self.mouth(c, a, b, road)
        across = shapes.polygons(shapely.union_all(across).difference(road))
        if not across.is_empty:
            self.fill("main", "lane", across)
        tips, paths = [], shapely.union_all([self.parts[k] for k in foot])
        for g in shapely.get_parts(self.islands):                  # a path through the middle of an island stays
            left = [p for p in shapely.get_parts(shapes.polygons(g.difference(shapes.around(paths, g)))) if p.area > 1]
            if len(left) < 2:
                tips.append(g)
        away = shapely.union_all([across, *tips])
        for k in foot:
            self.parts[k] = shapes.polygons(self.parts[k].difference(away))

    @staticmethod
    def mouth(c, a, b, road):
        """The parts of a path between stations a and b that have the road on both sides. Their ends are straight lines from side to side."""
        at = np.arange(a, b - 1 + 1e-6, 0.2)
        every = lambda v: np.interp(at, np.arange(len(c)), v)
        xy, side = np.column_stack([every(v) for v in c.xy.T]), np.column_stack([every(v) for v in c.side.T])
        rim = [xy + side * (every(c.edges.shift) + sign * every(c.edges.outer[s]))[:, None] for s, sign in ((0, 1), (1, -1))]
        left, right = (edges.runs(shapely.contains_xy(road, *(rim[s] + sign * 0.3 * side).T)) for s, sign in ((0, 1), (1, -1)))
        out = [np.vstack((rim[0][i:j], rim[1][m:n][::-1])) for i, j in left for m, n in right if j - i > 2 and n - m > 2 and i < n and m < j]
        return [shapely.make_valid(shapely.Polygon(p)) for p in out]

    def soft_paths(self):
        """A small curve where paths meet each other. A path meets a road at a sharp corner."""
        roads, nodes, cars = self.roads, {}, {n for c in self.roads.chains if c.kind == "car" for _, n in c.knots}
        for c in roads.chains:
            if c.kind == "foot":
                for k, n in c.knots:
                    if c.zone[k] == 0 and roads.ends[n] > 1 + (0 < k < len(c) - 1) and n not in cars:
                        nodes[n] = c.xy[k], max(nodes.get(n, (0, 0))[1], float(c.edges.outer[:, k].max()))
        paths = shapely.union_all([g for k, g in self.parts.items() if k[:2] == ("main", "foot")])
        if nodes and not paths.is_empty:
            taken = shapely.union_all([g for k, g in self.parts.items() if k[0] == "main" and k[1] in ("lane", "walk")] + [self.islands])
            more = shapes.soft_corners(paths, nodes.values())
            self.fill("main", "foot", more.difference(shapes.around(taken, more)))

    def shape(self, lines, height, buildings, open_water):
        """Ditches, embankments and cliffs of the map. Called when all roads and yards are known."""
        onto = shapely.union_all([self.zone("main", "lane", "walk", "foot", "lot"), self.zone("low", "lane", "walk", "foot"), buildings])
        flights = [f.area for f in (*self.stairs, *self.stone_walls)]
        blocked = shapes.polygons(shapely.union_all([shapes.around(onto, shapely.box(*shapely.total_bounds([g for *_, g in lines])).buffer(20)), *flights]))
        self.shaped = mapped.find(lines, height, blocked, open_water, shapely.union_all([self.decks.buffer(2), *(g.buffer(1) for g in flights)]))
        self.shaped_tree = shapely.STRtree([t.area for t, _ in self.shaped])

    def add(self, lots):
        """Yards and driveways, which are found last because they lead to everything else."""
        for surface in {facts["surface"][0] for _, facts in lots}:
            more = [g for g, facts in lots if facts["surface"][0] == surface]
            self.lots[surface] = clean.without_crumbs(shapes.polygons(shapely.union_all([self.lots.get(surface, shapely.Polygon()), *more])))

    @staticmethod
    def spots(lot, taken, lanes, look):
        """Lines between the parking spots of one lot, a list for each row."""
        try:
            return Plan.spot_lines(lot, taken, lanes, look)
        except Exception as e:                                     # one odd lot must not stop a run of hours
            log.warning("the parking lot at %.0f, %.0f gets no spots: %s: %s", *lot.representative_point().coords[0], type(e).__name__, e)
            return []

    @staticmethod
    def spot_lines(lot, taken, lanes, look):
        out = []
        for g in shapely.get_parts(shapes.polygons(lot.difference(shapes.around(taken, lot)))):
            if g.area > spots.LEAST:
                touch = shapes.polygons(g.buffer(0.6).intersection(shapes.around(lanes, g.buffer(2)).buffer(0.6)))
                found = spots.lay_out(g, [p.representative_point().coords[0] for p in shapely.get_parts(touch) if p.area > 3], look)
                room = g.buffer(-0.1)                              # paint never reaches a kerb or the grass
                out += [[p for p in shapely.get_parts(shapes.polygons(shapely.union_all(row).intersection(room))) if p.area > 0.1] for row in found.lines()] if found else []
        return out

    def widen(self):
        """Where the lower road comes out under the rounded corner of a junction, the bridge reaches over it to the edge of the lanes."""
        self.widened = shapely.Polygon()
        low = self.zone("low", "lane", "walk", "foot")
        if low.is_empty or not self.bridges:
            return
        lanes = shapes.polygons(self.zone("main", "lane").difference(shapely.union_all([b["whole"] for b in self.bridges])))
        for b in self.bridges:
            if not b["under"]:
                continue
            place = b["whole"].buffer(WIDER)
            free = shapes.around(lanes, place).intersection(place)
            over = shapes.around(low, place).intersection(place).buffer(BEARING, join_style="mitre").intersection(free)
            parts = [p for p in shapely.get_parts(shapes.opened(shapes.polygons(over), 0.5)) if p.dwithin(b["whole"], 0.6) and p.intersection(low).area > 1]
            if not parts:
                continue
            more = shapes.polygons(shapely.union_all(parts).buffer(0.6).intersection(free))
            more = shapes.polygons(shapely.union_all([p for p in shapely.get_parts(more) if p.dwithin(b["whole"], 0.05)]))
            whole = shapes.polygons(b["whole"].union(more).buffer(0.05, join_style="mitre").buffer(-0.05, join_style="mitre"))
            lanes = shapes.polygons(lanes.difference(more))
            rest = shapes.around(lanes, more.buffer(1))
            edge = more.boundary.intersection(rest.buffer(0.1))
            b["ends"] = [g for g in (*(e.difference(more.buffer(0.2)) for e in b["ends"]), edge) if not g.is_empty]
            b["deck"], b["whole"] = whole, whole
            self.widened = shapes.polygons(self.widened.union(more))
        for k in [k for k in self.parts if k[:2] == ("main", "lane")]:
            g = shapes.polygons(self.parts[k].intersection(self.widened))
            if not g.is_empty:
                on = ("deck",) + k[1:]
                self.parts[on] = shapes.polygons(self.parts[on].union(g.buffer(0.02))) if on in self.parts else g

    def other_halves(self, added, lots):
        """Make room for carriageways that the map leaves out: no footpath and no parking area lies on them."""
        if added.is_empty:
            return
        mains = [k for k in self.parts if k[:2] == ("main", "lane")]
        for p in shapely.get_parts(added):
            k = min(mains, key=lambda k: self.parts[k].distance(p.centroid))
            self.parts[k] = self.parts[k].union(p.difference(shapely.union_all([self.parts[m] for m in mains if m != k])))
        for k in self.parts:
            if k[0] == "main" and k[1] != "lane":
                self.parts[k] = shapes.polygons(self.parts[k].difference(added))
        lots[:] = [(q, facts) for g, facts in lots for q in [shapes.opened(g.difference(added), 0.5) if g.intersects(added) else g] if not q.is_empty]

    def from_photo(self, roads, lots, places):
        """Cut the islands out of the roads and add the lanes that the map lines leave out."""
        gather = lambda *kinds: shapes.polygons(shapely.union_all([g for k, g in self.parts.items() if k[0] == "main" and k[1] in kinds]))
        lanes = gather("lane")
        rest = shapely.union_all([g for k, g in self.parts.items() if k[:2] != ("main", "lane")] + [g for g, _ in lots])
        nodes = np.array([c.xy[k] for c in roads.chains if c.kind == "car" for k, n in c.knots if roads.ends[n] > 2])
        grass, self.extra = refine.refine(roads.photo, lanes, rest, nodes)
        lifted = shapely.union_all([g for k, g in self.parts.items() if k[0] != "main"]).buffer(1)
        grass, self.extra = (shapes.polygons(g.difference(lifted)) for g in (grass, self.extra))
        self.island_rows, self.one_way, filled = islands.find(roads, shapes.polygons(lanes.union(self.extra)), grass, self.crossings)
        self.island_rows = [(q, facts) for g, facts in self.island_rows for q in shapely.get_parts(shapes.polygons(g.difference(lifted))) if q.area > islands.LEAST]
        self.extra = shapes.polygons(self.extra.union(filled.difference(rest)))
        inside = getattr(roads, "openings", shapely.Polygon())
        if not inside.is_empty:                                    # the photo shows the roof: what the roads leave of a tunnel is a paved island
            self.island_rows = [(q, facts) for g, facts in self.island_rows for q in shapely.get_parts(shapes.polygons(g.difference(inside))) if q.area > islands.LEAST]
            self.extra = shapes.polygons(self.extra.difference(inside))
            left = shapes.polygons(inside.difference(shapely.union_all([lanes, rest, lifted])))
            wide = [g for g in shapely.get_parts(shapes.opened(left, 0.4)) if g.area > islands.LEAST]
            self.island_rows += [(g, dict(source="space between roads in a tunnel", confidence=0.4)) for g in wide]
            self.extra = shapes.polygons(self.extra.union(left.difference(shapely.union_all(wide))))
        self.islands = shapes.polygons(shapely.union_all([g for g, _ in self.island_rows]))
        near = cKDTree(np.vstack([c.xy for c in roads.chains if c.kind == "car"]))
        line = np.concatenate([c.line for c in roads.chains if c.kind == "car"])
        self.kerbed, self.stones = [], {}
        for g, facts in self.island_rows:
            style = roads.styles[line[near.query(g.centroid.coords[0])[1]]]
            stone, kerb = facts["source"].endswith("in a tunnel") or islands.paved(roads.photo, g), style["kerb"]
            facts.update(surface=style["island"]["surface"] if stone else "grass", kerb=bool(style["island"]["kerb"]))
            if facts["kerb"]:
                self.kerbed.append(((("main", "rim", kerb["surface"])), shapes.polygons(g.difference(g.buffer(-kerb["width"], join_style="mitre")))))
            if stone:
                self.stones.setdefault(("main", "island", style["island"]["surface"]), []).append(g)
        mains = [k for k in self.parts if k[:2] == ("main", "lane")]
        rims = {}
        for k, g in self.kerbed:
            rims.setdefault(k, []).append(g)
        self.stones = {k: shapes.polygons(shapely.union_all(v)) for k, v in {**rims, **self.stones}.items()}
        biggest = max(mains, key=lambda k: self.parts[k].area)
        self.parts[biggest] = shapes.polygons(self.parts[biggest].union(self.extra))
        for k in mains:
            self.parts[k] = shapes.opened(self.parts[k].difference(self.islands))
        lanes = gather("lane")
        curves = refine.curves(roads.photo, lanes, shapely.union_all([rest, lifted, self.islands]), nodes)
        joined = {k: [] for k in mains}
        for p in shapely.get_parts(curves):
            joined[min(mains, key=lambda k: self.parts[k].distance(p))].append(p.buffer(0.02))
        for k, more in joined.items():
            if more:
                self.parts[k] = shapes.polygons(shapely.union_all([self.parts[k], *more]).difference(self.islands))
        for p in shapely.get_parts(roads.bays):                    # bus stops and lay-bys that looked like a part of a lot
            k = min(mains, key=lambda k: self.parts[k].distance(p))
            self.parts[k] = shapes.polygons(self.parts[k].union(p.buffer(0.02)).difference(self.islands))
        # what no road runs through any more is not a lane: it belongs to the lot beside it
        cars = shapely.STRtree([shapely.LineString(c.xy) for c in roads.chains if c.kind == "car" and len(c.xy) > 1])
        for k in mains:
            pieces = shapely.get_parts(self.parts[k])
            loose = [p for p in pieces if p.area < LOOSE and not len(cars.query(p, predicate="intersects"))]
            if loose:
                self.parts[k] = shapely.union_all([p for p in pieces if not any(p is q for q in loose)])
            for p in loose:
                n = min(range(len(lots)), key=lambda n: lots[n][0].distance(p), default=None)
                if n is not None and lots[n][0].dwithin(p, 0.5):
                    lots[n] = shapes.polygons(lots[n][0].union(clean.tidy(p.buffer(0.3)))), lots[n][1]
        # no narrow tips of grass where a lot meets a road or a path
        paved, green = [gather("lane", "walk", "foot"), self.islands], roads.photo.strips
        green = shapely.Polygon() if green is None else green
        for n, (g, facts) in enumerate(lots):
            place = g.buffer(4)
            near = shapes.polygons(shapely.union_all([g, *(shapes.around(v, place).intersection(place) for v in paved)]))
            whole = shapely.union_all([shapely.Polygon(p.exterior) for p in shapely.get_parts(g)])        # the strips inside it stay
            tips = [p for p in shapely.get_parts(shapes.polygons(near.buffer(1.5).buffer(-1.5).difference(near))) if p.area < 12 and p.dwithin(g, 0.05) and not p.within(whole) and p.intersection(shapes.around(green, p)).area < 0.3 * p.area]
            if tips:
                lots[n] = shapes.polygons(shapely.union_all([g, *shapely.buffer(tips, 0.02)])), facts

    def bridge(self, b):
        c = self.roads.chains[b["chain"]]
        on = np.zeros(len(c) - 1, bool)
        on[b["first"]:b["last"]] = True
        style = self.roads.styles[c.line[b["last"]]]
        deck = self.roads.outline(c, on)
        e = c.edges
        end = lambda k: shapely.linestrings([c.xy[k] + c.side[k] * (e.shift[k] + e.outer[0][k]), c.xy[k] + c.side[k] * (e.shift[k] - e.outer[1][k])])
        length = float(np.hypot(*np.diff(c.xy[b["first"]:b["last"] + 1], axis=0).T).sum())
        slopes = bool(b["under"]) and (c.kind == "car" or length < 20)
        return dict(b, deck=deck, whole=deck, style=style, ends=[end(b["first"]), end(b["last"])], length=length, slopes=slopes)

    def drops(self):
        """Places where the kerb is lowered: where people cross, and where another road cuts the sidewalk."""
        lanes, walks = self.zone("main", "lane"), self.zone("main", "walk")
        spots = []
        rim = lanes.boundary
        for c in self.roads.chains:
            e = c.edges
            if c.kind == "foot":
                spots.append(shapely.get_coordinates(shapely.linestrings(c.xy + c.side * e.shift[:, None]).intersection(rim)))
                continue
            for s, sign in ((0, 1), (1, -1)):
                on = e.walk_source[s] != ""
                middle = c.xy + c.side * (e.shift + sign * (e.lane[s] + e.outer[s]) / 2)[:, None]
                free = on & ~shapely.contains_xy(lanes, *middle.T)
                spots.append(middle[np.flatnonzero(np.diff(free.astype(int)) != 0)])
        for x in self.crossings:
            c = self.roads.chains[x.chain]
            spots += [marks.place(c, x.at + x.skew * v + np.array((-0.5, 0, 0.5)) * max(x.length - 2, 0), v) for a, b, _ in x.parts for v in (a, b)]
        self.low_spots = cKDTree(np.vstack(spots)) if sum(map(len, spots)) else None
        carriers = [c for c in self.roads.chains if c.kind == "car"]
        self.kerb_tree = cKDTree(np.vstack([c.xy for c in carriers]))
        style = lambda key: np.concatenate([np.array([self.roads.styles[i]["kerb"][key] for i in c.line]) for c in carriers])
        self.kerb_height, self.kerb_low = style("height"), style("lowered")
        shapely.prepare(walks)
        self.walk_area = walks

    def lift(self, at):
        """Height of a sidewalk above the lane."""
        i = self.kerb_tree.query(at)[1]
        high, low = self.kerb_height[i], self.kerb_low[i]
        if self.low_spots is None:
            return high
        d = self.low_spots.query(at)[0]
        return low + (high - low) * np.clip((d - 1.5) / 1.2, 0, 1)


def kerb_line(lanes, walk, width):
    """The strip of a sidewalk that lies along the lanes."""
    return shapes.polygons(lanes.buffer(width).intersection(walk)) if not walk.is_empty else walk


def build(plan, ground, box):
    """Meshes of one tile: {file: Mesh}, the terrain mesh, and the results of the checks."""
    roads = plan.roads
    wide = box.buffer(25, join_style="mitre")
    near = {k: shapes.polygons(shapes.around(g, wide).intersection(wide)) for k, g in plan.parts.items()}
    near = {k: g for k, g in near.items() if not g.is_empty}
    raised = [(k, shapes.polygons(shapes.around(g, wide).intersection(wide))) for k, g in plan.stones.items()]
    bridges = [b for b in plan.bridges if b["deck"].intersects(wide)]
    decks = shapely.union_all([b["deck"] for b in bridges]) if bridges else shapely.Polygon()
    pick = lambda zone, kind: [(k, g) for k, g in near.items() if k[:2] == (zone, kind)]

    def layers(zone, cut):
        out = []
        lanes = shapes.polygons(shapely.union_all([g for _, g in pick(zone, "lane")]))
        for k, g in sorted(pick(zone, "lane"), key=lambda t: t[0][2] != "asphalt"):
            out.append(((zone, "lane", k[2]), g))
        out += [(k, g) for k, g in raised if zone == "main" and not g.is_empty]
        for k, g in pick(zone, "walk"):
            free = shapes.opened(shapes.polygons(g.difference(lanes)))
            out.append(((zone, "kerb", k[3]), kerb_line(lanes, free, k[4])))
            out.append(((zone, "walk", k[2]), free))
        for k, g in pick(zone, "foot"):
            out.append(((zone, "foot", k[2]), shapes.opened(shapes.polygons(g.difference(shapely.union_all([a for _, a in out]) if out else shapely.Polygon())))))
        return [(k, shapes.polygons(g.difference(cut)) if cut is not None else g) for k, g in out]

    areas = layers("low", None)
    lower = shapes.polygons(shapely.union_all([g for _, g in areas])) if areas else shapely.Polygon()
    areas += layers("main", decks.buffer(-0.03))              # a little under the ends of the decks, so no slit shows
    for n, b in enumerate(bridges):
        if b["slopes"]:
            areas.append((("slope", n, b["style"]["underpass"]["surface"]), shapes.opened(b["deck"].difference(lower), 0.1)))
    for surface, g in plan.lots.items():
        g = shapes.polygons(shapes.around(g, wide).intersection(wide).difference(decks))
        areas.append((("main", "lot", surface), shapes.opened(shapes.polygons(g.difference(shapely.union_all([a for _, a in areas]))), 0.8)))
    dug, steps, slabs = under_stairs(plan, ground, wide)
    at = next((k for k, (name, _) in enumerate(areas) if name[1] in ("foot", "lot") and name[0] == "main"), len(areas))
    areas[at:at] = [(name, g) for name, (g, _) in dug.items()]         # footpaths and yards make way for stairs, roads do not
    sea = []
    if ground.sea is not None and not ground.sea.is_empty:     # flat, except for the banks along the shore and the roads
        dry = shapely.union_all([g for _, g in areas]) if areas else shapely.Polygon()
        bottom = shapes.opened(ground.sea.buffer(-heights.BANK, quad_segs=2).difference(dry.buffer(heights.BANK, quad_segs=2)), 1.0)
        sea = [("sea", bottom)] if not bottom.is_empty else []
    changed, ditches = shaped_ground(plan, ground, wide)
    s = Surface(areas + sea + [(name, g) for name, (g, _) in changed.items()], box, rest="terrain", step={"terrain": TERRAIN, "sea": SEA_STEP})

    n = len(s.xy)
    flat = lambda at: plan.lift(at) * np.clip(1 - heights.lines_distance(plan.walk_area, at) / TAPER, 0, 1) if not plan.walk_area.is_empty else np.zeros(len(at))

    def height(name, at):
        zone, kind = name[:2]
        if name in dug:
            return dug[name][1](at)
        if zone == "slope":
            return slope(bridges[kind], roads, lower, at)
        h = (roads.low if zone == "low" else roads.main)(at)
        if kind == "lot":
            t = np.clip(1 - (roads.main.distance(at) - 4) / 8, 0, 1)
            h = t * h + (1 - t) * ground.smooth(at)
        if kind in ("walk", "kerb", "rim", "island"):
            h = h + plan.lift(at)
        elif kind != "lane" and zone == "main":
            h = h + flat(at)
        return h

    z = {}
    for name in s.names:
        if name != "terrain":
            i = s.nodes_of(name)
            z[name] = np.full(n, np.nan)
            if name not in changed:
                z[name][i] = height(name, s.xy[i]) if name != "sea" else heights.SEABED
    edge, edge_height = rim(areas, box, height) if "terrain" in s.names or changed else (np.empty((0, 2)), np.empty(0))
    for name in changed:                      # meets the roads like the rest of the ground does
        if name in z:
            z[name] = terrain(s, {k: v for k, v in z.items() if k not in changed}, changed[name][1], bridges, roads, edge, edge_height, name, ground)
    if "terrain" in s.names:
        z["terrain"] = terrain(s, z, ground, bridges, roads, edge, edge_height)
    files = {f: Mesh() for f in ("paved", "unpaved", "structures")}
    land = Mesh()
    material = lambda name: "ground" if name in LAND or name in dug or name in changed else name[2]
    mesh = lambda name: land if name in LAND or name in dug or name in changed else files[roads.library.materials[name[2]]["file"]]
    for k, name in enumerate(s.names):
        tri = s.tri[s.owner == k]
        if len(tri):
            add_top(mesh(name), material(name), s, tri, z[name])
    walls(s, z, mesh, material, files["structures"])
    draw(plan, s, z, ("main", "low"), files["structures"])
    for b in bridges:
        b["columns"] = []
        if shapely.Point(b["deck"].centroid).within(box):
            build_bridge(b, plan, near, files, s, z)
    make = stairs.Builder(files["structures"].add, ground, slabs)
    for f in steps + slabs:
        if f.builder == "path" and box.covers(shapely.Point(f.area.centroid)):
            (make.wall if isinstance(f, stairs.Wall) else make.staircase)(f)
    for d in ditches:
        mapped.pipe(files["structures"], d, box)
    return files, land, check(s, z, bridges, roads)


def shaped_ground(plan, ground, wide):
    """{name: (area, height)} of the ditches, embankments and cliffs near a tile, and the ditches themselves."""
    out, ditches = {}, []
    for i in sorted(plan.shaped_tree.query(wide, predicate="intersects")):
        thing, off = plan.shaped[i]
        ditches += [thing] if isinstance(thing, mapped.Ditch) else []
        for k, (g, h) in enumerate(thing.parts(ground)):
            g = shapes.polygons(shapes.around(g, wide).intersection(wide).difference(shapes.around(off, wide)))
            if not g.is_empty:
                out["land", "ground", thing.id, k] = g, h
    return out, ditches


def under_stairs(plan, ground, wide):
    """Ground that is shaped to fit stairs and retaining walls: {name: (area, height)}; and the stairs and the walls near a tile."""
    near = lambda tree, things: [things[i] for i in sorted(tree.query(wide.buffer(20), predicate="intersects"))]
    steps, slabs = near(plan.stair_tree, plan.stairs), near(plan.wall_tree, plan.stone_walls)
    out = {}
    for f in steps:
        for k, (g, h) in enumerate(f.bed if not f.free else ()):      # one area for each flat piece, so that no triangle spans two
            out["stairs", "ground", f.id, k] = g, h
        for k, p in enumerate(f.platforms):
            corners = shapely.get_coordinates(p.area)
            if (ground(np.vstack((corners, corners.mean(0)))) < p.z - stairs.SINK).all():       # nothing to dig away, so a path can go on below
                continue
            out["stairs", "ground", f.id, len(f.bed) + k] = p.area, lambda at, z=p.z: room_for(ground(at), z)
    pieces = [(g, h) for g, h in out.values()]

    def beside(w, at):                         # each side has its own height and the step is inside the wall, which holds the higher side
        at, top = w.beside(at, WALL_SIDE)
        z = np.fmin(ground(at), top)
        for g, h in pieces:
            on = shapely.dwithin(g, shapely.points(at), WALL_SIDE)
            if on.any():
                z[on] = h(at[on])
        return z

    for w in slabs:
        out["stairs", "wall", w.id, id(w)] = w.area, lambda at, w=w: beside(w, at)
    return {k: (shapes.polygons(shapes.around(g, wide).intersection(wide)), h) for k, (g, h) in out.items() if g.intersects(wide)}, steps, slabs


def room_for(low, z):
    """Ground under a platform at height z. A bank much higher than the platform stays."""
    return np.where(low < z + 0.6, np.fmin(low, z - stairs.SINK), low)


def slope(b, roads, lower, at):
    """Under a bridge: from the edge of the lower road up to the ends of the deck."""
    foot = roads.low(at)
    top = b["height"](at) - b["style"]["bridge"]["slab"]
    if b["style"]["underpass"]["shape"] == "rectangular":
        return np.maximum(top, foot)
    p = shapely.points(at)
    a = shapely.distance(lower, p)
    c = np.min([shapely.distance(end, p) for end in b["ends"]], 0)
    return foot + (np.maximum(top, foot) - foot) * a / np.maximum(a + c, 1e-6)


def rim(areas, box, height, reach=16):
    """Points along the outer edges of the roads and their heights. Also from outside the tile, so that neighbours agree."""
    near = box.buffer(reach, join_style="mitre")
    x0, y0, x1, y1 = near.bounds
    grid = shapely.multilinestrings([[(x, y0), (x, y1)] for x in np.arange(np.ceil(x0), x1)] + [[(x0, y), (x1, y)] for y in np.arange(np.ceil(y0), y1)])
    whole = shapely.union_all([g for _, g in areas]) if areas else shapely.Polygon()
    if whole.is_empty:
        return np.empty((0, 2)), np.empty(0)
    line = whole.boundary
    at = np.vstack((shapely.get_coordinates(line), shapely.get_coordinates(line.intersection(grid))))
    at = np.unique(at[shapely.intersects_xy(near, *at.T)].round(3), axis=0)
    h, p = np.full(len(at), np.nan), shapely.points(at)
    for name, g in areas:
        shapely.prepare(g)
        i = np.flatnonzero(shapely.dwithin(g, p, 0.01))
        if len(i):
            h[i] = np.fmax(h[i], height(name, at[i]))
    ok = np.isfinite(h)
    return at[ok], h[ok]


def terrain(s, z, ground, bridges, roads, edge, edge_height, name="terrain", around=None):
    """Heights of open ground. `around`: the ground beside it, if `ground` is a shape of its own such as a ditch."""
    around = around or ground
    i = s.nodes_of(name)
    at, h = s.xy[i], ground(s.xy[i])
    hard = np.full(len(s.xy), np.inf)
    for kind in ("road", "stairs", "land"):       # where a road meets stairs, a retaining wall or a ditch, the ground follows the road
        least = np.full(len(s.xy), np.inf)
        for other, v in z.items():
            if (other[0] if other[0] in ("stairs", "land") else "road") == kind:
                least = np.fmin(least, v)     # where several surfaces meet, the ground joins the lowest: walls close the rest
        hard = np.where(np.isfinite(hard), hard, least)
    if len(edge):
        h += heights.toward(at, edge, edge_height - around(edge))
    for b in bridges:
        if not b["slopes"]:
            under = shapely.contains_xy(b["deck"], *at.T)
            if under.any():
                h[under] = np.minimum(h[under], b["height"](at[under]) - b["style"]["bridge"]["slab"] - UNDER)
    out = np.full(len(s.xy), np.nan)
    out[i] = h
    on = np.isfinite(hard) & np.isfinite(out)
    out[on] = hard[on]                    # the same height as the road at every shared point
    return out


def add_top(mesh, material, s, tri, z):
    p = np.dstack((s.xy[tri], z[tri]))
    face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    normal = np.zeros((len(s.xy), 3))
    for k in range(3):
        np.add.at(normal, tri[:, k], face)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    mesh.add(material, p, normal[tri], s.xy[tri])


def draw(plan, s, z, zones, mesh):
    """Paint lying on the lanes: each mark is cut along the triangles under it, so that it follows them exactly."""
    if not plan.marks or not len(s.tri):
        return
    box = shapely.box(*s.xy.min(0), *s.xy.max(0))
    lanes = [k for k, n in enumerate(s.names) if n[0] in zones and n[1] in ("lane", "lot")]
    tri = np.flatnonzero(np.isin(s.owner, lanes))
    found = [i for i in plan.mark_tree.query(box) if plan.marks[i][1] in zones]
    if not len(tri) or not found:
        return
    tree = shapely.STRtree(shapely.polygons(s.xy[s.tri[tri]]))
    shape = np.array([plan.marks[i][2] for i in found])
    m, t = tree.query(shape, predicate="intersects")
    same = np.array([s.names[s.owner[tri[k]]][0] == plan.marks[found[i]][1] for i, k in zip(m, t)], bool)
    m, t = m[same], t[same]
    pieces, index = shapely.get_parts(shapely.intersection(shape[m], tree.geometries[t]), return_index=True)
    ok = (shapely.get_type_id(pieces) == 3) & (shapely.area(pieces) > 1e-5)
    pieces, index = pieces[ok], index[ok]
    fans, whose = shapely.get_parts(shapely.constrained_delaunay_triangles(pieces), return_index=True)
    if not len(fans):
        return
    p = shapely.get_coordinates(fans).reshape(-1, 4, 2)[:, :3]
    turned = np.cross(np.pad(p[:, 1] - p[:, 0], ((0, 0), (0, 1))), np.pad(p[:, 2] - p[:, 0], ((0, 0), (0, 1))))[:, 2] < 0
    p[turned] = p[turned][:, ::-1]
    k = tri[t[index[whose]]]
    corner = s.xy[s.tri[k]]
    high = np.full(s.tri[k].shape, np.nan)
    for number in lanes:
        on = s.owner[k] == number
        high[on] = z[s.names[number]][s.tri[k[on]]]
    a, b = corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]
    d = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    da, db = high[:, 1] - high[:, 0], high[:, 2] - high[:, 0]
    slope = np.column_stack(((da * b[:, 1] - db * a[:, 1]) / d, (db * a[:, 0] - da * b[:, 0]) / d))
    q = p - corner[:, :1]
    h = high[:, :1] + np.einsum("ijk,ik->ij", q, slope) + LIFT
    up = np.column_stack((-slope, np.ones(len(slope))))
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    colour = np.array([plan.marks[found[i]][0] for i in m])[index[whose]]
    for name in np.unique(colour):
        on = colour == name
        mesh.add(name, np.dstack((p[on], h[on])), np.repeat(up[on], 3, 0), p[on])


def walls(s, z, mesh, material, structures):
    """Upright faces where two neighbours have different heights: kerbs, and walls at underpasses."""
    e = s.shared()
    for l, r in np.unique(e[:, 2:], axis=0):
        a, b = e[(e[:, 2] == l) & (e[:, 3] == r)][:, :2].T
        left, right = s.names[l], s.names[r]
        for up, down, p, q in ((left, right, a, b), (right, left, b, a)):
            rise = np.fmax(z[up][p] - z[down][p], 0), np.fmax(z[up][q] - z[down][q], 0)
            on = np.maximum(*rise) > 0.004
            if not on.any():
                continue
            kinds = [n for n in (left, right) if n not in LAND and n[0] != "land"]
            special = next((n for n in kinds if n[1] in ("kerb", "rim")), None) or next((n for n in kinds if n[0] == "slope"), None)
            name = special or up
            low = [np.column_stack((s.xy[v[on]], z[down][v[on]])) for v in (p, q)]
            high = [np.column_stack((s.xy[v[on]], z[down][v[on]] + d[on])) for v, d in zip((p, q), rise)]
            if up[0] == "stairs":                  # mostly hidden behind the steps or the wall itself
                structures.quad("concrete", low[0], low[1], high[1], high[0])
                continue
            (structures if special else mesh(name)).quad(material(name), low[0], low[1], high[1], high[0])


def build_bridge(b, plan, near, files, ground, z):
    """Deck, side walls, railings and columns."""
    roads, look = plan.roads, b["style"]["bridge"]
    c, e = roads.chains[b["chain"]], roads.chains[b["chain"]].edges
    concrete, stone = files["structures"], look["surface"]
    deck, areas = b["deck"], []
    lanes = shapes.polygons(shapely.union_all([g for k, g in plan.parts.items() if k[:2] == ("deck", "lane")]).intersection(deck))
    for k, g in plan.parts.items():
        if k[0] != "deck" or not g.intersects(deck):
            continue
        g = shapes.polygons(g.intersection(deck))
        if k[1] == "walk":
            free = shapes.polygons(g.difference(lanes))
            areas += [(("deck", "kerb", k[3]), kerb_line(lanes, free, k[4])), (("deck", "walk", k[2]), free)]
        else:
            areas.insert(0, (("deck", k[1], k[2]), g))
    s = Surface(areas, shapely.box(*deck.bounds))
    h = {}
    for name in s.names:
        h[name] = np.full(len(s.xy), np.nan)
        i = s.nodes_of(name)
        h[name][i] = b["height"](s.xy[i]) + (plan.lift(s.xy[i]) if name[1] in ("walk", "kerb") else 0)
        tri = s.tri[s.owner == s.names.index(name)]
        add_top(files[roads.library.materials[name[2]]["file"]], name[2], s, tri, h[name])
    walls(s, h, lambda name: files[roads.library.materials[name[2]]["file"]], lambda name: name[2], concrete)
    draw(plan, s, h, ("deck",), concrete)
    bottom = np.dstack((s.xy[s.tri], (b["height"](s.xy) - look["slab"])[s.tri]))[:, ::-1]
    concrete.add(stone, bottom, np.tile((0.0, 0.0, -1.0), (len(bottom), 3, 1)), bottom[..., :2])

    walks = shapely.union_all([g for name, g in areas if name[1] in ("walk", "kerb")])
    for xy in open_sides(b):                              # the deck lies to the left of these lines
        base = b["height"](xy)
        beside = shapely.dwithin(walks, shapely.points(xy), 0.3) if not walks.is_empty else np.zeros(len(xy), bool)
        top = base + np.where(beside, plan.lift(xy), 0)
        lo, hi = np.column_stack((xy, base - look["slab"])), np.column_stack((xy, top))
        concrete.quad(stone, lo[:-1], lo[1:], hi[1:], hi[:-1])
        ahead = np.gradient(xy, axis=0)
        ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-9)
        line = np.column_stack((xy + np.column_stack((-ahead[:, 1], ahead[:, 0])) * look["parapet_width"] / 2, top))
        concrete.box(stone, line[:-1], line[1:], look["parapet_width"], -0.02, look["parapet_height"])
        rail, tall = look["railing"], look["railing_height"]
        for up in (tall - 0.05, (tall + look["parapet_height"]) / 2):
            concrete.box(rail, line[:-1], line[1:], 0.05, up, up + 0.05)
        for p in line[::2]:
            concrete.cylinder(rail, (*p[:2], p[2] + look["parapet_height"] - 0.02), p[2] + tall, 0.03, 6)
    for q in (b["first"], b["last"]):                     # the ends of the slab
        xy = c.xy[q] + c.side[q] * np.array([[e.shift[q] + e.outer[0][q]], [e.shift[q] - e.outer[1][q]]])
        a, d = np.column_stack((xy, b["height"](xy) - look["slab"]))
        up = np.array((0, 0, look["slab"] - 0.2))      # below the lowest point of the road surface
        concrete.quad(stone, *((d, a, a + up, d + up) if q == b["first"] else (a, d, d + up, a + up)))
    for xy in columns(b, roads, plan):
        foot = float(ground_height(ground, z, xy))
        if np.isfinite(foot):
            concrete.cylinder(stone, (*xy, foot - 0.3), float(b["height"](np.array([xy]))[0]) - look["slab"] + 0.02, look["column"] / 2)
            b["columns"].append(xy)


def open_sides(b, step=1.0, least=1.5):
    """The edges of a bridge where nothing continues beside it: lines with places a metre apart, with the deck to their left."""
    out, whole = [], b["whole"].simplify(0.05)
    closed = shapely.union_all([b["beside"].buffer(0.05), *(shapely.buffer(e, 0.1) for e in b["ends"])])
    for line in shapely.get_parts(shapely.line_merge(shapely.union_all([p.boundary for p in shapely.get_parts(whole)]).difference(closed))):
        if line.length < least:
            continue
        xy = shapely.get_coordinates(line.segmentize(step))
        middle, ahead = (xy[:-1] + xy[1:]) / 2, np.diff(xy, axis=0)
        left = middle + np.column_stack((-ahead[:, 1], ahead[:, 0])) / np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-9) * 0.1
        out.append(xy if shapely.contains_xy(b["whole"], *left.T).mean() > 0.5 else xy[::-1])
    return out


def columns(b, roads, plan):
    """Where the columns stand: along both edges of the lower road, or in the open ground under a long bridge."""
    look, lower = b["style"]["bridge"], plan.zone("low", "lane", "walk", "foot").intersection(b["group"].buffer(3))
    inner = b["group"].buffer(-0.7, join_style="mitre")      # decks side by side share one row, and each takes its own part
    radius = look["column"] / 2
    out, placed = [], []
    if not lower.is_empty:
        rim = lower.buffer(radius + 0.05, join_style="mitre").boundary.intersection(inner)
        for line in shapely.get_parts(shapely.line_merge(rim) if rim.geom_type == "MultiLineString" else rim):
            if line.geom_type != "LineString" or line.length < 0.8:
                continue
            n = 1 if line.length < 0.6 * look["column_spacing"] else max(2, int(round(line.length / look["column_spacing"])) + 1)
            row = [line.interpolate(t, normalized=True) for t in (np.linspace(0.02, 0.98, n) if n > 1 else (0.5,))]
            for p in row:                       # two rows in a narrow strip between lanes become one in its middle
                twin = next((q for q in placed if q.distance(p) < 0.75 * look["column_spacing"] and not shapely.LineString((p, q)).intersects(lower)), None)
                if twin is not None:
                    placed.remove(twin)
                    p = shapely.centroid(shapely.MultiPoint((p, twin)))
                placed.append(p)
        out = [p.coords[0] for p in placed if p.intersects(b["deck"])]
    elif b["length"] > 15:
        c = roads.chains[b["chain"]]
        n = int(b["length"] // 15)
        for t in np.linspace(b["first"], b["last"], n + 2)[1:-1]:
            k = int(round(t))
            for f in (-0.6, 0.6):
                out.append(tuple(c.xy[k] + c.side[k] * (c.edges.shift[k] + f * c.edges.outer[:, k].min())))
    return out


def ground_height(s, z, xy):
    """Height of the lowest surface of the tile at a point."""
    d = np.hypot(*(s.xy - xy).T)
    i = np.argsort(d)[:3]
    values = np.array([[v[k] for v in z.values()] for k in i])
    with np.errstate(all="ignore"):
        return np.nanmin(values) if np.isfinite(values).any() else np.nan


def check(s, z, bridges, roads):
    """Does ground stand above a road anywhere, and is there room under the bridges?"""
    if "terrain" not in s.names:
        return dict(points=0, above=0, worst=0.0, clearance=[])
    t = s.names.index("terrain")
    p = s.xy[s.tri]
    hard = np.flatnonzero(~np.isin(s.owner, [k for k, name in enumerate(s.names) if name in LAND or name[0] == "stairs"]))
    land = np.flatnonzero(s.owner == t)
    weights = np.array(((1, 1, 1), (4, 1, 1), (1, 4, 1), (1, 1, 4)), float)
    weights /= weights.sum(1, keepdims=True)
    above, worst, places = 0, 0.0, []
    # any terrain triangle that covers a point of a road
    at = np.einsum("wk,nkd->wnd", weights, p[hard]).reshape(-1, 2)
    tree = shapely.STRtree(shapely.polygons(p[land])) if len(land) else None
    if tree is not None and len(at):
        q, k = tree.query(shapely.points(at), predicate="within")
        for a, b in zip(q, k):
            tri = land[b]
            road = hard[a % len(hard)]
            m = np.linalg.solve(np.vstack((p[tri].T, np.ones(3))), np.r_[at[a], 1])
            g = m @ z["terrain"][s.tri[tri]]
            r = weights[a // len(hard)] @ z[s.names[s.owner[road]]][s.tri[road]]
            if g > r + 0.001:
                above, worst = above + 1, max(worst, float(g - r))
                places.append([round(float(v), 1) for v in at[a]])
    # the common edge: ground may only be higher beside a raised sidewalk
    for a, b, l, r in s.shared():
        if t in (l, r):
            o = s.names[r if l == t else l]
            d = np.array([z["terrain"][v] - z[o][v] for v in (a, b)])
            if d.max() > 0.005 and d.min() > 0.005:
                above, worst = above + 1, max(worst, float(d.max()))
                places.append([round(float(v), 1) for v in s.xy[a]])
    room = []
    for b in bridges:
        for m, at_, top in b["under"]:
            room.append(round(float(roads.chains[b["chain"]].z[top] - b["style"]["bridge"]["slab"] - roads.chains[m].z[at_]), 2))
    return dict(points=len(at), above=above, worst=round(worst, 3), places=places[:20], clearance=room)
