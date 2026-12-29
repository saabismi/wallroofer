"""Everything about the roads of the whole area: widths, surfaces, sidewalks, heights and crossings."""
import json
import logging

import numpy as np
import shapely
from scipy.spatial import cKDTree

from . import edges, heights, network, shapes
from .paths import CUT, MARK

log = logging.getLogger("roader")
GRAVEL = 0.060          # warmth of the photo's colour from which a surface is gravel; asphalt here is 0.02 to 0.058
DOUBT = 0.008           # closer to the limit than this is a weak guess
CLEARANCE = 3.6         # metres between two roads where the height of the lower one can't be measured
DEAD_END = 45           # metres; longer dead ends have enough of their own edges
CLEAR = 0.7             # confidence above which a found path keeps the surface that its own colour tells
SHORT = 20              # metres; shorter lines get their surface from the road they join
LINKED = 6.0            # metres from a footpath within which a sidewalk must come somewhere
INSIDE = 0.3            # share of a sidewalk that may lie inside other roads
APPROACH = 25           # metres; how far beyond an underpass the lower road is kept apart from the road above it
NEARBY, DEEP = 8.0, 1.2  # metres: a path this close to the edge of a road and this far below it is on the lower level
TUNNEL = 5.0            # metres; a road that runs further than this inside a building goes through it
CLEAR_HEIGHT = dict(car=4.5, foot=3.0)   # metres left free above a road or path inside a building; assumed
BESIDE = 0.3            # metres between the edge of the road and the wall of the tunnel
THIN_WALL = 7.0         # metres; roads closer together than this share one opening
PILLARS, PILLAR = 8, 0.6    # metres from one pillar to the next in such an opening, and from the edge of a road to a pillar's middle
ASHORE = 10.0            # metres from the free end of a bridge within which the ground tells its height
CROSSED = 30            # metres around a crossing where the lower road has no say in the height of the bridge


def surface_of(photo, points, style):
    """Surface, confidence and source, from the colour of the visible points."""
    if style.get("surface", "from photo") != "from photo":
        return style["surface"], 0.95 if "surface" not in style.get("changed", ()) else 1.0, "road class" if "surface" not in style.get("changed", ()) else "set by hand", None
    lit = (photo.sample(photo.light, points) > 100) & (photo.sample(photo.green, points) < 0.12)
    if lit.sum() < 25:
        return style.get("if_unclear", "asphalt"), 0.3, "assumed from the class", None
    warm = float(np.median(photo.sample(photo.warm, points)[lit]))
    sure = min(1.0, abs(warm - GRAVEL) / DOUBT)
    return "gravel" if warm > GRAVEL else "asphalt", round(0.45 + 0.4 * sure, 2), "photo colour", round(warm, 4)


class Roads:

    bays = shapely.Polygon()                                       # bus stops and lay-bys, found with the parking areas
    def __init__(self, lines, classes, levels, ids, library, photo, points, specs):
        self.lines, self.classes, self.levels, self.ids, self.photo = lines, classes, levels, ids, photo
        self.library, self.specs = library, specs
        self.styles = []
        for i, c in zip(ids, classes):
            spec = specs.setdefault(i, dict(id=i, style=None, overrides={}))
            suggested = library.by_class.get(str(c))
            style = library.style(spec.get("style") or suggested, spec.get("overrides", {}))
            style["changed"] = set(spec.get("overrides", {}))
            style["name"] = spec.get("style") or suggested
            spec["suggested_style"] = suggested
            self.styles.append(style)
        get = lambda key: np.array([s[key] for s in self.styles])
        self.width, self.widest = get("width").astype(float), get("widest").astype(float)
        self.chains, self.ends = network.chains(lines, [s["kind"] for s in self.styles], classes)
        self.level = [levels[c.line] for c in self.chains]

    def learn(self, *avoid):
        """Teach the photo what a road looks like here. `avoid`: masks of the photo with other hard surfaces, such as roofs."""
        rng = np.random.default_rng(0)
        x0, y0, x1, y1 = self.photo.bounds
        other = rng.uniform((x0, y0), (x1, y1), (60000, 2))
        r, c = (np.clip(np.round(v).astype(int), 0, n - 1) for v, n in zip(self.photo.pixels(other), self.photo.light.shape))
        ok = cKDTree(np.vstack([c.xy for c in self.chains])).query(other, distance_upper_bound=25)[0] > 25
        for mask in avoid:
            ok &= ~mask[r, c]
        self.photo.learn(np.vstack([c.xy for c in self.chains if c.kind == "car"]), other[ok])

    def highways(self):
        """Roads that no driveway, yard or parking area may join: those whose style says so, and the ramps between them."""
        shut = [any(self.styles[i].get("access") is False for i in np.unique(c.line)) for c in self.chains]
        ends = [c.xy[[0, -1]] for c in self.chains]
        if not any(shut):
            return shapely.Polygon()
        tree = cKDTree(np.vstack([c.xy for c, s in zip(self.chains, shut) if s]))
        shut = [s or c.kind == "car" and (tree.query(e)[0] < 1.0).all() for c, s, e in zip(self.chains, shut, ends)]
        return shapely.union_all([self.outline(c, self.pieces(c)) for c, s in zip(self.chains, shut) if s])

    def through(self, buildings):
        """Find the stretches that run inside a building. They stay at the level of the ground around it, also where the map
        calls them lower than the ground: the building gets a tunnel, the road no slope."""
        inside = shapes.polygons(buildings.buffer(-1.0))
        shapely.prepare(inside)
        for n, c in enumerate(self.chains):
            on = shapely.contains_xy(inside, *c.xy.T) if not inside.is_empty else np.zeros(len(c), bool)
            step = np.hypot(*np.diff(c.xy, axis=0).T).mean() if len(c) > 1 else 1
            c.inside = np.zeros(len(c), bool)
            for a, b in edges.runs(on):
                if (b - a) * step > TUNNEL:                        # less is a corner that map and footprint draw differently
                    c.inside[a:b] = True
            level = self.level[n].copy()
            for a, b in edges.runs(level == -1):
                if c.inside[a:b].mean() > 0.4:
                    level[a:b] = 0
            self.level[n] = level

    def free_ends(self, points):
        """A bridge that meets no other road, such as one to an islet, lies on the ground at its ends."""
        out, tree = [], None
        for n, c in enumerate(self.chains):
            for k, end in ((0, c.ends[0]), (len(c) - 1, c.ends[1])):
                if self.level[n][k] == 1 and self.ends[end] == 1:
                    tree = tree or cKDTree(points[:, :2])
                    d, i = tree.query(c.xy[k], k=min(10, len(points)))
                    if (d < ASHORE).any():
                        out.append((n, k, float(np.median(points[i[d < ASHORE], 2]))))
        return out

    def passages(self, buildings):
        """What the buildings have to leave free: (polygon, facts) of the roads inside them and a metre more at both ends, and points of pillars
        between roads that share one opening."""
        out, around, spots = [], buildings.buffer(1.0, join_style="mitre"), []
        for c in self.chains:
            for a, b in edges.runs(c.inside):
                on = np.zeros(len(c) - 1, bool)
                on[max(0, a - 6):b + 5] = True
                road = shapes.polygons(self.outline(c, on))
                g = max(shapely.get_parts(shapes.polygons(road.buffer(BESIDE, join_style="mitre").intersection(around))), key=lambda q: q.area, default=None)
                if g is None:
                    continue
                out.append((g, road, dict(name=self.ids[c.line[(a + b) // 2]], clear=CLEAR_HEIGHT[c.kind], floor=float(c.z[a:b].min()), top=float(c.z[a:b].max()), source="map road")))
                k = np.arange(a + 4, b - 3, PILLARS)
                spots += [c.xy[k] + c.side[k] * (c.edges.shift[k] + side)[:, None] for side in (c.edges.outer[0, k] + PILLAR, -c.edges.outer[1, k] - PILLAR)]
        self.openings = shapely.Polygon()
        if not out:
            return []
        rows, close = [], shapely.union_all([g.buffer(THIN_WALL / 2, join_style="mitre") for g, _, _ in out]).buffer(-THIN_WALL / 2, join_style="mitre")
        self.openings = shapes.polygons(close.intersection(buildings))
        for whole in shapely.get_parts(close):                     # what is left between two roads is too thin for a wall
            facts = [f for g, _, f in out if g.representative_point().within(whole)]
            if facts:
                rows.append((shapely.simplify(whole, 0.05), dict(kind="passage", name=", ".join(f["name"] for f in facts), clear=max(f["clear"] for f in facts), floor=round(min(f["floor"] for f in facts), 2),
                                                                 top=round(max(f["top"] for f in facts), 2), source="map road")))
        roads, kept = shapely.union_all([r for _, r, _ in out]).buffer(PILLAR - 0.05), []
        for p in np.vstack(spots) if spots else ():
            at = shapely.Point(p)
            if at.within(buildings) and at.within(close.buffer(-1.0)) and not at.within(roads) and all(np.hypot(*(p - q)) > PILLARS * 0.7 for q in kept):
                kept.append(p)
        return rows + [(shapely.Point(p), dict(kind="pillar", radius=0.35, name="between two roads", source="assumed")) for p in kept]

    def measure(self):
        """Edges of all roads, then their sidewalks."""
        for c, level in zip(self.chains, self.level):
            blind = level < 0
            for a, b in edges.runs(getattr(c, "inside", np.zeros(len(c), bool))):
                blind[max(0, a - 3):b + 3] = True                  # the photo shows the roof
            c.edges = edges.measure(c, self.photo, self.width[c.line] / 2, self.widest[c.line] / 2, blind)
            on, usual = getattr(c, "inside", np.zeros(len(c), bool)), self.width[c.line] / 2      # nothing is known of the width in there
            c.edges.lane[:, on] = np.minimum(c.edges.lane, usual)[:, on]
            c.edges.outer[:, on] = np.minimum(c.edges.outer, usual)[:, on]
        self.short_ends()
        foot = [c for c in self.chains if c.kind == "foot"]
        near, tree = None, None
        if foot:
            near = dict(xy=np.vstack([c.xy + c.side * c.edges.shift[:, None] for c in foot]), side=np.vstack([c.side for c in foot]),
                        half=np.concatenate([c.edges.outer.mean(0) for c in foot]))
            tree = cKDTree(near["xy"])
        allowed = np.array([s.get("sidewalk", {}).get("from_photo", False) for s in self.styles])
        for c in self.chains:
            if c.kind == "car":
                edges.sidewalks(c, c.edges, self.photo, tree, near, allowed[c.line])
            for s in (0, 1):
                if not len(c.edges.walk_source[s]):
                    c.edges.walk_source[s] = np.full(len(c), "", "U12")
        self.false_sidewalks()
        for c in self.chains:
            self.by_hand(c)

    def short_ends(self):
        """A short dead end, such as the way in to a yard, is as wide as its narrowest place: beyond it lies the yard, before it the junction."""
        cars = [c for c in self.chains if c.kind == "car"]
        if not cars:
            return
        stations = cKDTree(np.vstack([c.xy for c in cars]))
        owner = np.repeat(np.arange(len(cars)), [len(c) for c in cars])
        half = np.concatenate([c.edges.outer.max(0) for c in cars])
        for n, c in enumerate(cars):
            for (a, i), (b, j) in zip(c.knots, c.knots[1:]):
                if b - a > DEAD_END or (self.ends[i] == 1) == (self.ends[j] == 1):
                    continue
                k = np.arange(a, b + 1)
                near = [[m for m in found if owner[m] != n] for found in stations.query_ball_point(c.xy[k], half.max())]
                free = np.array([all(np.hypot(*(stations.data[m] - c.xy[s])) > half[m] for m in found) for s, found in zip(k, near)])
                got = edges.narrowest(c, self.photo, k[free], self.widest[c.line[k[free]]] / 2)
                if got and got[1] - got[0] < c.edges.outer[:, k[free]].sum(0).mean() - 1:
                    right, left = got
                    c.edges.shift[k] = (left + right) / 2
                    c.edges.outer[:, k] = c.edges.lane[:, k] = (left - right) / 2

    def false_sidewalks(self):
        """A pale strip that runs for long inside another road is part of a junction, and one that leads to no path is a worn shoulder."""
        cars = [c for c in self.chains if c.kind == "car"]
        lanes = np.array([self.outline(c, self.pieces(c), "lane") for c in cars])
        shapely.prepare(lanes)
        tree = shapely.STRtree(lanes)
        stations, sides = cKDTree(np.vstack([c.xy for c in cars])), np.vstack([c.side for c in cars])
        number = np.repeat(np.arange(len(cars)), [len(c) for c in cars])
        paths = [c.xy for c in self.chains if c.kind == "foot"]
        paths = cKDTree(np.vstack(paths)) if paths else None
        for n, c in enumerate(cars):
            e = c.edges
            for s, sign in ((0, 1), (1, -1)):
                facing = self.other_lanes(c, s, sign, stations, sides, number, n)
                for a, b in edges.runs(e.walk_source[s] != ""):
                    if facing[a:b].mean() > 0.4 and not (e.walk_source[s][a:b] == "map line").any():
                        e.outer[s][a:b] = e.lane[s][a:b]                    # the strip between two lanes of the same road
                        e.walk_source[s][a:b] = ""
                middle = c.xy + c.side * (e.shift + sign * (e.lane[s] + e.outer[s]) / 2)[:, None]
                i, other = tree.query(shapely.points(middle))
                covered = np.zeros(len(c), bool)
                covered[i[(other != n) & shapely.contains_xy(lanes[other], *middle[i].T)]] = True
                for a, b in edges.runs(e.walk_source[s] != ""):
                    mapped = (e.walk_source[s][a:b] == "map line").any()
                    alone = paths is None or paths.query(middle[a:b])[0].min() > LINKED
                    if covered[a:b].all() or not mapped and (alone or covered[a:b].mean() > INSIDE):
                        e.lane[s][a:b] = e.outer[s][a:b]
                        e.walk_source[s][a:b] = ""
                        continue
                    free = np.flatnonzero(~covered[a:b])                    # an end that runs into a junction stops at its edge
                    rest = free[-1] + 1 - free[0]
                    for i, j in ((a, a + free[0]), (a + free[-1] + 1, b)) if mapped or rest >= edges.LEAST_WALK else ((a, b),):
                        e.lane[s][i:j] = e.outer[s][i:j]
                        e.walk_source[s][i:j] = ""

    @staticmethod
    def other_lanes(c, s, sign, stations, sides, number, n):
        """Where another road runs in the same direction close to this side: the strip between them is a median."""
        e, out = c.edges, np.zeros(len(c), bool)
        for more in (4, 7, 10, 13):
            d, i = stations.query(c.xy + c.side * (e.shift + sign * (e.outer[s] + more))[:, None], distance_upper_bound=2.5)
            ok = np.isfinite(d)
            i = np.where(ok, i, 0)
            out |= ok & (number[i] != n) & (np.abs(np.einsum("ij,ij->i", sides[i], c.side)) > 0.95)
        return out

    def by_hand(self, c):
        """Widths that were set in the file of a road."""
        ahead = np.column_stack((c.side[:, 1], -c.side[:, 0]))
        for i in np.unique(c.line):
            hand = self.styles[i]["changed"] & {"width", "sidewalk_left", "sidewalk_right"}
            if not hand:
                continue
            on, e, style = c.line == i, c.edges, self.styles[i]
            p = shapely.get_coordinates(self.lines[i])
            turned = np.dot(ahead[on].sum(0), p[-1] - p[0]) < 0
            walk = e.outer - e.lane
            if "width" in hand:
                e.lane[:, on] = style["width"] / 2
            for s, key in enumerate(("sidewalk_left", "sidewalk_right")):
                k = 1 - s if turned else s
                if key in hand:
                    walk[k, on] = style[key]
                    e.walk_source[k] = np.where(on, "set by hand" if style[key] else "", e.walk_source[k])
            e.outer[:, on] = (e.lane + walk)[:, on]

    def pieces(self, c, i=None, level=None):
        """Mask of the stretches between stations that belong to line i or to a level."""
        on = np.ones(len(c) - 1, bool)
        if i is not None:
            on &= c.line[1:] == i
        if level is not None:
            on &= c.zone[1:] == level
        return on

    def outline(self, c, mask, part="outer"):
        e = c.edges
        g = shapes.ribbon(c, e.shift - getattr(e, part)[1], e.shift + getattr(e, part)[0], mask)
        return g.union(shapes.corners(c, getattr(e, part).min(0), mask)) if not g.is_empty else g

    def walks(self, c, mask):
        """Sidewalks on both sides."""
        e, out = c.edges, []
        for s, sign in ((0, 1), (1, -1)):
            on = (e.walk_source[s] != "")
            out.append(shapes.ribbon(c, e.shift + sign * e.lane[s], e.shift + sign * e.outer[s], mask & on[1:] & on[:-1]))
        return shapes.polygons(shapely.union_all(out))

    def surfaces(self):
        """Surface of every line, from the photo or its class."""
        self.surface = []
        spots = [[] for _ in self.lines]
        for c in self.chains:
            for k in (-0.5, 0, 0.5):
                xy = c.xy + c.side * (c.edges.shift + k * c.edges.lane.min(0))[:, None]
                for i in np.unique(c.line):
                    spots[i].append(xy[c.line == i])
        for same in self.one_piece():                              # what is one path or road gets one surface
            together = [p for i in same for p in spots[i]]
            for i in same:
                spots[i] = together
        for i, s in enumerate(self.styles):
            self.surface.append(surface_of(self.photo, np.vstack(spots[i]) if spots[i] else np.empty((0, 2)), s))
        # a short piece at a junction says little about itself: it gets the surface of the longest road it touches
        size, tree = shapely.length(self.lines), shapely.STRtree(self.lines)
        found = list(self.surface)
        for i in np.flatnonzero(size < SHORT):
            near = [j for j in tree.query(self.lines[i], predicate="intersects") if size[j] >= SHORT and self.styles[j]["kind"] == "car"]
            if near and self.styles[i]["kind"] == "car" and found[i][2] in ("photo colour", "assumed from the class"):
                j = max(near, key=lambda j: size[j])
                self.surface[i] = (found[j][0], round(0.9 * found[j][1], 2), "the road it joins", None)
        # a path found in the photo looks like the paths it joins, unless its own colour is clear
        for same in self.one_piece():
            if self.ids[same[0]].startswith(MARK) and found[same[0]][1] < CLEAR:
                near = {j for i in same for j in tree.query(self.lines[i], predicate="intersects")} - set(same)
                if near:
                    paved = sum(size[j] * (1 if found[j][0] == "asphalt" else -1) for j in near)
                    for i in same:
                        self.surface[i] = ("asphalt" if paved > 0 else "gravel", 0.5, "the paths it joins", None)

    def drawn_surfaces(self, drawn):
        """A road that lies mostly inside a yard drawn by hand has the surface of the yard, unless its own file says otherwise."""
        tree = shapely.STRtree(self.lines)
        for g, surface in zip(shapely.force_2d(drawn.geometry.values), drawn["surface"]):
            for i in tree.query(g, predicate="intersects") if surface in ("asphalt", "gravel") else ():
                if self.lines[i].intersection(g).length > 0.6 * self.lines[i].length and "surface" not in self.styles[i]["changed"]:
                    self.surface[i] = (surface, 0.95, "drawn by hand", None)

    def dead_ends(self):
        """Points where a car road ends without meeting another one."""
        return [shapely.Point(c.xy[k]) for c in self.chains if c.kind == "car" for k, n in ((0, c.ends[0]), (-1, c.ends[1])) if self.ends[n] == 1]

    def one_piece(self):
        """Numbers of the lines that were cut out of one map line, and of the found paths that hang together."""
        groups = {}
        for i, name in enumerate(self.ids):
            if CUT in name:
                groups.setdefault(name.split(CUT)[0], []).append(i)
        for name in groups:
            groups[name] += [i for i, other in enumerate(self.ids) if other == name]
        found = [i for i, name in enumerate(self.ids) if name.startswith(MARK)]
        for i in found:
            touching = [k for k, v in groups.items() if v[0] in found and any(self.lines[i].intersects(self.lines[j]) for j in v)]
            groups[self.ids[i]] = [i, *(j for k in touching for j in groups.pop(k))]
        return list(groups.values())

    def crossings(self):
        """Bridges: every stretch of a chain that runs above another road (level 1), and what it crosses."""
        self.bridges, lowered, over = [], [set() for _ in self.chains], [set() for _ in self.chains]
        centre = [shapely.linestrings(c.xy) for c in self.chains]
        tree = shapely.STRtree(centre)
        for n, c in enumerate(self.chains):
            for lo, hi in edges.runs(self.level[n][1:] == 1):
                stretch = np.arange(lo, hi + 1)
                line, under = shapely.linestrings(c.xy[stretch]), []
                for m in tree.query(line, predicate="intersects"):
                    if m == n:
                        continue
                    hits = [p for p in shapely.get_parts(line.intersection(centre[m])) if p.geom_type == "Point"]
                    for p in hits:
                        at = int(np.argmin(np.hypot(*(self.chains[m].xy - (p.x, p.y)).T)))
                        joined = {node for _, node in c.knots} & {node for k, node in self.chains[m].knots if abs(k - at) < 4}
                        if self.level[m][at] < 1 and not joined:            # they meet here, one doesn't pass over the other
                            under.append((int(m), at, int(stretch[np.argmin(np.hypot(*(c.xy[stretch] - (p.x, p.y)).T))])))
                            lowered[m].add(int(self.chains[m].line[at]))
                            over[m].add(id(c))
                self.bridges.append(dict(chain=n, first=lo, last=hi, under=under))

        beside = [set() for _ in self.chains]                               # roads that go under the same bridge
        for b in self.bridges:
            for m, *_ in b["under"]:
                beside[m] |= {id(self.chains[k]) for k, *_ in b["under"]}
        self.zones(lowered, [a | b for a, b in zip(over, beside)])

    def zones(self, lowered, over):
        """Zone of each station: -1 lower road of a crossing and its approaches, 0 the rest of the ground, 1 bridge."""
        cars = [(c, level) for c, level in zip(self.chains, self.level) if c.kind == "car"]
        tree = cKDTree(np.vstack([c.xy for c, _ in cars]))
        owner = np.concatenate([np.full(len(c), id(c)) for c, _ in cars])
        half, high = np.concatenate([c.edges.outer.max(0) for c, _ in cars]), np.concatenate([v for _, v in cars])
        for n, c in enumerate(self.chains):
            c.zone = self.level[n].copy()
            if lowered[n]:
                c.zone[np.isin(c.line, list(lowered[n])) & (c.zone == 0)] = -1
            under = edges.runs(c.zone == -1)
            if not under:
                continue
            d, i = tree.query(c.xy, k=min(30, len(half)))
            in_road = ((d < half[i] + c.edges.outer.max(0)[:, None]) & ~np.isin(owner[i], [id(c), *over[n]]) & (high[i] == 0)).any(1)
            for a, b in under:
                for k, step in ((a - 1, -1), (b, 1)):
                    for _ in range(APPROACH):
                        if not 0 <= k < len(c) or c.zone[k] != 0 or in_road[k]:
                            break
                        c.zone[k] = -1
                        k += step

    def rise(self, points, stairs=()):
        """Heights of all stations. A lower road without points of its own gets the usual clearance; a footpath follows its stairs."""
        half = [c.edges.outer.max(0) for c in self.chains]
        z, used = heights.solve(self.chains, half, self.level, points)
        fixed = self.shared_decks(z) + self.on_stairs(stairs) + self.free_ends(points)
        if fixed:
            z, used = heights.solve(self.chains, half, self.level, points, fixed)
        for b in self.bridges:
            for m, at, top in b["under"]:
                near = slice(max(0, at - 12), at + 13)
                gap = z[b["chain"]][top] - z[m][at]
                b.setdefault("gaps", []).append(round(float(gap), 2))
                if gap < 2.4 or (used[m][near] > 0).sum() < 3 and gap < 3:
                    fixed.append((m, at, z[b["chain"]][top] - CLEARANCE))
                    b["assumed"] = True
        if any(b.get("assumed") for b in self.bridges):
            z, used = heights.solve(self.chains, half, self.level, points, fixed)
        for c, h, n in zip(self.chains, z, used):
            c.z, c.used = h, n
            c.grade = np.gradient(h) if len(h) > 1 else np.zeros(1)
        self.points = points
        self.stay_low()

    def stay_low(self):
        """A path that comes out of an underpass belongs to the lower level for as long as a road lies high above it close by."""
        cars = [c for c in self.chains if c.kind == "car"]
        tree = cKDTree(np.vstack([c.xy for c in cars]))
        z, half = np.concatenate([c.z for c in cars]), np.concatenate([c.edges.outer.max(0) for c in cars])
        below = {}
        for n, c in enumerate(self.chains):
            if c.kind == "foot":
                d, i = tree.query(c.xy, k=min(30, len(z)))
                below[n] = ((d < half[i] + NEARBY) & (z[i] > c.z[:, None] + DEEP)).any(1) & (self.level[n] < 1)
        nodes, more = {node for c in self.chains for k, node in c.knots if c.zone[k] == -1}, True
        while more:
            more = False
            for n, low in below.items():
                c = self.chains[n]
                start = c.zone == -1
                start[[k for k, node in c.knots if node in nodes]] = True
                for a, b in edges.runs(low | (c.zone == -1)):
                    if start[a:b].any() and (c.zone[a:b] == 0).any():
                        c.zone[a:b] = -1
                        nodes |= {node for k, node in c.knots if a <= k < b}
                        more = True

    def on_stairs(self, stairs):
        """Footpaths that run up a staircase of the list have its height there."""
        feet = [(n, c) for n, c in enumerate(self.chains) if c.kind == "foot"]
        if not stairs or not feet:
            return []
        tree, fixed = shapely.STRtree([shapely.LineString(c.xy) for _, c in feet]), []
        for s in stairs:
            for i in () if s.free else tree.query(s.area, predicate="intersects"):
                n, c = feet[i]
                h = s.height(c.xy)
                fixed += [(n, int(k), float(h[k])) for k in np.flatnonzero(np.isfinite(h) & (self.level[n] == 0))]
        return fixed

    def shared_decks(self, z):
        """A footpath on the same bridge as a road is at the height of that road."""
        decks = [(n, on) for n, c in enumerate(self.chains) if c.kind == "car" and (on := np.flatnonzero(self.level[n] == 1)).size]
        if not decks:
            return []
        xy, h = np.vstack([self.chains[n].xy[on] for n, on in decks]), np.concatenate([z[n][on] for n, on in decks])
        side, half = np.vstack([self.chains[n].side[on] for n, on in decks]), np.concatenate([self.chains[n].edges.outer[:, on].max(0) for n, on in decks])
        tree, fixed = cKDTree(xy), []
        for n, c in enumerate(self.chains):
            on = np.flatnonzero(self.level[n] == 1)
            if c.kind != "foot" or not len(on):
                continue
            d, i = tree.query(c.xy[on])
            ok = (d < half[i] + c.edges.outer[:, on].max(0) + 1) & (np.abs(np.einsum("ij,ij->i", c.side[on], side[i])) > 0.9)
            fixed += [(n, int(k), float(h[j])) for k, j in zip(on[ok][::4], i[ok][::4])]
        return fixed

    def fields(self):
        """Road heights for the lower roads of crossings (low), for everything else (main), and for bridges (high)."""
        low, main, high = [], [], []
        spots = [self.chains[b["chain"]].xy[top] for b in self.bridges for *_, top in b["under"]]
        spots = cKDTree(np.array(spots)) if spots else None
        lower = {m for b in self.bridges for m, *_ in b["under"]}
        for n, c in enumerate(self.chains):
            under = c.zone == -1
            near = np.zeros(len(c), bool)
            for a, b in edges.runs(under):
                near[max(0, a - APPROACH):b + APPROACH] = True
            low.append(near & (self.level[n] < 1))
            deck = np.zeros(len(c), bool)
            for a, b in edges.runs(self.level[n] == 1):
                deck[a + 3:max(a + 3, b - 3)] = True                         # only the ends of a bridge meet the ground
            main.append(~under & ~deck)
            high.append(~under & ((self.level[n] == 1) | (spots.query(c.xy)[0] > CROSSED)) if n in lower else ~under)
        def field(masks):
            pick = lambda f: np.concatenate([f(c)[m] for c, m in zip(self.chains, masks)])
            ahead = lambda c: np.column_stack((c.side[:, 1], -c.side[:, 0]))
            return heights.Field(pick(lambda c: c.xy + c.side * c.edges.shift[:, None]), pick(ahead), pick(lambda c: c.z), pick(lambda c: c.grade))
        self.low, self.main = field(low), field(main)
        every = field(high)
        for b in self.bridges:                                 # a deck follows its own road and what joins it, not the ones that pass above or below
            c = self.chains[b["chain"]]
            k = slice(max(0, b["first"] - APPROACH), b["last"] + APPROACH)
            d, i = cKDTree(c.xy[k]).query(every.xy)
            b["height"] = every.only((d < NEARBY * 5) & (np.abs(every.z - c.z[k][i]) < 0.4 + 0.06 * d))


def read_specs(folder):
    out = {}
    for p in sorted(folder.glob("*.json")) if folder.exists() else ():
        s = json.loads(p.read_text(encoding="utf-8"))
        out[s["id"]] = s
    return out
