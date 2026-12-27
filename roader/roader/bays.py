"""Lines between parking spots, read from a sharp photo: thin pale lines side by side at the width of a car."""
import numpy as np
import shapely
from rasterio import features
from rasterio.transform import Affine
from scipy import ndimage

from . import shapes

LENGTH = 5.0            # metres of a line
WIDTH = 0.10
SPOT = (2.3, 2.5, 2.7, 2.9)        # metres between two lines
SLANT = (0.0, 0.5, -0.5, 1.0, -1.0)      # how much the next line lies further ahead, per metre between them
CELL = 0.2              # metres between samples across the lines
ALONG = 0.6             # the same along the lines
TURN = 6                # degrees between the directions tried
SEED = 5.5              # contrast that a group of lines must have on average, of 255
SURE = 22.0             # a row counts by itself when its contrast times the root of the lines seen is this much ...
WEAK = 13.0             # ... and beside a sure row in the same direction already at this much
SEEN = 1.6              # contrast of a single line that counts as seen
LEAST = 5               # lines in a row, at least
SHORTEST = 4.2          # metres of a line that must be free, or it is left out
REACH = 9.0             # metres to both sides where the ends of the lines are searched
MISSING = 4             # lines in a row that a parked car or a shadow may hide


class View:
    """A lot seen in one direction: how much each place looks like the middle of a line."""

    def __init__(self, detail, layer, lot, angle):
        a = np.radians(angle)
        self.ahead, self.right = np.array((np.cos(a), np.sin(a))), np.array((np.sin(a), -np.cos(a)))
        self.angle, self.origin = angle, np.array(lot.centroid.coords[0])
        corners = shapely.get_coordinates(lot) - self.origin
        u, v = corners @ self.right, corners @ self.ahead
        self.u0, self.v0 = u.min() - 1, v.min() - 1
        fine = int(round(ALONG / CELL))
        size = int((v.max() + 1 - self.v0) / CELL) + 1, int((u.max() + 1 - self.u0) / CELL) + 1
        grid = np.stack(np.meshgrid(np.arange(size[1]) * CELL + self.u0, np.arange(size[0]) * CELL + self.v0), -1)
        grey = detail.sample(layer, self.origin + grid[..., :1] * self.right + grid[..., 1:] * self.ahead)
        local = np.maximum(ndimage.uniform_filter(grey, 15), 20)
        grey = np.clip(grey / local, 0.6, 1.5) * 120                              # a line in the shade counts as much as one in the sun
        run = ndimage.uniform_filter1d(grey, int((LENGTH - 1) / CELL), axis=0)[::fine]
        self.shape = run.shape
        n = int(round(0.5 / CELL))
        beside = np.maximum(np.roll(run, n, 1), np.roll(run, -n, 1))
        self.line = np.clip(run - beside, -4, 12)
        self.line[:, :n] = self.line[:, -n:] = 0

    def place(self, u, v):
        return self.origin + (np.asarray(u) * CELL + self.u0)[..., None] * self.right + (np.asarray(v) * ALONG + self.v0)[..., None] * self.ahead

    def inside(self, area):
        """Where the places lie inside an area: (rows and columns, mask), only around it."""
        xy = shapely.get_coordinates(area) - self.origin
        c, r = (xy @ self.right - self.u0) / CELL, (xy @ self.ahead - self.v0) / ALONG
        r0, r1, c0, c1 = max(int(r.min()), 0), min(int(r.max()) + 2, self.shape[0]), max(int(c.min()), 0), min(int(c.max()) + 2, self.shape[1])
        if r1 <= r0 or c1 <= c0:
            return np.s_[0:0, 0:0], np.zeros((0, 0), bool)
        x, y = self.right / CELL, self.ahead / ALONG
        at = shapely.transform(area, lambda p: np.column_stack(((p - self.origin) @ x - self.u0 / CELL, (p - self.origin) @ y - self.v0 / ALONG)))
        return np.s_[r0:r1, c0:c1], features.rasterize([at], (r1 - r0, c1 - c0), transform=Affine.translation(c0 - 0.5, r0 - 0.5)).astype(bool)

    def groups(self, free):
        """How well seven lines at a regular distance fit around each place, and which distance and slant fits best."""
        line = np.where(free, self.line, -1).astype("f4") + 1                    # outside the lot there is nothing: 0
        half = -0.5 * line
        self.fit, self.kind = np.full(self.shape, -9, "f4"), np.zeros(self.shape, "u1")
        for n, (spot, slant) in enumerate(self.kinds):
            total = np.full(self.shape, -4, "f4")                                # seven lines less six times half the ground between
            for k in range(-3, 4):
                du, dv = k * spot / CELL, k * spot * slant / ALONG
                add(total, line, du, dv)
                if k < 3:
                    add(total, half, du + spot / 2 / CELL, dv + spot / 2 * slant / ALONG)
            better = total > self.fit * 7
            self.fit[better], self.kind[better] = total[better] / 7, n
        self.fit[~free] = -9

    kinds = [(a, b) for a in SPOT for b in SLANT]

    def best(self):
        """The place of the best group: (contrast, column, row, columns to the next line, rows to it)."""
        at = int(self.fit.argmax())
        spot, slant = self.kinds[self.kind.flat[at]]
        return float(self.fit.flat[at]), at % self.shape[1], at // self.shape[1], spot / CELL, spot * slant / ALONG


def add(total, a, du, dv):
    """Add to each place the value of `a` that lies `du` columns and `dv` rows further on."""
    du, dv = int(round(du)), int(round(dv))
    h, w = a.shape
    if abs(du) < w and abs(dv) < h:
        total[max(0, -dv):h - max(0, dv), max(0, -du):w - max(0, du)] += a[max(0, dv):h - max(0, -dv), max(0, du):w - max(0, -du)]


def follow(view, free, hidden, u, v, du, dv):
    """All lines of the row that goes through a place: (column, row, seen) from one end to the other."""
    h, w = view.shape
    def one_way(sign):
        out, x, y, missed = [], u, v, 0
        su, sv = sign * du, sign * dv
        while True:
            x, y = x + su, y + sv
            i, j = int(round(x)), int(round(y))
            if not (4 <= i < w - 4 and 2 <= j < h - 2) or not free[j, i]:
                break
            part = view.line[j - 1:j + 2, i - 2:i + 3]
            r, c = np.unravel_index(part.argmax(), part.shape)
            seen = part[r, c] > SEEN
            if seen:
                x, y = x + 0.6 * (c - 2), y + 0.5 * (r - 1)
                su, sv = 0.9 * su + 0.1 * (su + 0.6 * (c - 2)), 0.9 * sv + 0.1 * (sv + 0.5 * (r - 1))
                su = sign * np.clip(sign * su, SPOT[0] / CELL, SPOT[-1] / CELL)
            missed = 0 if seen else missed + (0.4 if hidden[j, i] else 1)
            out.append((x, y, bool(seen), bool(hidden[j, i])))
            if missed > MISSING:
                break
        last = max((k for k, p in enumerate(out) if p[2]), default=-1)
        if all(p[3] for p in out[last + 1:]) and missed <= MISSING:                    # the rest lies in the shade up to the edge
            last = len(out) - 1
        return out[:last + 1]
    return one_way(-1)[::-1] + [(u, v, True, False)] + one_way(1)


def straightened(middle, seen):
    """The lines of a row at even distances: along a straight line or one gentle curve through those that are seen."""
    k = np.arange(len(middle))
    if seen.sum() < 4:
        return middle
    bend = 2 if seen.sum() >= 9 else 1
    fit = np.polynomial.Polynomial.fit
    on = seen.copy()
    for _ in range(2):
        out = np.column_stack([fit(k[on], middle[on, i], bend, domain=(0, max(len(k) - 1, 1)))(k) for i in (0, 1)])
        off = np.hypot(*(middle - out).T)
        on = seen & (off < max(0.6, 2 * np.median(off[seen])))
        if on.sum() < 4:
            return out
    return out


def measured(detail, layer, middle, seen, angle):
    """Where the lines of a row really begin and end, and in which direction they run: (direction, start, end, own) along the
    lines from `middle`; `own`: how far each seen line itself lies from its place.

    Two rows back to back often share one line of double length.
    """
    along = np.arange(-REACH, REACH + 0.01, 0.25)
    best = None
    for turn in range(-4, 5):
        a = np.radians(angle + turn)
        ahead, right = np.array((np.cos(a), np.sin(a))), np.array((np.sin(a), -np.cos(a)))
        across = np.arange(-4, 5) * CELL
        at = middle[seen][:, None, None] + along[None, :, None, None] * ahead + across[None, None, :, None] * right
        grey = detail.sample(layer, at)
        grey = grey / np.maximum(grey.mean((1, 2), keepdims=True), 20) * 120
        line = grey[..., 2:-2] - np.maximum(grey[..., :-4], grey[..., 4:])                   # beside: 0.4 m to both sides
        core = line[:, np.abs(along) < 2].mean(1)
        k = core.argmax(1)
        each = np.clip(line[np.arange(len(k)), :, k], -15, 40)
        shape = ndimage.uniform_filter1d(each.mean(0), 3)
        score = shape[np.abs(along) < 2.5].sum()
        if best is None or score > best[0]:
            best = score, ahead, shape, each
    _, ahead, shape, each = best
    window = int(3 / 0.25)
    sums = np.where(np.abs(along) <= 3, ndimage.uniform_filter1d(shape, window), -99)
    k = int(sums.argmax())
    on = ndimage.binary_closing(shape > 0.4 * sums[k], np.ones(5)) if sums[k] > 1 else np.zeros(len(shape), bool)
    if not on[k]:
        return ahead, -LENGTH / 2, LENGTH / 2, np.zeros(len(each))
    first = k - np.argmin(on[k::-1]) + 1 if not on[:k].all() else 0
    last = k + np.argmin(on[k:]) - 1 if not on[k:].all() else len(on) - 1
    start, end = along[first], along[last]
    if end - start < 4.4:                                                    # partly worn or hidden: the usual length around what is seen
        start, end = (start + end - LENGTH) / 2, (start + end + LENGTH) / 2
    elif end - start > 2 * LENGTH + 1.5:
        start, end = -LENGTH / 2, LENGTH / 2
    size = max(int((end - start) / 0.25), 1)
    near = np.abs(along - (start + end) / 2) <= 3
    own = np.where(near, ndimage.uniform_filter1d(each, size, axis=1), -99).argmax(1)
    return ahead, start, end, along[own] - (start + end) / 2


def find(photo, detail, lot, taken, covered=None):
    """Lines between the parking spots of one lot, as thin polygons, a list for each row. `taken`: areas that stay free, such as crossings.

    `covered`: photo.covered as numbers, so that a caller with many lots converts it only once.
    """
    layer = next(iter(detail.sharp()), None)
    if layer is None or lot.area < 100:
        return []
    room = shapes.polygons(lot.difference(taken))
    if room.is_empty:
        return []
    covered = photo.covered.astype("f4") if covered is None else covered
    views = []
    for view in (View(detail, layer, lot, angle) for angle in range(0, 180, TURN)):
        at = view.place(*np.meshgrid(np.arange(view.shape[1]), np.arange(view.shape[0])))
        free = np.zeros(view.shape, bool)
        where, mask = view.inside(room)
        free[where] = mask
        hidden = (photo.sample(photo.shade, at) > 0.5) | (photo.sample(covered, at) > 0.5)
        view.line[hidden] = 0                                               # nothing is read from the shade, but rows go on through it
        view.groups(free)
        view.fit[hidden] = -9
        view.closed, view.top = [], view.fit.max()                        # areas that are taken since, and the best fit
        if view.top >= SEED:
            views.append((view, free, hidden))
    out, used, angles = [], shapely.Polygon(), []           # one list of lines for each row
    for _ in range(80 if views else 0):
        while True:                                                        # a view is brought up to date only when it seems to be the best
            view, free, hidden = max(views, key=lambda v: v[0].top)
            if not view.closed:
                break
            for areas, layer_of, value in zip(zip(*view.closed), (view.fit, free), (-9, False)):
                where, mask = view.inside(shapely.union_all(areas))
                layer_of[where][mask] = value
            view.closed, view.top = [], view.fit.max()
        value, u, v, du, dv = view.best()
        if value < SEED:
            break
        row = follow(view, free, hidden, u, v, du, dv)
        begin = shapely.Point(view.place(u, v)).buffer(1.5)
        middle = view.place(np.array([p[0] for p in row]), np.array([p[1] for p in row]))
        seen, clear = np.array([p[2] for p in row]), ~np.array([p[3] for p in row])
        middle = straightened(middle, seen)
        ahead, start, end = view.ahead, -LENGTH / 2, LENGTH / 2
        if seen.sum() >= LEAST:
            ahead, _, _, own = measured(detail, layer, middle, seen, view.angle)
            middle[seen] += own[:, None] * ahead                          # each line to its own place, then all in one even row again
            middle = straightened(middle, seen)
            ahead, start, end, _ = measured(detail, layer, middle, seen, view.angle)
        lines = shapely.linestrings(np.stack((middle + start * ahead, middle + end * ahead), 1))
        good = seen.sum() >= LEAST and seen.sum() > 0.6 * max(clear.sum(), 1)
        score = value * seen.sum()**0.5
        good &= score > SURE or score > WEAK and any(abs((view.angle - a + 90) % 180 - 90) <= 15 for a in angles)
        area = shapely.union_all(shapely.buffer(lines, 1.4, cap_style="flat")) if good else shapely.Polygon()
        area = area.union(begin)                                           # never the same place again
        if good:
            out.append([])
            for g in lines:
                whole = g.intersection(room)
                kept = whole.difference(used)
                kept = max((q for q in shapely.get_parts(kept) if q.geom_type == "LineString"), key=lambda q: q.length, default=None)
                if kept is not None and kept.length > SHORTEST:
                    out[-1].append(kept.buffer(WIDTH / 2, cap_style="flat"))
            used = used.union(area)
            angles.append(view.angle)
        near = area.buffer(1.0) if good else area                          # a row needs room to drive in and out, so no other begins right beside it
        for other, *_ in views:
            other.closed.append((near, area))
    return [row for row in out if len(row) >= LEAST]
