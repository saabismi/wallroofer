"""Facades given floor by floor and metre by metre, recesses with columns, and doors at known places.

A stretch of the outer wall is given by two points on the outline, `from` and `to`, left to right as seen from outside,
or by `facing`, two compass bearings: the longest unbroken stretch that faces that way. It may go round bends and corners.
Distances along it are metres from its left end. `length` is the length the distances were measured with, if the real
one is a little different. Floors are counted from 1, the ground floor; -1 is the top floor.
"""
import math

import numpy as np
import shapely
from shapely.geometry import LinearRing, LineString, Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import substring

ON_LINE = 0.06          # a wall this close to the outline is a part of it
BEND = 30               # degrees; a column stands at every corner sharper than this
COLUMN = 16             # sides of a round column
PASS = "recessed_balcony", "balcony"


def compass(v):
    return math.degrees(math.atan2(v[0], v[1])) % 360


class Stretch:
    """A part of the outline, from `start` metres along it for `length` metres."""

    def __init__(self, item, footprint):
        ring = LinearRing(orient(footprint).exterior.coords)
        self.ring, self.round = ring, ring.length
        if "from" in item:
            self.start = ring.project(Point(item["from"]))
            self.length = (ring.project(Point(item["to"])) - self.start) % self.round or self.round
        elif "facing" in item:
            self.start, self.length = self.longest(item["facing"])
        else:
            self.start, self.length = 0.0, self.round
        self.scale = self.length / item["length"] if item.get("length") else 1.0
        self.item = item

    def longest(self, facing):
        """The longest unbroken stretch that faces between two bearings, clockwise."""
        c, runs = np.asarray(self.ring.coords), []
        at = 0.0
        for p, q in zip(c, c[1:]):
            L, u = float(np.hypot(*(q - p))), q - p
            if L > 0 and (compass((u[1], -u[0])) - facing[0]) % 360 <= (facing[1] - facing[0]) % 360:
                if runs and abs(runs[-1][0] + runs[-1][1] - at) < 1e-6:
                    runs[-1][1] += L
                else:
                    runs.append([at, L])
            at += L
        if len(runs) > 1 and runs[0][0] < 1e-6 and abs(sum(runs[-1]) - self.round) < 1e-6:
            runs[0] = [runs[-1][0], runs[-1][1] + runs[0][1]]
            runs.pop()
        if not runs:
            raise ValueError(f"facades: no wall faces between {facing[0]} and {facing[1]} degrees")
        return max(runs, key=lambda r: r[1])

    def place(self, wall):
        """How far along the stretch a wall begins (negative if before it), or None if it is not a part of it."""
        ends = [Point(wall["p"] + wall["u"] * wall["L"] * k) for k in (0, 1)]
        if any(self.ring.distance(e) > ON_LINE for e in ends) or wall["L"] < 0.02:
            return None
        middle = self.ring.project(Point(wall["p"] + wall["u"] * wall["L"] / 2))
        begin = (middle - self.start) % self.round - wall["L"] / 2
        for at in (begin, begin - self.round):
            if at < self.length - 0.01 and at + wall["L"] > 0.01:
                return at
        return None

    def line(self):
        """The stretch as a line; closed if it goes all the way round."""
        end = self.start + self.length
        if end <= self.round + 1e-9:
            return substring(self.ring, self.start, min(end, self.round))
        a, b = substring(self.ring, self.start, self.round), substring(self.ring, 0, end - self.round)
        return LineString([*a.coords, *list(b.coords)[1:]])


def floors_of(row, count):
    """The floors of a row as numbers from 0."""
    given = row.get("floors")
    if given is None:
        return set(range(count))
    one = lambda f: f - 1 if f > 0 else count + f
    given = [given, given] if isinstance(given, int) else given
    return set(range(max(0, one(given[0])), min(count, one(given[1]) + 1)))


def series(strip, windows):
    """The windows and wall sections that fill a strip: its series again and again, stretched a little to fit."""
    a, b, parts = strip["from"], strip["to"], strip["series"]
    whole = sum(w for _, w in parts)
    n = 1 if strip.get("once") else max(1, round((b - a) / whole))
    k, at, openings, sections = (b - a) / (n * whole), a, [], []
    for name, width in parts * n:
        end = at + width * k
        if name in windows or name in PASS:
            openings.append(dict({q: strip[q] for q in ("sill", "height") if q in strip}, type=name, **{"from": at, "to": end}))
        elif name:
            low = strip.get("sill", 0.9)
            sections.append(dict(material=name, bottom=low, top=low + strip.get("height", 1.5), **{"from": at, "to": end}))
        at = end
    return openings, sections


def rows(item, windows):
    """The rows of a facade with their strips written out."""
    out = []
    for row in item["rows"]:
        openings, sections = list(row.get("openings", [])), list(row.get("sections", []))
        for strip in row.get("strips", []):
            o, w = series(strip, windows)
            openings, sections = openings + o, sections + w
        out.append(dict(row, openings=openings, sections=sections, own="openings" in row or "strips" in row))
    return out


def pieces(opening, width):
    """(left end, right end) of every copy of an opening. at: middles; from and to: ends."""
    if "at" in opening:
        at = opening["at"] if isinstance(opening["at"], list) else [opening["at"]]
        w = opening.get("width", width)
        return [(c - w / 2, c + w / 2) for c in at]
    return [(opening["from"], opening["to"])]


def recess(item, footprint):
    """The area that a recess takes from the lowest floors, in plan, and its open side as a line."""
    s, depth = Stretch(item, footprint), item["depth"]
    if s.length >= s.round - 1e-6:
        inner = footprint.buffer(-depth, join_style="mitre")
        return footprint.difference(inner), s.line()
    line = s.line()
    return line.buffer(depth, cap_style="flat", join_style="mitre").intersection(footprint), line


def column_places(line, every, inset):
    """Places along a line, moved inwards: at its ends and corners and evenly between them."""
    c = np.asarray(line.simplify(0.02).coords)
    closed = np.hypot(*(c[0] - c[-1])) < 1e-6
    u = np.diff(c, axis=0)
    long = np.hypot(*u.T)
    u = u / long[:, None]
    out = np.c_[u[:, 1], -u[:, 0]]

    def corner(i, j):
        """The corner between two pieces, moved inwards from both."""
        m = out[i] + out[j]
        return -m * inset / max(0.3, float(m @ out[i]))
    stops = [0.0]
    for k in range(1, len(u)):
        if u[k - 1] @ u[k] < math.cos(math.radians(BEND)):
            stops.append(float(long[:k].sum()))
    stops.append(float(long.sum()))
    along = np.r_[0, np.cumsum(long)]
    places = []
    for n, (a, b) in enumerate(zip(stops, stops[1:])):
        count = max(1, round((b - a) / every))
        for k in range(count + 1):
            if k == 0 and n:
                continue                                        # the corner belongs to the piece before it
            s = a + (b - a) * k / count
            i = min(max(int(np.searchsorted(along, s - 1e-6)) - 1, 0), len(u) - 1)
            j = min(i + 1, len(u) - 1) if abs(s - along[i + 1]) < 1e-6 else i
            q = c[i] + u[i] * (s - along[i])
            if closed and s in (0.0, stops[-1]):
                if s:
                    continue
                i, j = len(u) - 1, 0
            q = q + corner(i, j)
            if not closed and k == 0 and n == 0:
                q = q + u[0] * inset
            if not closed and s == stops[-1]:
                q = q - u[-1] * inset
            places.append(q)
    return places


def column(face, at, bottom, top, item, along=(1.0, 0.0)):
    """A round column (radius) or a square one (size: a number or two, the first along the wall)."""
    mat, at = item.get("material", "concrete_smooth"), np.asarray(at, float)
    if "size" in item:
        a, b = item["size"] if isinstance(item["size"], list) else (item["size"], item["size"])
        u = np.asarray(along, float)
        v = np.array((-u[1], u[0]))
        c = [at + u * a / 2 * i + v * b / 2 * j for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for p, q in zip(c, c[1:] + c[:1]):
            w = float(np.hypot(*(q - p)))
            face([(*p, bottom), (*q, bottom), (*q, top), (*p, top)], [(0, bottom), (w, bottom), (w, top), (0, top)], mat)
        return
    r = item.get("radius", 0.2)
    around = [np.array((math.cos(a), math.sin(a))) for a in np.linspace(0, 2 * math.pi, COLUMN + 1)]
    for k, (d, e) in enumerate(zip(around, around[1:])):
        w = 2 * math.pi * r / COLUMN
        face([(*(at + d * r), bottom), (*(at + e * r), bottom), (*(at + e * r), top), (*(at + d * r), top)],
             [(k * w, bottom), ((k + 1) * w, bottom), ((k + 1) * w, top), (k * w, top)], mat,
             [(*d, 0.0), (*e, 0.0), (*e, 0.0), (*d, 0.0)])


def nearest(walls, at, within=2.5):
    """The wall nearest to a point and the distance along it. walls: (anything, wall)."""
    found = []
    for who, w in walls:
        s = min(max(float((np.asarray(at) - w["p"]) @ w["u"]), 0.0), w["L"])
        d = float(np.hypot(*(np.asarray(at) - w["p"] - w["u"] * s)))
        if d <= within:
            found.append((round(d, 2), -w["L"], who, w, s))
    return min(found, key=lambda f: f[:2])[2:] if found else None
