"""Where the edges of a road and its sidewalks are, measured from the photo station by station."""
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d

OFFSET = 0.2            # metres between the places tried across the road
BEYOND = 1.6            # metres looked at outside an edge
SHIFT = 3.0             # metres the map line may be off sideways
STIFF = 5.0             # cost of one metre of change in the edge between two stations
PULL = 0.12             # how strongly a measured edge is pulled towards the usual width of its class
NEAR_NODE = 8           # metres around a junction where the edge can't be seen


@dataclass
class Edges:
    """Half widths left [0] and right [1] of each station, and how they were found."""
    outer: np.ndarray
    lane: np.ndarray                # equal to outer where there is no sidewalk
    seen: np.ndarray                # True where the photo shows the road
    shift: np.ndarray
    walk_source: list = field(default_factory=lambda: ["", ""])


def best_path(score, stiff, reach=2):
    """Best value per row of `score`, where a change between neighbouring rows costs `stiff` per column."""
    n, k = score.shape
    back = np.zeros((n, k), "i1")
    total = score[0].copy()
    padded = np.full((2 * reach + 1, k), -np.inf)
    for i in range(1, n):
        for m in range(-reach, reach + 1):
            row = padded[m + reach]
            if m < 0:
                row[-m:] = total[:m] + m * stiff
            elif m > 0:
                row[:-m] = total[m:] - m * stiff
            else:
                row[:] = total
        pick = padded.argmax(0)
        back[i] = pick - reach
        total = padded[pick, np.arange(k)] + score[i]
    out = np.empty(n, int)
    out[-1] = total.argmax()
    for i in range(n - 1, 0, -1):
        out[i - 1] = out[i] + back[i, out[i]]
    return out


def steady(v, long=25, soft=6):
    """Remove short dents and bumps, then round what is left."""
    if len(v) < 4:
        return np.full_like(v, np.median(v))
    return gaussian_filter1d(median_filter(v, min(long, len(v) // 2 * 2 - 1), mode="nearest"), soft, mode="nearest")


def measure(chain, photo, usual, widest, blind, prior=PULL):
    """Edges of a chain. `usual` and `widest` are half widths per station; `blind` marks stations hidden by a bridge."""
    n, reach = len(chain), widest.max() + SHIFT + BEYOND + 1
    across = np.arange(-reach, reach + OFFSET / 2, OFFSET)
    at = chain.xy[:, None] + chain.side[:, None] * across[None, :, None]
    hard = photo.sample(photo.hard, at)
    hard = uniform_filter1d(hard, 3, axis=0, mode="nearest")
    middle = int(round(reach / OFFSET))

    # the road itself may lie beside its map line
    limit = int(SHIFT / OFFSET)
    core = np.maximum(1, np.round(0.7 * usual / OFFSET).astype(int))
    total = np.cumsum(np.pad(hard, ((0, 0), (1, 0))), 1) * OFFSET
    span = lambda lo, hi: np.take_along_axis(total, hi, 1) - np.take_along_axis(total, lo, 1)
    c = middle + np.arange(-limit, limit + 1)[None]
    inside = span(c - core[:, None], c + core[:, None] + 1)
    rim = int(BEYOND / OFFSET)
    around = span(c - core[:, None] - rim, c - core[:, None]) + span(c + core[:, None] + 1, c + core[:, None] + 1 + rim)
    found = np.where(blind[:, None], 0, inside - 0.5 * around) - 0.04 * np.abs(c - middle) * OFFSET
    shift = best_path(found, 1.5 * STIFF * OFFSET, 1) - limit
    shift = gaussian_filter1d(shift * OFFSET, 4, mode="nearest") if n > 3 else shift * OFFSET

    at = np.round(shift / OFFSET).astype(int) + middle
    level = (span((at - core)[:, None], (at + core)[:, None] + 1)[:, 0]) / ((2 * core + 1) * OFFSET)
    seen = (level > 0.25) & ~blind & photo.inside(chain.xy)
    outer = np.empty((2, n))
    for s, sign in enumerate((1, -1)):
        steps = np.arange(1, int(widest.max() / OFFSET) + 1)
        far = np.clip(at[:, None] + sign * np.arange(0, len(steps) + rim + 1)[None], 0, len(across) - 1)
        profile = np.take_along_axis(hard, far, 1)
        run = np.cumsum(profile, 1) * OFFSET
        value = 2 * run[:, steps] - run[:, steps + rim]
        value = np.maximum(value, value.max(1, keepdims=True) - 2.5)       # one station can't dent the edge
        value -= prior * np.abs(steps * OFFSET - usual[:, None])
        value[~seen] = -0.002 * np.abs(steps * OFFSET - usual[~seen, None])
        value[steps[None] * OFFSET > widest[:, None]] -= 50
        outer[s] = steady((best_path(value, STIFF * OFFSET) + 1) * OFFSET)
    return Edges(outer, outer.copy(), seen, shift)


def narrowest(chain, photo, k, widest, least=3.0, window=3):
    """The narrowest place of a stretch where the photo shows both edges: metres to the right (negative) and left of the line, or None."""
    across = np.arange(-widest.max() - 1, widest.max() + 1 + OFFSET / 2, OFFSET) if len(k) else np.zeros(0)
    if len(k) < window:
        return None
    at = chain.xy[k][:, None] + chain.side[k][:, None] * across[None, :, None]
    hard = uniform_filter1d(photo.sample(photo.hard, at), window, axis=0, mode="nearest")
    hidden = photo.sample(photo.shade, at) > 0.5
    found = []
    for row, dark in zip(hard > 0, hidden):
        spans = [(a, b) for a, b in runs(row) if across[a] < 1.5 and across[b - 1] > -1.5 and a > 0 and b < len(row) and not dark[[a - 1, b]].any()]
        found += [(across[a] - OFFSET / 2, across[b - 1] + OFFSET / 2) for a, b in spans if (b - a) * OFFSET >= least]
    if len(found) < window:
        return None
    found.sort(key=lambda s: s[1] - s[0])
    return tuple(np.median(found[:max(window, len(found) // 4)], 0))


WALK = (1.4, 4.2)       # metres, narrowest and widest sidewalk
USUAL_WALK = 2.5
PALER = 7               # how much paler than the lane a sidewalk must look, of 255
SEPARATE = 12.0         # metres; a mapped footpath this close means that the pale edge of the road is a shoulder
LEAST_WALK = 30         # stations; a sidewalk that only the photo shows is at least this long
AGAINST = 15            # stations without a pale strip, in full view, over which a sidewalk from the photo is not continued
LEAST_LANES = 4.4       # metres of lanes that must remain between the sidewalks


def runs(mask):
    """Start and end (exclusive) of every stretch of True."""
    change = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return list(zip(change[::2], change[1::2]))


def bridge_gaps(on, hidden, short=45, long=150, least=18, against=None):
    """Join stretches over gaps that are short, or longer but mostly hidden. Drop what stays very short.

    against: stations that were seen to be something else. A gap with more than AGAINST of them stays open.
    """
    on = on.copy()
    found = runs(on)
    for (_, a), (b, _) in zip(found, found[1:]):
        if against is not None and against[a:b].sum() > AGAINST:
            continue
        if b - a <= short or (b - a <= long and hidden[a:b].mean() > 0.5):
            on[a:b] = True
    for a, b in runs(on):
        if b - a < least:
            on[a:b] = False
    return on


def pale_strip(chain, edges, s, photo):
    """Width of a paler strip along the edge at each station, and how much paler it is."""
    sign, n = (1, -1)[s], len(chain)
    depth = np.arange(0.1, WALK[1] + 3.2, 0.1)                # from the edge inwards
    at = chain.xy[:, None] + chain.side[:, None] * (edges.shift[:, None] + sign * (edges.outer[s][:, None] - depth[None]))[..., None]
    light = photo.sample(photo.light, at)
    clear = (~(photo.sample(photo.shade, at) > 0.2) & (photo.sample(photo.hard, at) > -0.2)).astype(float)
    window = min(21, n // 2 * 2 - 1) if n > 2 else 1
    green = uniform_filter1d(photo.sample(photo.green, at), window, axis=0, mode="nearest")
    firm = uniform_filter1d(np.clip(photo.sample(photo.hard, at), -1, 1), window, axis=0, mode="nearest")
    weight = uniform_filter1d(clear, window, axis=0, mode="nearest")
    light = uniform_filter1d(light * clear, window, axis=0, mode="nearest") / np.maximum(weight, 1e-6)
    light[weight < 0.25] = np.nan
    widths = np.arange(WALK[0], WALK[1] + 0.05, 0.2)
    gain = np.full((n, len(widths)), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for k, w in enumerate(widths):
            out, lane = (depth > 0.3) & (depth < w - 0.2), (depth > w + 0.3) & (depth < w + 2.8)
            a, b = light[:, out], light[:, lane]
            ok = (np.isfinite(a).mean(1) > 0.7) & (np.isfinite(b).mean(1) > 0.7)
            ok &= (firm[:, out].mean(1) > 0.35) & (w >= 2.0) & (green[:, out].mean(1) < 0.115)     # a strip of worn grass is pale too
            gain[:, k] = np.where(ok, np.nanmean(a, 1) - np.nanmean(b, 1) - 0.5 * np.nanstd(a, 1), np.nan)
    known = np.isfinite(gain).any(1)
    path = best_path(np.nan_to_num(gain, nan=0.0), 12, 1)
    return widths[path], np.where(known, np.nan_to_num(gain, nan=-99.0)[np.arange(n), path], np.nan)


def beside(chain, edges, s, tree, foot, apart=0.5):
    """Offset of a footpath line that runs along this side of the road at each station (nan if none), and its half width.

    apart: metres that may lie between the road and the path.
    """
    sign, n = (1, -1)[s], len(chain)
    offset, half = np.full(n, np.nan), np.full(n, 1.3)
    if tree is None:
        return offset, half
    ahead = np.column_stack((chain.side[:, 1], -chain.side[:, 0]))
    reach = float(edges.outer[s].max()) + 5 + apart
    near, index = tree.query(chain.xy + chain.side * edges.shift[:, None], k=24, distance_upper_bound=reach)
    for k in range(near.shape[1]):
        ok = np.isfinite(near[:, k])
        i = np.where(ok, index[:, k], 0)
        d = foot["xy"][i] - chain.xy
        across = sign * (np.einsum("ij,ij->i", d, chain.side) - edges.shift)
        level = np.abs(np.einsum("ij,ij->i", foot["side"][i], chain.side)) > 0.94
        ok &= level & (np.abs(np.einsum("ij,ij->i", d, ahead)) < 1.5) & np.isnan(offset)
        ok &= (across > 1.5) & (across - foot["half"][i] < edges.outer[s] + apart)
        offset[ok], half[ok] = across[ok], foot["half"][i][ok]
    return offset, half


def sidewalks(chain, edges, photo, tree, foot, allowed):
    """Split the sidewalks from the lanes. `allowed`: stations of roads that can have a sidewalk without a map line."""
    for s in (0, 1):
        width, paler = pale_strip(chain, edges, s, photo)
        offset, half = beside(chain, edges, s, tree, foot)
        lined = bridge_gaps(np.isfinite(offset), ~edges.seen)
        pale = np.nan_to_num(paler, nan=-99) > PALER
        own = bridge_gaps(np.isfinite(beside(chain, edges, s, tree, foot, SEPARATE)[0]), np.zeros(len(chain), bool))      # people have their own path here
        pale &= allowed & ~own
        pale = bridge_gaps(pale, np.isnan(paler), least=LEAST_WALK, against=own | (paler < -50)) & allowed & ~own
        on = lined | pale
        if not on.any():
            continue
        known = np.isfinite(offset)
        if known.any():
            i = np.arange(len(offset))
            offset, half = np.interp(i, i[known], offset[known]), np.interp(i, i[known], half[known])
            wide = lined & (offset + half > edges.outer[s])
            edges.outer[s] = np.where(wide, np.minimum(offset + half, edges.outer[s] + 3), edges.outer[s])
            width = np.where(lined & ~pale, np.clip(edges.outer[s] - offset + half, WALK[0], WALK[1]), width)
        lane = np.maximum(edges.outer[s] - steady(width, 35, 8), 0.6)
        on &= edges.outer[s] - lane >= WALK[0] - 0.3
        on = bridge_gaps(on, np.ones(len(on), bool), 6, 6, 10)
        edges.lane[s] = np.where(on, lane, edges.outer[s])
        edges.walk_source[s] = np.where(~on, "", np.where(pale & np.isfinite(paler), "photo", np.where(lined, "map line", "assumed")))
    for s in (0, 1):                                      # too narrow for a road between: give the space back
        on = edges.lane.sum(0) < LEAST_LANES
        if on.any() and len(edges.walk_source[s]):
            edges.lane[s][on] = edges.outer[s][on]
            edges.walk_source[s] = np.where(on, "", edges.walk_source[s])
