"""What the orthophoto shows: which pixels are asphalt or gravel, and which are covered by trees or shadow."""
import numpy as np
import rasterio
from rasterio import features
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates, uniform_filter
from shapely import union_all

SLOPE_CELL = 2.0        # metres between the heights that slopes are worked out from
STEP = 0.4              # metres; two pixels of a 0.2 m photo, which removes most of its noise
BINS = (48, 48)         # brightness, greenness
GREEN = (-0.05, 0.35)


class Photo:
    """The photo at STEP resolution. Layers are arrays with row 0 in the north."""

    def __init__(self, path, like=None):
        """`like`: another photo, whose pixels this one gets."""
        with rasterio.open(path) as src:
            if like is None:
                x0, y0, x1, y1 = src.bounds
                shape = round((y1 - y0) / STEP), round((x1 - x0) / STEP)
                rgb = src.read([1, 2, 3], out_shape=(3, *shape), resampling=Resampling.average).astype("f4")
                self.crs = src.crs
            else:
                (x0, y0, x1, y1), shape, self.crs = like.bounds, like.light.shape, like.crs
                how = Resampling.average if src.res[0] < 0.8 * STEP else Resampling.bilinear
                with WarpedVRT(src, src_crs=src.crs or self.crs, crs=self.crs, transform=like.transform, width=shape[1], height=shape[0], resampling=how) as view:
                    rgb = view.read([1, 2, 3]).astype("f4")
        self.bounds = x0, y0, x1, y1
        self.origin, self.pixel = np.array((x0, y1)), np.array(((x1 - x0) / shape[1], (y1 - y0) / shape[0]))
        self.transform = from_origin(x0, y1, *self.pixel)
        self.rgb = rgb.astype("u1")
        total = rgb.sum(0) + 1
        self.light = total / 3
        self.green = (2 * rgb[1] - rgb[0] - rgb[2]) / total
        self.warm = (rgb[0] - rgb[2]) / total
        self.hard = self.dark = self.shade = self.lessons = None
        self.strips = None                                     # clearly visible grass and hedges, as polygons
        self.roofs = None                                      # buildings, as polygons
        self.slope = np.zeros(shape, "f4")                     # of the ground, 0.1 = ten metres in a hundred
        self.covered = np.zeros(shape, bool)                   # under trees or roofs

    def pixels(self, xy):
        """Fractional row and column of map points, measured from pixel centres."""
        xy = np.asarray(xy, float)
        return (self.origin[1] - xy[..., 1]) / self.pixel[1] - 0.5, (xy[..., 0] - self.origin[0]) / self.pixel[0] - 0.5

    def sample(self, layer, xy, outside=0.0):
        return map_coordinates(layer, self.pixels(xy), order=1, mode="constant", cval=outside)

    def inside(self, xy):
        x0, y0, x1, y1 = self.bounds
        return (xy[..., 0] > x0) & (xy[..., 0] < x1) & (xy[..., 1] > y0) & (xy[..., 1] < y1)

    def paint(self, g):
        """Mask of the pixels inside a geometry."""
        if g.is_empty:
            return np.zeros(self.light.shape, bool)
        return features.rasterize([g], self.light.shape, transform=self.transform).astype(bool)

    def cut(self, *shapes):
        """The part of the layers around some geometries, and a mask in it for each of them."""
        rows, cols = self.light.shape
        x0, y0, x1, y1 = union_all(shapes).bounds
        r0, c0 = max(0, int((self.origin[1] - y1) / self.pixel[1])), max(0, int((x0 - self.origin[0]) / self.pixel[0]))
        r1, c1 = min(rows, int((self.origin[1] - y0) / self.pixel[1]) + 2), min(cols, int((x1 - self.origin[0]) / self.pixel[0]) + 2)
        where = np.s_[min(r0, rows - 1):max(r1, r0 + 1), min(c0, cols - 1):max(c1, c0 + 1)]
        size, move = self.light[where].shape, self.transform * self.transform.translation(where[1].start, where[0].start)
        return where, [features.rasterize([g], size, transform=move).astype(bool) if not g.is_empty else np.zeros(size, bool) for g in shapes]

    def learn(self, road_points, other_points):
        """Learn from this photo what roads look like: points on road lines against points far from any road.

        Sets `hard`: from -1 (surely not a road surface) to 1 (surely one), and `dark`: too dark to tell.
        """
        self.lessons = road_points, other_points

        def bins(light, green):
            a = np.clip(light / 256 * BINS[0], 0, BINS[0] - 1).astype(int)
            b = np.clip((green - GREEN[0]) / (GREEN[1] - GREEN[0]) * BINS[1], 0, BINS[1] - 1).astype(int)
            return a * BINS[1] + b

        def share(points):
            points = points[self.inside(points)]
            r, c = (np.round(v).astype(int) for v in self.pixels(points))
            r, c = np.clip(r, 0, self.light.shape[0] - 1), np.clip(c, 0, self.light.shape[1] - 1)
            count = np.bincount(bins(self.light[r, c], self.green[r, c]), minlength=BINS[0] * BINS[1]).reshape(BINS)
            smooth = gaussian_filter(count.astype(float), 1.2)
            return smooth / smooth.sum() + 1e-5, np.median(self.light[r, c])

        road, brightness = share(road_points)
        other, _ = share(other_points)
        self.brightness = brightness
        score = np.clip(np.log(road / other) / 1.5, -1, 1).ravel().astype("f4")
        self.hard = score[bins(self.light, self.green)]
        dim, grey = self.light < 0.75 * brightness, self.green < 0.125
        self.dark = dim & ((self.warm < -0.03) | (self.light < 0.55 * brightness))      # shadows are bluish
        self.hard[self.dark & grey] = 0                        # could be anything
        fresh = dim & ~self.dark & grey                        # new asphalt is dark, but not bluish
        self.hard[fresh] = np.maximum(self.hard[fresh], 0.6)
        self.hard = uniform_filter(self.hard, 3)
        self.shade = self.dark.astype("f4")                    # the same for sampling

    def slopes(self, points):
        """Work out how steep the ground is, from the ground points of the lidar."""
        x0, y0, x1, y1 = self.bounds
        size = int((y1 - y0) / SLOPE_CELL) + 1, int((x1 - x0) / SLOPE_CELL) + 1
        p = points[self.inside(points[:, :2])]
        if len(p) < 4:
            return
        at = np.ravel_multi_index((((y1 - p[:, 1]) / SLOPE_CELL).astype(int), ((p[:, 0] - x0) / SLOPE_CELL).astype(int)), size)
        count = np.bincount(at, minlength=size[0] * size[1]).reshape(size)
        z = np.bincount(at, p[:, 2], minlength=size[0] * size[1]).reshape(size) / np.maximum(count, 1)
        far, near = distance_transform_edt(count == 0, return_indices=True)
        dy, dx = np.gradient(gaussian_filter(z[tuple(near)], 0.7), SLOPE_CELL)
        steep = np.where(far * SLOPE_CELL < 8, np.hypot(dx, dy), 0)                        # nothing is known far from the points, as under a roof
        r, c = np.meshgrid(*((np.arange(n) + 0.5) * s / SLOPE_CELL - 0.5 for n, s in zip(self.light.shape, self.pixel[::-1])), indexing="ij", sparse=True)
        for a in range(0, len(r), 1024):
            rows = r[a:a + 1024]
            self.slope[a:a + 1024] = map_coordinates(steep, np.broadcast_arrays(rows, c), order=1, mode="nearest")

    def doubt(self):
        """Ground that looks nearly like paving, but isn't: brown heath on rock, and white roofs that lean over the ground."""
        light, warm = uniform_filter(self.light, 5) / self.brightness, uniform_filter(self.warm, 5)
        odd = ~self.dark & ((light < 0.8) & (warm > 0.06) | (light > 1.25) & (warm < 0.015))
        self.hard[odd] = np.minimum(self.hard[odd], 0)

    def see_through(self, paths):
        """Look at photos of other years where this one is in the shade: their shadows fall elsewhere.

        Afterwards `dark` is only what lies in the shade in all of them. `shade` still tells where this photo is dark.
        """
        total, years = np.zeros(self.hard.shape, "f4"), np.zeros(self.hard.shape, "f4")
        for path in paths:
            other = Photo(path, self)
            other.learn(*self.lessons)
            lit = ~other.dark & (other.light > 3)                  # black is outside that photo
            total += np.where(lit, other.hard, 0)
            years += lit
        others = total / np.maximum(years, 1)
        against = ~self.dark & (years > 1) & (others < -0.3)       # a roof that leans over the ground, or dry grass
        self.hard[against] = np.minimum(self.hard[against], 0)
        found = self.dark & (years > 0)
        self.hard = np.where(found, total / (years + 0.5), self.hard)     # one photo alone convinces less
        self.dark = self.dark & ~found

    def dots(self, xy):
        """Mask of the pixels that hold at least one of these points."""
        mask = np.zeros(self.light.shape, bool)
        r, c = (np.round(v).astype(int) for v in self.pixels(xy))
        ok = (r >= 0) & (r < mask.shape[0]) & (c >= 0) & (c < mask.shape[1])
        mask[r[ok], c[ok]] = True
        return mask

    def rule_out(self, roofs, no_ground):
        """Roofs are not roads, and where the lidar has no ground nearby the photo may show something higher up."""
        self.hard = np.where(no_ground, np.minimum(self.hard, 0), self.hard)
        self.hard[roofs] = -0.6
        self.covered |= roofs
