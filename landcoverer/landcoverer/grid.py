"""Grids of values that cover the whole area."""
import numpy as np
from rasterio.features import rasterize
from rasterio.transform import from_origin


class Raster:
    """Cells of one size over the whole area. Row 0 is in the north, like in a photo."""

    def __init__(self, bounds, cell):
        x0, y0, x1, y1 = bounds
        self.cell = cell
        self.x0, self.y1 = np.floor(x0 / cell) * cell, np.ceil(y1 / cell) * cell
        self.shape = int(np.ceil((self.y1 - y0) / cell)), int(np.ceil((x1 - self.x0) / cell))
        self.transform = from_origin(self.x0, self.y1, cell, cell)

    @property
    def bounds(self):
        return self.x0, self.y1 - self.shape[0] * self.cell, self.x0 + self.shape[1] * self.cell, self.y1

    def cells(self, xy):
        """Row, column and whether the point is inside."""
        r = np.floor((self.y1 - xy[:, 1]) / self.cell).astype(int)
        c = np.floor((xy[:, 0] - self.x0) / self.cell).astype(int)
        return r, c, (r >= 0) & (c >= 0) & (r < self.shape[0]) & (c < self.shape[1])

    def points(self, r, c):
        return np.column_stack((self.x0 + (np.asarray(c) + 0.5) * self.cell, self.y1 - (np.asarray(r) + 0.5) * self.cell))

    def at(self, values, xy, outside=0):
        r, c, ok = self.cells(xy)
        out = np.full(len(xy), outside, values.dtype)
        out[ok] = values[r[ok], c[ok]]
        return out

    def paint(self, geometries, touched=False):
        g = [p for p in np.atleast_1d(geometries) if p is not None and not p.is_empty]
        if not g:
            return np.zeros(self.shape, bool)
        return rasterize(g, self.shape, transform=self.transform, all_touched=touched).astype(bool)

    def count(self, xy):
        r, c, ok = self.cells(xy)
        return np.bincount(r[ok] * self.shape[1] + c[ok], minlength=self.shape[0] * self.shape[1]).reshape(self.shape)

    def highest(self, xy, z):
        r, c, ok = self.cells(xy)
        out = np.zeros(self.shape[0] * self.shape[1], "f4")
        np.maximum.at(out, r[ok] * self.shape[1] + c[ok], z[ok])
        return out.reshape(self.shape)
