"""Distances and routes over water.

The sea is a 400 m grid in a transverse Mercator projection centred on 12 E.
Between two points we use the straight line if it stays on water; otherwise
the shortest path over water cells (8-connected), which a ship would have to
take to get around land.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy import ndimage as ndi
from skimage.graph import MCP_Geometric

from .landmask import LandMask

CELL = 400.0
COARSE = 4  # long detours are routed on a 1.6 km grid: much faster, and precise enough at that range
LONG_M = 40_000.0
PROJ = "+proj=tmerc +lat_0=0 +lon_0=12 +k=1 +ellps=WGS84 +units=m"
# an 8-connected path is on average a few percent longer than the true curve
OCTILE_FIX = 0.96
PATH = Path("data/seagrid.npz")


@dataclass
class SeaGrid:
    water: np.ndarray  # bool [ny, nx], row 0 = southern edge
    x0: float
    y0: float
    cell: float = CELL
    _fwd: Transformer = field(default=None, repr=False)
    _inv: Transformer = field(default=None, repr=False)
    _fields: dict = field(default_factory=dict, repr=False)
    _coarse: "SeaGrid" = field(default=None, repr=False)

    def __post_init__(self):
        self._fwd = Transformer.from_crs("EPSG:4326", PROJ, always_xy=True)
        self._inv = Transformer.from_crs(PROJ, "EPSG:4326", always_xy=True)
        # nearest water cell for every cell, to snap harbour fixes that fall on "land"
        _, (iy, ix) = ndi.distance_transform_edt(~self.water, return_indices=True)
        self._snap = (iy.astype(np.int32), ix.astype(np.int32))

    # coordinates -------------------------------------------------------------
    def xy(self, lat, lon):
        x, y = self._fwd.transform(np.asarray(lon, float), np.asarray(lat, float))
        return np.asarray(x), np.asarray(y)

    def latlon(self, x, y):
        lon, lat = self._inv.transform(np.asarray(x, float), np.asarray(y, float))
        return np.asarray(lat), np.asarray(lon)

    def cell_of(self, x, y, snap: bool = True):
        ix = np.clip(np.floor((np.asarray(x) - self.x0) / self.cell).astype(int), 0, self.water.shape[1] - 1)
        iy = np.clip(np.floor((np.asarray(y) - self.y0) / self.cell).astype(int), 0, self.water.shape[0] - 1)
        if snap:
            iy, ix = self._snap[0][iy, ix], self._snap[1][iy, ix]
        return iy, ix

    # queries -----------------------------------------------------------------
    def line_clear(self, x1, y1, x2, y2) -> bool:
        """True if the straight segment stays on water cells (end cells may be land: harbours)."""
        n = int(np.hypot(x2 - x1, y2 - y1) / (self.cell / 2)) + 2
        t = np.linspace(0, 1, n)[1:-1]
        if len(t) == 0:
            return True
        iy, ix = self.cell_of(x1 + t * (x2 - x1), y1 + t * (y2 - y1), snap=False)
        w = self.water[iy, ix]
        # tolerate land within one cell of either end
        k = min(2, len(w) // 2)
        return bool(w[k: len(w) - k].all()) if len(w) > 2 * k else True

    def _field(self, x, y, reach_m: float):
        """Shortest water distance from (x, y) to every cell within reach_m. Cached per source cell."""
        sy, sx = self.cell_of(x, y)
        key = (int(sy), int(sx))
        hit = self._fields.get(key)
        if hit is not None and hit[0] >= reach_m:
            return hit
        r = int(reach_m / self.cell) + 3
        y_lo, y_hi = max(sy - r, 0), min(sy + r + 1, self.water.shape[0])
        x_lo, x_hi = max(sx - r, 0), min(sx + r + 1, self.water.shape[1])
        costs = np.where(self.water[y_lo:y_hi, x_lo:x_hi], 1.0, -1.0)
        costs[sy - y_lo, sx - x_lo] = 1.0
        mcp = MCP_Geometric(costs, fully_connected=True)
        cum, _ = mcp.find_costs([(sy - y_lo, sx - x_lo)])
        out = (reach_m, cum * self.cell * OCTILE_FIX, (y_lo, x_lo), mcp)
        if len(self._fields) > 256:
            self._fields.pop(next(iter(self._fields)))
        self._fields[key] = out
        return out

    def distance(self, lat1, lon1, lat2, lon2, max_m: float = 1.5e6) -> float:
        """Sea distance in metres from point 1 to point 2 (inf if unreachable within max_m)."""
        x1, y1 = self.xy(lat1, lon1)
        x2, y2 = self.xy(lat2, lon2)
        d = float(np.hypot(x2 - x1, y2 - y1))
        if d > max_m:
            return np.inf
        if self.line_clear(x1, y1, x2, y2):
            return d
        grid = self.coarse() if (d > LONG_M and self.cell < CELL * COARSE) else self
        return max(grid._lookup(x1, y1, x2, y2, max_m), d)

    def coarse(self) -> "SeaGrid":
        """The same sea at 1.6 km: a coarse cell is water if any of its fine cells is."""
        if self._coarse is None:
            ny, nx = (self.water.shape[0] // COARSE) * COARSE, (self.water.shape[1] // COARSE) * COARSE
            w = self.water[:ny, :nx].reshape(ny // COARSE, COARSE, nx // COARSE, COARSE).any(axis=(1, 3))
            self._coarse = SeaGrid(w, self.x0, self.y0, self.cell * COARSE)
        return self._coarse

    def _lookup(self, x1, y1, x2, y2, max_m):
        d = float(np.hypot(x2 - x1, y2 - y1))
        reach = min(max(2.0 * d + 30e3, 60e3), max_m * 1.2)
        _, dist, (y_lo, x_lo), _ = self._field(x1, y1, reach)
        ty, tx = self.cell_of(x2, y2)
        ty, tx = ty - y_lo, tx - x_lo
        if ty < 0 or tx < 0 or ty >= dist.shape[0] or tx >= dist.shape[1]:
            return np.inf
        return float(dist[ty, tx])

    def distances_from(self, lat, lon, lats, lons, max_m: float = 1.5e6) -> np.ndarray:
        """Sea distance from one point to many."""
        return np.array([self.distance(lat, lon, la, lo, max_m) for la, lo in zip(np.atleast_1d(lats), np.atleast_1d(lons))])

    def route(self, lat1, lon1, lat2, lon2) -> np.ndarray:
        """Polyline (lat, lon) over water from point 1 to point 2."""
        x1, y1 = self.xy(lat1, lon1)
        x2, y2 = self.xy(lat2, lon2)
        if self.line_clear(x1, y1, x2, y2):
            return np.array([[lat1, lon1], [lat2, lon2]], float)
        d = float(np.hypot(x2 - x1, y2 - y1))
        _, dist, (y_lo, x_lo), mcp = self._field(x1, y1, min(2.0 * d + 30e3, 1.8e6))
        ty, tx = self.cell_of(x2, y2)
        ty, tx = ty - y_lo, tx - x_lo
        if ty < 0 or tx < 0 or ty >= dist.shape[0] or tx >= dist.shape[1] or not np.isfinite(dist[ty, tx]):
            return np.array([[lat1, lon1], [lat2, lon2]], float)
        path = np.array(mcp.traceback((ty, tx)))
        xs = self.x0 + (path[:, 1] + x_lo + 0.5) * self.cell
        ys = self.y0 + (path[:, 0] + y_lo + 0.5) * self.cell
        la, lo = self.latlon(xs, ys)
        pts = np.column_stack([la, lo])
        pts[0], pts[-1] = (lat1, lon1), (lat2, lon2)
        return pts

    # storage -----------------------------------------------------------------
    def save(self, path: Path = PATH):
        np.savez_compressed(path, water=np.packbits(self.water), shape=self.water.shape, meta=[self.x0, self.y0, self.cell])

    @classmethod
    def load(cls, path: Path = PATH) -> "SeaGrid":
        z = np.load(path)
        shape = tuple(z["shape"])
        water = np.unpackbits(z["water"])[: shape[0] * shape[1]].reshape(shape).astype(bool)
        x0, y0, cell = z["meta"]
        return cls(water, float(x0), float(y0), float(cell))


def build(land: LandMask, cell: float = CELL, min_water_frac: float = 0.12) -> SeaGrid:
    """Rasterise the land mask to the projected grid. A cell is water if at
    least min_water_frac of it is water, so narrow straits and canals stay open."""
    fwd = Transformer.from_crs("EPSG:4326", PROJ, always_xy=True)
    ny, nx = land.land.shape
    lon_min, lat_max = land.lon0, land.lat0
    lon_max, lat_min = lon_min + nx * land.res, lat_max - ny * land.res
    cx, cy = fwd.transform([lon_min, lon_max, lon_min, lon_max, 12, 12], [lat_min, lat_min, lat_max, lat_max, lat_min, lat_max])
    x0, x1 = np.floor(min(cx) / cell) * cell, np.ceil(max(cx) / cell) * cell
    y0, y1 = np.floor(min(cy) / cell) * cell, np.ceil(max(cy) / cell) * cell
    gx, gy = int((x1 - x0) / cell), int((y1 - y0) / cell)
    wsum = np.zeros((gy, gx), np.float32)
    cnt = np.zeros((gy, gx), np.float32)
    lons = lon_min + (np.arange(nx) + 0.5) * land.res
    for r0 in range(0, ny, 500):
        rows = np.arange(r0, min(r0 + 500, ny))
        lats = lat_max - (rows + 0.5) * land.res
        LO, LA = np.meshgrid(lons, lats)
        x, y = fwd.transform(LO.ravel(), LA.ravel())
        ix = ((np.asarray(x) - x0) / cell).astype(np.int64)
        iy = ((np.asarray(y) - y0) / cell).astype(np.int64)
        ok = (ix >= 0) & (ix < gx) & (iy >= 0) & (iy < gy)
        flat = iy[ok] * gx + ix[ok]
        w = (~land.land[rows]).ravel()[ok].astype(np.float32)
        wsum += np.bincount(flat, weights=w, minlength=gx * gy).reshape(gy, gx).astype(np.float32)
        cnt += np.bincount(flat, minlength=gx * gy).reshape(gy, gx).astype(np.float32)
    water = np.where(cnt > 0, wsum / np.maximum(cnt, 1) >= min_water_frac, True)
    return SeaGrid(water, float(x0), float(y0), cell)


if __name__ == "__main__":
    g = build(LandMask.load())
    g.save()
    print("sea grid", g.water.shape, g.water.mean())
