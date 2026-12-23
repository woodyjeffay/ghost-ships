"""Where is AIS reception reliable?

AIS gaps are often just poor reception, not a transmitter being off. For each
map cell we look at moving vessels that passed through and ask: what share of
their time there was spent inside reporting gaps longer than five minutes?
A cell with enough traffic and few such gaps has good coverage. Detections in
other cells are never called "not matched to AIS".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import geo

DLAT, DLON = 0.05, 0.1  # about 5.6 km x 6 km
LAT0, LON0, LAT1, LON1 = 53.0, 6.0, 60.0, 18.0
GAP_S = 300.0
MAX_PAIR_S = 12 * 3600.0
PATH = Path("data/coverage.npz")


@dataclass
class Coverage:
    total_h: np.ndarray  # vessel-hours observed per cell (moving vessels)
    gap_h: np.ndarray  # of which inside gaps > GAP_S

    @property
    def quality(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.total_h > 0, 1 - self.gap_h / self.total_h, np.nan)

    def cell(self, lat, lon):
        i = np.floor((np.asarray(lat) - LAT0) / DLAT).astype(int)
        j = np.floor((np.asarray(lon) - LON0) / DLON).astype(int)
        ok = (i >= 0) & (i < self.total_h.shape[0]) & (j >= 0) & (j < self.total_h.shape[1])
        return i, j, ok

    def at(self, lat, lon):
        """(quality, vessel-hours) at points; quality NaN where nothing was observed."""
        i, j, ok = self.cell(lat, lon)
        q = np.full(np.shape(i), np.nan)
        h = np.zeros(np.shape(i))
        q[ok] = self.quality[i[ok], j[ok]]
        h[ok] = self.total_h[i[ok], j[ok]]
        return q, h

    def good(self, lat, lon, min_quality: float = 0.9, min_hours: float = 5.0):
        q, h = self.at(lat, lon)
        return (np.nan_to_num(q, nan=0.0) >= min_quality) & (h >= min_hours)

    def save(self, path: Path = PATH):
        np.savez_compressed(path, total_h=self.total_h, gap_h=self.gap_h)

    @classmethod
    def load(cls, path: Path = PATH) -> "Coverage":
        z = np.load(path)
        return cls(z["total_h"], z["gap_h"])


def accumulate(df: pd.DataFrame, cov: Coverage | None = None, min_sog_kn: float = 2.0) -> Coverage:
    """Add one batch of fixes (sorted by mmsi, ts) to the coverage tallies."""
    ny, nx = int(round((LAT1 - LAT0) / DLAT)), int(round((LON1 - LON0) / DLON))
    cov = cov or Coverage(np.zeros((ny, nx)), np.zeros((ny, nx)))
    m, ts = df["mmsi"].to_numpy(), df["ts"].to_numpy()
    la, lo, sog = df["lat"].to_numpy(), df["lon"].to_numpy(), df["sog"].to_numpy()
    same = m[1:] == m[:-1]
    dt = (ts[1:] - ts[:-1]).astype(float)
    use = same & (dt > 0) & (dt <= MAX_PAIR_S) & (np.nan_to_num(sog[:-1]) >= min_sog_kn)
    short = use & (dt <= GAP_S)
    # short pairs: all the time goes to the cell of the first fix
    i, j, ok = cov.cell(la[:-1][short], lo[:-1][short])
    np.add.at(cov.total_h, (i[ok], j[ok]), dt[short][ok] / 3600)
    # long pairs: spread the time along the straight line between the two fixes
    for k in np.nonzero(use & (dt > GAP_S))[0]:
        n = int(geo.haversine_m(la[k], lo[k], la[k + 1], lo[k + 1]) / 2000) + 1
        f = (np.arange(n) + 0.5) / n
        i, j, ok = cov.cell(la[k] + f * (la[k + 1] - la[k]), lo[k] + f * (lo[k + 1] - lo[k]))
        np.add.at(cov.total_h, (i[ok], j[ok]), dt[k] / n / 3600)
        np.add.at(cov.gap_h, (i[ok], j[ok]), dt[k] / n / 3600)
    return cov
