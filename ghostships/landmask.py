"""Land mask for the study area, built from ESA WorldCover 2021 (10 m, CC BY 4.0).

We read each 3x3 degree tile at 1/8 resolution (about 75 m x 40 m here) through
Planetary Computer and mosaic to one boolean grid. Water is WorldCover class 80
("permanent water bodies") or no-data (open ocean has no tile coverage).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests

BBOX = (6.0, 53.0, 18.0, 60.0)  # lon_min, lat_min, lon_max, lat_max
FACTOR = 8
RES = 8.333333333333333e-05 * FACTOR
PATH = Path("data/landmask.npz")


@dataclass
class LandMask:
    land: np.ndarray  # bool, row 0 = northern edge
    lon0: float
    lat0: float  # top edge
    res: float

    def is_land(self, lat, lon):
        r = np.floor((self.lat0 - np.asarray(lat)) / self.res).astype(int)
        c = np.floor((np.asarray(lon) - self.lon0) / self.res).astype(int)
        ok = (r >= 0) & (r < self.land.shape[0]) & (c >= 0) & (c < self.land.shape[1])
        out = np.zeros(np.shape(r), bool)
        out[ok] = self.land[r[ok], c[ok]]
        return out

    def save(self, path: Path = PATH):
        np.savez_compressed(path, land=np.packbits(self.land), shape=self.land.shape,
                            meta=np.array([self.lon0, self.lat0, self.res]))

    @classmethod
    def load(cls, path: Path = PATH) -> "LandMask":
        z = np.load(path)
        shape = tuple(z["shape"])
        land = np.unpackbits(z["land"])[: shape[0] * shape[1]].reshape(shape).astype(bool)
        lon0, lat0, res = z["meta"]
        return cls(land, float(lon0), float(lat0), float(res))


def build(bbox=BBOX) -> LandMask:
    import rasterio

    lon_min, lat_min, lon_max, lat_max = bbox
    n_rows = int(round((lat_max - lat_min) / RES))
    n_cols = int(round((lon_max - lon_min) / RES))
    land = np.zeros((n_rows, n_cols), bool)
    feats = requests.post(
        "https://planetarycomputer.microsoft.com/api/stac/v1/search",
        json={"collections": ["esa-worldcover"], "bbox": [lon_min + 0.01, lat_min + 0.01, lon_max - 0.01, lat_max - 0.01],
              "limit": 200, "datetime": "2021-01-01/2021-12-31"}, timeout=120,
    ).json()["features"]
    tok = requests.get("https://planetarycomputer.microsoft.com/api/sas/v1/token/esa-worldcover", timeout=60).json()["token"]
    for f in feats:
        with rasterio.open(f["assets"]["map"]["href"] + "?" + tok) as ds:
            a = ds.read(1, out_shape=(ds.height // FACTOR, ds.width // FACTOR))
            b = ds.bounds
        r0 = int(round((lat_max - b.top) / RES))
        c0 = int(round((b.left - lon_min) / RES))
        is_land = (a != 80) & (a != 0)
        rs, cs = max(r0, 0), max(c0, 0)
        re_, ce = min(r0 + a.shape[0], n_rows), min(c0 + a.shape[1], n_cols)
        if re_ > rs and ce > cs:
            land[rs:re_, cs:ce] = is_land[rs - r0 : re_ - r0, cs - c0 : ce - c0]
        print(f["id"], is_land.mean().round(3), flush=True)
    return LandMask(land, lon_min, lat_max, RES)


if __name__ == "__main__":
    m = build()
    m.save()
    print("saved", m.land.shape, m.land.mean())
