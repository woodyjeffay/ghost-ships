"""Sentinel-1 GRD scene access (Microsoft Planetary Computer) and geolocation.

A GRD image is in radar geometry: rows follow the satellite along its track
(one row every ~1.5 ms), columns run away from the satellite. The product
annotation carries a sparse grid tying (row, column) to latitude, longitude,
incidence angle and slant range. We spline that grid in both directions.
"""

from __future__ import annotations

import re
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests
from scipy.interpolate import RectBivariateSpline

from . import geo

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-grd"
C_LIGHT = 299_792_458.0
DATA = Path("data/s1")


def _t(s: str) -> float:
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp()


_token: tuple[float, str] | None = None


def sas_token() -> str:
    """Anonymous read token for the Sentinel-1 container. Cached for 20 minutes; the
    endpoint is rate-limited and now and then answers without a token."""
    import time

    global _token
    if _token and time.time() - _token[0] < 1200:
        return _token[1]
    for attempt in range(6):
        try:
            tok = requests.get(TOKEN, timeout=60).json()["token"]
            _token = (time.time(), tok)
            return tok
        except (KeyError, ValueError, requests.RequestException):
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("could not get a Planetary Computer SAS token")


def search(bbox, start: str, end: str) -> list[dict]:
    """IW dual-pol GRD items intersecting bbox between two ISO datetimes."""
    body = {
        "collections": ["sentinel-1-grd"], "bbox": list(bbox), "datetime": f"{start}/{end}",
        "limit": 500, "query": {"sar:instrument_mode": {"eq": "IW"}},
    }
    feats = requests.post(STAC, json=body, timeout=120).json()["features"]
    return sorted(feats, key=lambda f: f["properties"]["datetime"])


def base_url(item: dict) -> str:
    return item["assets"]["vv"]["href"].split("/measurement/")[0]


def short_id(item_id: str) -> str:
    m = re.match(r"(S1\w)_IW_GRDH_1SDV_(\d{8}T\d{6})", item_id)
    return f"{m.group(1)}_{m.group(2)}"


def fetch(item: dict, pols=("vv", "vh"), root: Path = DATA) -> Path:
    """Download annotation and measurement files for one scene. Returns its folder."""
    d = root / short_id(item["id"])
    d.mkdir(parents=True, exist_ok=True)
    tok = sas_token()
    base = base_url(item)
    ann = d / "annotation.xml"
    if not ann.exists():
        ann.write_text(requests.get(f"{base}/annotation/iw-vv.xml?{tok}", timeout=120).text)
    for p in pols:
        f = d / f"{p}.tiff"
        if not f.exists():
            tmp = d / f"{p}.part"
            subprocess.run(["curl", "-sf", "--retry", "3", "-o", str(tmp), f"{base}/measurement/iw-{p}.tiff?{tok}"], check=True)
            tmp.rename(f)
    return d


@dataclass
class SceneGeometry:
    """Row/column <-> lat/lon, plus per-pixel time and look geometry."""

    n_lines: int
    n_pixels: int
    t_first: float  # unix seconds of row 0
    line_dt: float  # seconds per row
    platform_speed: float  # m/s
    ascending: bool
    _lat: RectBivariateSpline
    _lon: RectBivariateSpline
    _inc: RectBivariateSpline
    _srt: RectBivariateSpline
    _inv: tuple  # polynomial coefficients for the first guess of the inverse

    @classmethod
    def from_annotation(cls, xml_text: str) -> "SceneGeometry":
        root = ET.fromstring(xml_text)
        info = root.find("imageAnnotation/imageInformation")
        pts = root.findall("geolocationGrid/geolocationGridPointList/geolocationGridPoint")
        rows = sorted({int(p.findtext("line")) for p in pts})
        cols = sorted({int(p.findtext("pixel")) for p in pts})
        shape = (len(rows), len(cols))
        g = {k: np.zeros(shape) for k in ("latitude", "longitude", "incidenceAngle", "slantRangeTime", "height")}
        for p in pts:
            i, j = rows.index(int(p.findtext("line"))), cols.index(int(p.findtext("pixel")))
            for k in g:
                g[k][i, j] = float(p.findtext(k))
        r, c = np.array(rows, float), np.array(cols, float)
        g["latitude"], g["longitude"] = _flatten_to_sea_level(
            g["latitude"], g["longitude"], g["height"], g["incidenceAngle"]
        )
        spl = lambda z: RectBivariateSpline(r, c, z, kx=3, ky=3)
        vel = [
            np.linalg.norm([float(o.findtext(f"velocity/{a}")) for a in "xyz"])
            for o in root.findall("generalAnnotation/orbitList/orbit")
        ]
        # cubic polynomial first guess for lat/lon -> row/col
        R, C = np.meshgrid(r, c, indexing="ij")
        lat0, lon0 = g["latitude"].mean(), g["longitude"].mean()
        A = _poly_terms(g["latitude"].ravel() - lat0, g["longitude"].ravel() - lon0)
        cr = np.linalg.lstsq(A, R.ravel(), rcond=None)[0]
        cc = np.linalg.lstsq(A, C.ravel(), rcond=None)[0]
        return cls(
            n_lines=int(info.findtext("numberOfLines")),
            n_pixels=int(info.findtext("numberOfSamples")),
            t_first=_t(info.findtext("productFirstLineUtcTime")),
            line_dt=float(info.findtext("azimuthTimeInterval")),
            platform_speed=float(np.mean(vel)),
            ascending=root.findtext("generalAnnotation/productInformation/pass").lower().startswith("asc"),
            _lat=spl(g["latitude"]), _lon=spl(g["longitude"]),
            _inc=spl(g["incidenceAngle"]), _srt=spl(g["slantRangeTime"]),
            _inv=(lat0, lon0, cr, cc),
        )

    # forward ---------------------------------------------------------------
    def to_latlon(self, row, col):
        row, col = np.asarray(row, float), np.asarray(col, float)
        return self._lat.ev(row, col), self._lon.ev(row, col)

    def time_at(self, row):
        return self.t_first + np.asarray(row, float) * self.line_dt

    @property
    def t_mid(self) -> float:
        return float(self.time_at(self.n_lines / 2))

    def incidence(self, row, col):
        return self._inc.ev(np.asarray(row, float), np.asarray(col, float))

    def slant_range(self, row, col):
        return self._srt.ev(np.asarray(row, float), np.asarray(col, float)) * C_LIGHT / 2

    # inverse ---------------------------------------------------------------
    def to_rowcol(self, lat, lon, iters: int = 4):
        """Invert the forward splines by Newton iteration from a polynomial guess."""
        lat, lon = np.atleast_1d(np.asarray(lat, float)), np.atleast_1d(np.asarray(lon, float))
        lat0, lon0, cr, cc = self._inv
        A = _poly_terms(lat - lat0, lon - lon0)
        row, col = A @ cr, A @ cc
        for _ in range(iters):
            la, lo = self.to_latlon(row, col)
            dla_r = self._lat.ev(row, col, dx=1)
            dla_c = self._lat.ev(row, col, dy=1)
            dlo_r = self._lon.ev(row, col, dx=1)
            dlo_c = self._lon.ev(row, col, dy=1)
            det = dla_r * dlo_c - dla_c * dlo_r
            ela, elo = lat - la, lon - lo
            row = row + (ela * dlo_c - elo * dla_c) / det
            col = col + (elo * dla_r - ela * dlo_r) / det
        return row, col

    def contains(self, lat, lon, margin: float = 0):
        row, col = self.to_rowcol(lat, lon)
        return (row >= margin) & (row < self.n_lines - margin) & (col >= margin) & (col < self.n_pixels - margin)

    # local look geometry ---------------------------------------------------
    def axes(self, row, col, step: float = 200.0):
        """Ground unit vectors (east, north) of +row (flight) and +col (away from radar)."""
        row, col = np.asarray(row, float), np.asarray(col, float)
        la, lo = self.to_latlon(row, col)
        la_a, lo_a = self.to_latlon(row + step, col)
        la_r, lo_r = self.to_latlon(row, col + step)
        ae, an = geo.to_local_m(la_a, lo_a, la, lo)
        re_, rn = geo.to_local_m(la_r, lo_r, la, lo)
        na, nr = np.hypot(ae, an), np.hypot(re_, rn)
        return (ae / na, an / na), (re_ / nr, rn / nr)

    def predicted_image_latlon(self, lat, lon, v_east, v_north):
        """Where a ship at (lat, lon) moving at (v_east, v_north) m/s shows up in the image."""
        row, col = self.to_rowcol(lat, lon)
        (ae, an), (re_, rn) = self.axes(row, col)
        shift = geo.azimuth_shift_m(
            v_east, v_north, re_, rn, self.incidence(row, col), self.slant_range(row, col), self.platform_speed
        )
        east, north = shift * ae, shift * an
        la = np.asarray(lat, float) + np.degrees(north / geo.R_EARTH)
        lo = np.asarray(lon, float) + np.degrees(east / (geo.R_EARTH * np.cos(np.radians(lat))))
        return la, lo, shift

    def footprint(self, n: int = 12):
        """Closed lon/lat ring around the scene."""
        r = np.linspace(0, self.n_lines - 1, n)
        c = np.linspace(0, self.n_pixels - 1, n)
        rr = np.concatenate([np.zeros(n), r, np.full(n, r[-1]), r[::-1]])
        cc = np.concatenate([c, np.full(n, c[-1]), c[::-1], np.zeros(n)])
        la, lo = self.to_latlon(rr, cc)
        return np.column_stack([lo, la])


def _flatten_to_sea_level(lat, lon, height, inc_deg):
    """Move grid points given at terrain height to where a zero-height point images.

    The annotation grid places each point at the local terrain height. A point
    at height h sits h / tan(incidence) further from the radar than the
    zero-height point that falls in the same image pixel. Left alone, hills on
    the coast would bend the spline over the adjacent sea.
    """
    lat2, lon2 = lat.copy(), lon.copy()
    # ground direction of increasing range, from neighbouring grid columns
    de, dn = geo.to_local_m(np.roll(lat, -1, 1), np.roll(lon, -1, 1), lat, lon)
    de[:, -1], dn[:, -1] = de[:, -2], dn[:, -2]
    norm = np.hypot(de, dn)
    shift = -height / np.tan(np.radians(inc_deg))
    lat2 += np.degrees(shift * dn / norm / geo.R_EARTH)
    lon2 += np.degrees(shift * de / norm / (geo.R_EARTH * np.cos(np.radians(lat))))
    return lat2, lon2


def _poly_terms(x, y):
    return np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y, x**3, x * x * y, x * y * y, y**3])


def load_geometry(scene_dir: Path) -> SceneGeometry:
    return SceneGeometry.from_annotation((Path(scene_dir) / "annotation.xml").read_text())
