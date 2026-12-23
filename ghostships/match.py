"""Match radar detections to vessels that were broadcasting AIS at image time."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from . import geo
from .ais import Tracks, split_present_and_gaps
from .scene import SceneGeometry


def ais_at_image_time(tracks: Tracks, geom: SceneGeometry, static: pd.DataFrame, margin_px: float = 0.0):
    """State of every vessel at the moment the radar swept over it.

    The image is built over ~25 s, so each row has its own time. We interpolate
    at the mid time, find the row, then interpolate again at that row's time.
    Returns (present, gaps): vessels broadcasting around the image time with
    their predicted image position, and vessels silent across it.
    """
    st = tracks.state_at(geom.t_mid)
    ok = st["lat"].notna().to_numpy()
    row = np.full(len(st), np.nan)
    row[ok], _ = geom.to_rowcol(st["lat"].to_numpy()[ok], st["lon"].to_numpy()[ok])
    t = np.where(np.isfinite(row), geom.time_at(np.clip(row, 0, geom.n_lines)), geom.t_mid)
    st = tracks.state_at(t)
    present, gaps = split_present_and_gaps(st)

    present = present.join(static[["length", "width", "to_bow", "to_stern", "ship_type", "class_b"]], on="mmsi")
    # move from the GPS antenna to the middle of the hull
    hdg = present["hdg"].where(present["hdg"].between(0, 359.99), present["cog"]).to_numpy(float)
    off = ((present["to_bow"] - present["to_stern"]) / 2).fillna(0).to_numpy(float)
    off = np.where(np.isfinite(hdg), off, 0.0)
    h = np.radians(np.nan_to_num(hdg))
    lat_c = present["lat"].to_numpy() + np.degrees(off * np.cos(h) / geo.R_EARTH)
    lon_c = present["lon"].to_numpy() + np.degrees(off * np.sin(h) / (geo.R_EARTH * np.cos(np.radians(present["lat"].to_numpy()))))
    present["lat_c"], present["lon_c"] = lat_c, lon_c
    r, c = geom.to_rowcol(lat_c, lon_c)
    inside = (r >= margin_px) & (r < geom.n_lines - margin_px) & (c >= margin_px) & (c < geom.n_pixels - margin_px)
    present = present[inside].copy()
    la, lo, shift = geom.predicted_image_latlon(
        present["lat_c"].to_numpy(), present["lon_c"].to_numpy(), present["ve"].to_numpy(), present["vn"].to_numpy()
    )
    present["lat_img"], present["lon_img"], present["az_shift_m"] = la, lo, shift
    return present.reset_index(drop=True), gaps.reset_index(drop=True)


def gate_m(length, gap_s, speed_ms):
    """How far a detection may sit from the predicted position and still match.

    Base geolocation tolerance, plus part of the hull length (the radar
    centroid can sit anywhere along a long ship), plus slack for interpolation
    across sparse fixes.
    """
    L = np.nan_to_num(np.asarray(length, float), nan=50.0)
    return 120.0 + 0.5 * L + 0.02 * np.asarray(gap_s, float) * np.maximum(np.asarray(speed_ms, float), 0.5)


def assign(det_lat, det_lon, ais_lat, ais_lon, gates) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One-to-one assignment minimising total distance, within each vessel's gate.

    Returns (det_index, ais_index, distance_m) for matched pairs.
    """
    det_lat, det_lon = np.asarray(det_lat, float), np.asarray(det_lon, float)
    ais_lat, ais_lon = np.asarray(ais_lat, float), np.asarray(ais_lon, float)
    if len(det_lat) == 0 or len(ais_lat) == 0:
        return np.empty(0, int), np.empty(0, int), np.empty(0)
    lat0, lon0 = np.nanmean(det_lat), np.nanmean(det_lon)
    dx, dy = geo.to_local_m(det_lat, det_lon, lat0, lon0)
    ax, ay = geo.to_local_m(ais_lat, ais_lon, lat0, lon0)
    d = np.hypot(dx[:, None] - ax[None, :], dy[:, None] - ay[None, :])
    big = 1e9
    cost = np.where(d <= np.asarray(gates)[None, :], d, big)
    ri, ci = linear_sum_assignment(cost)
    ok = cost[ri, ci] < big
    return ri[ok], ci[ok], d[ri[ok], ci[ok]]


def residuals_range_azimuth(geom: SceneGeometry, det_lat, det_lon, ais_lat, ais_lon):
    """Detection minus prediction, split into across-track (range) and along-track metres."""
    r, c = geom.to_rowcol(ais_lat, ais_lon)
    (ae, an), (re_, rn) = geom.axes(r, c)
    de, dn = geo.to_local_m(det_lat, det_lon, np.asarray(ais_lat), np.asarray(ais_lon))
    return de * re_ + dn * rn, de * ae + dn * an


def match_scene(det: pd.DataFrame, present: pd.DataFrame, geom: SceneGeometry, use_shift: bool = True,
                bias: tuple[float, float] | None = None):
    """Match detections (with lat, lon) to present vessels. Returns (pairs, bias).

    A constant per-scene offset (range, azimuth) is estimated from a first pass
    and removed before the final pass. bias may be supplied to skip estimation.
    """
    la = present["lat_img" if use_shift else "lat_c"].to_numpy()
    lo = present["lon_img" if use_shift else "lon_c"].to_numpy()
    speed = np.hypot(present["ve"], present["vn"]).to_numpy()
    gates = gate_m(present["length"], present["gap"], speed)
    if bias is None:
        di, ai, dist = assign(det["lat"], det["lon"], la, lo, gates + 100.0)
        if len(di) >= 8:
            rg, az = residuals_range_azimuth(geom, det["lat"].to_numpy()[di], det["lon"].to_numpy()[di], la[ai], lo[ai])
            bias = (float(np.median(rg)), float(np.median(az)))
        else:
            bias = (0.0, 0.0)
    dla, dlo = shift_latlon(geom, det["lat"].to_numpy(), det["lon"].to_numpy(), -bias[0], -bias[1])
    di, ai, dist = assign(dla, dlo, la, lo, gates)
    rg, az = residuals_range_azimuth(geom, dla[di], dlo[di], la[ai], lo[ai])
    pairs = pd.DataFrame({"det": di, "ais": ai, "dist_m": dist, "res_range_m": rg, "res_az_m": az})
    return pairs, bias


def shift_latlon(geom: SceneGeometry, lat, lon, d_range_m, d_az_m):
    """Move points by metres along the scene's range and azimuth directions."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    if len(lat) == 0:
        return lat, lon
    r, c = geom.to_rowcol(lat, lon)
    (ae, an), (re_, rn) = geom.axes(r, c)
    east = d_range_m * re_ + d_az_m * ae
    north = d_range_m * rn + d_az_m * an
    return lat + np.degrees(north / geo.R_EARTH), lon + np.degrees(east / (geo.R_EARTH * np.cos(np.radians(lat))))
