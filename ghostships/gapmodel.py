"""Where could a silent vessel have been at image time, and how well does a detection fit?

For a vessel whose AIS stopped at (t0, p0) and resumed at (t1, p1), and a
radar detection at time T and position P, we compute

  * hard feasibility: could it sail p0 -> P -> p1 over water in the time
    available, at a speed it has shown it can do?
  * a position likelihood (per square metre): a mixture of
      - "steady": it carried on at steady speed along the direct sea route,
        so P should be near the time-proportional point of that route, with a
        spread that grows with the length of the gap and the speed;
      - "wandering": it did something else, anywhere it could physically reach.
  * a length likelihood ratio from the radar length estimate.

All parameters are fitted on tuning data only (see scripts/fit_models.py).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from . import geo
from .routing import SeaGrid
from .scene import SceneGeometry

MAX_GAP_S = 24 * 3600.0
MIN_VMAX_KN = 8.0
MAX_VMAX_KN = 45.0
SPEED_SLACK_M = 600.0  # position noise allowance in the speed test


@dataclass
class KernelParams:
    c0: float = 150.0  # m, floor of the steady spread (geolocation, centroid, shift error)
    c1: float = 0.15  # spread per metre of (implied speed x bridge time)
    c2: float = 0.05  # spread per metre of (end-speed x bridge time)
    nu: float = 3.0  # tail weight of the steady component (2-D Student t)
    eps: float = 0.05  # share of the wandering component
    null_density: float = 1e-9  # unexplained detections per m^2 ("none of these")

    def to_dict(self):
        return asdict(self)


def vessel_vmax_kn(tracks, mmsi_list, exclude: dict | None = None) -> np.ndarray:
    """Top speed each vessel has shown in the loaded data, with headroom.

    exclude maps mmsi -> (t_from, t_to): fixes inside are ignored, so a hidden
    interval cannot leak into the speed limit during validation.
    """
    out = np.empty(len(mmsi_list))
    for i, m in enumerate(mmsi_list):
        k = np.searchsorted(tracks.vessels, m)
        if k >= len(tracks.vessels) or tracks.vessels[k] != m:
            out[i] = MIN_VMAX_KN
            continue
        a, b = tracks.start[k], tracks.start[k + 1]
        sog = tracks.sog[a:b]
        if exclude and m in exclude:
            ts = tracks.ts[a:b]
            sog = sog[(ts <= exclude[m][0]) | (ts >= exclude[m][1])]
        sog = sog[np.isfinite(sog) & (sog < 60)]
        top = np.quantile(sog, 0.995) if len(sog) else 0.0
        out[i] = np.clip(1.25 * top + 2.0, MIN_VMAX_KN, MAX_VMAX_KN)
    return out


def bridge_geometry(sea: SeaGrid, lat0, lon0, t0, lat1, lon1, t1, lat, lon, t):
    """Distances and the deviation of (lat, lon, t) from the steady path p0 -> p1.

    Returns dict with d0, d1, d01 (sea distances, m), tau0, tau1 (s), dev (m):
    distance from the time-proportional point of the direct route. In open
    water that is the plain distance to the linearly interpolated position.
    Around land it is built from sea distances: along-route error and the
    cross-route offset implied by the detour length.
    """
    tau0, tau1 = t - t0, t1 - t
    f = tau0 / (tau0 + tau1)
    d0 = sea.distance(lat, lon, lat0, lon0)
    d1 = sea.distance(lat, lon, lat1, lon1)
    x0, y0 = sea.xy(lat0, lon0)
    x1, y1 = sea.xy(lat1, lon1)
    x, y = sea.xy(lat, lon)
    if sea.line_clear(x0, y0, x1, y1):
        d01 = float(np.hypot(x1 - x0, y1 - y0))
        dev = float(np.hypot(x - (x0 + f * (x1 - x0)), y - (y0 + f * (y1 - y0))))
    else:
        d01 = sea.distance(lat0, lon0, lat1, lon1)
        if not np.isfinite(d0 + d1 + d01):
            dev = np.inf
        else:
            along = d0 - f * (d0 + d1)
            excess = max(d0 + d1 - d01, 0.0)
            cross = np.sqrt(2 * excess * d0 * d1 / max(d0 + d1, 1.0))
            dev = float(np.hypot(along, cross))
    return {"d0": d0, "d1": d1, "d01": d01, "tau0": tau0, "tau1": tau1, "dev": dev}


def steady_scale(p: KernelParams, tau0, tau1, d01, sog0_kn, sog1_kn):
    """Spread (m) of the steady component."""
    tau0, tau1 = np.asarray(tau0, float), np.asarray(tau1, float)
    h = tau0 * tau1 / (tau0 + tau1)  # "bridge time": small near either end of the gap
    v_impl = np.asarray(d01, float) / (tau0 + tau1)
    v_ends = np.nanmean(np.vstack([np.nan_to_num(sog0_kn, nan=0.0), np.nan_to_num(sog1_kn, nan=0.0)]), axis=0) * geo.KNOT
    return np.sqrt(p.c0**2 + (p.c1 * v_impl * h) ** 2 + (p.c2 * v_ends * h) ** 2)


def t2_density(r, s, nu):
    """Isotropic 2-D Student-t density per unit area at radius r, scale s."""
    return (1.0 / (2 * np.pi * s**2)) * (1 + (r / s) ** 2 / nu) ** (-(nu + 2) / 2)


def reach_area(vmax_ms, tau0, tau1):
    """Rough area (m^2) a vessel could be in: a disc limited by the nearer end of the gap."""
    r = np.maximum(np.asarray(vmax_ms) * np.minimum(tau0, tau1), 500.0)
    return np.pi * r**2


def position_density(p: KernelParams, dev, tau0, tau1, d01, sog0_kn, sog1_kn, vmax_ms):
    """Likelihood (per m^2) of the detection position for one silent vessel."""
    s = steady_scale(p, tau0, tau1, d01, sog0_kn, sog1_kn)
    steady = t2_density(np.asarray(dev, float), s, p.nu)
    wander = 1.0 / reach_area(vmax_ms, tau0, tau1)
    return (1 - p.eps) * steady + p.eps * wander


def feasible(d0, d1, tau0, tau1, vmax_ms, slack=SPEED_SLACK_M):
    return (np.asarray(d0) <= vmax_ms * tau0 + slack) & (np.asarray(d1) <= vmax_ms * tau1 + slack)


def candidates_for(det_lat, det_lon, det_t, gaps: pd.DataFrame, vmax_kn: np.ndarray, sea: SeaGrid,
                   geom: SceneGeometry | None = None) -> pd.DataFrame:
    """Silent vessels that could physically be this detection, with bridge geometry.

    gaps has one row per silent vessel (mmsi, t0, lat0, lon0, sog0, t1, lat1,
    lon1, sog1). If geom is given, the detection is first moved back along
    track by the azimuth shift the vessel's implied velocity would cause.
    """
    g = gaps
    tau0, tau1 = det_t - g["t0"].to_numpy(), g["t1"].to_numpy() - det_t
    vmax = np.asarray(vmax_kn, float) * geo.KNOT
    ok = (tau0 > 0) & (tau1 > 0) & (tau0 + tau1 <= MAX_GAP_S)
    e0 = geo.haversine_m(det_lat, det_lon, g["lat0"].to_numpy(), g["lon0"].to_numpy())
    e1 = geo.haversine_m(det_lat, det_lon, g["lat1"].to_numpy(), g["lon1"].to_numpy())
    # straight-line distance never exceeds sea distance, so this prefilter is safe.
    # 1.5 km extra covers the largest plausible azimuth shift.
    ok &= feasible(e0, e1, tau0, tau1, vmax, SPEED_SLACK_M + 1500.0)
    rows = []
    for i in np.nonzero(ok)[0]:
        r = g.iloc[i]
        lat, lon, shift = det_lat, det_lon, 0.0
        if geom is not None:
            lat, lon, shift = unshift(geom, det_lat, det_lon, r["lat0"], r["lon0"], r["lat1"], r["lon1"], e0[i], e1[i], tau0[i] + tau1[i])
        b = bridge_geometry(sea, r["lat0"], r["lon0"], r["t0"], r["lat1"], r["lon1"], r["t1"], lat, lon, det_t)
        if not np.isfinite(b["dev"]) or not feasible(b["d0"], b["d1"], b["tau0"], b["tau1"], vmax[i]):
            continue
        # distance to the straight-line interpolated position: used by the baseline only
        f = b["tau0"] / (b["tau0"] + b["tau1"])
        lin = geo.haversine_m(det_lat, det_lon, r["lat0"] + f * (r["lat1"] - r["lat0"]), r["lon0"] + f * (r["lon1"] - r["lon0"]))
        rows.append({"mmsi": int(r["mmsi"]), **b, "sog0": r["sog0"], "sog1": r["sog1"], "vmax_ms": vmax[i],
                     "az_shift_m": shift, "lin_dist": float(lin), "lat_adj": lat, "lon_adj": lon})
    cols = ["mmsi", "d0", "d1", "d01", "tau0", "tau1", "dev", "sog0", "sog1", "vmax_ms", "az_shift_m", "lin_dist", "lat_adj", "lon_adj"]
    return pd.DataFrame(rows, columns=cols)


def unshift(geom: SceneGeometry, lat, lon, lat0, lon0, lat1, lon1, e0, e1, tau):
    """Undo the azimuth shift a vessel sailing p0 -> p1 would have had in the image.

    Speed is taken as (path through the detection) / gap time, direction as
    p0 -> p1. Vessels that did not move net get no correction.
    """
    de, dn = geo.to_local_m(lat1, lon1, lat0, lon0)
    d01 = float(np.hypot(de, dn))
    if d01 < 500.0:
        return lat, lon, 0.0
    speed = (e0 + e1) / tau
    ve, vn = speed * de / d01, speed * dn / d01
    row, col = geom.to_rowcol(lat, lon)
    (ae, an), (re_, rn) = geom.axes(row, col)
    shift = float(geo.azimuth_shift_m(ve, vn, re_[0], rn[0], geom.incidence(row, col)[0], geom.slant_range(row, col)[0], geom.platform_speed))
    lat_t = lat - np.degrees(shift * an[0] / geo.R_EARTH)
    lon_t = lon - np.degrees(shift * ae[0] / (geo.R_EARTH * np.cos(np.radians(lat))))
    return float(lat_t), float(lon_t), shift
