"""Per-scene processing: radar detections, AIS matching, unmatched detections."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from . import ais, detect, geo, match, radar
from .landmask import LandMask
from .scene import SceneGeometry, load_geometry, short_id

RAW = Path("data/s1")
OUT = Path("data/scenes")
CHIP = 48  # half-size of saved image crops, in 20 m pixels (about 1.9 km across)
# Azimuth ambiguity distance for IW: lambda * R * PRF / (2 V) is 4.4 to 6.1 km
AMBIGUITY_PX = (200.0, 325.0)


def detect_scene(item: dict, keep_arrays: bool = False, land: LandMask | None = None) -> Path:
    """Download one scene at 20 m, detect bright objects at sea, save detections and crops."""
    sid = short_id(item["id"])
    out = OUT / sid
    if (out / "detections.parquet").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    raw = radar.fetch20(item, RAW)
    geom = load_geometry(raw)
    vv, vh = np.load(raw / "vv20.npy"), np.load(raw / "vh20.npy")
    land = land or LandMask.load()
    sea = radar.sea_mask(geom, vv.shape, land, valid=(vv > 0) & (vh > 0))
    p = detect.DetectParams()
    rvv = detect.cfar_ratio(vv.astype(np.float32) ** 2, sea, p)
    det = detect.detect(None, sea, p, ratio=rvv)
    del rvv
    rvh = detect.cfar_ratio(vh.astype(np.float32) ** 2, sea, p)
    rvh_max = ndi.maximum_filter(rvh, size=7)
    ri = np.clip(det["row"].round().astype(int), 0, vv.shape[0] - 1)
    ci = np.clip(det["col"].round().astype(int), 0, vv.shape[1] - 1)
    det["peak_vh"] = rvh_max[ri, ci]
    del rvh, rvh_max
    det = det.rename(columns={"peak": "peak_vv"})
    # native-pixel coordinates of the 20 m pixel centre
    nrow, ncol = det["row"].to_numpy() * 2 + 0.5, det["col"].to_numpy() * 2 + 0.5
    det["lat"], det["lon"] = geom.to_latlon(nrow, ncol)
    det["t"] = geom.time_at(nrow)
    det["inc"] = geom.incidence(nrow, ncol)
    det["ambiguity"] = detect.flag_azimuth_ambiguities(det, AMBIGUITY_PX)
    det.insert(0, "scene", sid)
    det.insert(1, "det_id", np.arange(len(det)))

    chips = np.zeros((len(det), 2, 2 * CHIP, 2 * CHIP), np.uint16)
    pv, ph = np.pad(vv, CHIP), np.pad(vh, CHIP)
    for k, (r, c) in enumerate(zip(ri, ci)):
        chips[k, 0] = pv[r: r + 2 * CHIP, c: c + 2 * CHIP]
        chips[k, 1] = ph[r: r + 2 * CHIP, c: c + 2 * CHIP]
    np.savez_compressed(out / "chips.npz", chips=chips)
    lw = np.array([detect.measure_chip(ch[0]) for ch in chips]).reshape(-1, 3)
    det["len_vv"], det["wid_vv"], det["blob_px"] = lw[:, 0], lw[:, 1], lw[:, 2]
    # small quicklook of the whole scene for maps and checks
    np.save(out / "quicklook.npy", vv[::16, ::16])
    np.save(out / "sea16.npy", sea[::16, ::16])
    meta = {
        "scene": sid, "item_id": item["id"], "t_mid": geom.t_mid, "ascending": geom.ascending,
        "platform": item["properties"]["platform"], "relative_orbit": item["properties"]["sat:relative_orbit"],
        "footprint": geom.footprint().round(5).tolist(), "n_detections": int(len(det)), "shape20": list(vv.shape),
    }
    (out / "meta.json").write_text(json.dumps(meta))
    det.to_parquet(out / "detections.parquet")
    if not keep_arrays:
        for f in ("vv20.npy", "vh20.npy"):
            (raw / f).unlink(missing_ok=True)
    return out


def load_scene(sid: str):
    d = OUT / sid
    det = pd.read_parquet(d / "detections.parquet")
    meta = json.loads((d / "meta.json").read_text())
    geom = load_geometry(RAW / sid)
    return det, meta, geom


def load_tracks(t_mid: float, before: int = 1, after: int = 1):
    """Cleaned AIS tracks and static data for the days around a scene."""
    days = ais.days_around(t_mid, before, after)
    df = ais.load_positions(days)
    df, shared = ais.clean(df)
    df = df[~df["mmsi"].isin(shared)]
    return ais.Tracks.from_frame(df), ais.load_static(days), shared


def match_detections(det: pd.DataFrame, geom: SceneGeometry, tracks: ais.Tracks, static: pd.DataFrame,
                     bias: tuple[float, float] | None = None):
    """Match detections to broadcasting vessels. Returns (det with match columns, present, gaps, bias)."""
    present, gaps = match.ais_at_image_time(tracks, geom, static)
    pairs, bias = match.match_scene(det, present, geom, bias=bias)
    det = det.copy()
    det["lat_adj"], det["lon_adj"] = match.shift_latlon(geom, det["lat"].to_numpy(), det["lon"].to_numpy(), -bias[0], -bias[1])
    det["mmsi"] = -1
    det["match_dist_m"] = np.nan
    det["ais_length"] = np.nan
    det["rg_raw"] = np.nan  # detection minus prediction before the scene offset is removed
    det["az_raw"] = np.nan
    det["ais_sog"] = np.nan
    idx = det.index.to_numpy()[pairs["det"].to_numpy()]
    det.loc[idx, "rg_raw"] = pairs["res_range_m"].to_numpy() + bias[0]
    det.loc[idx, "az_raw"] = pairs["res_az_m"].to_numpy() + bias[1]
    det.loc[idx, "ais_sog"] = present["sog"].to_numpy()[pairs["ais"].to_numpy()]
    det.loc[idx, "mmsi"] = present["mmsi"].to_numpy()[pairs["ais"].to_numpy()]
    det.loc[idx, "match_dist_m"] = pairs["dist_m"].to_numpy()
    det.loc[idx, "ais_length"] = present["length"].to_numpy()[pairs["ais"].to_numpy()]
    present = present.copy()
    present["det_id"] = -1
    present.loc[present.index[pairs["ais"].to_numpy()], "det_id"] = det["det_id"].to_numpy()[pairs["det"].to_numpy()]
    det["near_ais_m"] = distance_to_ais_wakes(det, present)
    return det, present, gaps, bias


def distance_to_ais_wakes(det: pd.DataFrame, present: pd.DataFrame, n: int = 9) -> np.ndarray:
    """Distance from each detection to the nearest broadcasting vessel's true-to-imaged segment.

    A moving ship's hull is imaged displaced from its true position; its wake
    stays at the true position, and bright sidelobes surround the hull. An
    unmatched blob near either is most likely part of that ship.
    """
    if len(present) == 0 or len(det) == 0:
        return np.full(len(det), np.inf)
    lat0, lon0 = det["lat_adj"].mean(), det["lon_adj"].mean()
    dx, dy = geo.to_local_m(det["lat_adj"].to_numpy(), det["lon_adj"].to_numpy(), lat0, lon0)
    ax, ay = geo.to_local_m(present["lat_c"].to_numpy(), present["lon_c"].to_numpy(), lat0, lon0)
    bx, by = geo.to_local_m(present["lat_img"].to_numpy(), present["lon_img"].to_numpy(), lat0, lon0)
    best = np.full(len(det), np.inf)
    own = present["det_id"].to_numpy()
    ids = det["det_id"].to_numpy()
    for f in np.linspace(0, 1, n):
        px, py = ax + f * (bx - ax), ay + f * (by - ay)
        d = np.hypot(dx[:, None] - px[None, :], dy[:, None] - py[None, :])
        d[ids[:, None] == own[None, :]] = np.inf  # a detection is not "near" the vessel it was matched to
        best = np.minimum(best, d.min(axis=1))
    return best
