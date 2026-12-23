"""Find large radar detections not matched to AIS, and rank silent vessels for each.

Public output (data/ghosts_public.json, later copied into the site) carries no
vessel identity: candidates are "A", "B", ... with a ship type, a rounded
length and a probability. Identities go to private/identities.json, which is
gitignored.

Usage: uv run python scripts/find_ghosts.py
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ghostships import config, coverage, geo, identify, persistence, pipeline
from ghostships.routing import SeaGrid

cfg = json.loads(Path("scenes.json").read_text())
sea = SeaGrid.load()
models = identify.Models.load()
cov = coverage.Coverage.load()
allv = pd.read_parquet("data/all_detections.parquet")
allv["len_cal"] = models.length_cal(allv["len_vv"])
allv["d_fixed"] = persistence.distance_to_fixed(allv)

aton = pd.concat([pd.read_parquet(f) for f in sorted(Path("data/ais").glob("aton-*.parquet"))]).drop_duplicates("MMSI")
aton = aton[aton["Latitude"].between(50, 62)]


def near_aton(lat, lon):
    if len(aton) == 0:
        return np.inf
    return float(geo.haversine_m(lat, lon, aton["Latitude"].to_numpy(), aton["Longitude"].to_numpy()).min())


def clip_route(pts, lat, lon, end_lat, end_lon, radius_m=12_000, keep_off_m=2_000):
    """Shorten and round a route so it shows direction of travel near the detection
    without publishing the vessel's last or next AIS position."""
    pts = np.asarray(pts, float)
    # a clear straight leg comes back as just its two ends: fill it in every 400 m or so
    seg = geo.haversine_m(pts[:-1, 0], pts[:-1, 1], pts[1:, 0], pts[1:, 1]) if len(pts) > 1 else np.array([])
    dense = [pts[:1]]
    for a, b, m in zip(pts[:-1], pts[1:], seg):
        n = max(int(np.ceil(m / 400.0)), 1)
        dense.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    pts = np.vstack(dense)
    d_det = geo.haversine_m(lat, lon, pts[:, 0], pts[:, 1])
    d_end = geo.haversine_m(end_lat, end_lon, pts[:, 0], pts[:, 1])
    keep = (d_det <= radius_m) & (d_end >= keep_off_m)
    out = [[round(float(a), 3), round(float(b), 3)] for a, b in pts[keep]]
    dedup = [p for i, p in enumerate(out) if i == 0 or p != out[i - 1]]
    return dedup[::max(1, len(dedup) // 25)]


def describe_type(t):
    t = str(t)
    return "type not reported" if t in ("Undefined", "nan", "None", "Other", "") else t.lower()


public, private, funnel = [], {}, []
for sid in cfg["tune"] + cfg["test"]:
    d = allv[allv["scene"] == sid]
    if len(d) == 0:
        continue
    _, meta, geom = pipeline.load_scene(sid)
    un = d[d["mmsi"] < 0]
    steps = {"scene": sid, "detections": int(len(d)), "matched_to_ais": int((d["mmsi"] > 0).sum()), "unmatched": int(len(un))}
    un = un[un["len_cal"] >= config.MIN_LEN_CAL]
    steps["large"] = int(len(un))
    un = un[~un["fixed"] & (un["n_hits"] == 0)]
    steps["not_seen_on_other_dates"] = int(len(un))
    un = un[un["n_cover"] >= config.MIN_OTHER_PASSES]
    steps["enough_other_passes"] = int(len(un))
    un = un[un["d_fixed"] > config.MIN_DIST_TO_FIXED_M]
    steps["not_beside_fixed_object"] = int(len(un))
    un = un[~un["ambiguity"] & (un["peak_vh"] >= 8)]
    steps["not_radar_artefact"] = int(len(un))
    un = un[un["near_ais_m"] > config.MIN_DIST_TO_AIS_M]
    steps["clear_of_ais_ships"] = int(len(un))
    un = un[cov.good(un["lat_adj"], un["lon_adj"], config.MIN_COVERAGE, config.MIN_COVERAGE_HOURS)]
    steps["good_ais_coverage"] = int(len(un))
    un = un[[near_aton(a, b) > 200 for a, b in zip(un["lat_adj"], un["lon_adj"])]] if len(un) else un
    steps["final"] = int(len(un))
    funnel.append(steps)
    print(steps, flush=True)
    if len(un) == 0:
        continue
    tracks, static, _ = pipeline.load_tracks(meta["t_mid"])
    gaps = pd.read_parquet(pipeline.OUT / sid / "gaps.parquet")
    tables = identify.score_ghosts(un, gaps, tracks, static, sea, geom, models)
    for (_, g), tab in zip(un.iterrows(), tables):
        gid = f"{sid[4:12]}-{int(g['det_id']):04d}"
        q, hours = cov.at(g["lat_adj"], g["lon_adj"])
        entry = {
            "id": gid, "scene": sid, "time_utc": datetime.fromtimestamp(g["t"], timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "lat": round(float(g["lat_adj"]), 4), "lon": round(float(g["lon_adj"]), 4),
            "length_m": int(round(g["len_cal"] / 10) * 10), "length_err_m": int(round(models.length_sigma(g["len_cal"]) / 5) * 5),
            "other_passes": int(g["n_cover"]), "coverage": round(float(q), 2), "det_id": int(g["det_id"]),
            "n_feasible": int((tab["mmsi"] >= 0).sum()), "candidates": [],
            "p_none": round(float(tab.loc[tab["mmsi"] == -1, "prob"].sum()), 3),
        }
        priv = []
        shown = tab[(tab["mmsi"] >= 0) & (tab["prob"] >= 0.01)].head(5)
        for k, (_, c) in enumerate(shown.iterrows()):
            label = "ABCDE"[k]
            st = static.loc[int(c["mmsi"])] if int(c["mmsi"]) in static.index else None
            gp = gaps[gaps["mmsi"] == int(c["mmsi"])].iloc[0]
            leg0 = sea.route(gp["lat0"], gp["lon0"], c["lat_adj"], c["lon_adj"])
            leg1 = sea.route(c["lat_adj"], c["lon_adj"], gp["lat1"], gp["lon1"])
            gap_h = (c["tau0"] + c["tau1"]) / 3600
            entry["candidates"].append({
                "label": label, "type": describe_type(c["ship_type"]),
                "length_m": None if not np.isfinite(c["ais_length"]) else int(round(c["ais_length"] / 10) * 10),
                "prob": round(float(c["prob"]), 3),
                "silent_h": round(gap_h, 1) if gap_h < 3 else int(round(gap_h)),
                "speed_kn": int(round((c["d0"] + c["d1"]) / (c["tau0"] + c["tau1"]) / geo.KNOT)),
                "route_in": clip_route(leg0, g["lat_adj"], g["lon_adj"], gp["lat0"], gp["lon0"]),
                "route_out": clip_route(leg1, g["lat_adj"], g["lon_adj"], gp["lat1"], gp["lon1"]),
            })
            priv.append({
                "label": label, "mmsi": int(c["mmsi"]), "prob": float(c["prob"]),
                "name": None if st is None else str(st["name"]), "imo": None if st is None else str(st["imo"]),
                "callsign": None if st is None else str(st["callsign"]), "ais_length": None if st is None else float(st["length"]),
                "ship_type": str(c["ship_type"]),
                "last_fix_utc": datetime.fromtimestamp(gp["t0"], timezone.utc).isoformat(), "last_fix": [float(gp["lat0"]), float(gp["lon0"])],
                "next_fix_utc": datetime.fromtimestamp(gp["t1"], timezone.utc).isoformat(), "next_fix": [float(gp["lat1"]), float(gp["lon1"])],
                "deviation_m": float(c["dev"]), "len_ratio": float(c["len_ratio"]),
            })
        public.append(entry)
        private[gid] = {"scene": sid, "det_id": int(g["det_id"]), "lat": float(g["lat_adj"]), "lon": float(g["lon_adj"]),
                        "time_utc": entry["time_utc"], "length_m": float(g["len_cal"]), "p_none": entry["p_none"], "candidates": priv}

Path("data/ghosts_public.json").write_text(json.dumps({"ghosts": public, "funnel": funnel}, indent=1))
Path("private").mkdir(exist_ok=True)
Path("private/identities.json").write_text(json.dumps(private, indent=1))
print(len(public), "unmatched large detections;", sum(1 for g in public if g["candidates"]), "with at least one candidate")
