"""Match detections to AIS for every tune/test scene, then flag objects that persist across dates.

Writes data/scenes/<scene>/{matched,present,gaps}.parquet and data/all_detections.parquet.
Usage: uv run python scripts/match_scenes.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ghostships import match, persistence, pipeline

cfg = json.loads(Path("scenes.json").read_text())
role = {s: r for r in ("tune", "test", "persist") for s in cfg[r]}
frames, geoms, t_mid, biases = [], {}, {}, []
for sid, r in role.items():
    if not (pipeline.OUT / sid / "detections.parquet").exists():
        print("missing", sid)
        continue
    det, meta, geom = pipeline.load_scene(sid)
    geoms[sid], t_mid[sid] = geom, meta["t_mid"]
    if r != "persist":
        tracks, static, shared = pipeline.load_tracks(meta["t_mid"])
        det, present, gaps, bias = pipeline.match_detections(det, geom, tracks, static)
        present.to_parquet(pipeline.OUT / sid / "present.parquet")
        gaps.to_parquet(pipeline.OUT / sid / "gaps.parquet")
        biases.append(bias)
        n = int((det["mmsi"] > 0).sum())
        print(f"{sid} {r}: {len(det)} detections, {n} matched, offset range {bias[0]:.0f} m azimuth {bias[1]:.0f} m", flush=True)
    det["role"] = r
    frames.append(det)

mean_bias = tuple(np.mean(biases, axis=0)) if biases else (0.0, 0.0)
for det in frames:
    if "lat_adj" not in det:
        g = geoms[det["scene"].iloc[0]]
        det["lat_adj"], det["lon_adj"] = match.shift_latlon(g, det["lat"].to_numpy(), det["lon"].to_numpy(), -mean_bias[0], -mean_bias[1])
        det["mmsi"] = -1
allv = pd.concat(frames, ignore_index=True)
allv = persistence.add_persistence(allv, geoms, t_mid)
allv["fixed"] = persistence.is_fixed(allv["n_cover"], allv["n_hits"])
allv.to_parquet("data/all_detections.parquet")
for sid, d in allv.groupby("scene"):
    d.to_parquet(pipeline.OUT / sid / "matched.parquet")
print("total detections", len(allv), "fixed", int(allv["fixed"].sum()), "mean offset", np.round(mean_bias, 1))
