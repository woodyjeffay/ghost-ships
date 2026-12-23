"""Held-out hide-and-seek validation on the test scenes. Writes results/validation.json.

Parameters come from models.json (fitted on tuning scenes and days only).
Usage: uv run python scripts/validate.py
"""
import json
import sys
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ghostships import config, identify, pipeline, validate
from ghostships.routing import SeaGrid

rng = np.random.default_rng(config.SEED_TEST)
cfg = json.loads(Path("scenes.json").read_text())
sea = SeaGrid.load()
models = identify.Models.load()
w_bins = np.array(models.notes["gap_bin_share"])
w_bins = w_bins / w_bins.sum()
t0 = time.time()

PREP = Path("data/test_prepared.pkl")
if PREP.exists() and "--fresh" not in sys.argv:
    prepared, prepared_noshift, per_scene = pickle.loads(PREP.read_bytes())  # reuse (pass --fresh to redraw)
else:
    prepared, prepared_noshift, per_scene = [], [], []
    for s in cfg["test"]:
        if not (pipeline.OUT / s / "matched.parquet").exists():
            print("missing", s)
            continue
        _, meta, geom = pipeline.load_scene(s)
        d = pd.read_parquet(pipeline.OUT / s / "matched.parquet")
        tr, st, _ = pipeline.load_tracks(meta["t_mid"])
        ships = validate.eligible_ships(d, config.MIN_LEN_CAL, models)
        groups = validate.plan_cases(ships, tr, meta["t_mid"], rng, models.gap_quantiles, config.GROUP_SIZE, config.ABSENT_FRAC)
        for g in groups:
            prepared.append(validate.prepare_group(g, d, tr, st, sea, geom))
            prepared_noshift.append(validate.prepare_group(g, d, tr, st, sea, geom, use_shift=False))
        per_scene.append({"scene": s, "ships": int(len(ships)), "cases": int(sum(len(g) for g in groups))})
        print(f"{s}: {len(ships)} ships, {len(groups)} rounds, {round(time.time() - t0)} s", flush=True)
    PREP.write_bytes(pickle.dumps((prepared, prepared_noshift, per_scene)))


def run(prep, **kw):
    return pd.DataFrame([r for g, tabs in prep for r in validate.score_group(g, tabs, models, **kw)])


res = run(prepared)
res.to_parquet("data/validation_cases.parquet")
summary = validate.summarise(res, w_bins)

# paired bootstrap for the top-1 difference (model minus baseline), reweighted to real gap lengths
boot = np.random.default_rng(1)
w_case = np.array([w_bins[b] / max((res["gap_bin"] == b).sum(), 1) for b in res["gap_bin"]])
w_case = w_case / w_case.sum()
diff = res["model_top1"].to_numpy(float) - res["base_top1"].to_numpy(float)
m1 = res["model_top1"].to_numpy(float)
b1 = res["base_top1"].to_numpy(float)
n = len(res)
draws = np.array([boot.choice(n, n, p=None) for _ in range(4000)])
wd = w_case[draws]
wd = wd / wd.sum(axis=1, keepdims=True)
ci = lambda v: [float(x) for x in np.quantile((wd * v[draws]).sum(axis=1), [0.025, 0.975])]
c1 = res["basec_top1"].to_numpy(float)
summary["ci95"] = {"model_top1": ci(m1), "base_top1": ci(b1), "basec_top1": ci(c1), "top1_difference": ci(diff),
                   "top1_difference_vs_cutoff_baseline": ci(m1 - c1)}
summary["top1_difference"] = float((w_case * diff).sum())
summary["top1_difference_vs_cutoff_baseline"] = float((w_case * (m1 - c1)).sum())
summary["baseline_cutoff_m"] = models.baseline_cutoff_m

summary["ablations"] = {
    "no_length": validate.summarise(run(prepared, use_length=False), w_bins),
    "no_joint_assignment": validate.summarise(run(prepared, joint=False), w_bins),
    "no_azimuth_shift_correction": validate.summarise(run(prepared_noshift), w_bins),
}
for k, v in summary["ablations"].items():
    summary["ablations"][k] = {kk: v[kk] for kk in ("model_top1", "model_top3", "ece", "mean_log_p_truth")}
summary["per_scene"] = per_scene
summary["gap_bin_weights"] = [float(x) for x in w_bins]
summary["moving_share"] = float((res["ais_sog"] > 1).mean())
summary["median_candidates"] = float(res["n_candidates"].median())
summary["test_scenes"] = cfg["test"]
summary["settings"] = {"group_size": config.GROUP_SIZE, "absent_frac": config.ABSENT_FRAC, "seed": config.SEED_TEST,
                       "min_len_cal": config.MIN_LEN_CAL}
Path("results").mkdir(exist_ok=True)
Path("results/validation.json").write_text(json.dumps(summary, indent=1))
print(json.dumps({k: summary[k] for k in ("n_cases", "n_present", "n_absent", "model_top1", "model_top3", "base_top1", "base_top3", "basec_top1", "basec_top3", "baseline_cutoff_m", "top1_difference_vs_cutoff_baseline",
                                          "ci95", "present_only", "absent_only", "by_gap", "calibration", "ece", "ablations")}, indent=1))
