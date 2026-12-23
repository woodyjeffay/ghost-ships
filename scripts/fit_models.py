"""Fit every model parameter on tuning data only, and write models.json.

  1. AIS coverage map (all days; used only to decide where a detection may be
     called "not matched to AIS", not in validation scoring).
  2. Real gap-length distribution (tuning days).
  3. Position kernel: how far vessels stray from the steady path across a gap
     (tuning days, AIS only: hide a stretch of a real track, compare).
  4. Radar length calibration, its error, detection probability vs length
     (tuning scenes).
  5. Position floor c0 and the "none of these" density, by hide-and-seek on
     tuning scenes.

Usage: uv run python scripts/fit_models.py
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ghostships import ais, config, coverage, gapmodel, geo, identify, pipeline, validate
from ghostships.gapmodel import KernelParams
from ghostships.routing import SeaGrid

rng = np.random.default_rng(config.SEED_TUNE)
rng_cases = np.random.default_rng(config.SEED_TUNE + 1)  # separate stream, so cached stages do not shift it
cfg = json.loads(Path("scenes.json").read_text())
cfg["tune"] = [s for s in cfg["tune"] if (pipeline.OUT / s / "matched.parquet").exists()]
sea = SeaGrid.load()
models = identify.Models()
t00 = time.time()

# 1. coverage -------------------------------------------------------------------
if not coverage.PATH.exists() or "--coverage" in sys.argv:
    cov = None
    for day in config.ALL_DAYS:
        if not (ais.AIS_DIR / f"pos-{day}.parquet").exists():
            print("WARNING: no AIS for", day, "- coverage map is incomplete", flush=True)
            continue
        df, _ = ais.clean(ais.load_positions([day]))
        cov = coverage.accumulate(df, cov)
    cov.save()
    print("coverage done", round(time.time() - t00), "s", flush=True)

# 2 + 3. gaps and kernel from tuning-day AIS ---------------------------------------
df = ais.load_positions(config.TUNE_DAYS)
df, shared = ais.clean(df)
df = df[~df["mmsi"].isin(shared)].reset_index(drop=True)
static = ais.load_static(config.TUNE_DAYS)
tracks = ais.Tracks.from_frame(df)
big = static.index[static["length"] >= 50].to_numpy()

m, ts, sog = tracks.mmsi, tracks.ts, np.nan_to_num(tracks.sog)
same = m[1:] == m[:-1]
dt = (ts[1:] - ts[:-1]).astype(float)
moving = (sog[:-1] > 1) | (sog[1:] > 1)
is_big = np.isin(m[:-1], big)
real_gaps = dt[same & moving & is_big & (dt > 600) & (dt <= 24 * 3600)]
models.gap_quantiles = [float(x) for x in np.quantile(real_gaps, np.linspace(0.0005, 0.9995, 1000))]
bin_share = [float(((real_gaps >= lo) & (real_gaps < hi)).mean()) for lo, hi in validate.GAP_BINS]
print("real gaps (moving, >=50 m):", len(real_gaps), "bin shares", np.round(bin_share, 3), flush=True)

SAMPLES = Path("data/kernel_samples.parquet")
if SAMPLES.exists() and "--fresh" not in sys.argv:
    S = pd.read_parquet(SAMPLES)  # reuse (pass --fresh to redraw)
else:
    # sample bridges: hide a stretch of a real track and see where the ship actually was
    N = 6000
    rows_big = np.nonzero(np.isin(m, big))[0]
    samples = []
    tries = 0
    while len(samples) < N and tries < 20 * N:
        tries += 1
        i = int(rng.choice(rows_big))
        k = np.searchsorted(tracks.vessels, m[i])
        a, b = tracks.start[k], tracks.start[k + 1]
        if i == a or i == b - 1 or ts[i + 1] - ts[i - 1] > 600:
            continue  # the vessel must be broadcasting around the test time
        G = validate.sample_gap(rng, models.gap_quantiles, int(rng.integers(len(validate.GAP_BINS))))
        u = rng.uniform(0.05, 0.95)
        lo, hi = ts[i] - u * G, ts[i] + (1 - u) * G
        i0 = a + np.searchsorted(ts[a:b], lo, side="right") - 1
        i1 = a + np.searchsorted(ts[a:b], hi, side="left")
        if i0 < a or i1 >= b or ts[i1] - ts[i0] > 24 * 3600:
            continue
        bg = gapmodel.bridge_geometry(sea, tracks.lat[i0], tracks.lon[i0], ts[i0], tracks.lat[i1], tracks.lon[i1], ts[i1],
                                      tracks.lat[i], tracks.lon[i], ts[i])
        if not np.isfinite(bg["dev"]):
            continue
        s_out = np.concatenate([tracks.sog[a:i0 + 1], tracks.sog[i1:b]])
        s_out = s_out[np.isfinite(s_out) & (s_out < 60)]
        vmax = np.clip(1.25 * (np.quantile(s_out, 0.995) if len(s_out) else 0) + 2, gapmodel.MIN_VMAX_KN, gapmodel.MAX_VMAX_KN) * geo.KNOT
        samples.append({**bg, "sog0": tracks.sog[i0], "sog1": tracks.sog[i1], "vmax_ms": vmax, "sog_true": tracks.sog[i]})
    S = pd.DataFrame(samples)
    S.to_parquet(SAMPLES)
feas = gapmodel.feasible(S["d0"], S["d1"], S["tau0"], S["tau1"], S["vmax_ms"])
print(f"kernel samples {len(S)}; truly-visited points passing the speed test: {feas.mean():.3f}", flush=True)


# The floor c0 is held at 100 m here: AIS-to-AIS deviations of stationary vessels are a
# few metres, far below what radar positions can resolve. c0 is fitted on radar cases in step 5.
C0_FIXED = 100.0


def nll(theta):
    p = KernelParams(c0=C0_FIXED, c1=float(np.exp(theta[0])), p=float(theta[1]), nu=float(0.3 + np.exp(theta[2])))
    d = gapmodel.position_density(p, S["dev"].to_numpy(), S["tau0"].to_numpy(), S["tau1"].to_numpy(), S["d01"].to_numpy(),
                                  S["sog0"].to_numpy(), S["sog1"].to_numpy())
    return -np.log(np.maximum(d, 1e-300)).mean()


best = None
for start in ([-3.0, 0.8, 0.0], [-2.0, 0.5, -1.0], [-4.0, 1.0, 0.5]):
    r = minimize(nll, start, method="Nelder-Mead", options={"maxiter": 6000, "xatol": 1e-5, "fatol": 1e-8})
    if best is None or r.fun < best.fun:
        best = r
th = best.x
k_ais = KernelParams(c0=C0_FIXED, c1=float(np.exp(th[0])), p=float(th[1]), nu=float(0.3 + np.exp(th[2])))
print("kernel (AIS only):", k_ais, "nll", round(best.fun, 4), flush=True)
del df

# 4. radar length and detection probability from tuning scenes ------------------------
det = pd.concat([pd.read_parquet(pipeline.OUT / s / "matched.parquet") for s in cfg["tune"]], ignore_index=True)
mt = det[(det["mmsi"] > 0) & det["ais_length"].notna() & det["len_vv"].notna() & (det["match_dist_m"] <= 100)]
x, y = mt["len_vv"].to_numpy(), mt["ais_length"].to_numpy()
keep = np.ones(len(x), bool)
for _ in range(3):  # trimmed least squares: AIS dimensions are sometimes plain wrong
    A = np.column_stack([np.ones(keep.sum()), x[keep]])
    coef = np.linalg.lstsq(A, y[keep], rcond=None)[0]
    res = y - (coef[0] + coef[1] * x)
    keep = np.abs(res) < 3 * res[keep].std()
models.len_a, models.len_b = float(coef[0]), float(coef[1])
res_k = res[keep]
sa = np.linalg.lstsq(np.column_stack([np.ones(keep.sum()), y[keep]]), np.abs(res_k) * 1.2533, rcond=None)[0]
models.len_sigma_a, models.len_sigma_b = float(max(sa[0], 10.0)), float(max(sa[1], 0.0))
print(f"length: L = {coef[0]:.1f} + {coef[1]:.3f} x radar; residual sd {res_k.std():.1f} m (n={keep.sum()}, {len(x) - keep.sum()} trimmed);"
      f" sigma = {models.len_sigma_a:.1f} + {models.len_sigma_b:.3f} L", flush=True)

# detection probability: of broadcasting vessels in open water, which became a large detection?
rows = []
for s in cfg["tune"]:
    pr = pd.read_parquet(pipeline.OUT / s / "present.parquet")
    d = pd.read_parquet(pipeline.OUT / s / "matched.parquet")
    _, meta, geom = pipeline.load_scene(s)
    sea16 = np.load(pipeline.OUT / s / "sea16.npy")
    r, c = geom.to_rowcol(pr["lat_img"].to_numpy(), pr["lon_img"].to_numpy())
    r16 = np.clip((r / 32).astype(int), 0, sea16.shape[0] - 1)
    c16 = np.clip((c / 32).astype(int), 0, sea16.shape[1] - 1)
    large = set(d.loc[(d["mmsi"] > 0) & (models.length_cal(d["len_vv"]) >= config.MIN_LEN_CAL), "mmsi"])
    rows.append(pd.DataFrame({"length": pr["length"], "at_sea": sea16[r16, c16], "large": pr["mmsi"].isin(large)}))
P = pd.concat(rows)
P = P[P["at_sea"] & P["length"].notna()]


def nll_pdet(th):
    p = 1 / (1 + np.exp(-(P["length"].to_numpy() - th[0]) / np.exp(th[1])))
    p = np.clip(p, 1e-6, 1 - 1e-6)
    z = P["large"].to_numpy()
    return -(z * np.log(p) + (1 - z) * np.log(1 - p)).mean()


r = minimize(nll_pdet, [60.0, np.log(15.0)], method="Nelder-Mead")
models.pdet_mid, models.pdet_scale = float(r.x[0]), float(np.exp(r.x[1]))
fl = mt.loc[models.length_cal(mt["len_vv"]) >= config.MIN_LEN_CAL, "ais_length"].to_numpy()
models.fleet_lengths = [float(v) for v in np.quantile(fl, np.linspace(0.01, 0.99, 99))]
print(f"p(detect as large): 50% at {models.pdet_mid:.0f} m, scale {models.pdet_scale:.1f} m (n={len(P)}, {int(P['large'].sum())} detected)", flush=True)

# 5. position floor and "none" density by hide-and-seek on tuning scenes -------------------
models.kernel = KernelParams(**k_ais.to_dict())
PREP = Path("data/tune_prepared.pkl")
if PREP.exists() and "--fresh" not in sys.argv:
    prepared = pickle.loads(PREP.read_bytes())  # reuse (pass --fresh to redraw)
else:
    prepared = []
    for s in cfg["tune"]:
        d, meta, geom = pipeline.load_scene(s)
        d = pd.read_parquet(pipeline.OUT / s / "matched.parquet")
        tr, st, _ = pipeline.load_tracks(meta["t_mid"])
        ships = validate.eligible_ships(d, config.MIN_LEN_CAL, models)
        groups = validate.plan_cases(ships, tr, meta["t_mid"], rng_cases, models.gap_quantiles, config.GROUP_SIZE, config.ABSENT_FRAC)
        for g in groups:
            prepared.append(validate.prepare_group(g, d, tr, st, sea, geom))
        print(f"  tuning scene {s}: {len(ships)} ships, {len(groups)} rounds, {round(time.time() - t00)} s", flush=True)
    PREP.write_bytes(pickle.dumps(prepared))
n_cases = sum(len(g) for g, _ in prepared)
w_bins = np.array(bin_share) / np.sum(bin_share)


def objective(th):
    models.kernel.c0 = float(np.exp(th[0]))
    models.kernel.null_density = float(np.exp(th[1]))
    res = pd.DataFrame([r for g, tabs in prepared for r in validate.score_group(g, tabs, models)])
    lp = np.log(np.clip(res["p_truth"], 1e-6, 1))
    # weight gap-length bins by how often such gaps really occur
    return -sum(w * lp[res["gap_bin"] == b].mean() for b, w in enumerate(w_bins) if (res["gap_bin"] == b).any())


grid = [(c0, nd) for c0 in (5, 10, 20, 40, 80, 160, 320) for nd in 10.0 ** np.arange(-11.0, -7.4, 0.5)]
vals = [objective([np.log(c0), np.log(nd)]) for c0, nd in grid]
c0, nd = grid[int(np.argmin(vals))]
r = minimize(objective, [np.log(c0), np.log(nd)], method="Nelder-Mead", options={"maxiter": 120, "xatol": 0.03, "fatol": 1e-5})
models.kernel.c0, models.kernel.null_density = float(np.exp(r.x[0])), float(np.exp(r.x[1]))
res = pd.DataFrame([r_ for g, tabs in prepared for r_ in validate.score_group(g, tabs, models)])
# the stronger baseline's "none" distance: the cutoff that maximises its own top-1 on these tuning cases
wt = np.array([w_bins[b] / max((res["gap_bin"] == b).sum(), 1) for b in res["gap_bin"]])
d_near = res["base_dist"].fillna(np.inf).to_numpy()
absent, near_ok = res["truth_absent"].to_numpy(), res["base_nearest_is_truth"].to_numpy()
cuts = np.exp(np.linspace(np.log(30), np.log(50_000), 120))
score = [float((wt * np.where(d_near <= c, near_ok, absent)).sum()) for c in cuts]
models.baseline_cutoff_m = float(cuts[int(np.argmax(score))])
res = pd.DataFrame([r_ for g, tabs in prepared for r_ in validate.score_group(g, tabs, models)])
summ = validate.summarise(res, w_bins)
print(f"baseline 'none' cutoff = {models.baseline_cutoff_m:.0f} m (tuning top-1 {max(score) / wt.sum():.3f})")
print(f"tuning cases {n_cases}: c0 = {models.kernel.c0:.0f} m, none density = {models.kernel.null_density:.2e} per m^2")
print("tuning-set (in-sample) top-1 model", round(summ["model_top1"], 3), "baseline", round(summ["base_top1"], 3))
models.notes = {
    "tune_days": config.TUNE_DAYS, "tune_scenes": cfg["tune"], "kernel_samples": int(len(S)),
    "kernel_ais_only": k_ais.to_dict(), "real_gap_count": int(len(real_gaps)), "gap_bin_share": bin_share,
    "length_fit_n": int(keep.sum()), "length_residual_sd_m": float(res_k.std()),
    "length_mae_m": float(np.abs(res_k).mean()), "tuning_cases": int(n_cases),
    "tuning_in_sample": {k: summ[k] for k in ("model_top1", "model_top3", "base_top1", "base_top3", "basec_top1", "basec_top3")},
    "shared_mmsi_excluded": int(len(shared)), "min_len_cal": config.MIN_LEN_CAL,
}
models.save()
print("wrote models.json", round(time.time() - t00), "s")
