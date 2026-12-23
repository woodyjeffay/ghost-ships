"""Hide-and-seek validation.

Take ships that were broadcasting and were matched to a radar detection with
confidence. Delete their AIS for a realistic stretch around the image time (or
delete them entirely), then ask the system who each detection is. The truth is
known, so we can score the answer.

Leak control:
  * the hidden ship's fixes inside the gap are removed before anything is
    computed from its track (speed limits, gap end points);
  * the per-scene geolocation offset is re-estimated without the hidden ships;
  * all fitted parameters come from tuning scenes and tuning days only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import identify
from .ais import split_present_and_gaps
from .assign import NONE

GAP_BINS = [(600, 1800), (1800, 3600), (3600, 3 * 3600), (3 * 3600, 24 * 3600)]
GAP_BIN_NAMES = ["10-30 min", "30-60 min", "1-3 h", "3-24 h"]


def gap_bin(seconds: float) -> int:
    for k, (lo, hi) in enumerate(GAP_BINS):
        if lo <= seconds < hi:
            return k
    return len(GAP_BINS) - 1


def sample_gap(rng, quantiles: np.ndarray, bin_index: int) -> float:
    """Draw a gap length from the empirical distribution, restricted to one bin."""
    lo, hi = GAP_BINS[bin_index]
    q = np.asarray(quantiles, float)
    inside = q[(q >= lo) & (q < hi)]
    if len(inside) == 0:
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return float(rng.choice(inside))


def eligible_ships(det: pd.DataFrame, min_len_cal: float, models: identify.Models) -> pd.DataFrame:
    """Matched detections we trust as ground truth and that would qualify as a large detection."""
    d = det[(det["mmsi"] > 0) & (det["match_dist_m"] <= 100) & det["len_vv"].notna()].copy()
    d["len_cal"] = models.length_cal(d["len_vv"])
    d = d[(d["len_cal"] >= min_len_cal) & ~d["ambiguity"] & (d["near_ais_m"] > 700)]
    return d


def plan_cases(ships: pd.DataFrame, tracks, t_scene: float, rng, quantiles, group_size: int = 6,
               absent_frac: float = 0.25) -> list[pd.DataFrame]:
    """Assign each ship a hidden interval (stratified over gap-length bins) or mark it absent.

    Returns groups of ships that are hidden at the same time.
    """
    ships = ships.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)
    rows = []
    for i, s in ships.iterrows():
        absent = rng.random() < absent_frac
        tr = tracks.track(int(s["mmsi"]))
        b = int(i % len(GAP_BINS))
        hide = None
        for _ in range(20):
            g = sample_gap(rng, quantiles, b)
            u = rng.uniform(0.05, 0.95)
            lo, hi = s["t"] - u * g, s["t"] + (1 - u) * g
            # the ship must be seen again on both sides, otherwise it is not a "gap"
            if (tr[:, 0] <= lo).any() and (tr[:, 0] >= hi).any():
                before, after = tr[tr[:, 0] <= lo][-1, 0], tr[tr[:, 0] >= hi][0, 0]
                if after - before <= 24 * 3600:
                    hide = (lo, hi, after - before)
                    break
        if hide is None:
            continue
        rows.append({**s.to_dict(), "absent": absent, "hide_from": hide[0], "hide_to": hide[1],
                     "gap_s": hide[2], "gap_bin": gap_bin(hide[2])})
    plan = pd.DataFrame(rows)
    return [plan.iloc[k: k + group_size] for k in range(0, len(plan), group_size)]


def prepare_group(group: pd.DataFrame, det_all: pd.DataFrame, tracks, static, sea, geom, use_shift: bool = True):
    """Hide one group of ships and collect the candidates for each of their detections.

    Returns (ghosts, candidate tables). No fitted parameter is used here.
    """
    from . import match

    hidden = group[~group["absent"]]
    t_from = {int(m): float(a) for m, a in zip(hidden["mmsi"], hidden["hide_from"])}
    t_to = {int(m): float(b) for m, b in zip(hidden["mmsi"], hidden["hide_to"])}
    tr = tracks.without([int(m) for m in group.loc[group["absent"], "mmsi"]])
    tr = tr.without(list(t_from), t_from, t_to)
    _, gaps = split_present_and_gaps(tr.state_at(geom.t_mid))

    # geolocation offset from the ships that are still broadcasting
    rest = det_all[(det_all["mmsi"] > 0) & ~det_all["mmsi"].isin(group["mmsi"])]
    bias = (float(rest["rg_raw"].median()), float(rest["az_raw"].median())) if len(rest) >= 8 else (0.0, 0.0)
    ghosts = group.copy()
    ghosts["lat_adj"], ghosts["lon_adj"] = match.shift_latlon(geom, ghosts["lat"].to_numpy(), ghosts["lon"].to_numpy(), -bias[0], -bias[1])
    tables = identify.build_candidates(ghosts, gaps, tr, static, sea, geom, use_shift)
    return ghosts, tables


def score_group(ghosts: pd.DataFrame, tables: list[pd.DataFrame], models: identify.Models, **kw) -> list[dict]:
    """Score prepared detections and compare with the truth."""
    out = []
    for (_, g), tab in zip(ghosts.iterrows(), identify.posteriors(ghosts, tables, models, **kw)):
        truth = -1 if g["absent"] else int(g["mmsi"])
        ranked = [int(m) for m in tab["mmsi"]]
        base = identify.baseline_ranking(tab)
        basec = identify.baseline_ranking(tab, models.baseline_cutoff_m)
        cand = tab[tab["mmsi"] >= 0]
        out.append({
            "scene": g["scene"], "det_id": int(g["det_id"]), "truth_absent": bool(g["absent"]),
            "gap_s": float(g["gap_s"]), "gap_bin": int(g["gap_bin"]), "ais_length": float(g["ais_length"]),
            "ais_sog": float(g["ais_sog"]),
            "n_candidates": int((tab["mmsi"] >= 0).sum()),
            "truth_is_candidate": bool(truth in ranked),
            "model_top1": ranked[0] == truth, "model_top3": truth in ranked[:3],
            "model_conf": float(tab["prob"].iloc[0]),
            "p_truth": float(tab.loc[tab["mmsi"] == truth, "prob"].sum()),
            "p_none": float(tab.loc[tab["mmsi"] == -1, "prob"].sum()),
            # the baseline always names its nearest feasible ship; it says "none" only with no candidates
            "base_top1": (base[0] == truth) if base else (truth == -1),
            "base_top3": (truth in base[:3]) if base else (truth == -1),
            # the stronger baseline says "none" when the nearest feasible ship is beyond a tuned distance
            "basec_top1": basec[0] == truth, "basec_top3": truth in basec[:3],
            "base_dist": float(cand["lin_dist"].min()) if len(cand) else float("nan"),
            "base_dist_truth": float(cand.loc[cand["mmsi"] == truth, "lin_dist"].min()) if (cand["mmsi"] == truth).any() else float("nan"),
            "base_nearest_is_truth": bool(base and base[0] == truth),
        })
    return out


def summarise(res: pd.DataFrame, bin_weights: np.ndarray | None = None) -> dict:
    """Accuracy, calibration and by-gap-length figures.

    bin_weights: real-world share of each gap-length bin. Cases are sampled
    evenly across bins so the long ones are measurable; the headline figures
    reweight them back to how often such gaps really occur.
    """
    def acc(d, col):
        return float(d[col].mean()) if len(d) else float("nan")

    def weighted(col, d=res):
        if bin_weights is None:
            return acc(d, col)
        num = den = 0.0
        for b, w in enumerate(bin_weights):
            sub = d[d["gap_bin"] == b]
            if len(sub):
                num += w * sub[col].mean()
                den += w
        return float(num / den) if den else float("nan")

    present = res[~res["truth_absent"]]
    absent = res[res["truth_absent"]]
    cols = ("model_top1", "model_top3", "base_top1", "base_top3", "basec_top1", "basec_top3")
    out = {
        "n_cases": int(len(res)), "n_present": int(len(present)), "n_absent": int(len(absent)),
        **{k: weighted(k) for k in cols},
        "unweighted": {k: acc(res, k) for k in cols},
        "present_only": {k: weighted(k, present) for k in cols},
        "absent_only": {"model_says_none": weighted("model_top1", absent), "base_says_none": weighted("base_top1", absent),
                        "basec_says_none": weighted("basec_top1", absent)},
        "by_gap": [],
    }
    for b, name in enumerate(GAP_BIN_NAMES):
        sub = res[res["gap_bin"] == b]
        out["by_gap"].append({"bin": name, "n": int(len(sub)), **{k: acc(sub, k) for k in cols},
                              "n_present": int((~sub["truth_absent"]).sum()),
                              **{"present_" + k: acc(sub[~sub["truth_absent"]], k) for k in ("model_top1", "base_top1", "basec_top1")}})
    # calibration of the model's stated confidence in its top answer
    edges = [0.0, 0.5, 0.7, 0.85, 0.95, 1.0000001]
    cal, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sub = res[(res["model_conf"] >= lo) & (res["model_conf"] < hi)]
        if len(sub):
            cal.append({"range": f"{round(lo * 100)}-{min(round(hi * 100), 100)}%", "n": int(len(sub)),
                        "stated": float(sub["model_conf"].mean()), "correct": float(sub["model_top1"].mean())})
            ece += len(sub) / len(res) * abs(sub["model_conf"].mean() - sub["model_top1"].mean())
    out["calibration"] = cal
    out["ece"] = float(ece)
    out["mean_log_p_truth"] = float(np.log(np.clip(res["p_truth"], 1e-6, 1)).mean())
    return out
