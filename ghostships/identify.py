"""Turn unmatched detections plus silent vessels into ranked candidates with probabilities."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import assign, gapmodel
from .assign import NONE
from .gapmodel import KernelParams
from .routing import SeaGrid

MODELS = Path("models.json")


@dataclass
class Models:
    """Everything fitted on tuning data. Stored in models.json."""

    kernel: KernelParams = field(default_factory=KernelParams)
    len_a: float = 19.0  # calibrated length = len_a + len_b * radar length
    len_b: float = 0.63
    len_sigma_a: float = 30.0  # length error sd = len_sigma_a + len_sigma_b * AIS length
    len_sigma_b: float = 0.0
    pdet_mid: float = 45.0  # logistic detection probability vs AIS length (m)
    pdet_scale: float = 12.0
    fleet_lengths: list = field(default_factory=lambda: [60.0, 90.0, 120.0, 180.0, 230.0])
    gap_quantiles: list = field(default_factory=list)  # empirical gap lengths (s), for validation only
    baseline_cutoff_m: float = 1000.0  # the stronger baseline says "none" beyond this distance (tuned)
    notes: dict = field(default_factory=dict)

    def save(self, path: Path = MODELS):
        d = {**self.__dict__, "kernel": self.kernel.to_dict()}
        path.write_text(json.dumps(d, indent=1))

    @classmethod
    def load(cls, path: Path = MODELS) -> "Models":
        d = json.loads(path.read_text())
        d["kernel"] = KernelParams(**d["kernel"])
        return cls(**d)

    # --- pieces of the score -------------------------------------------------
    def length_cal(self, radar_len):
        return self.len_a + self.len_b * np.asarray(radar_len, float)

    def length_sigma(self, ais_len):
        return self.len_sigma_a + self.len_sigma_b * np.asarray(ais_len, float)

    def _len_pdf(self, x, ais_len):
        """Density of a calibrated radar length x given the AIS length. Slightly heavy tails
        because AIS dimensions are sometimes simply wrong."""
        s = self.length_sigma(ais_len)
        z = (x - np.asarray(ais_len, float)) / s
        core = np.exp(-0.5 * z**2) / (s * np.sqrt(2 * np.pi))
        wide = np.exp(-0.5 * (z / 3) ** 2) / (3 * s * np.sqrt(2 * np.pi))
        return 0.9 * core + 0.1 * wide

    def length_ratio(self, radar_len_cal, ais_len):
        """How much more likely this radar length is for a ship of ais_len than for a typical
        detected ship. 1.0 when either length is unknown."""
        ais_len = np.asarray(ais_len, float)
        if not np.isfinite(radar_len_cal):
            return np.ones_like(ais_len)
        fleet = np.asarray(self.fleet_lengths, float)
        marginal = self._len_pdf(radar_len_cal, fleet).mean()
        lr = self._len_pdf(radar_len_cal, np.nan_to_num(ais_len, nan=100.0)) / marginal
        return np.where(np.isfinite(ais_len), lr, 1.0)

    def p_detect(self, ais_len):
        """Chance that a vessel of this length shows up as a large radar detection."""
        ais_len = np.asarray(ais_len, float)
        p = 1 / (1 + np.exp(-(np.nan_to_num(ais_len, nan=self.pdet_mid) - self.pdet_mid) / self.pdet_scale))
        return np.where(np.isfinite(ais_len), p, 0.3)


def build_candidates(ghosts: pd.DataFrame, gaps: pd.DataFrame, tracks, static: pd.DataFrame, sea: SeaGrid, geom,
                     use_shift: bool = True) -> list[pd.DataFrame]:
    """For each unmatched detection, the silent vessels that could physically be it.

    This is the expensive, parameter-free part (sea distances). ghosts needs
    lat_adj, lon_adj, t. gaps holds the silent vessels at image time.
    """
    vmax_all = gapmodel.vessel_vmax_kn(tracks, gaps["mmsi"].to_numpy()) if len(gaps) else np.empty(0)
    tables = []
    for _, g in ghosts.iterrows():
        c = gapmodel.candidates_for(g["lat_adj"], g["lon_adj"], g["t"], gaps, vmax_all, sea, geom if use_shift else None)
        c["ais_length"] = static["length"].reindex(c["mmsi"]).to_numpy() if len(c) else []
        c["ship_type"] = static["ship_type"].reindex(c["mmsi"]).fillna("Undefined").to_numpy() if len(c) else []
        tables.append(c)
    return tables


def posteriors(ghosts: pd.DataFrame, tables: list[pd.DataFrame], models: Models, joint: bool = True,
               use_length: bool = True) -> list[pd.DataFrame]:
    """Probabilities for each candidate and for "none of these" (mmsi = -1), best first."""
    scored, weights, nulls = [], [], []
    for (_, g), c in zip(ghosts.iterrows(), tables):
        c = c.copy()
        if len(c):
            c["pos_density"] = gapmodel.position_density(models.kernel, c["dev"], c["tau0"], c["tau1"], c["d01"],
                                                         c["sog0"], c["sog1"])
            len_cal = float(models.length_cal(g["len_vv"])) if np.isfinite(g["len_vv"]) else np.nan
            c["len_ratio"] = models.length_ratio(len_cal, c["ais_length"].to_numpy()) if use_length else 1.0
            c["p_detect"] = models.p_detect(c["ais_length"].to_numpy())
            c["weight"] = c["pos_density"] * c["len_ratio"] * c["p_detect"]
        else:
            c["pos_density"] = c["len_ratio"] = c["p_detect"] = c["weight"] = []
        scored.append(c)
        weights.append(dict(zip(c["mmsi"].astype(int), c["weight"].astype(float))))
        nulls.append(models.kernel.null_density)
    post = (assign.joint_posteriors if joint else assign.independent_posteriors)(weights, nulls)
    out = []
    for c, p in zip(scored, post):
        c["prob"] = [p.get(int(m), 0.0) for m in c["mmsi"]]
        none = {col: np.nan for col in c.columns}
        none.update({"mmsi": -1, "prob": p.get(NONE, 0.0), "ship_type": "none of these"})
        c = pd.concat([c, pd.DataFrame([none])], ignore_index=True) if len(c) else pd.DataFrame([none])
        out.append(c.sort_values("prob", ascending=False).reset_index(drop=True))
    return out


def score_ghosts(ghosts, gaps, tracks, static, sea, geom, models: Models, joint: bool = True,
                 use_length: bool = True, use_shift: bool = True) -> list[pd.DataFrame]:
    """build_candidates followed by posteriors."""
    tables = build_candidates(ghosts, gaps, tracks, static, sea, geom, use_shift)
    return posteriors(ghosts, tables, models, joint, use_length)


def baseline_ranking(candidates: pd.DataFrame, cutoff_m: float | None = None) -> list[int]:
    """Nearest-feasible-ship baseline: order the physically feasible silent vessels by the
    distance from the detection to their straight-line interpolated position.

    With cutoff_m, "none" (-1) is slotted into the ranking at that distance, so this
    stronger baseline answers "none" when no feasible vessel is within the cutoff."""
    c = candidates[candidates["mmsi"] >= 0].sort_values("lin_dist")
    ranked = [int(m) for m in c["mmsi"]]
    if cutoff_m is None:
        return ranked
    n_within = int((c["lin_dist"] <= cutoff_m).sum())
    return ranked[:n_within] + [-1] + ranked[n_within:]
