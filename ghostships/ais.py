"""AIS tracks: loading, cleaning, interpolation to a time, and gap finding."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import geo

AIS_DIR = Path("data/ais")
MAX_SPEED_KN = 50.0  # anything faster between two fixes is treated as an error
PRESENT_MAX_GAP_S = 600  # fixes on both sides within this span => "broadcasting"


def day_str(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d")


def days_around(t: float, before: int = 1, after: int = 1) -> list[str]:
    d = datetime.fromtimestamp(t, timezone.utc)
    return [(d + timedelta(days=k)).strftime("%Y-%m-%d") for k in range(-before, after + 1)]


def load_positions(days: list[str], ais_dir: Path = AIS_DIR) -> pd.DataFrame:
    parts = [pd.read_parquet(ais_dir / f"pos-{d}.parquet") for d in days if (ais_dir / f"pos-{d}.parquet").exists()]
    df = pd.concat(parts, ignore_index=True)
    return df.sort_values(["mmsi", "ts"], kind="stable").reset_index(drop=True)


def load_static(days: list[str], ais_dir: Path = AIS_DIR) -> pd.DataFrame:
    """One row per MMSI: the most frequently reported static fields."""
    parts = [pd.read_parquet(ais_dir / f"static-{d}.parquet") for d in days if (ais_dir / f"static-{d}.parquet").exists()]
    st = pd.concat(parts, ignore_index=True)
    st = st.sort_values("n", ascending=False)
    # prefer rows that carry dimensions
    st["has_dim"] = st["Length"].notna() | (st["A"].notna() & st["B"].notna())
    st = st.sort_values(["has_dim", "n"], ascending=False).drop_duplicates("MMSI")
    out = pd.DataFrame({"mmsi": st["MMSI"].astype("int64")})
    ab = st["A"].fillna(0) + st["B"].fillna(0)
    length = np.where(ab > 0, ab, st["Length"])
    length = np.where((length > 2) & (length < 460), length, np.nan)
    cd = st["C"].fillna(0) + st["D"].fillna(0)
    width = np.where(cd > 0, cd, st["Width"])
    out["length"] = length
    out["width"] = np.where((width > 1) & (width < 75), width, np.nan)
    out["to_bow"] = st["A"].to_numpy(float)
    out["to_stern"] = st["B"].to_numpy(float)
    out["ship_type"] = st["Ship type"].fillna("Undefined").to_numpy()
    out["class_b"] = (st["Type of mobile"] == "Class B").to_numpy()
    for k, c in (("name", "Name"), ("imo", "IMO"), ("callsign", "Callsign")):
        out[k] = st[c].to_numpy()
    return out.set_index("mmsi")


def clean(df: pd.DataFrame, max_speed_kn: float = MAX_SPEED_KN) -> tuple[pd.DataFrame, set[int]]:
    """Drop impossible single-fix jumps; report MMSIs that look shared by two ships.

    Input must be sorted by (mmsi, ts). A fix is dropped when reaching it from
    the previous fix AND leaving it for the next both need more than
    max_speed_kn. If a vessel shows many impossible legs (10 or more, and over
    2% of its legs), two transmitters are probably using the same MMSI; its
    track cannot be trusted and callers should leave it out.
    """
    vmax = max_speed_kn * geo.KNOT

    def leg_speed(d):
        same = d["mmsi"].to_numpy()[1:] == d["mmsi"].to_numpy()[:-1]
        dist = geo.haversine_m(d["lat"].to_numpy()[:-1], d["lon"].to_numpy()[:-1], d["lat"].to_numpy()[1:], d["lon"].to_numpy()[1:])
        dt = np.maximum(d["ts"].to_numpy()[1:] - d["ts"].to_numpy()[:-1], 1)
        # allow 100 m of position noise so near-simultaneous fixes are not flagged
        return np.where(same, np.maximum(dist - 100, 0) / dt, 0.0)

    # shared MMSI: judged before removing spikes, which would otherwise eat the evidence
    sp = leg_speed(df)
    bad = pd.Series(np.concatenate([[False], sp > vmax])).groupby(df["mmsi"].to_numpy()).agg(["sum", "size"])
    shared = set(int(m) for m in bad.index[(bad["sum"] >= 10) & (bad["sum"] / bad["size"] > 0.02)])
    for _ in range(2):
        sp = leg_speed(df)
        bad_in = np.concatenate([[False], sp > vmax])
        bad_out = np.concatenate([sp > vmax, [False]])
        first = np.concatenate([[True], df["mmsi"].to_numpy()[1:] != df["mmsi"].to_numpy()[:-1]])
        last = np.concatenate([first[1:], [True]])
        drop = (bad_in & bad_out) | (bad_in & last) | (bad_out & first)
        drop &= ~df["mmsi"].isin(shared).to_numpy()
        if not drop.any():
            break
        df = df[~drop].reset_index(drop=True)
    return df, shared


@dataclass
class Tracks:
    """All fixes for a few days, sorted by (mmsi, ts), with fast bracketing lookup."""

    mmsi: np.ndarray
    ts: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    sog: np.ndarray
    cog: np.ndarray
    hdg: np.ndarray
    vessels: np.ndarray  # unique mmsi, sorted
    start: np.ndarray  # first row of each vessel; len = n_vessels + 1

    @classmethod
    def from_frame(cls, df: pd.DataFrame) -> "Tracks":
        mmsi = df["mmsi"].to_numpy(np.int64)
        vessels, start = np.unique(mmsi, return_index=True)
        return cls(mmsi, df["ts"].to_numpy(np.int64), df["lat"].to_numpy(float), df["lon"].to_numpy(float),
                   df["sog"].to_numpy(float), df["cog"].to_numpy(float), df["heading"].to_numpy(float),
                   vessels, np.append(start, len(mmsi)))

    def bracket(self, t):
        """Row indices of the last fix <= t and the first fix > t for every vessel (-1 if none).

        t may be a scalar or one value per vessel.
        """
        t = np.broadcast_to(np.asarray(t, float), self.vessels.shape)
        prev = np.full(len(self.vessels), -1)
        nxt = np.full(len(self.vessels), -1)
        for k in range(len(self.vessels)):
            a, b = self.start[k], self.start[k + 1]
            i = a + np.searchsorted(self.ts[a:b], t[k], side="right")
            if i > a:
                prev[k] = i - 1
            if i < b:
                nxt[k] = i
        return prev, nxt

    def state_at(self, t) -> pd.DataFrame:
        """Bracketing fixes and the interpolated position of every vessel at time t."""
        tt = np.broadcast_to(np.asarray(t, float), self.vessels.shape).copy()
        prev, nxt = self.bracket(tt)
        hp, hn = prev >= 0, nxt >= 0
        g = lambda arr, idx, has: np.where(has, arr[np.maximum(idx, 0)], np.nan)
        t0, t1 = g(self.ts, prev, hp), g(self.ts, nxt, hn)
        la0, lo0, la1, lo1 = g(self.lat, prev, hp), g(self.lon, prev, hp), g(self.lat, nxt, hn), g(self.lon, nxt, hn)
        both = hp & hn
        f = np.where(both, (tt - t0) / np.maximum(t1 - t0, 1e-9), 0.0)
        lat = np.where(both, la0 + f * (la1 - la0), np.where(hp, la0, la1))
        lon = np.where(both, lo0 + f * (lo1 - lo0), np.where(hp, lo0, lo1))
        # velocity: reported SOG/COG of the nearer fix; fall back to displacement
        near_prev = hp & (~hn | ((tt - t0) <= (t1 - tt)))
        sog = np.where(near_prev, g(self.sog, prev, hp), g(self.sog, nxt, hn))
        cog = np.where(near_prev, g(self.cog, prev, hp), g(self.cog, nxt, hn))
        hdg = np.where(near_prev, g(self.hdg, prev, hp), g(self.hdg, nxt, hn))
        ve, vn = geo.velocity_en(sog, cog)
        with np.errstate(invalid="ignore", divide="ignore"):
            de, dn = geo.to_local_m(la1, lo1, la0, lo0)
            dve, dvn = de / (t1 - t0), dn / (t1 - t0)
        missing = ~np.isfinite(ve) | ~np.isfinite(vn)
        ve = np.where(missing, np.where(both, dve, 0.0), ve)
        vn = np.where(missing, np.where(both, dvn, 0.0), vn)
        return pd.DataFrame({
            "mmsi": self.vessels, "t": tt, "lat": lat, "lon": lon, "ve": ve, "vn": vn, "sog": sog, "cog": cog, "hdg": hdg,
            "t0": t0, "lat0": la0, "lon0": lo0, "t1": t1, "lat1": la1, "lon1": lo1,
            "sog0": g(self.sog, prev, hp), "cog0": g(self.cog, prev, hp),
            "sog1": g(self.sog, nxt, hn), "cog1": g(self.cog, nxt, hn),
            "gap": t1 - t0,
        })

    def track(self, mmsi: int, t_from: float = -np.inf, t_to: float = np.inf):
        k = np.searchsorted(self.vessels, mmsi)
        if k >= len(self.vessels) or self.vessels[k] != mmsi:
            return np.empty((0, 3))
        a, b = self.start[k], self.start[k + 1]
        m = (self.ts[a:b] >= t_from) & (self.ts[a:b] <= t_to)
        return np.column_stack([self.ts[a:b][m], self.lat[a:b][m], self.lon[a:b][m]])

    def without(self, mmsi_list, t_from: dict | None = None, t_to: dict | None = None) -> "Tracks":
        """Copy with fixes removed.

        With no time bounds the vessels are removed entirely. With bounds
        (dicts mmsi -> time) only fixes strictly inside (t_from, t_to) go,
        which is how validation hides a ship around the image time.
        """
        keep = np.ones(len(self.mmsi), bool)
        for m in mmsi_list:
            k = np.searchsorted(self.vessels, m)
            if k >= len(self.vessels) or self.vessels[k] != m:
                continue
            a, b = self.start[k], self.start[k + 1]
            if t_from is None:
                keep[a:b] = False
            else:
                keep[a:b] &= ~((self.ts[a:b] > t_from[m]) & (self.ts[a:b] < t_to[m]))
        mm = self.mmsi[keep]
        vessels, start = np.unique(mm, return_index=True)
        return Tracks(mm, self.ts[keep], self.lat[keep], self.lon[keep], self.sog[keep], self.cog[keep],
                      self.hdg[keep], vessels, np.append(start, len(mm)))


def split_present_and_gaps(state: pd.DataFrame, present_max_gap: float = PRESENT_MAX_GAP_S):
    """Vessels broadcasting around t, and vessels silent across t.

    present: fixes on both sides, no more than present_max_gap apart.
    gaps:    fixes on both sides, further apart than that (silent across t).
    Vessels with a fix on only one side are in neither set here.
    """
    both = state["t0"].notna() & state["t1"].notna()
    present = state[both & (state["gap"] <= present_max_gap)].copy()
    gaps = state[both & (state["gap"] > present_max_gap)].copy()
    return present, gaps
