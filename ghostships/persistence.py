"""Find radar detections that stay put across dates (turbines, platforms, bridges, buoys).

A ship moves between passes; a structure does not. For every detection we
count how many other scenes, taken at least 12 hours apart, covered the same
spot, and in how many of them something was detected within 150 m.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .routing import PROJ

RADIUS_M = 150.0
MIN_SEPARATION_S = 12 * 3600.0


def add_persistence(det: pd.DataFrame, geoms: dict, t_mid: dict, radius_m: float = RADIUS_M) -> pd.DataFrame:
    """Add n_cover (other-date scenes covering the spot) and n_hits (of those, with a detection there).

    det needs columns scene, lat_adj, lon_adj. geoms maps scene -> SceneGeometry.
    """
    from pyproj import Transformer

    fwd = Transformer.from_crs("EPSG:4326", PROJ, always_xy=True)
    x, y = fwd.transform(det["lon_adj"].to_numpy(), det["lat_adj"].to_numpy())
    xy = np.column_stack([x, y])
    scenes = det["scene"].to_numpy()
    n_cover = np.zeros(len(det), int)
    n_hits = np.zeros(len(det), int)
    trees = {s: cKDTree(xy[scenes == s]) for s in geoms if (scenes == s).any()}
    lat, lon = det["lat_adj"].to_numpy(), det["lon_adj"].to_numpy()
    for s, g in geoms.items():
        # every detection from a scene far enough in time that lies inside scene s
        other = np.array([abs(t_mid[o] - t_mid[s]) >= MIN_SEPARATION_S for o in scenes])
        idx = np.nonzero(other)[0]
        if len(idx) == 0:
            continue
        inside = g.contains(lat[idx], lon[idx], margin=400)
        idx = idx[inside]
        n_cover[idx] += 1
        if s in trees and len(idx):
            d, _ = trees[s].query(xy[idx], distance_upper_bound=radius_m)
            n_hits[idx] += np.isfinite(d)
    out = det.copy()
    out["n_cover"], out["n_hits"] = n_cover, n_hits
    return out


def is_fixed(n_cover, n_hits) -> np.ndarray:
    """Seen at the same spot on two other dates, or on at least half of the other passes."""
    n_cover, n_hits = np.asarray(n_cover), np.asarray(n_hits)
    return (n_hits >= 2) | ((n_cover > 0) & (n_hits / np.maximum(n_cover, 1) >= 0.5))


def distance_to_fixed(det: pd.DataFrame) -> np.ndarray:
    """Distance (m) from each detection to the nearest *other* detection flagged as fixed.

    Bridges, harbour walls and wind farms throw detections whose centre moves a
    little from pass to pass, and bright structures have sidelobes. Those slip
    past the same-spot test but sit right next to something that does not.
    det needs columns lat_adj, lon_adj, fixed.
    """
    from pyproj import Transformer

    fwd = Transformer.from_crs("EPSG:4326", PROJ, always_xy=True)
    x, y = fwd.transform(det["lon_adj"].to_numpy(), det["lat_adj"].to_numpy())
    xy = np.column_stack([x, y])
    fixed = det["fixed"].to_numpy(bool)
    if fixed.sum() < 2:
        return np.full(len(det), np.inf)
    d, _ = cKDTree(xy[fixed]).query(xy, k=2)
    return np.where(fixed, d[:, 1], d[:, 0])  # a fixed detection is at distance 0 from itself
