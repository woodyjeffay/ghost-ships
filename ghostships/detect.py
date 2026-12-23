"""Ship detection in a Sentinel-1 GRD amplitude image.

A simple two-stage CFAR ("constant false alarm rate") detector:

1. Compare each pixel's intensity with the mean of a ring of sea around it.
   Pixels well above the ring are candidates.
2. Group neighbouring candidates into blobs, keep blobs with a strong peak,
   and measure each blob's position, length and width.

It is tuned for large vessels, not small craft.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage as ndi


@dataclass
class DetectParams:
    pixel_m: float = 20.0  # working pixel size
    outer_px: int = 101  # background window (about 2 km)
    guard_px: int = 35  # excluded centre (about 700 m), longer than any ship
    grow_ratio: float = 4.0  # pixel joins a blob above this x background
    peak_ratio: float = 15.0  # blob needs at least one pixel above this
    min_pixels: int = 3
    min_sea_frac: float = 0.3  # ring must be at least this much sea


def cfar_ratio(intensity: np.ndarray, sea: np.ndarray, p: DetectParams) -> np.ndarray:
    """Intensity divided by the local sea background mean (ring window)."""
    w = sea.astype(np.float32)
    iw = intensity.astype(np.float32) * w
    n_out, n_g = p.outer_px**2, p.guard_px**2
    s_out = ndi.uniform_filter(iw, p.outer_px, mode="constant") * n_out
    s_g = ndi.uniform_filter(iw, p.guard_px, mode="constant") * n_g
    c_out = ndi.uniform_filter(w, p.outer_px, mode="constant") * n_out
    c_g = ndi.uniform_filter(w, p.guard_px, mode="constant") * n_g
    cnt = c_out - c_g
    mean = (s_out - s_g) / np.maximum(cnt, 1)
    ok = cnt > p.min_sea_frac * (n_out - n_g)
    ratio = np.zeros_like(iw)
    np.divide(intensity, mean, out=ratio, where=ok & (mean > 0) & sea)
    return ratio


def measure_blob(rows, cols, weights, pixel_m: float):
    """Centroid, length, width and orientation of one blob from weighted pixel moments.

    Length and width are the extents along the principal axes. These are raw
    radar extents; they overstate true size (blur, sidelobes) and are
    calibrated against AIS-reported lengths elsewhere.
    """
    w = weights / weights.sum()
    r0, c0 = (rows * w).sum(), (cols * w).sum()
    y, x = (rows - r0) * pixel_m, (cols - c0) * pixel_m
    if len(rows) < 2:
        return r0, c0, pixel_m, pixel_m, 0.0
    cov = np.array([[(w * x * x).sum(), (w * x * y).sum()], [(w * x * y).sum(), (w * y * y).sum()]])
    vals, vecs = np.linalg.eigh(cov)
    major, minor = vecs[:, 1], vecs[:, 0]
    pm, pn = x * major[0] + y * major[1], x * minor[0] + y * minor[1]
    length = pm.max() - pm.min() + pixel_m
    width = pn.max() - pn.min() + pixel_m
    angle = np.degrees(np.arctan2(major[1], major[0]))  # in image axes (x = col, y = row)
    return r0, c0, length, width, angle


def detect(intensity: np.ndarray, sea: np.ndarray, p: DetectParams = DetectParams(), ratio=None) -> pd.DataFrame:
    """Detect bright compact objects on the sea. Returns one row per object.

    row/col are in the pixel grid of `intensity`.
    """
    if ratio is None:
        ratio = cfar_ratio(intensity, sea, p)
    lab, n = ndi.label(ratio > p.grow_ratio, structure=np.ones((3, 3)))
    if n == 0:
        return pd.DataFrame(columns=["row", "col", "length_raw", "width_raw", "angle", "peak", "pixels", "sum_ratio"])
    idx = np.arange(1, n + 1)
    peak = ndi.maximum(ratio, lab, idx)
    size = ndi.sum(np.ones_like(ratio, dtype=np.float32), lab, idx)
    keep = idx[(peak >= p.peak_ratio) & (size >= p.min_pixels)]
    slices = ndi.find_objects(lab)
    out = []
    for k in keep:
        sl = slices[k - 1]
        sub = lab[sl] == k
        rr, cc = np.nonzero(sub)
        rat = ratio[sl][sub]
        # measure on the bright core: sidelobes of strong ships would inflate the size
        core = rat >= max(p.grow_ratio, 0.03 * rat.max())
        r0, c0, length, width, ang = measure_blob(rr[core] + sl[0].start, cc[core] + sl[1].start, rat[core], p.pixel_m)
        out.append((r0, c0, length, width, ang, float(rat.max()), int(sub.sum()), float(rat.sum())))
    return pd.DataFrame(out, columns=["row", "col", "length_raw", "width_raw", "angle", "peak", "pixels", "sum_ratio"])


def measure_chip(chip: np.ndarray, pixel_m: float = 20.0, k: float = 20.0, search: int = 3):
    """Length and width (m) of the object at the centre of an amplitude crop.

    Take the pixels connected to the central peak that exceed k times the
    crop's median intensity, weight them by log intensity (so one very bright
    reflector does not dominate), and convert the second moments along the
    principal axes to the length of a uniform bar: sqrt(12 * variance).
    Of the simple estimators tried on AIS-matched ships this had the lowest
    error; it is still rough and is calibrated against AIS lengths later.
    Returns (length, width, n_pixels); NaNs if nothing exceeds the threshold.
    """
    inten = chip.astype(np.float64) ** 2
    c = inten.shape[0] // 2
    bg = np.median(inten[inten > 0]) if (inten > 0).any() else 0.0
    if bg <= 0:
        return np.nan, np.nan, 0
    lab, _ = ndi.label(inten >= k * bg, structure=np.ones((3, 3)))
    sub = inten[c - search: c + search + 1, c - search: c + search + 1]
    pr, pc = np.unravel_index(sub.argmax(), sub.shape)
    kk = lab[c - search + pr, c - search + pc]
    if kk == 0:
        return np.nan, np.nan, 0
    rr, cc = np.nonzero(lab == kk)
    w = np.log(inten[rr, cc] / (k * bg)) + 0.1
    w /= w.sum()
    y, x = (rr - (rr * w).sum()) * pixel_m, (cc - (cc * w).sum()) * pixel_m
    cov = np.array([[(w * x * x).sum(), (w * x * y).sum()], [(w * x * y).sum(), (w * y * y).sum()]])
    lo, hi = np.linalg.eigvalsh(cov)
    return float(np.sqrt(12 * hi + pixel_m**2)), float(np.sqrt(12 * max(lo, 0) + pixel_m**2)), int(len(rr))


def flag_azimuth_ambiguities(det: pd.DataFrame, prf_shift_px: tuple[float, float], col_tol: float = 8.0,
                             power_ratio: float = 30.0) -> np.ndarray:
    """Mark detections that sit one ambiguity distance along-track from a much brighter one.

    Azimuth ambiguities ("ghost echoes") of a strong target appear displaced
    along the flight direction by lambda * R * PRF / (2 V), a few km for
    Sentinel-1 IW, at the same range. prf_shift_px is the (min, max) of that
    distance in pixels.
    """
    flag = np.zeros(len(det), bool)
    if len(det) < 2:
        return flag
    r, c, s = det["row"].to_numpy(), det["col"].to_numpy(), det["sum_ratio"].to_numpy()
    for i in range(len(det)):
        d_row = np.abs(r - r[i])
        cand = (np.abs(c - c[i]) < col_tol) & (d_row > prf_shift_px[0]) & (d_row < prf_shift_px[1]) & (s > power_ratio * s[i])
        flag[i] = cand.any()
    return flag
