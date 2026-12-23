"""Read Sentinel-1 GRD measurements at 20 m and build the sea mask in image geometry.

The GRD files on Planetary Computer are cloud-optimised GeoTIFFs with built-in
reduced-resolution copies. The first one (20 m pixels) is an RMS average of
the 10 m amplitudes, i.e. a mean of intensity, which is what a detector wants
and close to the instrument's real ~20 m resolution. Reading only that level
cuts the download to about a quarter.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .landmask import LandMask
from .scene import SceneGeometry, base_url, sas_token, short_id, DATA

SCALE = 2  # 20 m pixels = 2 x native 10 m


def read20(src: str) -> np.ndarray:
    """Amplitude at 20 m pixel spacing (uint16) from a local path or URL."""
    import rasterio

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MULTIRANGE="YES",
                      GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", CPL_VSIL_CURL_CHUNK_SIZE="4194304",
                      GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2"):
        with rasterio.open(src, overview_level=0) as ds:
            return ds.read(1)


def fetch20(item: dict, root: Path = DATA) -> Path:
    """Cache annotation and 20 m VV/VH arrays for one scene. Returns its folder."""
    import requests

    d = root / short_id(item["id"])
    d.mkdir(parents=True, exist_ok=True)
    base = base_url(item)
    tok = None
    ann = d / "annotation.xml"
    if not ann.exists():
        tok = tok or sas_token()
        ann.write_text(requests.get(f"{base}/annotation/iw-vv.xml?{tok}", timeout=120).text)
    for pol in ("vv", "vh"):
        f = d / f"{pol}20.npy"
        if f.exists():
            continue
        local = d / f"{pol}.tiff"
        if local.exists():
            a = read20(str(local))
        else:
            tok = tok or sas_token()
            a = read20(f"{base}/measurement/iw-{pol}.tiff?{tok}")
        np.save(f, a)
    return d


def sea_mask(geom: SceneGeometry, shape: tuple[int, int], land: LandMask, buffer_m: float = 300.0,
             pixel_m: float = 20.0, valid: np.ndarray | None = None) -> np.ndarray:
    """True where a 20 m pixel is sea, at least buffer_m from land and from the image edge."""
    step = 8
    rr = np.arange(0, shape[0] + step, step)
    cc = np.arange(0, shape[1] + step, step)
    R, C = np.meshgrid(rr, cc, indexing="ij")
    lat, lon = geom.to_latlon(R.ravel() * SCALE, C.ravel() * SCALE)
    coarse = land.is_land(lat, lon).reshape(R.shape)
    is_land = np.repeat(np.repeat(coarse, step, 0), step, 1)[: shape[0], : shape[1]]
    if valid is not None:
        is_land = is_land | ~valid
    k = int(round(buffer_m / pixel_m))
    # grow land by the buffer with a box filter (cheap and good enough)
    grown = ndi.uniform_filter(is_land.astype(np.float32), 2 * k + 1, mode="constant", cval=1.0) > 1e-6
    return ~grown
