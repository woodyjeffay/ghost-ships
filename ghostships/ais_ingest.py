"""Stream one day of Danish Maritime Authority AIS and keep a compact copy.

The daily file is a ~650 MB zip holding a ~3 GB CSV. Nothing is written to
disk except the filtered result: the zip is inflated on the fly from the HTTP
stream and parsed in chunks.

Outputs (all under data/ais/, which is gitignored):
  pos-YYYY-MM-DD.parquet     one fix per vessel per BIN_S seconds
  static-YYYY-MM-DD.parquet  per-vessel static fields (most frequent value)
  aton-YYYY-MM-DD.parquet    aids to navigation (fixed objects)
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from stream_unzip import stream_unzip

URL = "http://aisdata.ais.dk/aisdk-{day}.zip"
BIN_S = 20  # keep at most one fix per vessel per 20 s
OUT = Path("data/ais")

COLS = [
    "# Timestamp", "Type of mobile", "MMSI", "Latitude", "Longitude",
    "Navigational status", "SOG", "COG", "Heading", "IMO", "Callsign", "Name",
    "Ship type", "Width", "Length", "A", "B", "C", "D",
]
STATIC = ["IMO", "Callsign", "Name", "Ship type", "Width", "Length", "A", "B", "C", "D"]


class _GenReader(io.RawIOBase):
    """File-like view of a generator of byte chunks."""

    def __init__(self, gen):
        self._gen = iter(gen)
        self._buf = b""

    def readable(self):
        return True

    def readinto(self, b):
        while not self._buf:
            try:
                self._buf = next(self._gen)
            except StopIteration:
                return 0
        n = min(len(b), len(self._buf))
        b[:n] = self._buf[:n]
        self._buf = self._buf[n:]
        return n


def _csv_stream(day: str):
    r = requests.get(URL.format(day=day), stream=True, timeout=120)
    r.raise_for_status()
    for _name, _size, chunks in stream_unzip(r.iter_content(chunk_size=1 << 20)):
        yield from chunks


def clean_positions(df: pd.DataFrame) -> pd.DataFrame:
    """Vessel fixes only, valid coordinates, one per vessel per time bin."""
    df = df[df["Type of mobile"].isin(["Class A", "Class B"])]
    df = df[
        df["Latitude"].between(-90, 90)
        & df["Longitude"].between(-180, 180)
        & ~((df["Latitude"] == 0) & (df["Longitude"] == 0))
        & (df["Latitude"] != 91)
        & df["MMSI"].between(200_000_000, 799_999_999)
    ]
    ts = pd.to_datetime(df["# Timestamp"], format="%d/%m/%Y %H:%M:%S")
    # pandas picks the datetime unit itself; pin it to seconds before taking integers
    t = ts.astype("datetime64[s]").astype("int64").to_numpy()
    out = pd.DataFrame(
        {
            "ts": t,
            "mmsi": df["MMSI"].to_numpy(np.int64),
            "lat": df["Latitude"].to_numpy(np.float64),
            "lon": df["Longitude"].to_numpy(np.float64),
            "sog": df["SOG"].to_numpy(np.float32),
            "cog": df["COG"].to_numpy(np.float32),
            "heading": df["Heading"].to_numpy(np.float32),
            "cls_b": (df["Type of mobile"] == "Class B").to_numpy(),
            "nav": df["Navigational status"].astype("string").to_numpy(),
        }
    )
    out["bin"] = out["ts"] // BIN_S
    return out.drop_duplicates(["mmsi", "bin"])


def ingest(day: str, out_dir: Path = OUT) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"pos-{day}.parquet"
    if dest.exists():
        return dest
    reader = io.BufferedReader(_GenReader(_csv_stream(day)), buffer_size=1 << 22)
    pos, stat, aton = [], [], []
    rows = 0
    for chunk in pd.read_csv(
        reader, usecols=COLS, chunksize=2_000_000, low_memory=False,
        dtype={"IMO": "string", "Callsign": "string", "Name": "string", "Ship type": "string",
               "Type of mobile": "string", "Navigational status": "string", "# Timestamp": "string"},
    ):
        rows += len(chunk)
        pos.append(clean_positions(chunk))
        s = chunk[chunk["Type of mobile"].isin(["Class A", "Class B"])][["MMSI", "Type of mobile"] + STATIC]
        s = s[s["Length"].notna() | s["Name"].notna()]
        stat.append(s.value_counts(dropna=False).reset_index(name="n"))
        a = chunk[chunk["Type of mobile"] == "AtoN"][["MMSI", "Latitude", "Longitude", "Name"]]
        aton.append(a.drop_duplicates(["MMSI"]))
        print(f"  {day}: {rows/1e6:.0f}M rows", file=sys.stderr, flush=True)

    p = pd.concat(pos).drop_duplicates(["mmsi", "bin"]).drop(columns="bin")
    p = p.sort_values(["mmsi", "ts"]).reset_index(drop=True)
    p["nav"] = p["nav"].astype("category")
    tmp = dest.with_suffix(".tmp")
    p.to_parquet(tmp, compression="zstd")

    st = pd.concat(stat).groupby(["MMSI", "Type of mobile"] + STATIC, dropna=False)["n"].sum().reset_index()
    st = st.sort_values("n", ascending=False).drop_duplicates("MMSI")
    st.to_parquet(out_dir / f"static-{day}.parquet", compression="zstd")
    pd.concat(aton).drop_duplicates(["MMSI"]).to_parquet(out_dir / f"aton-{day}.parquet", compression="zstd")
    tmp.rename(dest)
    print(f"{day}: {rows} raw rows -> {len(p)} fixes, {p['mmsi'].nunique()} vessels", flush=True)
    return dest


if __name__ == "__main__":
    for d in sys.argv[1:]:
        ingest(d)
