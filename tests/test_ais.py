"""AIS ingest, cleaning, time interpolation and gap finding. Synthetic inputs."""

import io

import numpy as np
import pandas as pd
import pytest

from ghostships import ais, geo
from ghostships.ais_ingest import COLS, clean_positions

HEADER = ("# Timestamp,Type of mobile,MMSI,Latitude,Longitude,Navigational status,ROT,SOG,COG,Heading,IMO,Callsign,"
          "Name,Ship type,Cargo type,Width,Length,Type of position fixing device,Draught,Destination,ETA,"
          "Data source type,A,B,C,D\n")


def _row(ts, kind, mmsi, lat, lon):
    return f"{ts},{kind},{mmsi},{lat},{lon},Under way using engine,0.0,9.1,270.1,271,Unknown,Unknown,,Undefined,,,,Undefined,,Unknown,,AIS,,,,\n"


def test_ingest_parses_day_first_timestamps_and_filters():
    csv = HEADER + "".join([
        _row("03/03/2026 00:00:00", "Class A", 219000001, 55.2, 13.7),
        _row("03/03/2026 00:00:05", "Class A", 219000001, 55.2, 13.7),  # same 20 s bin: dropped
        _row("03/03/2026 17:01:30", "Class A", 219000001, 55.3, 13.7),
        _row("03/03/2026 00:00:00", "Base Station", 2190064, 56.7, 11.5),  # not a vessel
        _row("03/03/2026 00:00:00", "Class A", 219000002, 91.0, 181.0),  # "not available" position
    ])
    out = clean_positions(pd.read_csv(io.StringIO(csv), usecols=COLS))
    assert list(out["mmsi"]) == [219000001, 219000001]
    # 3 March 2026 17:01:30 UTC as unix seconds (day-first, not month-first)
    assert out["ts"].iloc[1] == 1772557290
    assert out["ts"].iloc[1] - out["ts"].iloc[0] == 17 * 3600 + 90


def _frame(rows):
    df = pd.DataFrame(rows, columns=["mmsi", "ts", "lat", "lon", "sog", "cog", "heading"])
    return df.sort_values(["mmsi", "ts"]).reset_index(drop=True)


def test_interpolation_at_exact_time():
    # vessel 1 sails due north at 10 m/s; fixes at t=0 and t=100
    dlat = np.degrees(1000 / geo.R_EARTH)
    tr = ais.Tracks.from_frame(_frame([
        (1, 0, 55.0, 10.0, 10 / geo.KNOT, 0.0, 0.0),
        (1, 100, 55.0 + dlat, 10.0, 10 / geo.KNOT, 0.0, 0.0),
        (2, 50, 56.0, 11.0, 0.0, 0.0, 0.0),
    ]))
    st = tr.state_at(25.0).set_index("mmsi")
    assert st.loc[1, "lat"] == pytest.approx(55.0 + 0.25 * dlat)
    assert geo.haversine_m(st.loc[1, "lat"], 10.0, 55.0, 10.0) == pytest.approx(250, rel=1e-6)
    assert st.loc[1, "vn"] == pytest.approx(10.0, rel=1e-6) and st.loc[1, "ve"] == pytest.approx(0.0, abs=1e-9)
    assert st.loc[1, "gap"] == 100
    # vessel 2 has only a later fix: no bracketing
    assert np.isnan(st.loc[2, "t0"]) and st.loc[2, "t1"] == 50


def test_interpolation_accepts_one_time_per_vessel():
    tr = ais.Tracks.from_frame(_frame([
        (1, 0, 55.0, 10.0, 5, 0, 0), (1, 100, 55.1, 10.0, 5, 0, 0),
        (2, 0, 56.0, 11.0, 5, 0, 0), (2, 100, 56.1, 11.0, 5, 0, 0),
    ]))
    st = tr.state_at(np.array([10.0, 90.0])).set_index("mmsi")
    assert st.loc[1, "lat"] == pytest.approx(55.01) and st.loc[2, "lat"] == pytest.approx(56.09)


def test_present_versus_gap_split():
    tr = ais.Tracks.from_frame(_frame([
        (1, 0, 55.0, 10.0, 5, 0, 0), (1, 300, 55.0, 10.0, 5, 0, 0),  # 5 min apart: broadcasting
        (2, 0, 55.0, 10.0, 5, 0, 0), (2, 7200, 55.2, 10.0, 5, 0, 0),  # 2 h apart: silent
        (3, 0, 55.0, 10.0, 5, 0, 0),  # never comes back
    ]))
    present, gaps = ais.split_present_and_gaps(tr.state_at(150.0))
    assert list(present["mmsi"]) == [1] and list(gaps["mmsi"]) == [2]


def test_clean_drops_single_impossible_jump():
    rows = [(1, 60 * k, 55.0 + 0.001 * k, 10.0, 6, 0, 0) for k in range(10)]
    rows[5] = (1, 300, 57.0, 12.0, 6, 0, 0)  # 250 km away for one fix
    out, shared = ais.clean(_frame(rows))
    assert len(out) == 9 and out["lat"].max() < 55.02 and not shared


def test_clean_flags_shared_mmsi():
    # two ships 300 km apart alternating under one MMSI
    rows = []
    for k in range(40):
        rows.append((1, 60 * k, 55.0 if k % 2 == 0 else 57.5, 10.0, 6, 0, 0))
    rows += [(2, 60 * k, 56.0 + 0.001 * k, 11.0, 6, 0, 0) for k in range(40)]
    _, shared = ais.clean(_frame(rows))
    assert shared == {1}


def test_hiding_removes_only_the_interval():
    tr = ais.Tracks.from_frame(_frame([(1, 100 * k, 55.0, 10.0, 5, 0, 0) for k in range(10)]
                                      + [(2, 100 * k, 56.0, 10.0, 5, 0, 0) for k in range(10)]))
    hid = tr.without([1], {1: 250.0}, {1: 650.0})
    assert list(hid.track(1)[:, 0]) == [0, 100, 200, 700, 800, 900]
    assert len(hid.track(2)) == 10
    st = hid.state_at(400.0).set_index("mmsi")
    assert st.loc[1, "t0"] == 200 and st.loc[1, "t1"] == 700
    gone = tr.without([1])
    assert len(gone.track(1)) == 0 and len(gone.track(2)) == 10
