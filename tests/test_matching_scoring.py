"""Matching, sea routing, the gap model and joint probabilities. Synthetic inputs."""

import numpy as np
import pytest

from ghostships import assign, gapmodel, geo, match
from ghostships.assign import NONE
from ghostships.detect import DetectParams, detect, measure_blob
from ghostships.routing import SeaGrid


# --- matching ---------------------------------------------------------------

def test_assign_is_one_to_one_and_respects_gates():
    # two detections near vessel A; a greedy nearest match would use A twice
    det_lat = np.array([55.0000, 55.0009])  # 0 m and 100 m north
    det_lon = np.array([10.0, 10.0])
    ais_lat = np.array([55.00027, 55.0030])  # A at 30 m, B at 334 m
    ais_lon = np.array([10.0, 10.0])
    di, ai, dist = match.assign(det_lat, det_lon, ais_lat, ais_lon, gates=np.array([300.0, 300.0]))
    assert dict(zip(di, ai)) == {0: 0, 1: 1}
    di, ai, _ = match.assign(det_lat, det_lon, ais_lat, ais_lon, gates=np.array([300.0, 150.0]))
    assert dict(zip(di, ai)) == {0: 0}  # B's gate is too tight for detection 1; nothing else is allowed


def test_gate_grows_with_length_and_sparse_fixes():
    assert match.gate_m(300, 20, 8) > match.gate_m(50, 20, 8)
    assert match.gate_m(100, 600, 8) > match.gate_m(100, 20, 8)


# --- detector ---------------------------------------------------------------

def test_detector_finds_a_ship_and_measures_it():
    rng = np.random.default_rng(0)
    img = rng.gamma(4.0, 25.0, size=(400, 400)).astype(np.float32)  # speckled sea, mean 100
    img[200, 190:201] = 20000.0  # 11 pixels along the column axis = 220 m at 20 m
    sea = np.ones_like(img, bool)
    det = detect(img, sea, DetectParams())
    assert len(det) == 1
    d = det.iloc[0]
    assert d["row"] == pytest.approx(200, abs=0.5) and d["col"] == pytest.approx(195, abs=0.5)
    assert d["length_raw"] == pytest.approx(220, abs=25)


def test_detector_ignores_land():
    rng = np.random.default_rng(0)
    img = rng.gamma(4.0, 25.0, size=(300, 300)).astype(np.float32)
    img[100:110, 100:110] = 50000.0
    sea = np.ones_like(img, bool)
    sea[90:120, 90:120] = False
    assert len(detect(img, sea, DetectParams())) == 0


def test_measure_blob_diagonal():
    rows = np.arange(10.0)
    cols = np.arange(10.0)
    r0, c0, length, width, _ = measure_blob(rows, cols, np.ones(10), 20.0)
    assert r0 == pytest.approx(4.5) and c0 == pytest.approx(4.5)
    assert length == pytest.approx(9 * 20 * np.sqrt(2) + 20)
    assert width == pytest.approx(20)


# --- sea routing ------------------------------------------------------------

def _grid_with_wall():
    water = np.ones((200, 200), bool)
    water[0:150, 100:103] = False  # a wall from the southern edge, open at the north
    return SeaGrid(water, x0=-40_000.0, y0=6_100_000.0, cell=400.0)


def test_sea_distance_straight_when_clear():
    g = _grid_with_wall()
    a = g.latlon(-30_000, 6_170_000)
    b = g.latlon(-10_000, 6_170_000)
    assert g.distance(a[0], a[1], b[0], b[1]) == pytest.approx(20_000, rel=1e-3)


def test_sea_distance_goes_around_land():
    g = _grid_with_wall()
    a = g.latlon(-10_000, 6_110_000)  # west of the wall, far south
    b = g.latlon(10_000, 6_110_000)  # east of the wall
    d = g.distance(a[0], a[1], b[0], b[1])
    # must climb to the gap at y = 6_160_000 and come back: at least 2 * 50 km
    assert 100_000 < d < 125_000
    route = g.route(a[0], a[1], b[0], b[1])
    x, y = g.xy(route[:, 0], route[:, 1])
    iy, ix = g.cell_of(x, y, snap=False)
    assert g.water[iy, ix].all()


# --- gap model --------------------------------------------------------------

def _open_sea():
    return SeaGrid(np.ones((500, 500), bool), x0=-100_000.0, y0=6_100_000.0, cell=400.0)


def test_bridge_geometry_on_the_steady_path_has_zero_deviation():
    g = _open_sea()
    p0, p1 = g.latlon(0, 6_150_000), g.latlon(36_000, 6_150_000)  # 36 km east in 2 h = 5 m/s
    mid = g.latlon(9_000, 6_150_000)  # a quarter of the way
    b = gapmodel.bridge_geometry(g, p0[0], p0[1], 0.0, p1[0], p1[1], 7200.0, mid[0], mid[1], 1800.0)
    assert b["dev"] == pytest.approx(0, abs=30)
    assert b["d0"] == pytest.approx(9_000, rel=1e-3) and b["d1"] == pytest.approx(27_000, rel=1e-3)
    off = g.latlon(9_000, 6_154_000)  # 4 km off the path
    b2 = gapmodel.bridge_geometry(g, p0[0], p0[1], 0.0, p1[0], p1[1], 7200.0, off[0], off[1], 1800.0)
    assert b2["dev"] == pytest.approx(4_000, rel=0.02)


def test_feasibility_uses_both_legs():
    v = 10.0
    assert gapmodel.feasible(9_000, 27_000, 1800, 5400, v)
    assert not gapmodel.feasible(30_000, 6_000, 1800, 5400, v)  # 30 km in 30 min is 16.7 m/s
    assert not gapmodel.feasible(6_000, 70_000, 1800, 5400, v)


def test_position_density_prefers_small_deviation_and_short_gaps():
    p = gapmodel.KernelParams()
    kw = dict(d01=36_000.0, sog0_kn=10.0, sog1_kn=10.0)
    near = gapmodel.position_density(p, 200.0, 1800.0, 5400.0, **kw)
    far = gapmodel.position_density(p, 5_000.0, 1800.0, 5400.0, **kw)
    assert near > far > 0
    long_gap = gapmodel.position_density(p, 200.0, 6 * 3600.0, 6 * 3600.0, d01=200_000.0, sog0_kn=10.0, sog1_kn=10.0)
    assert near > long_gap


def test_t2_density_integrates_to_one():
    r = np.linspace(0, 2e6, 2_000_001)
    dens = gapmodel.t2_density(r, 300.0, 3.0)
    assert np.trapezoid(dens * 2 * np.pi * r, r) == pytest.approx(1.0, abs=2e-3)


def test_spread_grows_faster_than_gap_length():
    p = gapmodel.KernelParams(c0=0.0, c1=0.03, p=0.9)
    one = gapmodel.steady_scale(p, 1800.0, 1800.0, 18_000.0, 10.0, 10.0)  # 1 h gap, middle
    four = gapmodel.steady_scale(p, 7200.0, 7200.0, 72_000.0, 10.0, 10.0)  # 4 h gap, middle
    assert four / one == pytest.approx(4 * 4**0.9, rel=1e-6)
    # a vessel that did not move and reports zero speed keeps only the floor
    still = gapmodel.steady_scale(gapmodel.KernelParams(c0=150.0), 7200.0, 7200.0, 0.0, 0.0, 0.0)
    assert still == pytest.approx(150.0)


# --- joint probabilities ----------------------------------------------------

def test_posteriors_sum_to_one_and_include_none():
    post = assign.joint_posteriors([{"a": 3.0, "b": 1.0}], [1.0])
    assert post[0] == pytest.approx({NONE: 0.2, "a": 0.6, "b": 0.2})


def test_one_vessel_cannot_explain_two_detections():
    # both detections like vessel "a"; only detection 1 has an alternative
    w = [{"a": 10.0}, {"a": 10.0, "b": 5.0}]
    joint = assign.joint_posteriors(w, [1.0, 1.0])
    indep = assign.independent_posteriors(w, [1.0, 1.0])
    # combos: (N,N)=1 (N,a)=10 (N,b)=5 (a,N)=10 (a,b)=50  -> total 76
    assert joint[0]["a"] == pytest.approx(60 / 76)
    assert joint[1]["a"] == pytest.approx(10 / 76)
    assert joint[1]["b"] == pytest.approx(55 / 76)
    assert joint[0]["a"] + joint[1]["a"] <= 1.0 + 1e-9
    assert indep[0]["a"] + indep[1]["a"] > 1.0  # the unconstrained version double-counts
    for p in joint:
        assert sum(p.values()) == pytest.approx(1.0)


def test_no_candidates_means_none():
    post = assign.joint_posteriors([{}], [1.0])
    assert post[0] == {NONE: 1.0}


def test_baseline_with_cutoff_slots_none_into_the_ranking():
    import pandas as pd
    from ghostships import identify

    tab = pd.DataFrame({"mmsi": [11, 22, 33, -1], "lin_dist": [900.0, 200.0, 5000.0, float("nan")]})
    assert identify.baseline_ranking(tab) == [22, 11, 33]
    assert identify.baseline_ranking(tab, cutoff_m=1000.0) == [22, 11, -1, 33]
    assert identify.baseline_ranking(tab, cutoff_m=100.0) == [-1, 22, 11, 33]
    assert identify.baseline_ranking(tab.iloc[3:], cutoff_m=100.0) == [-1]


def test_distance_to_fixed_ignores_self():
    import pandas as pd
    from ghostships import persistence

    det = pd.DataFrame({"lat_adj": [55.0, 55.0, 55.009, 56.0], "lon_adj": [11.0, 11.0, 11.0, 11.0],
                        "fixed": [True, False, True, False]})
    d = persistence.distance_to_fixed(det)
    assert d[1] == pytest.approx(0.0, abs=1.0)  # sits on a fixed object
    assert d[0] == pytest.approx(1000.0, rel=0.02)  # a fixed object's nearest *other* fixed object
    assert d[3] > 100_000
