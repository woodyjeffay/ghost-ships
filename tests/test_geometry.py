"""Geometry: distances, local frames, azimuth shift, scene geolocation.

All inputs here are synthetic. Synthetic data is used in tests only.
"""

import numpy as np
import pytest

from ghostships import geo
from ghostships.scene import SceneGeometry


def test_haversine_one_degree_of_latitude():
    assert geo.haversine_m(55.0, 10.0, 56.0, 10.0) == pytest.approx(111_195, rel=1e-3)


def test_haversine_longitude_shrinks_with_latitude():
    d = geo.haversine_m(60.0, 10.0, 60.0, 11.0)
    assert d == pytest.approx(111_195 * np.cos(np.radians(60)), rel=2e-3)


def test_local_frame_round_trip():
    lat, lon = np.array([55.1, 55.3, 54.9]), np.array([10.2, 10.9, 11.4])
    e, n = geo.to_local_m(lat, lon, 55.0, 11.0)
    la, lo = geo.from_local_m(e, n, 55.0, 11.0)
    assert np.allclose(la, lat) and np.allclose(lo, lon)


def test_velocity_components():
    ve, vn = geo.velocity_en(10.0, 90.0)  # 10 kn due east
    assert ve == pytest.approx(5.14444, rel=1e-5)
    assert vn == pytest.approx(0.0, abs=1e-9)


def test_azimuth_shift_sign_and_size():
    # range axis points east (radar is to the west, looking east)
    kw = dict(range_east=1.0, range_north=0.0, incidence_deg=30.0, slant_range_m=850e3, platform_speed=7500.0)
    toward = geo.azimuth_shift_m(-10.0, 0.0, **kw)  # sailing west, toward the radar
    away = geo.azimuth_shift_m(10.0, 0.0, **kw)
    along = geo.azimuth_shift_m(0.0, 10.0, **kw)  # sailing parallel to the track
    assert toward == pytest.approx(850e3 * 10 * 0.5 / 7500)  # 566.7 m, in the flight direction
    assert away == pytest.approx(-toward)
    assert along == pytest.approx(0.0, abs=1e-9)


def _fake_annotation(heights=None, displace=None):
    """A small ascending-like scene: rows go north-north-west, columns go east."""
    rows = [0, 2000, 4000, 6000]
    cols = [0, 3000, 6000, 9000, 12000]
    pts = []
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            north = r * 10.0 * np.cos(np.radians(12)) + c * 10.0 * np.sin(np.radians(12))
            east = -r * 10.0 * np.sin(np.radians(12)) + c * 10.0 * np.cos(np.radians(12))
            if displace and (i, j) in displace:  # move this point along the range axis
                east += displace[(i, j)] * np.cos(np.radians(12))
                north += displace[(i, j)] * np.sin(np.radians(12))
            lat, lon = geo.from_local_m(east, north, 55.0, 10.0)
            h = 0.0 if heights is None else heights[i][j]
            pts.append(
                f"<geolocationGridPoint><azimuthTime>2026-01-01T00:00:00</azimuthTime>"
                f"<slantRangeTime>{2 * (800e3 + c * 6.0) / 299792458.0}</slantRangeTime>"
                f"<line>{r}</line><pixel>{c}</pixel><latitude>{lat}</latitude><longitude>{lon}</longitude>"
                f"<height>{h}</height><incidenceAngle>{30 + c / 1000.0}</incidenceAngle>"
                f"<elevationAngle>27</elevationAngle></geolocationGridPoint>"
            )
    return f"""<product>
      <generalAnnotation><productInformation><pass>Ascending</pass></productInformation>
        <orbitList><orbit><velocity><x>4500</x><y>0</y><z>6000</z></velocity></orbit></orbitList>
      </generalAnnotation>
      <imageAnnotation><imageInformation>
        <productFirstLineUtcTime>2026-01-01T00:00:00.000000</productFirstLineUtcTime>
        <azimuthTimeInterval>0.0015</azimuthTimeInterval>
        <numberOfSamples>12001</numberOfSamples><numberOfLines>6001</numberOfLines>
      </imageInformation></imageAnnotation>
      <geolocationGrid><geolocationGridPointList>{''.join(pts)}</geolocationGridPointList></geolocationGrid>
    </product>"""


def test_scene_round_trip_and_spacing():
    g = SceneGeometry.from_annotation(_fake_annotation())
    rng = np.random.default_rng(1)
    r, c = rng.uniform(0, 5800, 200), rng.uniform(0, 12000, 200)
    lat, lon = g.to_latlon(r, c)
    r2, c2 = g.to_rowcol(lat, lon)
    assert np.abs(r2 - r).max() < 0.01 and np.abs(c2 - c).max() < 0.01
    la2, lo2 = g.to_latlon(r + 100, c)
    assert geo.haversine_m(lat, lon, la2, lo2).mean() == pytest.approx(1000, rel=5e-3)


def test_scene_time_and_speed():
    g = SceneGeometry.from_annotation(_fake_annotation())
    assert g.platform_speed == pytest.approx(7500.0)
    assert g.time_at(2000) - g.time_at(0) == pytest.approx(3.0)
    assert g.ascending


def test_scene_axes_are_unit_and_perpendicular():
    g = SceneGeometry.from_annotation(_fake_annotation())
    (ae, an), (re_, rn) = g.axes(3000, 6000)
    assert np.hypot(ae, an) == pytest.approx(1.0) and np.hypot(re_, rn) == pytest.approx(1.0)
    assert ae * re_ + an * rn == pytest.approx(0.0, abs=1e-2)
    assert an > 0.9 and re_ > 0.9  # flying roughly north, looking roughly east


def test_predicted_image_position_moves_along_track_only():
    g = SceneGeometry.from_annotation(_fake_annotation())
    lat, lon = g.to_latlon(3000, 6000)
    (ae, an), (re_, rn) = g.axes(3000, 6000)
    # 8 m/s straight toward the radar (against the range axis)
    la, lo, shift = g.predicted_image_latlon(lat, lon, -8 * re_, -8 * rn)
    expect = g.slant_range(3000, 6000) * 8 * np.sin(np.radians(g.incidence(3000, 6000))) / g.platform_speed
    assert shift[0] == pytest.approx(expect, rel=1e-6)
    r2, c2 = g.to_rowcol(la, lo)
    assert c2[0] == pytest.approx(6000, abs=0.5)  # no range displacement
    assert (r2[0] - 3000) * 10 == pytest.approx(expect, rel=0.01)  # ahead, in the flight direction


def test_terrain_height_is_flattened_to_sea_level():
    # One grid point sits on a 500 m hill. The annotation reports such a point
    # displaced away from the radar by h / tan(incidence). After flattening,
    # the sea-level geolocation must be the same as for a flat scene.
    flat = SceneGeometry.from_annotation(_fake_annotation())
    heights = [[0.0] * 5 for _ in range(4)]
    heights[2][2] = 500.0
    d = 500.0 / np.tan(np.radians(30 + 6000 / 1000.0))
    hill = SceneGeometry.from_annotation(_fake_annotation(heights, displace={(2, 2): d}))
    unfixed = SceneGeometry.from_annotation(_fake_annotation(displace={(2, 2): d}))
    lat_f, lon_f = flat.to_latlon(4000, 6000)
    la, lo = hill.to_latlon(4000, 6000)
    # (the fake scene's flat-earth frame is only good to ~1%, hence 10 m on a 690 m shift)
    assert geo.haversine_m(la, lo, lat_f, lon_f) < 10.0
    la_u, lo_u = unfixed.to_latlon(4000, 6000)
    assert geo.haversine_m(la_u, lo_u, lat_f, lon_f) == pytest.approx(d, rel=0.02)
