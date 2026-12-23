"""Small geometry helpers: distances, local metric frames, azimuth shift."""

from __future__ import annotations

import numpy as np

R_EARTH = 6_371_008.8  # mean radius, metres
KNOT = 0.514444  # m/s


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres. Accepts scalars or arrays."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def to_local_m(lat, lon, lat0, lon0):
    """East/north offsets in metres from (lat0, lon0). Fine within ~100 km."""
    east = np.radians(np.asarray(lon) - lon0) * R_EARTH * np.cos(np.radians(lat0))
    north = np.radians(np.asarray(lat) - lat0) * R_EARTH
    return east, north


def from_local_m(east, north, lat0, lon0):
    lat = lat0 + np.degrees(np.asarray(north) / R_EARTH)
    lon = lon0 + np.degrees(np.asarray(east) / (R_EARTH * np.cos(np.radians(lat0))))
    return lat, lon


def velocity_en(sog_kn, cog_deg):
    """Speed over ground (knots) and course (degrees from north) -> east, north m/s."""
    v = np.asarray(sog_kn, dtype=float) * KNOT
    c = np.radians(cog_deg)
    return v * np.sin(c), v * np.cos(c)


def azimuth_shift_m(v_east, v_north, range_east, range_north, incidence_deg, slant_range_m, platform_speed):
    """Along-track image displacement of a moving target, in metres.

    A SAR places a target at the along-track position where its Doppler shift
    is zero. A target with line-of-sight velocity toward the radar therefore
    appears ahead of where it really is, by

        shift = slant_range * v_toward / platform_speed

    (range_east, range_north) is the ground unit vector pointing away from the
    radar (the direction of increasing range). Positive result = displaced in
    the flight direction.
    """
    v_ground_away = np.asarray(v_east) * range_east + np.asarray(v_north) * range_north
    v_toward = -v_ground_away * np.sin(np.radians(incidence_deg))
    return slant_range_m * v_toward / platform_speed
