"""
tests/test_location_service.py
────────────────────────────────
Unit tests for the Haversine distance formula and geofence check.

These tests run without any database or AI model — purely mathematical.
"""

import math
import pytest

from app.services.location_service import haversine_distance, is_within_geofence


class TestHaversineDistance:
    """Test the haversine_distance function with known GPS coordinates."""

    def test_same_point_is_zero(self):
        """Distance from a point to itself must be 0."""
        dist = haversine_distance(28.6139, 77.2090, 28.6139, 77.2090)
        assert dist == pytest.approx(0.0, abs=1e-6)

    def test_known_distance_new_delhi_to_agra(self):
        """
        New Delhi (28.6139, 77.2090) → Agra (27.1767, 78.0081).
        Straight-line (great-circle) distance ≈ 178 km. We accept ±5 km tolerance.
        Note: road distance (~210 km) is longer due to indirect routing.
        """
        dist = haversine_distance(28.6139, 77.2090, 27.1767, 78.0081)
        assert 173_000 < dist < 183_000, f"Expected ~178 km, got {dist/1000:.1f} km"

    def test_short_distance_within_office(self):
        """
        Two points ~14 m apart (one lat-degree ≈ 111 km → 0.0001° ≈ 11 m).
        Result must be in the tens-of-metres range.
        """
        # Move 0.0001° north (≈ 11 m) and 0.0001° east (≈ 9 m at lat 28°)
        dist = haversine_distance(28.6139, 77.2090, 28.6140, 77.2091)
        assert 10 < dist < 25, f"Expected ~14 m, got {dist:.2f} m"

    def test_symmetry(self):
        """Distance from A→B must equal B→A."""
        d1 = haversine_distance(28.6139, 77.2090, 19.0760, 72.8777)  # Delhi→Mumbai
        d2 = haversine_distance(19.0760, 72.8777, 28.6139, 77.2090)  # Mumbai→Delhi
        assert d1 == pytest.approx(d2, rel=1e-6)

    def test_equator_crossing(self):
        """Points that cross the equator should still give a positive distance."""
        dist = haversine_distance(-1.0, 0.0, 1.0, 0.0)
        assert dist > 0

    def test_antimeridian_crossing(self):
        """Points near ±180° longitude should still return a positive result."""
        dist = haversine_distance(0.0, 179.9, 0.0, -179.9)
        assert dist > 0

    def test_poles(self):
        """Distance between the poles must be approximately half Earth's circumference."""
        dist = haversine_distance(90.0, 0.0, -90.0, 0.0)
        half_circumference = math.pi * 6_371_000  # ≈ 20,015 km
        assert dist == pytest.approx(half_circumference, rel=0.001)

    def test_returns_float(self):
        """Return type must be float."""
        dist = haversine_distance(28.6139, 77.2090, 28.6139, 77.2090)
        assert isinstance(dist, float)


class TestGeofenceCheck:
    """Test is_within_geofence using the office location from settings."""

    def test_exactly_at_office_is_inside(self):
        """The office location itself must be inside the geofence."""
        # The office lat/lon are set in conftest.py via env vars
        within, dist = is_within_geofence(28.6139, 77.2090)
        assert within is True
        assert dist == pytest.approx(0.0, abs=1e-3)

    def test_point_50m_away_is_inside(self):
        """A point ~50 m north should be inside the default 100 m radius."""
        # 0.00045° latitude ≈ 50 m
        within, dist = is_within_geofence(28.6139 + 0.00045, 77.2090)
        assert within is True
        assert dist < 100

    def test_point_200m_away_is_outside(self):
        """A point ~200 m north should be outside the default 100 m radius."""
        # 0.0018° latitude ≈ 200 m
        within, dist = is_within_geofence(28.6139 + 0.0018, 77.2090)
        assert within is False
        assert dist > 100

    def test_custom_radius_override(self):
        """Custom radius override must be respected."""
        # Use a 1 m radius — only the exact office location would be inside
        within, dist = is_within_geofence(28.6140, 77.2090, radius_m=1.0)
        assert within is False

    def test_large_radius_includes_distant_point(self):
        """With a 50 km radius, a point a few km away should be inside."""
        within, dist = is_within_geofence(28.6500, 77.2090, radius_m=50_000)
        assert within is True

    def test_returns_tuple(self):
        """Return type must be a (bool, float) tuple."""
        result = is_within_geofence(28.6139, 77.2090)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], bool)
        assert isinstance(result[1], float)
