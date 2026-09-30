"""
app/services/location_service.py
──────────────────────────────────
Pure geographic functions.

  • haversine_distance  — great-circle distance between two GPS points.
  • is_within_geofence  — checks whether a point is within the configured radius.

No database access; no side effects. Easy to unit-test in isolation.
"""

import math

from app.config import settings


# Earth's mean radius in metres (WGS-84 approximation)
_EARTH_RADIUS_M: float = 6_371_000.0


def haversine_distance(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    """
    Calculate the great-circle distance between two GPS points.

    Uses the Haversine formula, which gives accurate results for distances
    up to a few hundred kilometres (well within our 100 m geofence use case).

    Args:
        lat1: Latitude of point 1 in decimal degrees.
        lon1: Longitude of point 1 in decimal degrees.
        lat2: Latitude of point 2 in decimal degrees.
        lon2: Longitude of point 2 in decimal degrees.

    Returns:
        Distance in **metres** (float).

    Example:
        >>> haversine_distance(28.6139, 77.2090, 28.6140, 77.2091)
        ~14.6  # metres
    """
    # Convert degrees → radians
    φ1 = math.radians(lat1)
    φ2 = math.radians(lat2)
    Δφ = math.radians(lat2 - lat1)
    Δλ = math.radians(lon2 - lon1)

    # Haversine formula
    a = math.sin(Δφ / 2) ** 2 + math.cos(φ1) * math.cos(φ2) * math.sin(Δλ / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    return _EARTH_RADIUS_M * c


def is_within_geofence(
    employee_lat: float,
    employee_lon: float,
    radius_m: float | None = None,
) -> tuple[bool, float]:
    """
    Check whether the employee is within the configured office geofence.

    Args:
        employee_lat: Employee's GPS latitude.
        employee_lon: Employee's GPS longitude.
        radius_m:     Override the configured geofence radius (useful in tests).

    Returns:
        (within_geofence, distance_m):
            within_geofence — True if the employee is inside the radius.
            distance_m      — Haversine distance from the office in metres.
    """
    effective_radius = radius_m if radius_m is not None else settings.geofence_radius_m

    distance = haversine_distance(
        lat1=settings.office_latitude,
        lon1=settings.office_longitude,
        lat2=employee_lat,
        lon2=employee_lon,
    )
    return distance <= effective_radius, distance
