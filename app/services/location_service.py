import math

from app.config import settings

_EARTH_RADIUS_M: float = 6_371_000.0


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two GPS points, in metres."""
    φ1 = math.radians(lat1)
    φ2 = math.radians(lat2)
    Δφ = math.radians(lat2 - lat1)
    Δλ = math.radians(lon2 - lon1)

    a = math.sin(Δφ / 2) ** 2 + math.cos(φ1) * math.cos(φ2) * math.sin(Δλ / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    return _EARTH_RADIUS_M * c


def is_within_geofence(
    employee_lat: float,
    employee_lon: float,
    radius_m: float | None = None,
) -> tuple[bool, float]:
    """Returns (within_geofence, distance_m). radius_m overrides the config value."""
    effective_radius = radius_m if radius_m is not None else settings.geofence_radius_m
    distance = haversine_distance(
        lat1=settings.office_latitude,
        lon1=settings.office_longitude,
        lat2=employee_lat,
        lon2=employee_lon,
    )
    return distance <= effective_radius, distance
