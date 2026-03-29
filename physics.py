"""Time dilation computation engine using general and special relativity.

Computes gravitational (GR) and velocity (SR) time dilation for aircraft
flights relative to a stationary ground observer, using the weak-field
approximation in the Earth-Centered Inertial (ECI) frame.

Sign convention:
  - Positive dilation = plane clock ran FASTER than ground (you aged more)
  - Negative dilation = plane clock ran SLOWER (you aged less)
  - Gravitational effect is typically positive (altitude → faster clock)
  - Velocity effect is typically negative (speed → slower clock)
"""

import numpy as np
import boule
import pymap3d

C = 299_792_458.0  # speed of light, m/s
C_SQ = C * C
OMEGA = 7.292115e-5  # Earth angular velocity, rad/s
FT_TO_M = 0.3048
KTS_TO_MS = 0.514444


def compute_dilation(track_points: list[dict], observer: dict) -> dict:
    """Compute time dilation for a flight track relative to a ground observer.

    Args:
        track_points: List of dicts with keys: ts (unix), lat, lon, alt_m, gspeed_ms, heading
        observer: Dict with keys: lat, lon, elevation_m

    Returns:
        Dict with keys:
            total_ns, gravitational_ns, velocity_ns: scalar totals
            per_waypoint: list of dicts for time-series plotting (downsampled)
    """
    if len(track_points) < 2:
        return _empty_result()

    ts = np.array([p["ts"] for p in track_points], dtype=np.float64)
    lats = np.array([p["lat"] for p in track_points], dtype=np.float64)
    lons = np.array([p["lon"] for p in track_points], dtype=np.float64)
    alts = np.array([p["alt_m"] for p in track_points], dtype=np.float64)

    obs_lat = observer["lat"]
    obs_lon = observer["lon"]
    obs_alt = observer["elevation_m"]

    # --- Gravitational time dilation ---
    # Boule uses geodetic convention: V is positive, decreases with height.
    # GR needs Newtonian convention where higher altitude = higher (less negative) potential.
    # Formula: grav_rate = (V_observer - V_plane) / c^2
    # Positive result = plane clock runs faster (correct: gravity weaker at altitude).
    V_plane = boule.WGS84.normal_gravitational_potential(lats, alts)
    V_observer = boule.WGS84.normal_gravitational_potential(obs_lat, obs_alt)
    grav_rate = (V_observer - V_plane) / C_SQ

    # --- Velocity time dilation (ECI frame) ---
    # Convert geodetic to ECEF, then compute ECI velocity analytically.
    x, y, z = pymap3d.geodetic2ecef(lats, lons, alts)

    # ECEF velocity via finite differences (np.gradient handles variable spacing)
    vx_ecef = np.gradient(x, ts)
    vy_ecef = np.gradient(y, ts)
    vz_ecef = np.gradient(z, ts)

    # ECEF -> ECI: v_eci = v_ecef + (omega x r)
    # omega = (0, 0, w), r = (x, y, z)
    # omega x r = (-w*y, w*x, 0)
    vx_eci = vx_ecef - OMEGA * y
    vy_eci = vy_ecef + OMEGA * x
    vz_eci = vz_ecef

    v_plane_sq = vx_eci**2 + vy_eci**2 + vz_eci**2

    # Observer ECI velocity (stationary on ground, only Earth rotation)
    x_obs, y_obs, z_obs = pymap3d.geodetic2ecef(obs_lat, obs_lon, obs_alt)
    v_obs_sq = (OMEGA * x_obs) ** 2 + (OMEGA * y_obs) ** 2  # |omega x r_obs|^2

    vel_rate = -(v_plane_sq - v_obs_sq) / (2.0 * C_SQ)

    # --- Combined ---
    total_rate = grav_rate + vel_rate

    # --- Integrate ---
    grav_dilation_s = np.trapezoid(grav_rate, x=ts)
    vel_dilation_s = np.trapezoid(vel_rate, x=ts)
    total_dilation_s = np.trapezoid(total_rate, x=ts)

    # Cumulative arrays for time-series
    dt = np.diff(ts)
    cum_grav = np.concatenate([[0.0], np.cumsum(grav_rate[:-1] * dt)])
    cum_vel = np.concatenate([[0.0], np.cumsum(vel_rate[:-1] * dt)])
    cum_total = np.concatenate([[0.0], np.cumsum(total_rate[:-1] * dt)])

    # Downsample for storage (every 10th point)
    step = max(1, len(ts) // 500)
    indices = np.arange(0, len(ts), step)
    if indices[-1] != len(ts) - 1:
        indices = np.append(indices, len(ts) - 1)

    per_waypoint = []
    for i in indices:
        per_waypoint.append({
            "ts": float(ts[i]),
            "grav_ns": float(cum_grav[i] * 1e9),
            "vel_ns": float(cum_vel[i] * 1e9),
            "total_ns": float(cum_total[i] * 1e9),
        })

    return {
        "total_ns": float(total_dilation_s * 1e9),
        "gravitational_ns": float(grav_dilation_s * 1e9),
        "velocity_ns": float(vel_dilation_s * 1e9),
        "per_waypoint": per_waypoint,
    }


def compute_gravity_grid() -> tuple[list, list, list]:
    """Compute normal gravity on a 1-degree global grid.

    Returns:
        (lats, lons, gravity_ms2): Flattened arrays of lat, lon, and gravity in m/s^2.
    """
    lats_1d = np.arange(-90, 91, 1.0)
    lons_1d = np.arange(-180, 180, 1.0)
    LAT, LON = np.meshgrid(lats_1d, lons_1d, indexing="ij")
    lat_flat = LAT.ravel()
    height_flat = np.zeros_like(lat_flat)
    gravity = boule.WGS84.normal_gravity(lat_flat, height_flat, si_units=True)
    return lat_flat.tolist(), LON.ravel().tolist(), gravity.tolist()


def great_circle_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Haversine great-circle distance in km."""
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def compute_track_distance(track_points: list[dict]) -> float:
    """Total distance along a track in km."""
    total = 0.0
    for i in range(1, len(track_points)):
        total += great_circle_distance(
            track_points[i - 1]["lat"], track_points[i - 1]["lon"],
            track_points[i]["lat"], track_points[i]["lon"],
        )
    return total


def _empty_result() -> dict:
    return {
        "total_ns": 0.0,
        "gravitational_ns": 0.0,
        "velocity_ns": 0.0,
        "per_waypoint": [],
    }
