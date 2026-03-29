"""Flightradar24 API client wrapper for fetching and normalizing flight data."""

import os
from datetime import datetime

from pyfr24 import FR24API
from pyfr24.exceptions import (
    FR24AuthenticationError,
    FR24ConnectionError,
    FR24Error,
    FR24NotFoundError,
    FR24RateLimitError,
    FR24ValidationError,
)

FT_TO_M = 0.3048
KTS_TO_MS = 0.514444


class FlightFetchError(Exception):
    """Raised when flight data cannot be fetched."""


def create_api() -> FR24API:
    """Create FR24API instance from environment variable.

    Raises:
        FlightFetchError: If FR24_API_TOKEN is not set.
    """
    token = os.environ.get("FR24_API_TOKEN", "").strip()
    if not token:
        raise FlightFetchError(
            "FR24_API_TOKEN environment variable is not set. "
            "Get your token from fr24api.flightradar24.com"
        )
    return FR24API(token)


def fetch_flight(api: FR24API, flight_number: str, date: str) -> dict:
    """Fetch flight summary and track data from FR24.

    Args:
        api: FR24API instance.
        flight_number: e.g. "UA2151", "BA115", "LH400".
        date: ISO date string "YYYY-MM-DD".

    Returns:
        Dict with keys: id, flight_number, date, origin, destination,
        datetime_takeoff, duration_seconds, aircraft_type, track (normalized).

    Raises:
        FlightFetchError: On any retrieval or parsing failure.
    """
    try:
        date_from = f"{date}T00:00:00Z"
        date_to = f"{date}T23:59:59Z"

        summary = api.get_flight_summary_full(
            flights=flight_number,
            flight_datetime_from=date_from,
            flight_datetime_to=date_to,
        )

        data = summary.get("data", [])

        # If no results, try as callsign (handles codeshare / operating carrier codes)
        if not data:
            summary = api.get_flight_summary_full(
                flights=flight_number,
                flight_datetime_from=date_from,
                flight_datetime_to=date_to,
                callsign=flight_number,
            )
            data = summary.get("data", [])

        if not data:
            raise FlightFetchError(
                f"No flights found for {flight_number} on {date}. "
                "Check the flight number and date. "
                "For codeshare flights, try the operating carrier's flight number."
            )

        # Select the most recent flight if multiple matches
        selected = max(
            data,
            key=lambda x: x.get("datetime_takeoff", "") or x.get("first_seen", ""),
        )

        fr24_id = selected.get("fr24_id") or selected.get("id")
        if not fr24_id:
            raise FlightFetchError("Flight found but missing FR24 identifier.")

        # Fetch track data
        track_response = api.get_flight_tracks(fr24_id)

        # Extract tracks from response (handle multiple response formats)
        if isinstance(track_response, list):
            if len(track_response) == 1 and isinstance(track_response[0], dict) and "tracks" in track_response[0]:
                raw_tracks = track_response[0]["tracks"]
            else:
                raw_tracks = track_response
        elif isinstance(track_response, dict):
            raw_tracks = track_response.get("tracks", [])
        else:
            raw_tracks = []

        if not raw_tracks:
            raise FlightFetchError(
                f"Flight {flight_number} found but no track data available. "
                "Track data may not be available for this flight."
            )

        track = normalize_track(raw_tracks)
        if len(track) < 2:
            raise FlightFetchError("Insufficient track points after filtering.")

        # Extract metadata
        duration = selected.get("flight_time") or selected.get("flight_duration_seconds")
        if not duration and len(track) >= 2:
            duration = int(track[-1]["ts"] - track[0]["ts"])

        return {
            "id": fr24_id,
            "flight_number": selected.get("flight", flight_number.upper()),
            "date": date,
            "origin": (
                selected.get("origin_icao")
                or selected.get("orig_icao")
                or selected.get("orig_iata")
                or "?"
            ),
            "destination": (
                selected.get("destination_icao_actual")
                or selected.get("destination_icao")
                or selected.get("dest_icao_actual")
                or selected.get("dest_icao")
                or selected.get("dest_iata_actual")
                or selected.get("dest_iata")
                or "?"
            ),
            "datetime_takeoff": selected.get("datetime_takeoff", ""),
            "duration_seconds": duration or 0,
            "aircraft_type": selected.get("type", selected.get("aircraft_type", "")),
            "track": track,
        }

    except FlightFetchError:
        raise
    except FR24AuthenticationError:
        raise FlightFetchError("Invalid or expired FR24 API token. Check FR24_API_TOKEN.")
    except FR24RateLimitError:
        raise FlightFetchError("FR24 API rate limit exceeded. Please wait and try again.")
    except FR24NotFoundError:
        raise FlightFetchError(f"No flights found for {flight_number} on {date}.")
    except FR24ConnectionError:
        raise FlightFetchError("Cannot reach Flightradar24 API. Check your internet connection.")
    except FR24ValidationError as e:
        raise FlightFetchError(f"Invalid request: {e}")
    except FR24Error as e:
        raise FlightFetchError(f"FR24 API error: {e}")
    except Exception as e:
        raise FlightFetchError(f"Unexpected error fetching flight data: {e}")


def normalize_track(raw_tracks: list) -> list[dict]:
    """Convert raw FR24 track points to normalized format.

    Raw fields: timestamp (ISO string), lat, lon, alt (feet), gspeed (knots),
                track (heading degrees), vspeed, squawk, callsign, source.

    Returns sorted, filtered list of dicts with keys:
        ts (unix float), lat, lon, alt_m, gspeed_ms, heading.
    """
    points = []
    for p in raw_tracks:
        lat = p.get("lat")
        lon = p.get("lon")
        alt = p.get("alt")
        ts_str = p.get("timestamp")

        if lat is None or lon is None or ts_str is None:
            continue

        try:
            ts_unix = _parse_timestamp(ts_str)
        except (ValueError, TypeError):
            continue

        alt_m = float(alt or 0) * FT_TO_M
        gspeed_ms = float(p.get("gspeed") or 0) * KTS_TO_MS
        heading = float(p.get("track") or 0)

        points.append({
            "ts": ts_unix,
            "lat": float(lat),
            "lon": float(lon),
            "alt_m": max(0.0, alt_m),
            "gspeed_ms": max(0.0, gspeed_ms),
            "heading": heading,
        })

    points.sort(key=lambda x: x["ts"])

    # Remove duplicate timestamps
    filtered = []
    prev_ts = None
    for p in points:
        if p["ts"] != prev_ts:
            filtered.append(p)
            prev_ts = p["ts"]

    return filtered


def _parse_timestamp(ts_str) -> float:
    """Parse an ISO 8601 timestamp string to unix epoch float."""
    if isinstance(ts_str, (int, float)):
        return float(ts_str)
    ts_str = str(ts_str).strip()
    # Try common formats
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S+00:00", "%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%S"):
        try:
            dt = datetime.strptime(ts_str, fmt)
            return dt.timestamp()
        except ValueError:
            continue
    # Fallback: try pandas-style parsing
    from datetime import timezone
    dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
    return dt.replace(tzinfo=timezone.utc).timestamp() if dt.tzinfo is None else dt.timestamp()
