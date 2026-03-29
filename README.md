# Flight Time Dilation Calculator

A web dashboard that computes relativistic time dilation for real flights. Enter a flight number and date, and the app fetches the actual trajectory from Flightradar24, then calculates how much your clock diverged from a ground observer due to both general and special relativity.

![Python](https://img.shields.io/badge/python-3.12-blue)
![Dash](https://img.shields.io/badge/dash-2.17+-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

## How It Works

At airline cruising altitude (~35,000 ft), two competing relativistic effects alter the passage of time:

- **Gravitational time dilation (GR):** Weaker gravity at altitude means your clock runs *faster* than on the ground (~+40–50 ns over a 10-hour flight).
- **Velocity time dilation (SR):** Motion through spacetime means your clock runs *slower* (~-10–25 ns, direction-dependent in the ECI frame).

The net effect depends on altitude, speed, heading (eastbound vs westbound), and observer latitude. This app computes both components using real flight track data and the WGS84 geopotential model.

## Features

- Real flight data from Flightradar24 API (track positions every ~5 seconds)
- Gravitational potential via [Boule](https://github.com/fatiando/boule) WGS84 ellipsoid model
- ECI-frame velocity computation using ECEF coordinates + Earth rotation
- Interactive dark-themed dashboard:
  - World map with flight paths and toggleable gravity strength overlay
  - Cumulative time dilation graph (gravitational, velocity, total)
  - Altitude & speed profile
  - Summary statistics with per-flight breakdown table
- Cumulative frequent flyer tracking (session-based)
- Configurable ground observer location (50+ cities or custom coordinates)
- Export/import flight data (JSON) and table export (CSV)
- Sortable columns, print-friendly report mode

## Prerequisites

- Python 3.12+
- **Flightradar24 API subscription** — sign up at [fr24api.flightradar24.com](https://fr24api.flightradar24.com) and obtain an API token

## Setup

### Local

```bash
# Clone the repo
git clone https://github.com/cjct-dev/FlightDilation.git
cd FlightDilation

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure API token
cp .env.example .env
# Edit .env and add your FR24 API token

# Run
python app.py
```

Open [http://localhost:8050](http://localhost:8050)

### Docker

```bash
# Configure API token
cp .env.example .env
# Edit .env and add your FR24 API token

# Build and run
docker compose up --build
```

Open [http://localhost:8050](http://localhost:8050)

## Usage

1. Select your **observer location** (the ground reference point) from the city dropdown or enter custom coordinates.
2. Enter a **flight number** (e.g. `BA115`, `UA2151`) and the **date** it flew.
3. Click **Add Flight** — the app fetches the trajectory and computes time dilation.
4. Add more flights to accumulate totals. Changing the observer recomputes all results.
5. Use **Export** (JSON, includes track data for re-import) or **CSV** (table summary) to save results.

## Physics

The computation uses the weak-field metric in the Earth-Centered Inertial (ECI) frame:

```
dτ_plane/dt − dτ_ground/dt ≈ (U_obs − U_plane)/c² − (v²_plane − v²_obs)/(2c²)
```

Where:
- `U` = WGS84 normal gravitational potential (via Boule)
- `v` = velocity in ECI frame (ECEF velocity + ω×r Earth rotation term)
- Positive result = plane clock ran faster (you aged more)

Validated against the [Hafele-Keating experiment](https://en.wikipedia.org/wiki/Hafele%E2%80%93Keating_experiment) (1971): our model produces eastward −58 ns (measured −59±10 ns) and westward +293 ns (measured +273±7 ns).

## Project Structure

```
app.py           # Dash web application (layout + 13 callbacks)
physics.py       # Time dilation engine (GR + SR computation)
fr24_client.py   # Flightradar24 API wrapper
cities.py        # Observer city database (50+ cities)
requirements.txt # Python dependencies
Dockerfile       # Container build
docker-compose.yml
.env.example     # API token template
```

## License

MIT
