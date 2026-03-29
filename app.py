"""Flight Time Dilation Calculator — Dash web application.

Computes relativistic time dilation for flights using Flightradar24 data,
showing gravitational (GR) and velocity (SR) effects on interactive maps
and time-series graphs.

Run: python app.py
Then open http://localhost:8050
"""

import json
import os
from datetime import datetime

import dash
import dash_bootstrap_components as dbc
import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, State, callback_context, dash_table, dcc, html
from plotly.subplots import make_subplots

from cities import CITIES
from fr24_client import FlightFetchError, create_api, fetch_flight
from physics import compute_dilation, compute_gravity_grid, compute_track_distance

# ---------------------------------------------------------------------------
# App init
# ---------------------------------------------------------------------------
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY],
    title="Flight Time Dilation",
    update_title="Calculating...",
)

app.index_string = """<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
        @media print {
            body { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
            .d-print-none,
            .dash-table-container .row-delete-button,
            .previous-next-container { display: none !important; }
            .card { break-inside: avoid; }
            .js-plotly-plot { break-inside: avoid; }
            @page { size: landscape; margin: 1cm; }
        }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>"""

# Pre-compute gravity grid at import time (~50ms)
GRAVITY_LATS, GRAVITY_LONS, GRAVITY_VALS = compute_gravity_grid()

# Try to create FR24 API client at startup
try:
    fr24_api = create_api()
    API_AVAILABLE = True
    API_ERROR = ""
except FlightFetchError as e:
    fr24_api = None
    API_AVAILABLE = False
    API_ERROR = str(e)

# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------
COL_GRAV = "#00d4ff"      # cyan — gravitational
COL_VEL = "#ff4d6a"       # red — velocity
COL_TOTAL = "#ffffff"      # white — total
COL_ACCENT = "#7c4dff"    # purple accent
COL_BG_CARD = "#1a1a2e"   # card background

FLIGHT_COLORS = [
    "#00d4ff", "#ff4d6a", "#ffd600", "#00e676", "#e040fb",
    "#ff6e40", "#40c4ff", "#69f0ae", "#ffab40", "#7c4dff",
]

# City dropdown options
CITY_OPTIONS = [{"label": name, "value": name} for name in CITIES.keys()] + [
    {"label": "Custom (manual entry)", "value": "Custom"}
]

# ---------------------------------------------------------------------------
# Layout helper components
# ---------------------------------------------------------------------------

def stat_card(card_id: str, label: str, value: str = "—") -> dbc.Card:
    return dbc.Card(
        dbc.CardBody([
            html.H6(label, className="text-muted mb-1", style={"fontSize": "0.75rem"}),
            html.H4(value, id=card_id, className="mb-0", style={"fontWeight": "600"}),
        ]),
        className="h-100",
        style={"backgroundColor": COL_BG_CARD, "border": "1px solid #333"},
    )


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
app.layout = dbc.Container(
    fluid=True,
    className="py-3",
    style={"maxWidth": "1600px"},
    children=[

        # Stores
        dcc.Store(id="flights-store", storage_type="session", data=json.dumps({"flights": [], "observer": None})),

        # --- ROW 1: Header ---
        dbc.Row([
            dbc.Col(
                html.Div([
                    html.H2("Flight Time Dilation Calculator",
                            className="mb-0", style={"fontWeight": "700", "letterSpacing": "0.5px"}),
                    html.P("How much did relativity affect your clock?",
                           className="text-muted mb-0", style={"fontSize": "0.9rem"}),
                ]),
            ),
            dbc.Col(
                dbc.Button(
                    "Print Report",
                    id="print-report-btn",
                    color="secondary",
                    size="sm",
                    outline=True,
                    className="mt-1",
                ),
                width="auto",
                className="d-flex align-items-center d-print-none",
            ),
        ], className="mb-3"),

        # --- ROW 2: Input + Summary ---
        dbc.Row([
            # Left: Input form
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("Add Flight", style={"backgroundColor": COL_BG_CARD}),
                    dbc.CardBody([
                        # API status warning
                        dbc.Alert(
                            API_ERROR,
                            id="api-warning",
                            color="danger",
                            is_open=not API_AVAILABLE,
                            className="mb-3 py-2",
                            style={"fontSize": "0.8rem"},
                        ),
                        dbc.Row([
                            dbc.Col([
                                dbc.Label("Flight Number", size="sm"),
                                dbc.Input(
                                    id="flight-number-input",
                                    placeholder="e.g. BA115",
                                    type="text",
                                    size="sm",
                                    disabled=not API_AVAILABLE,
                                ),
                            ], md=6),
                            dbc.Col([
                                dbc.Label("Date", size="sm"),
                                dbc.Input(
                                    id="flight-date-picker",
                                    placeholder="YYYY-MM-DD",
                                    type="date",
                                    size="sm",
                                    disabled=not API_AVAILABLE,
                                ),
                            ], md=6),
                        ], className="mb-2"),
                        dbc.Button(
                            "Add Flight",
                            id="add-flight-btn",
                            color="primary",
                            size="sm",
                            className="w-100 mb-2",
                            disabled=not API_AVAILABLE,
                        ),
                        dcc.Loading(
                            html.Div(id="status-message"),
                            type="dot",
                            color=COL_ACCENT,
                        ),
                    ]),
                ], style={"backgroundColor": COL_BG_CARD, "border": "1px solid #333"}, className="mb-3"),

                # Observer location
                dbc.Card([
                    dbc.CardHeader("Observer Location", style={"backgroundColor": COL_BG_CARD}),
                    dbc.CardBody([
                        dbc.Label("City", size="sm"),
                        dbc.Select(
                            id="observer-city-dropdown",
                            options=CITY_OPTIONS,
                            value="London",
                            size="sm",
                            className="mb-2",
                        ),
                        dbc.Row([
                            dbc.Col([
                                dbc.Label("Lat", size="sm"),
                                dbc.Input(id="observer-lat-input", type="number", size="sm",
                                          value=51.5074, step=0.0001),
                            ], md=4),
                            dbc.Col([
                                dbc.Label("Lon", size="sm"),
                                dbc.Input(id="observer-lon-input", type="number", size="sm",
                                          value=-0.1278, step=0.0001),
                            ], md=4),
                            dbc.Col([
                                dbc.Label("Elev (m)", size="sm"),
                                dbc.Input(id="observer-alt-input", type="number", size="sm",
                                          value=11, step=1),
                            ], md=4),
                        ]),
                    ]),
                ], style={"backgroundColor": COL_BG_CARD, "border": "1px solid #333"}),
            ], md=4, lg=3, className="d-print-none"),

            # Right: Summary stats
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader(
                        dbc.Row([
                            dbc.Col(html.Span("Cumulative Summary"), width="auto"),
                            dbc.Col(
                                dbc.ButtonGroup([
                                    dbc.Button("Export", id="export-btn", color="secondary",
                                               size="sm", outline=True),
                                    dbc.Button("CSV", id="export-csv-btn", color="secondary",
                                               size="sm", outline=True),
                                    dcc.Upload(
                                        id="import-upload",
                                        children=dbc.Button("Import", color="secondary",
                                                            size="sm", outline=True),
                                    ),
                                ], size="sm"),
                                width="auto",
                                className="ms-auto",
                            ),
                        ], align="center", className="g-0"),
                        style={"backgroundColor": COL_BG_CARD},
                    ),
                    dcc.Download(id="export-download"),
                    dcc.Download(id="export-csv-download"),
                    dbc.CardBody([
                        dbc.Row([
                            dbc.Col(stat_card("stat-flights", "Total Flights", "0"), md=2),
                            dbc.Col(stat_card("stat-hours", "Flight Hours", "0.0"), md=2),
                            dbc.Col(stat_card("stat-distance", "Distance (km)", "0"), md=2),
                            dbc.Col(stat_card("stat-grav-ns", "Gravity (ns)", "0.00"), md=2),
                            dbc.Col(stat_card("stat-vel-ns", "Velocity (ns)", "0.00"), md=2),
                            dbc.Col(stat_card("stat-total-ns", "Net Dilation (ns)", "0.00"), md=2),
                        ], className="mb-3 g-2"),
                        html.Div(id="aging-summary", className="text-center mb-3",
                                 style={"fontSize": "1rem", "color": COL_ACCENT}),
                        dbc.Row([
                            dbc.Col(width="auto"),
                            dbc.Col(
                                dbc.Switch(
                                    id="table-show-all-toggle",
                                    label="Show all flights",
                                    value=False,
                                    className="mb-0",
                                    style={"fontSize": "0.8rem"},
                                ),
                                width="auto",
                                className="ms-auto d-print-none",
                            ),
                        ], align="center", className="mb-2"),
                        dash_table.DataTable(
                            id="flights-table",
                            columns=[
                                {"name": "Flight", "id": "flight"},
                                {"name": "Date", "id": "date"},
                                {"name": "Route", "id": "route"},
                                {"name": "Duration", "id": "duration"},
                                {"name": "Avg Alt (ft)", "id": "avg_alt"},
                                {"name": "Grav (ns)", "id": "grav_ns"},
                                {"name": "Vel (ns)", "id": "vel_ns"},
                                {"name": "Net (ns)", "id": "net_ns"},
                            ],
                            data=[],
                            sort_action="native",
                            sort_mode="single",
                            style_table={"overflowX": "auto"},
                            style_header={
                                "backgroundColor": "#16213e",
                                "color": "#ccc",
                                "fontWeight": "600",
                                "fontSize": "0.75rem",
                                "border": "1px solid #333",
                                "cursor": "pointer",
                            },
                            style_cell={
                                "backgroundColor": COL_BG_CARD,
                                "color": "#ddd",
                                "fontSize": "0.8rem",
                                "border": "1px solid #333",
                                "padding": "6px 8px",
                            },
                            row_deletable=True,
                            page_size=10,
                        ),
                    ]),
                ], style={"backgroundColor": COL_BG_CARD, "border": "1px solid #333"}),
            ], md=8, lg=9),
        ], className="mb-3"),

        # --- ROW 3: Map + Time Series ---
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        dbc.Row([
                            dbc.Col(
                                html.H6("Flight Map", className="mb-0"),
                                width="auto",
                            ),
                            dbc.Col(
                                dbc.Switch(
                                    id="gravity-overlay-toggle",
                                    label="Gravity Overlay",
                                    value=False,
                                    className="mb-0",
                                    style={"fontSize": "0.8rem"},
                                ),
                                width="auto",
                                className="ms-auto",
                            ),
                        ], align="center", className="mb-2"),
                        dcc.Graph(
                            id="flight-map",
                            style={"height": "550px"},
                            config={"scrollZoom": True},
                        ),
                    ]),
                ], style={"backgroundColor": COL_BG_CARD, "border": "1px solid #333"}),
            ], md=7),

            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H6("Time Dilation Over Flight", className="mb-2"),
                        dcc.Graph(
                            id="dilation-timeseries",
                            style={"height": "550px"},
                        ),
                    ]),
                ], style={"backgroundColor": COL_BG_CARD, "border": "1px solid #333"}),
            ], md=5),
        ], className="mb-3"),

        # --- ROW 4: Altitude / Speed profile ---
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H6("Altitude & Speed Profile", className="mb-2"),
                        dcc.Graph(
                            id="altitude-speed-profile",
                            style={"height": "300px"},
                        ),
                    ]),
                ], style={"backgroundColor": COL_BG_CARD, "border": "1px solid #333"}),
            ], md=12),
        ]),
    ],
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_store(data_json: str) -> dict:
    if not data_json:
        return {"flights": [], "observer": None}
    return json.loads(data_json)


def _set_store(data: dict) -> str:
    return json.dumps(data)


def _get_observer(city_val, lat_val, lon_val, alt_val) -> dict:
    if city_val and city_val != "Custom" and city_val in CITIES:
        c = CITIES[city_val]
        return {"name": city_val, "lat": c["lat"], "lon": c["lon"], "elevation_m": c["elevation_m"]}
    try:
        return {
            "name": "Custom",
            "lat": float(lat_val or 0),
            "lon": float(lon_val or 0),
            "elevation_m": float(alt_val or 0),
        }
    except (ValueError, TypeError):
        return {"name": "London", "lat": 51.5074, "lon": -0.1278, "elevation_m": 11}


def _format_duration(seconds: int) -> str:
    h, m = divmod(int(seconds), 3600)
    m = m // 60
    return f"{h}h {m:02d}m"


def _empty_map_fig() -> go.Figure:
    fig = go.Figure(go.Scattermap(lat=[], lon=[], mode="markers"))
    fig.update_layout(
        map=dict(style="carto-darkmatter", center=dict(lat=30, lon=0), zoom=1.5),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=0, b=0),
    )
    return fig


def _empty_ts_fig(title: str = "") -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=50, r=20, t=30, b=40),
        xaxis_title="Elapsed Time (min)",
        yaxis_title="Cumulative Dilation (ns)",
        title=dict(text=title, font=dict(size=12)),
    )
    return fig


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

# 1. Observer city sync
@app.callback(
    [Output("observer-lat-input", "value"),
     Output("observer-lon-input", "value"),
     Output("observer-alt-input", "value")],
    Input("observer-city-dropdown", "value"),
    prevent_initial_call=True,
)
def sync_observer_fields(city):
    if city and city != "Custom" and city in CITIES:
        c = CITIES[city]
        return c["lat"], c["lon"], c["elevation_m"]
    return dash.no_update, dash.no_update, dash.no_update


# 2. Recompute dilation when observer location changes
@app.callback(
    [Output("flights-store", "data", allow_duplicate=True),
     Output("status-message", "children", allow_duplicate=True)],
    [Input("observer-lat-input", "value"),
     Input("observer-lon-input", "value"),
     Input("observer-alt-input", "value")],
    [State("observer-city-dropdown", "value"),
     State("flights-store", "data")],
    prevent_initial_call=True,
)
def recompute_on_observer_change(obs_lat, obs_lon, obs_alt, city, store_json):
    store = _get_store(store_json)
    flights = store.get("flights", [])
    if not flights:
        return dash.no_update, dash.no_update

    observer = _get_observer(city, obs_lat, obs_lon, obs_alt)

    for flight in flights:
        track = flight.get("track", [])
        if track:
            flight["dilation"] = compute_dilation(track, observer)
            distance = compute_track_distance(track)
            flight["stats"]["distance_km"] = round(distance, 1)

    store["observer"] = observer
    msg = dbc.Alert(
        f"Recalculated {len(flights)} flight(s) for observer at {observer.get('name', 'Custom')}",
        color="info", className="py-1 mb-0", duration=3000,
    )
    return _set_store(store), msg


# 3. Add flight
@app.callback(
    [Output("flights-store", "data"),
     Output("status-message", "children")],
    Input("add-flight-btn", "n_clicks"),
    [State("flight-number-input", "value"),
     State("flight-date-picker", "value"),
     State("observer-city-dropdown", "value"),
     State("observer-lat-input", "value"),
     State("observer-lon-input", "value"),
     State("observer-alt-input", "value"),
     State("flights-store", "data")],
    prevent_initial_call=True,
)
def add_flight(n_clicks, flight_num, flight_date, city, obs_lat, obs_lon, obs_alt, store_json):
    if not n_clicks:
        return dash.no_update, dash.no_update

    # Validate inputs
    if not flight_num or not flight_num.strip():
        return dash.no_update, dbc.Alert("Enter a flight number.", color="warning", className="py-1 mb-0")
    if not flight_date:
        return dash.no_update, dbc.Alert("Select a flight date.", color="warning", className="py-1 mb-0")

    flight_num = flight_num.strip().upper()
    observer = _get_observer(city, obs_lat, obs_lon, obs_alt)
    store = _get_store(store_json)

    try:
        flight_data = fetch_flight(fr24_api, flight_num, flight_date)
    except FlightFetchError as e:
        return dash.no_update, dbc.Alert(str(e), color="danger", className="py-1 mb-0")
    except Exception as e:
        return dash.no_update, dbc.Alert(f"Unexpected error: {e}", color="danger", className="py-1 mb-0")

    # Compute time dilation
    dilation = compute_dilation(flight_data["track"], observer)
    distance = compute_track_distance(flight_data["track"])

    # Compute flight stats
    alts_ft = [p["alt_m"] / 0.3048 for p in flight_data["track"]]
    speeds_kts = [p["gspeed_ms"] / 0.514444 for p in flight_data["track"]]

    flight_record = {
        "id": flight_data["id"],
        "flight_number": flight_data["flight_number"],
        "date": flight_data["date"],
        "origin": flight_data["origin"],
        "destination": flight_data["destination"],
        "duration_seconds": flight_data["duration_seconds"],
        "aircraft_type": flight_data.get("aircraft_type", ""),
        "track": flight_data["track"],
        "dilation": dilation,
        "stats": {
            "max_alt_ft": int(max(alts_ft)) if alts_ft else 0,
            "avg_alt_ft": int(np.mean(alts_ft)) if alts_ft else 0,
            "max_speed_kts": int(max(speeds_kts)) if speeds_kts else 0,
            "avg_speed_kts": int(np.mean(speeds_kts)) if speeds_kts else 0,
            "distance_km": round(distance, 1),
        },
    }

    store["flights"].append(flight_record)
    store["observer"] = observer

    msg = dbc.Alert(
        f"Added {flight_num} ({flight_data['origin']}-{flight_data['destination']}): "
        f"net dilation {dilation['total_ns']:+.2f} ns",
        color="success",
        className="py-1 mb-0",
        duration=5000,
    )
    return _set_store(store), msg


# 4. Remove flight (row deletion from DataTable)
@app.callback(
    Output("flights-store", "data", allow_duplicate=True),
    Input("flights-table", "data"),
    State("flights-store", "data"),
    prevent_initial_call=True,
)
def remove_flight(table_data, store_json):
    if table_data is None:
        return dash.no_update

    store = _get_store(store_json)
    current_flights = store.get("flights", [])

    # If table has fewer rows than store, a deletion happened
    if len(table_data) >= len(current_flights):
        return dash.no_update

    # Keep only flights whose IDs still appear in the table
    table_ids = {row.get("id") for row in table_data}
    store["flights"] = [f for f in current_flights if f["id"] in table_ids]
    return _set_store(store)


# 5. Update map
@app.callback(
    Output("flight-map", "figure"),
    [Input("flights-store", "data"),
     Input("gravity-overlay-toggle", "value")],
)
def update_map(store_json, show_gravity):
    store = _get_store(store_json)
    flights = store.get("flights", [])
    observer = store.get("observer")
    fig = go.Figure()

    # Gravity overlay
    if show_gravity:
        fig.add_trace(go.Densitymap(
            lat=GRAVITY_LATS,
            lon=GRAVITY_LONS,
            z=GRAVITY_VALS,
            radius=25,
            colorscale="Viridis",
            opacity=0.35,
            showscale=True,
            colorbar=dict(
                title=dict(text="g (m/s\u00b2)", font=dict(size=10)),
                len=0.4, x=0.01, y=0.5,
                tickfont=dict(size=9),
                bgcolor="rgba(0,0,0,0.5)",
            ),
            name="Gravity",
            hovertemplate="Lat: %{lat:.1f}\u00b0<br>Lon: %{lon:.1f}\u00b0<br>g: %{z:.4f} m/s\u00b2<extra></extra>",
        ))

    # Flight paths
    all_lats, all_lons = [], []
    for i, flight in enumerate(flights):
        color = FLIGHT_COLORS[i % len(FLIGHT_COLORS)]
        track = flight["track"]
        lats = [p["lat"] for p in track]
        lons = [p["lon"] for p in track]
        all_lats.extend(lats)
        all_lons.extend(lons)

        fig.add_trace(go.Scattermap(
            lat=lats, lon=lons,
            mode="lines",
            line=dict(width=3, color=color),
            name=f"{flight['flight_number']}",
            hovertemplate=(
                f"{flight['flight_number']}<br>"
                "Lat: %{lat:.2f}\u00b0<br>Lon: %{lon:.2f}\u00b0<extra></extra>"
            ),
        ))

        # Origin/destination markers
        if track:
            fig.add_trace(go.Scattermap(
                lat=[track[0]["lat"], track[-1]["lat"]],
                lon=[track[0]["lon"], track[-1]["lon"]],
                mode="markers+text",
                marker=dict(size=10, color=color),
                text=[flight["origin"], flight["destination"]],
                textposition="top center",
                textfont=dict(size=10, color=color),
                showlegend=False,
                hovertemplate="%{text}<extra></extra>",
            ))

    # Observer marker
    if observer:
        fig.add_trace(go.Scattermap(
            lat=[observer["lat"]], lon=[observer["lon"]],
            mode="markers+text",
            marker=dict(size=12, color=COL_ACCENT, symbol="star"),
            text=[observer.get("name", "Observer")],
            textposition="top center",
            textfont=dict(size=10, color=COL_ACCENT),
            name="Observer",
            hovertemplate=f"{observer.get('name', 'Observer')}<br>"
                          f"Elev: {observer.get('elevation_m', 0):.0f} m<extra></extra>",
        ))
        all_lats.append(observer["lat"])
        all_lons.append(observer["lon"])

    # Auto-fit bounds
    if all_lats:
        center_lat = (min(all_lats) + max(all_lats)) / 2
        center_lon = (min(all_lons) + max(all_lons)) / 2
        lat_range = max(all_lats) - min(all_lats)
        lon_range = max(all_lons) - min(all_lons)
        span = max(lat_range, lon_range, 5)
        zoom = max(1, min(10, 360 / span * 0.8))
    else:
        center_lat, center_lon, zoom = 30, 0, 1.5

    fig.update_layout(
        map=dict(style="carto-darkmatter", center=dict(lat=center_lat, lon=center_lon), zoom=zoom),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(x=0.99, y=0.99, xanchor="right", bgcolor="rgba(0,0,0,0.6)", font=dict(size=10)),
        showlegend=True,
    )
    return fig


# 6. Update time-series
@app.callback(
    Output("dilation-timeseries", "figure"),
    Input("flights-store", "data"),
)
def update_timeseries(store_json):
    store = _get_store(store_json)
    flights = store.get("flights", [])

    if not flights:
        return _empty_ts_fig("Add a flight to see time dilation")

    fig = go.Figure()

    for i, flight in enumerate(flights):
        wp = flight.get("dilation", {}).get("per_waypoint", [])
        if not wp:
            continue

        color = FLIGHT_COLORS[i % len(FLIGHT_COLORS)]
        ts_arr = [p["ts"] for p in wp]
        t0 = ts_arr[0]
        elapsed_min = [(t - t0) / 60.0 for t in ts_arr]

        label = flight["flight_number"]

        # Gravitational
        fig.add_trace(go.Scatter(
            x=elapsed_min,
            y=[p["grav_ns"] for p in wp],
            mode="lines",
            name=f"{label} Grav",
            line=dict(color=COL_GRAV, width=1.5, dash="dot"),
            legendgroup=label,
            hovertemplate="%{y:.2f} ns<extra>Gravity</extra>",
        ))

        # Velocity
        fig.add_trace(go.Scatter(
            x=elapsed_min,
            y=[p["vel_ns"] for p in wp],
            mode="lines",
            name=f"{label} Vel",
            line=dict(color=COL_VEL, width=1.5, dash="dot"),
            legendgroup=label,
            hovertemplate="%{y:.2f} ns<extra>Velocity</extra>",
        ))

        # Total
        fig.add_trace(go.Scatter(
            x=elapsed_min,
            y=[p["total_ns"] for p in wp],
            mode="lines",
            name=f"{label} Total",
            line=dict(color=color, width=2.5),
            legendgroup=label,
            hovertemplate="%{y:.2f} ns<extra>Total</extra>",
        ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=50, r=20, t=10, b=40),
        xaxis_title="Elapsed Time (min)",
        yaxis_title="Cumulative Dilation (ns)",
        legend=dict(font=dict(size=9), bgcolor="rgba(0,0,0,0.5)"),
        hovermode="x unified",
    )
    return fig


# 7. Update altitude/speed profile
@app.callback(
    Output("altitude-speed-profile", "figure"),
    Input("flights-store", "data"),
)
def update_alt_speed(store_json):
    store = _get_store(store_json)
    flights = store.get("flights", [])

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    if not flights:
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=50, r=50, t=10, b=40),
        )
        return fig

    for i, flight in enumerate(flights):
        track = flight.get("track", [])
        if not track:
            continue

        color = FLIGHT_COLORS[i % len(FLIGHT_COLORS)]
        ts_arr = [p["ts"] for p in track]
        t0 = ts_arr[0]

        # Downsample for display
        step = max(1, len(track) // 500)
        indices = list(range(0, len(track), step))
        if indices[-1] != len(track) - 1:
            indices.append(len(track) - 1)

        elapsed = [(ts_arr[j] - t0) / 60.0 for j in indices]
        alts = [track[j]["alt_m"] / 0.3048 for j in indices]  # back to feet for display
        speeds = [track[j]["gspeed_ms"] / 0.514444 for j in indices]  # back to knots

        label = flight["flight_number"]

        fig.add_trace(
            go.Scatter(x=elapsed, y=alts, mode="lines", name=f"{label} Alt",
                       line=dict(color=color, width=2),
                       hovertemplate="%{y:.0f} ft<extra>Altitude</extra>"),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(x=elapsed, y=speeds, mode="lines", name=f"{label} Speed",
                       line=dict(color=color, width=1, dash="dash"),
                       hovertemplate="%{y:.0f} kts<extra>Speed</extra>"),
            secondary_y=True,
        )

    fig.update_xaxes(title_text="Elapsed Time (min)")
    fig.update_yaxes(title_text="Altitude (ft)", secondary_y=False)
    fig.update_yaxes(title_text="Ground Speed (kts)", secondary_y=True)
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=50, r=50, t=10, b=40),
        legend=dict(font=dict(size=9), bgcolor="rgba(0,0,0,0.5)"),
        hovermode="x unified",
    )
    return fig


# 8. Update summary stats + table
@app.callback(
    [Output("stat-flights", "children"),
     Output("stat-hours", "children"),
     Output("stat-distance", "children"),
     Output("stat-grav-ns", "children"),
     Output("stat-vel-ns", "children"),
     Output("stat-total-ns", "children"),
     Output("aging-summary", "children"),
     Output("flights-table", "data", allow_duplicate=True)],
    Input("flights-store", "data"),
    prevent_initial_call=True,
)
def update_summary(store_json):
    store = _get_store(store_json)
    flights = store.get("flights", [])

    if not flights:
        return "0", "0.0", "0", "0.00", "0.00", "0.00", "", []

    total_flights = len(flights)
    total_seconds = sum(f.get("duration_seconds", 0) for f in flights)
    total_hours = total_seconds / 3600.0
    total_distance = sum(f.get("stats", {}).get("distance_km", 0) for f in flights)
    total_grav = sum(f.get("dilation", {}).get("gravitational_ns", 0) for f in flights)
    total_vel = sum(f.get("dilation", {}).get("velocity_ns", 0) for f in flights)
    total_ns = sum(f.get("dilation", {}).get("total_ns", 0) for f in flights)

    if total_ns >= 0:
        aging_text = f"You aged {abs(total_ns):.2f} ns MORE than your ground observer"
    else:
        aging_text = f"You aged {abs(total_ns):.2f} ns LESS than your ground observer"

    table_data = []
    for f in flights:
        d = f.get("dilation", {})
        s = f.get("stats", {})
        table_data.append({
            "id": f["id"],
            "flight": f["flight_number"],
            "date": f["date"],
            "route": f"{f.get('origin', '?')} - {f.get('destination', '?')}",
            "duration": _format_duration(f.get("duration_seconds", 0)),
            "avg_alt": f"{s.get('avg_alt_ft', 0):,}",
            "grav_ns": f"{d.get('gravitational_ns', 0):+.2f}",
            "vel_ns": f"{d.get('velocity_ns', 0):+.2f}",
            "net_ns": f"{d.get('total_ns', 0):+.2f}",
        })

    return (
        str(total_flights),
        f"{total_hours:.1f}",
        f"{total_distance:,.0f}",
        f"{total_grav:+.2f}",
        f"{total_vel:+.2f}",
        f"{total_ns:+.2f}",
        aging_text,
        table_data,
    )


# 9. Export flights data (JSON)
@app.callback(
    Output("export-download", "data"),
    Input("export-btn", "n_clicks"),
    State("flights-store", "data"),
    prevent_initial_call=True,
)
def export_flights(n_clicks, store_json):
    if not n_clicks:
        return dash.no_update
    store = _get_store(store_json)
    if not store.get("flights"):
        return dash.no_update

    # Strip full track data to keep export size reasonable — keep only summary + dilation
    export_data = {
        "version": 1,
        "exported_at": datetime.utcnow().isoformat() + "Z",
        "observer": store.get("observer"),
        "flights": [],
    }
    for f in store["flights"]:
        export_flight = {
            "id": f["id"],
            "flight_number": f["flight_number"],
            "date": f["date"],
            "origin": f.get("origin", "?"),
            "destination": f.get("destination", "?"),
            "duration_seconds": f.get("duration_seconds", 0),
            "aircraft_type": f.get("aircraft_type", ""),
            "dilation": f.get("dilation", {}),
            "stats": f.get("stats", {}),
            "track": f.get("track", []),
        }
        export_data["flights"].append(export_flight)

    return dcc.send_string(
        json.dumps(export_data, indent=2),
        filename=f"flight_dilation_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json",
    )


# 10. Export CSV
@app.callback(
    Output("export-csv-download", "data"),
    Input("export-csv-btn", "n_clicks"),
    State("flights-store", "data"),
    prevent_initial_call=True,
)
def export_csv(n_clicks, store_json):
    if not n_clicks:
        return dash.no_update
    store = _get_store(store_json)
    flights = store.get("flights", [])
    if not flights:
        return dash.no_update

    import csv
    import io

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "Flight", "Date", "Origin", "Destination", "Route", "Duration",
        "Aircraft", "Distance (km)", "Max Alt (ft)", "Avg Alt (ft)",
        "Max Speed (kts)", "Avg Speed (kts)",
        "Gravity (ns)", "Velocity (ns)", "Net Dilation (ns)",
    ])
    for f in flights:
        d = f.get("dilation", {})
        s = f.get("stats", {})
        writer.writerow([
            f["flight_number"],
            f["date"],
            f.get("origin", "?"),
            f.get("destination", "?"),
            f"{f.get('origin', '?')}-{f.get('destination', '?')}",
            _format_duration(f.get("duration_seconds", 0)),
            f.get("aircraft_type", ""),
            s.get("distance_km", 0),
            s.get("max_alt_ft", 0),
            s.get("avg_alt_ft", 0),
            s.get("max_speed_kts", 0),
            s.get("avg_speed_kts", 0),
            f"{d.get('gravitational_ns', 0):+.2f}",
            f"{d.get('velocity_ns', 0):+.2f}",
            f"{d.get('total_ns', 0):+.2f}",
        ])

    return dcc.send_string(
        buf.getvalue(),
        filename=f"flight_dilation_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.csv",
    )


# 11. Import flights data
@app.callback(
    [Output("flights-store", "data", allow_duplicate=True),
     Output("status-message", "children", allow_duplicate=True)],
    Input("import-upload", "contents"),
    State("import-upload", "filename"),
    State("flights-store", "data"),
    prevent_initial_call=True,
)
def import_flights(contents, filename, store_json):
    if contents is None:
        return dash.no_update, dash.no_update

    import base64
    try:
        content_type, content_string = contents.split(",")
        decoded = base64.b64decode(content_string).decode("utf-8")
        import_data = json.loads(decoded)
    except Exception:
        return dash.no_update, dbc.Alert(
            "Failed to parse file. Expected a JSON export file.",
            color="danger", className="py-1 mb-0",
        )

    imported_flights = import_data.get("flights", [])
    if not imported_flights:
        return dash.no_update, dbc.Alert(
            "No flights found in the imported file.",
            color="warning", className="py-1 mb-0",
        )

    # Validate each flight has required fields
    required = {"id", "flight_number", "date", "dilation"}
    for f in imported_flights:
        if not required.issubset(f.keys()):
            return dash.no_update, dbc.Alert(
                f"Invalid flight data in import: missing {required - f.keys()}",
                color="danger", className="py-1 mb-0",
            )

    store = _get_store(store_json)

    # Merge: add imported flights, skip duplicates by id
    existing_ids = {f["id"] for f in store.get("flights", [])}
    new_flights = [f for f in imported_flights if f["id"] not in existing_ids]
    store["flights"].extend(new_flights)

    # Use imported observer if we don't have one
    if import_data.get("observer") and not store.get("observer"):
        store["observer"] = import_data["observer"]

    msg = dbc.Alert(
        f"Imported {len(new_flights)} flight(s) from {filename}"
        + (f" ({len(imported_flights) - len(new_flights)} duplicates skipped)" if len(new_flights) < len(imported_flights) else ""),
        color="success", className="py-1 mb-0", duration=5000,
    )
    return _set_store(store), msg


# 12. Table show-all toggle
@app.callback(
    Output("flights-table", "page_size"),
    Input("table-show-all-toggle", "value"),
    State("flights-store", "data"),
)
def toggle_table_page_size(show_all, store_json):
    if show_all:
        store = _get_store(store_json)
        return max(len(store.get("flights", [])), 10)
    return 10


# 13. Print report — clientside callback triggers window.print()
#     Also temporarily zooms the map out to show the whole world.
app.clientside_callback(
    """
    function(n_clicks) {
        if (!n_clicks) return window.dash_clientside.no_update;

        // Zoom the map out to world view for print
        var mapGraph = document.getElementById('flight-map');
        if (mapGraph && mapGraph._fullLayout) {
            // Plotly relayout to world zoom
            Plotly.relayout(mapGraph, {
                'map.center': {lat: 20, lon: 0},
                'map.zoom': 1.0
            });
        }

        // Small delay so the map re-renders before print dialog opens
        setTimeout(function() {
            window.print();
        }, 600);

        return window.dash_clientside.no_update;
    }
    """,
    Output("print-report-btn", "n_clicks"),
    Input("print-report-btn", "n_clicks"),
    prevent_initial_call=True,
)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8050))
    debug = os.environ.get("DASH_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
