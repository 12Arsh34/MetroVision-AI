import time
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from stream_service import get_stream_service
from ui import (
    render_alerts,
    render_metrics,
    render_prediction_chart,
    render_trend,
    render_zones,
)

FRAME_WIDTH = 960
FRAME_HEIGHT = 540
ZONE_COLUMNS = ["x1", "y1", "x2", "y2"]


def _inject_styles():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&display=swap');

        :root {
            --bg: #07111f;
            --panel: rgba(10, 21, 38, 0.82);
            --panel-strong: rgba(14, 28, 49, 0.94);
            --line: rgba(109, 154, 198, 0.22);
            --text: #f4efe6;
            --muted: #9cb3c9;
            --accent: #44d1a3;
            --accent-2: #f6a04d;
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(68, 209, 163, 0.16), transparent 28%),
                radial-gradient(circle at top right, rgba(246, 160, 77, 0.14), transparent 24%),
                linear-gradient(180deg, #06101b 0%, #091525 100%);
            color: var(--text);
        }

        [data-testid="stAppViewContainer"] {
            font-family: "Space Grotesk", sans-serif;
        }

        [data-testid="stHeader"] {
            background: rgba(0, 0, 0, 0);
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(8, 18, 31, 0.97), rgba(12, 24, 40, 0.95));
            border-right: 1px solid var(--line);
        }

        [data-testid="stMetric"] {
            background: linear-gradient(180deg, rgba(13, 27, 46, 0.96), rgba(9, 20, 35, 0.96));
            border: 1px solid var(--line);
            border-radius: 18px;
            padding: 0.85rem 1rem;
            box-shadow: 0 18px 40px rgba(0, 0, 0, 0.16);
        }

        [data-testid="stMetricLabel"] {
            color: var(--muted);
            font-size: 0.82rem;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }

        [data-testid="stMetricValue"] {
            color: var(--text);
            font-weight: 700;
        }

        .metro-hero {
            background: linear-gradient(135deg, rgba(10, 24, 41, 0.96), rgba(7, 18, 30, 0.92));
            border: 1px solid var(--line);
            border-radius: 24px;
            padding: 1.2rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 22px 50px rgba(0, 0, 0, 0.2);
        }

        .metro-kicker {
            color: var(--accent);
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.16em;
            margin-bottom: 0.45rem;
        }

        .metro-title {
            color: var(--text);
            font-size: 2.2rem;
            line-height: 1;
            margin: 0;
            font-weight: 700;
        }

        .metro-subtitle {
            color: var(--muted);
            margin-top: 0.55rem;
            font-size: 1rem;
        }

        .metro-section {
            color: var(--text);
            font-size: 1.15rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin: 0.5rem 0 0.75rem 0;
        }

        .metro-panel {
            background: linear-gradient(180deg, rgba(13, 27, 46, 0.94), rgba(8, 18, 31, 0.94));
            border: 1px solid var(--line);
            border-radius: 22px;
            padding: 0.9rem 1rem 1rem;
            box-shadow: 0 20px 45px rgba(0, 0, 0, 0.14);
            min-height: 100%;
        }

        .metro-panel img {
            border-radius: 16px;
        }

        .metro-panel-title {
            color: var(--text);
            font-size: 1.1rem;
            font-weight: 700;
            margin-bottom: 0.75rem;
        }

        .metro-status {
            background: linear-gradient(90deg, rgba(68, 209, 163, 0.12), rgba(246, 160, 77, 0.08));
            border: 1px solid var(--line);
            border-radius: 16px;
            padding: 0.8rem 1rem;
            color: var(--muted);
            margin-bottom: 0.75rem;
        }

        .stAlert {
            border-radius: 16px;
            border: 1px solid var(--line);
        }

        hr {
            border-color: rgba(109, 154, 198, 0.16) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_hero():
    st.markdown(
        """
        <div class="metro-hero">
            <div class="metro-kicker">Predictive Surveillance</div>
            <h1 class="metro-title">Smart Metro Crowd Monitoring</h1>
            <div class="metro-subtitle">
                Live detection, tracking, zone congestion, heatmap activity, and 60-second crowd forecasting in one control room.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _section_title(label):
    st.markdown(f'<div class="metro-section">{label}</div>', unsafe_allow_html=True)


def _default_state():
    st.session_state.setdefault("people_history", [])
    st.session_state.setdefault("predicted_people_history", [])
    st.session_state.setdefault("active_config", None)
    st.session_state.setdefault("displayed_snapshot", None)
    st.session_state.setdefault("last_analytics_update", 0.0)
    st.session_state.setdefault("last_history_marker", None)
    st.session_state.setdefault(
        "zone_rows",
        pd.DataFrame(columns=ZONE_COLUMNS, data=[]),
    )


def _sanitize_zones(zone_df):
    zones = []
    if zone_df is None or zone_df.empty:
        return zones

    for record in zone_df.to_dict("records"):
        values = []
        valid = True
        for key, limit in zip(
            ZONE_COLUMNS, [FRAME_WIDTH, FRAME_HEIGHT, FRAME_WIDTH, FRAME_HEIGHT]
        ):
            value = record.get(key)
            if value in ("", None):
                valid = False
                break
            try:
                value = int(value)
            except (TypeError, ValueError):
                valid = False
                break
            value = max(0, min(limit, value))
            values.append(value)
        if not valid:
            continue
        x1, y1, x2, y2 = values
        if x1 == x2 or y1 == y2:
            continue
        zones.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
    return zones


def _stream_config(source_path, model_path, zones):
    return {
        "source_path": str(source_path),
        "model_path": str(model_path),
        "zones": list(zones),
    }


def _render_stream_panel(title, stream_url):
    st.markdown(
        f"""
        <div class="metro-panel">
            <div class="metro-panel-title">{title}</div>
            <img src="{stream_url}" style="display:block;width:100%;height:auto;" />
        </div>
        """,
        unsafe_allow_html=True,
    )


def _empty_snapshot(status):
    return {
        "people_count": 0,
        "density": "LOW",
        "future_people_count": 0,
        "future_density": "LOW",
        "prediction_confidence": 0.0,
        "forecast_horizon_seconds": 60,
        "status": status,
        "zones": {},
        "actual_history": [],
        "predicted_history": [],
        "error": None,
    }


def main():
    st.set_page_config(layout="wide")
    _default_state()
    _inject_styles()
    _render_hero()

    service = get_stream_service()
    default_source = PROJECT_ROOT / "videos" / "metro.mp4"
    default_model = PROJECT_ROOT / "yolov8l.pt"

    with st.sidebar:
        st.header("Controls")
        source_path = Path(
            st.text_input("Video Source", value=str(default_source))
        ).expanduser()
        model_path = Path(
            st.text_input("Model Path", value=str(default_model))
        ).expanduser()
        analytics_refresh = st.slider(
            "Analytics Refresh (seconds)",
            min_value=0.5,
            max_value=5.0,
            value=2.0,
            step=0.5,
        )
        st.caption("Video stays live. Charts and predictive analytics update on this interval.")
        st.caption(
            f"Zone coordinates use the processed frame size {FRAME_WIDTH}x{FRAME_HEIGHT}."
        )
        zone_df = st.data_editor(
            st.session_state.zone_rows,
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "x1": st.column_config.NumberColumn(
                    "x1", min_value=0, max_value=FRAME_WIDTH, step=1
                ),
                "y1": st.column_config.NumberColumn(
                    "y1", min_value=0, max_value=FRAME_HEIGHT, step=1
                ),
                "x2": st.column_config.NumberColumn(
                    "x2", min_value=0, max_value=FRAME_WIDTH, step=1
                ),
                "y2": st.column_config.NumberColumn(
                    "y2", min_value=0, max_value=FRAME_HEIGHT, step=1
                ),
            },
            key="zone_editor",
        )
        st.session_state.zone_rows = zone_df
        start_clicked = st.button("Start", use_container_width=True)
        stop_clicked = st.button("Stop", use_container_width=True)
        reset_clicked = st.button("Reset Charts", use_container_width=True)

    if reset_clicked:
        st.session_state.people_history = []
        st.session_state.predicted_people_history = []
        st.session_state.last_analytics_update = 0.0
        st.session_state.last_history_marker = None

    zones = _sanitize_zones(zone_df)
    configured_zone_count = len(zones)
    config = _stream_config(source_path, model_path, zones)

    if start_clicked:
        service.start_stream(
            config["source_path"], config["model_path"], zones=config["zones"]
        )
        st.session_state.active_config = config
        st.session_state.last_analytics_update = 0.0
        st.session_state.last_history_marker = None

    if stop_clicked:
        service.stop_stream()
        st.session_state.active_config = None
        st.session_state.last_analytics_update = 0.0
        st.session_state.last_history_marker = None

    if st.session_state.active_config and st.session_state.active_config != config:
        service.start_stream(
            config["source_path"], config["model_path"], zones=config["zones"]
        )
        st.session_state.active_config = config
        st.session_state.last_analytics_update = 0.0
        st.session_state.last_history_marker = None

    _section_title("System Snapshot")
    metric_cols = st.columns(6)
    current_people_metric = metric_cols[0].empty()
    current_density_metric = metric_cols[1].empty()
    future_people_metric = metric_cols[2].empty()
    future_density_metric = metric_cols[3].empty()
    confidence_metric = metric_cols[4].empty()
    status_metric = metric_cols[5].empty()

    _section_title("Live Monitoring")
    stream_cols = st.columns(2)
    with stream_cols[0]:
        _render_stream_panel("Live Surveillance Feed", service.get_stream_urls()["video"])
    with stream_cols[1]:
        _render_stream_panel("Crowd Heatmap", service.get_stream_urls()["heatmap"])

    _section_title("Analytics")
    analytics_cols = st.columns(3)
    trend_chart = analytics_cols[0].empty()
    prediction_chart = analytics_cols[1].empty()
    zone_chart = analytics_cols[2].empty()

    _section_title("Alerts")
    alert_panel = st.empty()
    footer_panel = st.empty()

    @st.fragment(run_every=0.25)
    def analytics_fragment():
        current_time = time.time()
        latest_snapshot = service.snapshot()

        snapshot_committed = False
        if (
            st.session_state.displayed_snapshot is None
            or current_time - st.session_state.last_analytics_update >= analytics_refresh
            or latest_snapshot["status"] != "Running"
        ):
            st.session_state.displayed_snapshot = latest_snapshot
            st.session_state.last_analytics_update = current_time
            snapshot_committed = True

        snapshot = st.session_state.displayed_snapshot or latest_snapshot

        if snapshot["status"] == "Error":
            error_snapshot = _empty_snapshot("Error")
            render_metrics(
                current_people_metric,
                current_density_metric,
                future_people_metric,
                future_density_metric,
                confidence_metric,
                status_metric,
                error_snapshot,
            )
            render_trend(trend_chart, st.session_state.people_history)
            render_prediction_chart(
                prediction_chart,
                st.session_state.people_history,
                st.session_state.predicted_people_history,
            )
            render_zones(
                zone_chart,
                snapshot.get("zones", {}),
                configured_count=configured_zone_count,
            )
            st.error(snapshot["error"] or "Stream processing failed.")
            return

        if snapshot["status"] != "Running":
            idle_snapshot = _empty_snapshot(snapshot["status"])
            render_metrics(
                current_people_metric,
                current_density_metric,
                future_people_metric,
                future_density_metric,
                confidence_metric,
                status_metric,
                idle_snapshot,
            )
            render_trend(trend_chart, st.session_state.people_history)
            render_prediction_chart(
                prediction_chart,
                st.session_state.people_history,
                st.session_state.predicted_people_history,
            )
            render_zones(zone_chart, {}, configured_count=configured_zone_count)
            st.info("Press Start to begin live inference in the dashboard.")
            return

        render_metrics(
            current_people_metric,
            current_density_metric,
            future_people_metric,
            future_density_metric,
            confidence_metric,
            status_metric,
            snapshot,
        )

        history_marker = (
            snapshot.get("people_count"),
            snapshot.get("future_people_count"),
            snapshot.get("future_density"),
            st.session_state.last_analytics_update,
        )
        if snapshot_committed and history_marker != st.session_state.last_history_marker:
            st.session_state.people_history.append(snapshot["people_count"])
            st.session_state.predicted_people_history.append(snapshot["future_people_count"])
            st.session_state.people_history = st.session_state.people_history[-200:]
            st.session_state.predicted_people_history = (
                st.session_state.predicted_people_history[-200:]
            )
            st.session_state.last_history_marker = history_marker

        render_trend(trend_chart, st.session_state.people_history)
        render_prediction_chart(
            prediction_chart,
            st.session_state.people_history,
            st.session_state.predicted_people_history,
        )
        render_zones(
            zone_chart,
            snapshot["zones"],
            configured_count=configured_zone_count,
        )
        render_alerts(alert_panel, snapshot)
        footer_panel.markdown(
            f"""
            <div class="metro-status">
                FPS: {snapshot.get('fps', 0.0):.2f} |
                Forecast horizon: {snapshot['forecast_horizon_seconds']}s |
                Active zones: {len(snapshot['zones'])}
            </div>
            """,
            unsafe_allow_html=True,
        )

    analytics_fragment()


if __name__ == "__main__":
    main()
