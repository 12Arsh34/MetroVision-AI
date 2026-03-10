import pandas as pd


def render_metrics(
    current_people_metric,
    current_density_metric,
    future_people_metric,
    future_density_metric,
    confidence_metric,
    status_metric,
    output,
):
    current_people_metric.metric("Current People", output["people_count"])
    current_density_metric.metric("Current Crowd", output["density"])
    future_people_metric.metric(
        f"Predicted ({output['forecast_horizon_seconds']}s)", output["future_people_count"]
    )
    future_density_metric.metric("Future Density", output["future_density"])
    confidence_metric.metric(
        "Prediction Confidence", f"{int(output['prediction_confidence'] * 100)}%"
    )
    status_metric.metric("System Status", output["status"])


def render_trend(trend_chart, history):
    trend_chart.subheader("Crowd Trend")
    base_history = history if history else [0]
    trend_df = pd.DataFrame({"Actual": base_history})
    trend_df["Smoothed"] = trend_df["Actual"].rolling(window=8, min_periods=1).mean()
    trend_chart.line_chart(trend_df)


def render_prediction_chart(prediction_chart, actual_history, predicted_history):
    prediction_chart.subheader("Actual vs Predicted Crowd")
    actual_series = actual_history if actual_history else [0]
    predicted_series = predicted_history if predicted_history else [0]
    target_len = max(len(actual_series), len(predicted_series))
    actual_series = actual_series + [actual_series[-1]] * (target_len - len(actual_series))
    predicted_series = predicted_series + [predicted_series[-1]] * (
        target_len - len(predicted_series)
    )
    forecast_df = pd.DataFrame(
        {
            "Actual": actual_series,
            "Predicted": predicted_series,
        }
    )
    prediction_chart.line_chart(forecast_df)


def render_zones(zone_chart, zones, configured_count=0):
    zone_chart.subheader("Zone Congestion")
    if zones:
        zone_df = pd.DataFrame.from_dict(zones, orient="index", columns=["People"])
    else:
        placeholder_count = max(configured_count, 1)
        zone_df = pd.DataFrame(
            {"People": [0] * placeholder_count},
            index=[f"Zone {i + 1}" for i in range(placeholder_count)],
        )
    zone_chart.bar_chart(zone_df)


def render_alerts(alert_panel, output):
    alert = None
    if output["future_density"] == "HIGH":
        alert = f"Crowd surge expected in {output['forecast_horizon_seconds']} seconds"
    elif output["density"] == "HIGH":
        alert = "OVERCROWDING DETECTED"

    for zone, count in output["zones"].items():
        if count > 15:
            alert = f"{zone} overcrowded"

    if alert:
        alert_panel.error(alert)
    else:
        alert_panel.success("System Normal")
