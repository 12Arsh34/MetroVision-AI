import cv2
import time

def resize_frame(frame, width=960, height=540):
    """Resize frame to given dimensions for faster processing."""
    return cv2.resize(frame, (width, height))

def calculate_fps(prev_time):
    """Calculate FPS given previous timestamp."""
    current = time.time()
    fps = 1.0 / (current - prev_time) if prev_time and current > prev_time else 0.0
    return fps, current


def density_from_count(person_count):
    if person_count < 10:
        return "LOW"
    if person_count < 25:
        return "MEDIUM"
    return "HIGH"


def predict_crowd_trend(history, lookback=8, horizon=5):
    if not history:
        return {
            "trend_direction": "STABLE",
            "predicted_count": 0,
            "predicted_density": "LOW",
        }

    window = history[-lookback:]
    if len(window) < 2:
        predicted_count = int(window[-1])
        return {
            "trend_direction": "STABLE",
            "predicted_count": predicted_count,
            "predicted_density": density_from_count(predicted_count),
        }

    deltas = [curr - prev for prev, curr in zip(window, window[1:])]
    avg_delta = sum(deltas) / len(deltas)
    projected = max(0, int(round(window[-1] + (avg_delta * horizon))))

    if avg_delta > 0.35:
        trend_direction = "RISING"
    elif avg_delta < -0.35:
        trend_direction = "FALLING"
    else:
        trend_direction = "STABLE"

    return {
        "trend_direction": trend_direction,
        "predicted_count": projected,
        "predicted_density": density_from_count(projected),
    }
