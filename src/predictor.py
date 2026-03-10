import threading
from dataclasses import dataclass

import numpy as np

from src.utils import density_from_count


@dataclass
class PredictorState:
    coefficients: np.ndarray | None = None
    intercept: float = 0.0
    rmse: float | None = None
    trained: bool = False


class CrowdPredictor:
    def __init__(self, window_size=20, horizon_steps=60, min_history=50):
        self.window_size = window_size
        self.horizon_steps = horizon_steps
        self.min_history = min_history
        self._state = PredictorState()
        self._lock = threading.Lock()

    def _build_dataset(self, history):
        series = np.asarray(history, dtype=np.float32)
        if len(series) < self.window_size + self.horizon_steps:
            return None, None

        features = []
        targets = []
        limit = len(series) - self.window_size - self.horizon_steps + 1
        for start_idx in range(limit):
            end_idx = start_idx + self.window_size
            target_idx = end_idx + self.horizon_steps - 1
            features.append(series[start_idx:end_idx])
            targets.append(series[target_idx])

        if not features:
            return None, None
        return np.asarray(features, dtype=np.float32), np.asarray(targets, dtype=np.float32)

    def fit(self, history):
        x_train, y_train = self._build_dataset(history)
        if x_train is None or y_train is None:
            return False

        design = np.hstack([x_train, np.ones((x_train.shape[0], 1), dtype=np.float32)])
        solution, _, _, _ = np.linalg.lstsq(design, y_train, rcond=None)
        coefficients = solution[:-1]
        intercept = float(solution[-1])
        predictions = (x_train @ coefficients) + intercept
        rmse = float(np.sqrt(np.mean((predictions - y_train) ** 2)))

        with self._lock:
            self._state = PredictorState(
                coefficients=coefficients,
                intercept=intercept,
                rmse=rmse,
                trained=True,
            )
        return True

    def _fallback_prediction(self, history):
        if not history:
            predicted_count = 0
            trend_direction = "STABLE"
        elif len(history) == 1:
            predicted_count = int(history[-1])
            trend_direction = "STABLE"
        else:
            recent = history[-min(len(history), 8):]
            deltas = [curr - prev for prev, curr in zip(recent, recent[1:])]
            avg_delta = sum(deltas) / len(deltas)
            predicted_count = max(0, int(round(recent[-1] + (avg_delta * self.horizon_steps))))
            if avg_delta > 0.35:
                trend_direction = "RISING"
            elif avg_delta < -0.35:
                trend_direction = "FALLING"
            else:
                trend_direction = "STABLE"

        return {
            "future_people_count": predicted_count,
            "future_density": density_from_count(predicted_count),
            "prediction_confidence": 0.35,
            "trend_direction": trend_direction,
            "model_ready": False,
        }

    def predict(self, history):
        history = list(history)
        if len(history) < self.window_size:
            return self._fallback_prediction(history)

        with self._lock:
            state = self._state

        if not state.trained or state.coefficients is None:
            return self._fallback_prediction(history)

        features = np.asarray(history[-self.window_size:], dtype=np.float32)
        predicted = float((features @ state.coefficients) + state.intercept)
        predicted = max(0, int(round(predicted)))

        if len(history) >= 2:
            delta = predicted - history[-1]
            if delta > 1:
                trend_direction = "RISING"
            elif delta < -1:
                trend_direction = "FALLING"
            else:
                trend_direction = "STABLE"
        else:
            trend_direction = "STABLE"

        rmse = state.rmse if state.rmse is not None else max(1.0, predicted * 0.2)
        confidence = max(0.1, min(0.99, 1.0 - (rmse / max(10.0, predicted + 5.0))))

        return {
            "future_people_count": predicted,
            "future_density": density_from_count(predicted),
            "prediction_confidence": round(confidence, 2),
            "trend_direction": trend_direction,
            "model_ready": True,
        }
