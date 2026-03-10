import json
import socket
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from http import server

import cv2

from src.detect_people import CrowdDetector
from src.predictor import CrowdPredictor
from src.utils import calculate_fps


class _ThreadedHTTPServer(server.ThreadingHTTPServer):
    daemon_threads = True


class ProcessedStreamService:
    def __init__(self, host="127.0.0.1"):
        self.host = host
        self.port = self._find_free_port()
        self._lock = threading.Lock()
        self._server = None
        self._server_thread = None
        self._worker_thread = None
        self._stop_event = threading.Event()
        self._detector = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="predictor-train")
        self._training_future = None
        self._predictor = CrowdPredictor(window_size=20, horizon_steps=60, min_history=50)
        self._latest_frames = {"video": None, "heatmap": None}
        self._latest_metrics = {
            "people_count": 0,
            "density": "LOW",
            "zones": {},
            "fps": 0.0,
            "trend_direction": "STABLE",
            "future_people_count": 0,
            "future_density": "LOW",
            "prediction_confidence": 0.0,
            "forecast_horizon_seconds": 60,
            "actual_history": [],
            "predicted_history": [],
            "status": "Stopped",
            "error": None,
        }
        self._stream_config = None
        self._count_history = deque(maxlen=200)
        self._predicted_history = deque(maxlen=200)
        self._ensure_server()

    def _find_free_port(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((self.host, 0))
            return sock.getsockname()[1]

    def _make_handler(self):
        service = self

        class StreamHandler(server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/health":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps(service.snapshot()).encode("utf-8"))
                    return

                if self.path not in ("/video.mjpg", "/heatmap.mjpg"):
                    self.send_response(404)
                    self.end_headers()
                    return

                stream_key = "video" if self.path == "/video.mjpg" else "heatmap"
                self.send_response(200)
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()

                try:
                    while True:
                        frame_bytes = service.get_frame(stream_key)
                        if frame_bytes is None:
                            time.sleep(0.03)
                            continue
                        header = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(frame_bytes)}\r\n\r\n".encode("utf-8")
                        )
                        self.wfile.write(header)
                        self.wfile.write(frame_bytes)
                        self.wfile.write(b"\r\n")
                        time.sleep(0.03)
                except (BrokenPipeError, ConnectionResetError):
                    return

            def log_message(self, format, *args):
                return

        return StreamHandler

    def _ensure_server(self):
        if self._server is not None:
            return
        self._server = _ThreadedHTTPServer((self.host, self.port), self._make_handler())
        self._server_thread = threading.Thread(
            target=self._server.serve_forever,
            name="processed-stream-http",
            daemon=True,
        )
        self._server_thread.start()

    def get_stream_urls(self):
        return {
            "video": f"http://{self.host}:{self.port}/video.mjpg",
            "heatmap": f"http://{self.host}:{self.port}/heatmap.mjpg",
        }

    def get_frame(self, stream_key):
        with self._lock:
            return self._latest_frames.get(stream_key)

    def snapshot(self):
        with self._lock:
            return dict(self._latest_metrics)

    def start_stream(self, source_path, model_path, frame_size=(960, 540), zones=None):
        config = {
            "source_path": str(source_path),
            "model_path": str(model_path),
            "frame_size": tuple(frame_size),
            "zones": list(zones or []),
        }
        if self._stream_config == config and self.is_running():
            return

        self.stop_stream()
        self._stop_event = threading.Event()
        self._stream_config = config
        self._predictor = CrowdPredictor(window_size=20, horizon_steps=60, min_history=50)
        with self._lock:
            self._latest_frames = {"video": None, "heatmap": None}
            self._count_history.clear()
            self._predicted_history.clear()
            self._latest_metrics = {
                "people_count": 0,
                "density": "LOW",
                "zones": {},
                "fps": 0.0,
                "trend_direction": "STABLE",
                "future_people_count": 0,
                "future_density": "LOW",
                "prediction_confidence": 0.0,
                "forecast_horizon_seconds": 60,
                "actual_history": [],
                "predicted_history": [],
                "status": "Starting",
                "error": None,
            }

        self._worker_thread = threading.Thread(
            target=self._run_stream,
            args=(config,),
            name="processed-stream-worker",
            daemon=True,
        )
        self._worker_thread.start()

    def _run_stream(self, config):
        prev_time = None
        last_sample_time = 0.0
        try:
            self._detector = CrowdDetector(
                model_path=config["model_path"],
                source=config["source_path"],
                frame_size=config["frame_size"],
                zones=config["zones"],
            )

            while not self._stop_event.is_set():
                output = self._detector.process_next_frame()
                if output is None:
                    with self._lock:
                        self._latest_metrics["status"] = "Stopped"
                    break

                fps, prev_time = calculate_fps(prev_time)
                current_time = time.time()
                if current_time - last_sample_time >= 1.0:
                    last_sample_time = current_time
                    self._count_history.append(output["people_count"])
                    self._maybe_train_predictor()

                prediction = self._predictor.predict(list(self._count_history))
                if len(self._predicted_history) < len(self._count_history):
                    self._predicted_history.append(prediction["future_people_count"])

                output["video_frame"] = self._annotate_prediction(output["video_frame"], prediction)
                output["heatmap_frame"] = self._annotate_prediction(output["heatmap_frame"], prediction)

                video_ok, video_bytes = cv2.imencode(".jpg", output["video_frame"])
                heat_ok, heat_bytes = cv2.imencode(".jpg", output["heatmap_frame"])
                if not video_ok or not heat_ok:
                    continue

                with self._lock:
                    self._latest_frames["video"] = video_bytes.tobytes()
                    self._latest_frames["heatmap"] = heat_bytes.tobytes()
                    self._latest_metrics = {
                        "people_count": output["people_count"],
                        "density": output["density"],
                        "zones": output["zones"],
                        "fps": fps,
                        "trend_direction": prediction["trend_direction"],
                        "future_people_count": prediction["future_people_count"],
                        "future_density": prediction["future_density"],
                        "prediction_confidence": prediction["prediction_confidence"],
                        "forecast_horizon_seconds": 60,
                        "actual_history": list(self._count_history),
                        "predicted_history": list(self._predicted_history)[-len(self._count_history):],
                        "status": "Running",
                        "error": None,
                    }
        except Exception as exc:
            with self._lock:
                self._latest_metrics["status"] = "Error"
                self._latest_metrics["error"] = str(exc)
        finally:
            if self._detector is not None:
                self._detector.release()
                self._detector = None

    def _maybe_train_predictor(self):
        if len(self._count_history) < self._predictor.min_history:
            return
        if self._training_future is not None and not self._training_future.done():
            return
        history_snapshot = list(self._count_history)
        self._training_future = self._executor.submit(self._predictor.fit, history_snapshot)

    def stop_stream(self):
        self._stop_event.set()
        if self._detector is not None:
            self._detector.release()
            self._detector = None
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)
        self._worker_thread = None
        self._stream_config = None
        with self._lock:
            self._latest_metrics["status"] = "Stopped"

    def is_running(self):
        return self._worker_thread is not None and self._worker_thread.is_alive()

    def _annotate_prediction(self, frame, prediction):
        annotated = frame.copy()
        cv2.putText(
            annotated,
            f"Future Count (60s): {prediction['future_people_count']}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            annotated,
            f"Future Density: {prediction['future_density']}",
            (20, 155),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            annotated,
            f"Prediction Confidence: {int(prediction['prediction_confidence'] * 100)}%",
            (20, 190),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        return annotated


_SERVICE = None
_SERVICE_LOCK = threading.Lock()


def get_stream_service():
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is None:
            _SERVICE = ProcessedStreamService()
        return _SERVICE
