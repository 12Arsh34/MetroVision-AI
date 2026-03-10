import json
import logging
import os
import time
from pathlib import Path

import cv2
import numpy as np
from src.runtime_config import PROJECT_ROOT
from ultralytics import YOLO

logging.getLogger("ultralytics").setLevel(logging.ERROR)


class CrowdDetector:
    def __init__(
        self,
        model_path="yolov8l.pt",
        source="videos/metro.mp4",
        frame_size=(900, 600),
        zones=None,
        conf=0.20,
        imgsz=960,
        tracker="bytetrack.yaml",
        heat_decay=0.95,
        heat_radius=50,
        max_runtime=None,
    ):
        self.model_path = str(Path(model_path))
        self.source = str(Path(source))
        self.model = YOLO(self.model_path)
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise ValueError(f"Unable to open video source: {self.source}")
        self.frame_size = frame_size
        self.zones = zones or []
        self.conf = conf
        self.imgsz = imgsz
        self.tracker = tracker
        self.heat_decay = heat_decay
        self.heat_radius = heat_radius
        self.max_runtime = max_runtime
        self.start_time = time.time()
        self.heatmap = None
        self.zone_colors = [
            (0, 255, 0),
            (0, 165, 255),
            (255, 0, 255),
            (255, 255, 0),
        ]

    def _density_from_count(self, person_count):
        if person_count < 10:
            return "LOW", (0, 255, 0)
        if person_count < 25:
            return "MEDIUM", (0, 255, 255)
        return "HIGH", (0, 0, 255)

    def _draw_zones(self, frame, zone_counts):
        zone_layer = frame.copy()

        for i, (zx1, zy1, zx2, zy2) in enumerate(self.zones):
            color = self.zone_colors[i % len(self.zone_colors)]
            cv2.rectangle(zone_layer, (zx1, zy1), (zx2, zy2), color, -1)

        blended = cv2.addWeighted(zone_layer, 0.2, frame, 0.8, 0)

        for i, (zx1, zy1, zx2, zy2) in enumerate(self.zones):
            color = self.zone_colors[i % len(self.zone_colors)]
            cv2.rectangle(blended, (zx1, zy1), (zx2, zy2), color, 3)
            cv2.putText(
                blended,
                f"Zone {i + 1}: {zone_counts[i]}",
                (zx1 + 10, zy1 + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )

        return blended

    def process_next_frame(self):
        if self.max_runtime and (time.time() - self.start_time > self.max_runtime):
            return None

        ret, frame = self.cap.read()
        if not ret:
            return None

        frame = cv2.resize(frame, self.frame_size)
        h, w = frame.shape[:2]

        if self.heatmap is None:
            self.heatmap = np.zeros((h, w), dtype=np.float32)

        results = self.model.track(
            frame,
            persist=True,
            classes=[0],
            tracker=self.tracker,
            conf=self.conf,
            imgsz=self.imgsz,
            verbose=False,
        )
        result = results[0]

        person_count = 0
        zone_counts = [0] * len(self.zones)
        self.heatmap *= self.heat_decay

        video_frame = frame.copy()

        if result.boxes.id is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            ids = result.boxes.id.cpu().numpy()

            for box, track_id in zip(boxes, ids):
                x1, y1, x2, y2 = map(int, box)
                person_count += 1

                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                cv2.circle(self.heatmap, (cx, cy), self.heat_radius, 2, -1)

                cv2.rectangle(video_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    video_frame,
                    f"ID {int(track_id)}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

                for i, (zx1, zy1, zx2, zy2) in enumerate(self.zones):
                    if zx1 < cx < zx2 and zy1 < cy < zy2:
                        zone_counts[i] += 1

        heatmap_blur = cv2.GaussianBlur(self.heatmap, (51, 51), 0)
        heatmap_norm = cv2.normalize(heatmap_blur, None, 0, 255, cv2.NORM_MINMAX).astype(
            np.uint8
        )
        heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)
        heatmap_frame = cv2.addWeighted(frame, 0.7, heatmap_color, 0.5, 0)

        density, density_color = self._density_from_count(person_count)

        cv2.putText(
            video_frame,
            f"People Count: {person_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            video_frame,
            f"Density: {density}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            density_color,
            2,
        )

        cv2.putText(
            heatmap_frame,
            f"People Count: {person_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            heatmap_frame,
            f"Density: {density}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            density_color,
            2,
        )

        if self.zones:
            video_frame = self._draw_zones(video_frame, zone_counts)
            heatmap_frame = self._draw_zones(heatmap_frame, zone_counts)

        zone_dict = {f"Zone {i + 1}": count for i, count in enumerate(zone_counts)}
        return {
            "video_frame": video_frame,
            "heatmap_frame": heatmap_frame,
            "people_count": person_count,
            "density": density,
            "zones": zone_dict,
        }

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def save_metrics(people_count, density, zone_counts, path="data/metrics.json"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "people_count": people_count,
                "density": density,
                "zones": zone_counts,
            },
            f,
        )


def run_standalone():
    detector = CrowdDetector(
        model_path=str(PROJECT_ROOT / "yolov8l.pt"),
        source=str(PROJECT_ROOT / "videos" / "metro.mp4"),
        max_runtime=60,
    )
    os.makedirs(PROJECT_ROOT / "data", exist_ok=True)

    while True:
        output = detector.process_next_frame()
        if output is None:
            break

        save_metrics(
            output["people_count"],
            output["density"],
            output["zones"],
            path=str(PROJECT_ROOT / "data" / "metrics.json"),
        )
        cv2.imshow("Metro Crowd Monitoring", output["video_frame"])
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    detector.release()
    cv2.destroyAllWindows()



if __name__ == "__main__":
    run_standalone()
