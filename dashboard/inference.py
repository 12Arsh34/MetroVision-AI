import streamlit as st
from src import runtime_config  # noqa: F401
from ultralytics import YOLO

from src.detect_people import CrowdDetector
from src.utils import calculate_fps

@st.cache_resource
def load_model(model_path: str):
    """Load YOLO model once and cache it."""
    return YOLO(model_path)

def video_stream(source_path: str, model_path: str, frame_size=(960, 540)):
    """Generator that yields processed frames with FPS and detector overlays."""
    detector = CrowdDetector(
        model_path=model_path,
        source=source_path,
        frame_size=frame_size,
    )
    detector.model = load_model(model_path)  # use cached model
    prev_time = None
    while True:
        output = detector.process_next_frame()
        if output is None:
            break
        fps, prev_time = calculate_fps(prev_time)
        output["fps"] = fps
        yield output
    detector.release()
