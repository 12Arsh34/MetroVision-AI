# Smart Metro Crowd Monitoring

Smart Metro Crowd Monitoring is a computer vision project for detecting, tracking, visualizing, and forecasting crowd movement inside a metro environment. It combines YOLOv8 person detection, ByteTrack-based tracking, zone-level congestion analysis, heatmap generation, and a live Streamlit dashboard with short-term crowd prediction.

The system is designed to answer two practical questions in real time:

- What is happening right now?
- What is likely to happen next?

That makes it useful for crowd supervision, congestion monitoring, and early warning scenarios inside stations, platforms, or controlled transit areas.

## Features

- Real-time person detection using YOLOv8
- Multi-object tracking using ByteTrack
- Live people counting
- Density classification: `LOW`, `MEDIUM`, `HIGH`
- Zone-based crowd monitoring
- Heatmap visualization
- Live Streamlit dashboard
- 60-second crowd forecasting using a lightweight ML predictor
- Prediction confidence scoring
- Early crowd surge alerts

## Tech Stack

- Python
- OpenCV
- Ultralytics YOLOv8
- ByteTrack
- Streamlit
- NumPy
- Pandas

## Project Structure

```text
metro_yolo/
|-- dashboard/
|   |-- app.py
|   |-- dashboard.py
|   |-- inference.py
|   |-- stream_service.py
|   `-- ui.py
|-- src/
|   |-- detect_people.py
|   |-- predictor.py
|   |-- runtime_config.py
|   `-- utils.py
|-- tests/
|   |-- test_inference.py
|   `-- test_stream.py
|-- videos/
|   `-- metro.mp4
|-- yolov8n.pt
|-- yolov8m.pt
|-- yolov8l.pt
`-- requirements.txt
```

## How It Works

The processing pipeline is:

```text
Video Input
-> YOLOv8 Detection
-> ByteTrack Tracking
-> People Counting
-> Density Estimation
-> Zone Monitoring
-> Heatmap Generation
-> Rolling Crowd History
-> ML-Based Crowd Forecasting
-> Streamlit Dashboard
```

### Current Detection Model

By default, the project uses:

- `yolov8l.pt` for person detection
- ByteTrack for tracking

Only the `person` class is tracked in the current implementation.

## Installation

### 1. Create and activate a virtual environment

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

## Running the Project

### Run the dashboard

From the project root:

```powershell
cd "C:\Users\Shoaib Kazi\OneDrive\metro_yolo"
& ".\.venv\Scripts\python.exe" -m streamlit run .\dashboard\dashboard.py
```

After startup, Streamlit will give you a local URL, usually:

```text
http://localhost:8501
```

### What the dashboard shows

- Current people count
- Current crowd density
- Predicted people count after 60 seconds
- Predicted future density
- Prediction confidence
- Live surveillance feed
- Crowd heatmap
- Crowd trend chart
- Actual vs predicted chart
- Zone congestion chart
- Live alerts

## Dashboard Controls

The sidebar provides:

- `Video Source`
- `Model Path`
- `Analytics Refresh`
- Zone coordinate editor
- `Start`
- `Stop`
- `Reset Charts`

### Zone configuration

Zones are entered manually using coordinates:

- `x1`, `y1`, `x2`, `y2`

These coordinates are based on the processed frame size:

```text
960 x 540
```

Example zone:

```text
x1 = 80
y1 = 120
x2 = 350
y2 = 400
```

## Crowd Prediction Module

The prediction logic lives in:

- [src/predictor.py](src/predictor.py)

It uses a lightweight time-series forecasting approach based on recent crowd history.

### Current behaviour

- Maintains a rolling history of people count
- Uses recent values to train a lightweight regression model
- Predicts future people count approximately 60 seconds ahead
- Converts predicted count to a crowd density label
- Returns a confidence estimate

### Prediction output

Example:

```text
Current Crowd: MEDIUM
Predicted Crowd (next 60s): HIGH
Predicted Count: 26
Confidence: 78%
```

## Files You Should Know

### `src/detect_people.py`

Handles:

- YOLOv8 inference
- ByteTrack tracking
- people counting
- density classification
- zone counting
- heatmap generation

### `src/predictor.py`

Handles:

- rolling-history forecasting
- lightweight ML model fitting
- future people count prediction
- future density conversion
- confidence calculation

### `dashboard/stream_service.py`

Handles:

- background live processing
- MJPEG stream generation for dashboard video
- asynchronous predictor training
- prediction overlay on video frames
- data snapshot delivery to the dashboard

### `dashboard/app.py`

Main Streamlit dashboard application.

### `dashboard/ui.py`

Contains dashboard rendering helpers for metrics, charts, and alerts.

## Running Tests

```powershell
& ".\.venv\Scripts\python.exe" -m unittest discover -s tests -v
```

Current tests cover:

- utility functions
- FPS calculation
- basic trend prediction helper behaviour
- stream generator integration

## Using a Custom YOLO Model

If you want to switch to your own model later, replace the model path in the dashboard sidebar or update the default value in the app.

Examples:

- `yolov8n.pt`
- `yolov8m.pt`
- `yolov8l.pt`
- your own trained weight file such as `best.pt`

## Training Your Own Model

This repository is currently set up for inference and dashboard monitoring. If you want to train a custom crowd/person model, the usual next steps are:

1. Collect and label images or video frames
2. Prepare data in YOLO format
3. Train with Ultralytics YOLO
4. Export the best weights
5. Replace the model path in the dashboard with your trained model

Example training command:

```powershell
yolo task=detect mode=train model=yolov8n.pt data=your_dataset.yaml epochs=50 imgsz=640
```

After training, your best model is usually saved as:

```text
runs/detect/train/weights/best.pt
```

Then use that file in the dashboard.

## Notes

- The live video is streamed inside the dashboard using a local MJPEG service.
- Analytics update at a slower interval than the video to keep charts readable.
- Forecast quality improves once enough history has been collected during runtime.
- The current prediction model is intentionally lightweight so it does not block inference.

## Future Improvements

- Replace the lightweight predictor with a stronger forecasting model
- Add a formal training pipeline for a custom YOLO model
- Add UI-based zone drawing instead of numeric zone entry
- Store historical analytics to disk or database
- Add support for RTSP/IP camera streams
- Add model evaluation dashboards

## Author Notes

This project is structured as a practical applied computer vision system rather than a research prototype. The focus is on keeping the live monitoring pipeline responsive while still adding useful predictive analytics on top of detection and tracking.
