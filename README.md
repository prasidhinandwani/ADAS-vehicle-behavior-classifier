# ADAS Video & Scenario Dataset (Detection + Behavior Classification)

This repository contains a simple ADAS (Advanced Driver Assistance Systems) demo that:
- Detects and tracks vehicles using YOLOv8 (`yolov8n.pt`) and DeepSORT-style tracking from `ultralytics`;
- Runs a small physics/Kalman filter to compute velocities/accelerations for tracked objects;
- Classifies short time-windows of motion into `brake`, `normal`, or `swerve` using a small TFLite model (`model.tflite`);
- Includes a scenario generator (`generate_scenarios.py`) that synthesizes labeled CSV training samples.

---

**Project structure**

- `main_video_adas.py` — main demo: reads a video, runs YOLO tracking, computes physics features, and classifies behavior using a TFLite model.
- `generate_scenarios.py` — creates synthetic realistic scenario CSVs in `adas_training_data_v2/` (normal, brake, swerve).
- `model.tflite` — TFLite model used by `main_video_adas.py` (expected to output three confidences: brake, normal, swerve).
- `yolov8n.pt` — YOLOv8 model weights used for vehicle/person detection/tracking (required by `ultralytics` API).
- `adas_training_data_v2/` — generated CSV dataset (many `brake.*.csv`, `normal.*.csv`, `swerve.*.csv` files).
- `requirements.txt` — pinned minimal runtime dependencies for this repo.
- `installed_packages.txt` — a full `pip freeze` from the environment used when generating `requirements.txt`.

---

**Quick setup (Windows PowerShell)**

1. Create and activate a virtual environment (recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r .\requirements.txt
```

Notes:
- `requirements.txt` (root) contains the core pinned packages used by the project:

```
numpy==2.2.6
opencv-python==4.12.0.88
tensorflow==2.20.0
ultralytics==8.3.233
filterpy==1.4.5
```

- The environment used to produce the pinned list included additional packages such as `torch`/`torchvision` and dev tools — see `installed_packages.txt` if you want to recreate the exact environment.
- If you only need to run the TFLite model and want a smaller install on edge devices, replace `tensorflow` with an appropriate `tflite-runtime` build for your platform (see note in `requirements.txt`).

---

**Generate synthetic dataset**

`generate_scenarios.py` synthesizes labeled CSV files describing short time-windows (1 second by default at 30 Hz) for three behavior classes: `normal`, `brake`, and `swerve`.

Usage:

```powershell
python .\generate_scenarios.py
```

This will create `SAMPLES_PER_CLASS * 3` CSV files inside `adas_training_data_v2/`. Each CSV file has the header:

```
timestamp,vx,vy,ax,ay
```

- `timestamp`: milliseconds since window start
- `vx`: lateral velocity (m/s) — important for swerve
- `vy`: longitudinal velocity (m/s)
- `ax`: lateral acceleration (m/s^2)
- `ay`: longitudinal acceleration (m/s^2) — important for braking

Example file names: `brake.0.csv`, `normal.5.csv`, `swerve.12.csv`.

The generator includes configurable parameters at the top of the file, such as `SAMPLES_PER_CLASS`, `DURATION_SEC`, and noise levels to increase realism.

---

**Run the demo (`main_video_adas.py`)**

By default `main_video_adas.py` contains top-level constants you can edit:

- `VIDEO_PATH` — path to the input video (default: `highway.mp4`). You can use any compatible video file or a webcam device by passing `0` to `cv2.VideoCapture` (requires small code change).
- `MODEL_PATH` — path to the TFLite model (default: `model.tflite`). The code attempts to detect quantization from input tensor quantization values.

To run the demo:

```powershell
python .\main_video_adas.py
```

What it does:
- Loads a YOLOv8 tracker (`yolov8n.pt`) and the TFLite interpreter.
- Tracks detected objects, computes a short history window of estimated velocities/accelerations using a Kalman filter, and passes the window to the TFLite model for classification.
- Displays an overlayed window `ADAS Detection` with labels (`normal`, `brake`, `swerve`) and per-object bounding boxes and confidences.

Notes & tips:
- Ensure `model.tflite` and `yolov8n.pt` are present in the working directory or update `MODEL_PATH` and the YOLO constructor path.
- If the TFLite interpreter fails to load on Windows due to missing native runtime, consider installing full `tensorflow` (already in `requirements.txt`) or using a prebuilt `tflite-runtime` wheel matching your Python/OS.
- The script tries to detect quantized input tensors and adjust the preprocessing; if you convert or replace `model.tflite`, ensure its input layout matches the code (a flat vector formed from `EI_WINDOW_SIZE` history entries).

---

**Additional / optional dependencies**

Depending on how you run YOLO and whether you want GPU acceleration, you may need additional packages:

- `torch` and `torchvision` (for some Ultralytics configurations)
- CUDA/cuDNN drivers if you want GPU inference with PyTorch-backed YOLO (not required for CPU runs)

If you want the exact environment used to generate these files, see `installed_packages.txt` and optionally create a `requirements-full.txt` from it.

---

**Troubleshooting**

- "CRITICAL ERROR: Cannot open video": verify `VIDEO_PATH` is correct and that codecs are installed. Try opening the file in VLC to confirm.
- "Error loading models": check `MODEL_PATH` and `yolov8n.pt` file permissions. Inspect the printed exception stack for more details.
- If YOLO tracking returns empty results, ensure the `ultralytics` version is compatible with your `torch` installation.



---

