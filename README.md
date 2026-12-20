# UpRight

**Local-first fall detection with instant alerts.**

UpRight is a Python-based fall detection prototype that uses computer vision to detect potential falls through a webcam, IP camera, RTSP stream, or video file.

Video processing runs locally on the user's system. The project uses YOLO pose estimation and person tracking to extract body position and movement features for fall detection.

## Features

- Human pose estimation using YOLO26
- Person tracking with ByteTrack
- Support for multiple people
- Geometric feature extraction from body keypoints
- Fall detection with multi-frame confirmation
- Local fall snapshot storage
- Telegram and SMS alert support
- Support for webcam, RTSP streams, and video files

## How It Works

The planned processing pipeline is:

1. Capture frames from a camera or video source.
2. Detect human poses and track people using YOLO and ByteTrack.
3. Extract body features such as torso angle, bounding-box aspect ratio, hip position, and torso length.
4. Analyze movement over time to identify potential falls.
5. Confirm a fall using a multi-frame state machine.
6. Save a snapshot and send configured alerts.

## Feature Extraction

UpRight includes independent geometry functions in `src/upright/features.py`.

| Function | Description |
|---|---|
| `torso_angle_deg()` | Calculates the torso angle relative to the vertical axis. |
| `bbox_aspect()` | Calculates bounding-box width divided by height. |
| `hip_center_y()` | Calculates the average vertical position of the two hips. |
| `torso_length()` | Calculates the distance between the shoulder center and hip center. |

These functions use pose keypoints and bounding-box coordinates. They do not require a camera or a YOLO model.

Low-confidence or unusable keypoints are handled safely.

## Privacy

Video frames are processed locally on the user's system. Images are not sent to external AI model services for inference.

If alert integrations are enabled, configured alert messages or snapshots may be transmitted through Telegram or the selected SMS provider.

## Performance Benchmark

The benchmark measures frame reading, pose estimation, and person tracking. Model loading and the first three warm-up frames are excluded from the reported measurements.

### Test Environment

| Component | Specification |
|---|---|
| CPU | Intel Core i3-12100F |
| GPU | NVIDIA GeForce RTX 2060 SUPER (8 GB) |
| RAM | 15.8 GB |
| Operating System | Windows 10 Pro |
| Python | 3.12.10 |
| CPU PyTorch | 2.15.0+cpu |
| GPU PyTorch | 2.16.0+cu132 |

The CPU and GPU benchmarks were performed in separate Python virtual environments.

### Benchmark Results

Test video: `Test CCTV.mp4`

Original video frame rate: 30 FPS

Warm-up frames: 3 (excluded from measurements)

| Device | Image Size | Frame Stride | Frames Read | Frames Processed | Time (s) | Processed FPS | Read FPS | Real-time Factor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | 640 | 1 | 989 | 989 | 52.56 | 18.82 | 18.82 | 0.63x |
| CPU | 480 | 1 | 989 | 989 | 38.54 | 25.66 | 25.66 | 0.86x |
| CPU | 480 | 2 | 989 | 495 | 20.48 | 24.17 | 48.30 | 1.61x |
| NVIDIA GPU | 640 | 1 | 989 | 989 | 13.30 | 74.36 | 74.36 | 2.48x |

### CPU vs GPU

At image size 640 with every frame processed:

- CPU performance: 18.82 FPS
- GPU performance: 74.36 FPS
- GPU speed improvement: approximately 3.95x

The GPU benchmark exceeded the 30 FPS target while processing every frame.

The GPU result demonstrates a substantial performance improvement using the NVIDIA RTX 2060 SUPER.

### Running the Benchmark

Run these commands from the project root.

CPU benchmark:

```powershell
.\.venv312\Scripts\Activate.ps1

python eval/benchmark_fps.py "data/test_videos/Test CCTV.mp4" --imgsz 640

python eval/benchmark_fps.py "data/test_videos/Test CCTV.mp4" --imgsz 480

python eval/benchmark_fps.py "data/test_videos/Test CCTV.mp4" --imgsz 480 --frame-stride 2
```

GPU benchmark:

```powershell
.\.venv312-gpu\Scripts\Activate.ps1

python eval/benchmark_fps.py "data/test_videos/Test CCTV.mp4" --imgsz 640
```

Available options:

- `--imgsz`: Sets the pose model input image size.
- `--frame-stride`: Sets how many frames to skip between processed frames.
- `--warmup`: Sets the number of warm-up frames excluded from measurement. Default is 3.

A frame stride of 2 processes every second frame. This reduces the number of frames analyzed and may affect detection accuracy.

## Testing and Code Quality

The project uses pytest for automated tests and Ruff for code quality checks.

Run the checks from the development environment:

```powershell
.\.venv312\Scripts\Activate.ps1

ruff check .
ruff format --check .
pytest -q
```

During T3 validation, all 112 automated tests passed and Ruff checks completed successfully.

## Project Status

Under development.

## Disclaimer

UpRight is a software prototype, not a medical device or certified safety system. It does not replace emergency services, a caregiver, or a dedicated emergency button.