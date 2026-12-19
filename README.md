# UpRight

**Local-first fall detection with instant alerts.**

UpRight is a Python-based fall detection prototype that uses computer vision to detect potential falls through a camera or video stream.

## Features

- Real-time human pose detection
- Fall detection with multi-frame confirmation
- Support for multiple people
- Fall snapshots saved locally
- Telegram and SMS alert support

## Privacy

Video processing is performed locally on the user's system. Images are not sent to external AI services.

## Project Status

Under development.

## Disclaimer

UpRight is a software prototype, not a medical device or certified safety system. It does not replace emergency services, a caregiver, or a dedicated emergency button.

## Feature Extraction and Performance Benchmark

UpRight extracts torso angle, bounding-box aspect ratio, hip center position, and torso length from pose keypoints.

### Benchmark Environment

| Component | Specification |
|---|---|
| CPU | Intel Core i3-12100F |
| GPU | NVIDIA GeForce RTX 2060 SUPER (not used) |
| RAM | 15.8 GB |
| OS | Windows 10 Pro |
| Python | 3.12.10 |
| PyTorch | 2.15.0+cpu |
| Processing Device | CPU |

### FPS Benchmark Results

Video source: Test CCTV.mp4  
Source video FPS: 30  
Warm-up frames: 3 (excluded from measurements)

| Image Size | Frame Stride | Frames Read | Frames Processed | Time (s) | Processed FPS | Read FPS | Real-time Factor |
|---|---:|---:|---:|---:|---:|---:|---:|
| 640 | 1 | 989 | 989 | 52.56 | 18.82 | 18.82 | 0.63x |
| 480 | 1 | 989 | 989 | 38.54 | 25.66 | 25.66 | 0.86x |
| 480 | 2 | 989 | 495 | 20.48 | 24.17 | 48.30 | 1.61x |

The benchmark was performed using CPU inference. The GPU was not used.

With image size 480 and frame stride 2, the application processed the video faster than its original playback speed, while analyzing every second frame.