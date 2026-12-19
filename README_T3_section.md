## Feature extraction (`src/upright/features.py`)

Small, pure functions (NumPy only, no camera and no model) that turn a person's
pose into numbers the fall detector can reason about. Keypoints are the COCO
array of shape `(17, 3)` = `(x, y, confidence)`; image `y` grows downward.

| Function | Returns | Notes |
|---|---|---|
| `torso_angle_deg(kp, min_conf=0.5)` | `0°` upright … `90°` horizontal | Uses shoulders (5, 6) and hips (11, 12); `atan2(abs(dx), abs(dy))`, so lean direction and head-up/down do not matter |
| `bbox_aspect(box)` | width / height | `> 1` means a wide box (often lying down); `None` for a zero or invalid box |
| `hip_center_y(kp, min_conf=0.5)` | average y of hips 11 and 12 | Grows when the person drops (y is downward) |
| `torso_length(kp, min_conf=0.5)` | pixel distance shoulder centre → hip centre | Body-size reference for "torso lengths per second" |

Rules shared by all of them:

- A required keypoint below `min_conf` (or NaN) → the function returns `None` ("not enough evidence"); it never guesses.
- A wrongly shaped array (not `(17, 3)`) or a box that is not four numbers → `ValueError` (it is a bug, not a bad frame).

## FPS benchmark (`eval/benchmark_fps.py`)

Measures the real end-to-end speed: reading frames + pose estimation + tracking.
Run it from the project root with the virtual environment active.

```powershell
python eval/benchmark_fps.py "data/test_videos/Test CCTV.mp4" --imgsz 640
python eval/benchmark_fps.py "data/test_videos/Test CCTV.mp4" --imgsz 480
python eval/benchmark_fps.py "data/test_videos/Test CCTV.mp4" --imgsz 480 --frame-stride 2
```

| Option | Meaning |
|---|---|
| `--imgsz N` | Pose image size for this run (default: `pose.imgsz` in `config.yaml`) |
| `--frame-stride N` | Process every N-th frame (`1` = every frame, `2` = every second frame). The skipped frames are still read |
| `--warmup N` | Frames processed before timing starts (default `3`) |

How it is measured:

- Model loading and the one-time weights download are **not** timed.
- **Warm-up frames are excluded** from every reported number (the first inferences are slower). They still go through the same tracker, so tracking continues without a break.
- Timing uses `time.perf_counter()` around the whole loop.
- **Average processed FPS** = frames processed / elapsed seconds. The report also shows how many video frames were read per second and the real-time factor (1.00x or more = keeps up with the video's own FPS).

### Benchmark results

> **Not measured yet.** Run the three commands above on your laptop, then replace
> the placeholders below with the real numbers. Do not publish numbers you did not measure.

Laptop used:

| Item | Value |
|---|---|
| CPU | `TODO: fill in` |
| GPU | `TODO: fill in (or "none / integrated")` |
| RAM | `TODO: fill in` |
| OS | `TODO: fill in` |
| Python | `TODO: fill in` |
| Ultralytics version | `TODO: fill in` |
| Test video | `TODO: fill in (name, resolution, length, video FPS)` |

Results (paste the "README row" printed by the script):

| imgsz | stride | frames read | frames processed | elapsed (s) | processed FPS |
|---|---|---|---|---|---|
| 640 | 1 | `TODO` | `TODO` | `TODO` | `TODO` |
| 480 | 1 | `TODO` | `TODO` | `TODO` | `TODO` |
| 480 | 2 | `TODO` | `TODO` | `TODO` | `TODO` |