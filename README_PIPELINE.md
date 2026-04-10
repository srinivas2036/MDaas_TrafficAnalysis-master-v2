# DeepStream Traffic Analytics Pipeline

## Overview

This repository implements a modular, production-oriented traffic analytics workflow built on NVIDIA DeepStream.

The solution is intentionally split into three stages so each stage can be validated independently:

1. **Detection and tracking**: run vehicle detection and multi-object tracking, then save track-level data to CSV.
2. **Lane and road inference**: consume the tracking CSV, infer roads and lanes from trajectories, and generate an `nvdsanalytics` configuration.
3. **Full analytics execution**: run DeepStream again with the generated analytics configuration to produce enriched analytics outputs, metrics, and optional annotated video.

This design gives you:

- clear separation of concerns
- reproducible intermediate artifacts
- easier debugging and quality control
- the ability to re-run analytics generation without re-running inference
- support for dynamic input video resolution

---

## Architecture at a Glance

```text
Input video
   |
   v
[ Script 1: detect_and_track_production.py ]
   |-- tracking.csv
   |-- optional tracking_output.mp4
   v
[ Script 2: build_nvdsanalytics_config_production.py ]
   |-- nvdsanalytics_config.txt
   |-- lanes_debug.png
   v
[ Script 3: full_analytics_pipeline_production.py ]
   |-- analytics_output.mp4
   |-- traffic_metrics.csv
   |-- lane_stats.csv
   |-- road_stats.csv
   |-- lane_timeseries.csv
   |-- road_timeseries.csv
```

---

## Files

### Core scripts

- `detect_and_track_production.py`
- `build_nvdsanalytics_config_production.py`
- `full_analytics_pipeline_production.py`

### Required configs

- `dstest1_pgie_config.txt`
- `tracker_config.txt`

### Generated artifacts

- `tracking.csv`
- `nvdsanalytics_config.txt`
- `lanes_debug.png`
- `analytics_output.mp4`
- `traffic_metrics.csv`
- `lane_stats.csv`
- `road_stats.csv`
- `lane_timeseries.csv`
- `road_timeseries.csv`

---

## Prerequisites

## Hardware

- NVIDIA GPU supported by DeepStream
- CUDA-compatible driver properly installed

## Software

- NVIDIA DeepStream 8.x
- Python with:
  - `opencv-python`
  - `numpy`
  - `pandas`
  - `matplotlib`
  - `scikit-learn`
- GStreamer runtime and DeepStream Python bindings (`pyds`)

## Validation checks

Before running the pipeline, verify:

```bash
nvidia-smi
python3 -c "import pyds; print('pyds OK')"
gst-inspect-1.0 nvstreammux
```

---

## Input Assumptions

The current pipeline is best suited for:

- fixed traffic cameras
- highways or arterial roads with stable perspective
- mostly straight or mildly curved roads
- enough vehicle flow to form stable trajectory clusters
- one or more carriageways with multiple lanes

It is less reliable for:

- intersections
- merge/diverge ramps with heavy weaving
- very sparse traffic
- highly unstable tracking IDs

---

## Stage 1: Detection and Tracking

### Purpose

This stage performs vehicle detection and tracking and exports a compact tracking CSV.

### Script

```bash
python3 detect_and_track_production.py input.mp4 \
  --pgie-config dstest1_pgie_config.txt \
  --tracker-config tracker_config.txt \
  --output-csv tracking.csv
```

### Optional rendered tracking video

```bash
python3 detect_and_track_production.py input.mp4 \
  --pgie-config dstest1_pgie_config.txt \
  --tracker-config tracker_config.txt \
  --output-csv tracking.csv \
  --render-output \
  --output-video tracking_output.mp4
```

### What it does

- reads input video resolution dynamically
- rewrites PGIE and tracker config paths to absolute paths at runtime
- runs DeepStream detection and tracking
- writes one CSV row per tracked vehicle per frame
- optionally writes a tracking video

### Output CSV schema

`tracking.csv` contains:

- `frame_num`
- `timestamp_sec`
- `object_id`
- `class_id`
- `label`
- `bbox_left`
- `bbox_top`
- `bbox_width`
- `bbox_height`
- `center_x`
- `center_y`
- `speed_px_per_sec`

### Notes

- Only cars are retained by default.
- Resolution is inferred from the input video, so the pipeline is not tied to 960x600 or any fixed size.
- Optional `--enable-padding` preserves aspect ratio inside `nvstreammux`.

---

## Stage 2: Lane and Road Inference

### Purpose

This stage consumes tracked trajectories and generates an `nvdsanalytics` config.

### Script

```bash
python3 build_nvdsanalytics_config_production.py \
  --csv tracking.csv \
  --video input.mp4 \
  --output-config nvdsanalytics_config.txt \
  --output-viz lanes_debug.png
```

### What it does

- reads the input video width and height dynamically
- loads compact tracking CSV or richer DeepStream CSV
- builds trajectories by `object_id`
- filters short or low-displacement tracks
- splits tracks into roads using mean position and motion direction
- clusters lanes per road using near-camera lateral offsets
- builds non-overlapping lane ROIs and road ROIs
- writes a complete `nvdsanalytics_config.txt`
- saves a debug visualization for verification

### Important options

```bash
--num-roads 2
--lanes-per-road 4
--min-track-len 30
--min-displacement 50
```

### Debug output

`lanes_debug.png` is essential for QA. Review it before running stage 3.

---

## Stage 3: Full Analytics Pipeline

### Purpose

This stage runs the final analytics pipeline with the generated configuration.

### Script

```bash
python3 full_analytics_pipeline_production.py input.mp4 \
  --pgie-config dstest1_pgie_config.txt \
  --tracker-config tracker_config.txt \
  --analytics-config nvdsanalytics_config.txt \
  --output-video analytics_output.mp4 \
  --output-csv traffic_metrics.csv \
  --lane-stats-csv lane_stats.csv \
  --road-stats-csv road_stats.csv \
  --lane-timeseries-csv lane_timeseries.csv \
  --road-timeseries-csv road_timeseries.csv
```

### Optional visual overlays

By default, the output video is kept clean.

To render object boxes and labels:

```bash
--render-boxes
```

To preserve aspect ratio in muxing:

```bash
--enable-padding
```

### What it does

- reruns inference and tracking
- applies `nvdsanalytics`
- enriches each object with road, lane, direction, and line-crossing information
- writes the final enriched analytics CSV
- writes road-level and lane-level summary metrics
- writes road-level and lane-level time-series metrics
- optionally renders output video

---

## Outputs Explained

## 1. `tracking.csv`

Raw tracking output from stage 1.

Use this to:

- validate tracker stability
- inspect trajectories
- regenerate lane config without re-running inference

## 2. `nvdsanalytics_config.txt`

Generated analytics config used by stage 3.

Contains:

- road ROIs
- lane ROIs
- direction rules
- line-crossing rules

## 3. `traffic_metrics.csv`

Final enriched per-object, per-frame analytics CSV.

Typical columns:

- road
n- lane
- direction
- crossed lines
- pixel speed
- optional metric speed

## 4. `lane_stats.csv`

Lane-level summary metrics:

- total flow count
- average flow per time bucket
- average speed in px/s
- average speed in km/h if calibration is provided

## 5. `road_stats.csv`

Road-level summary metrics with the same structure.

## 6. `lane_timeseries.csv`

Lane-level time series by time bucket.

## 7. `road_timeseries.csv`

Road-level time series by time bucket.

---

## Typical End-to-End Workflow

### Step 1: Run tracking

```bash
python3 detect_and_track_production.py input.mp4 \
  --pgie-config dstest1_pgie_config.txt \
  --tracker-config tracker_config.txt \
  --output-csv tracking.csv
```

### Step 2: Build lane config

```bash
python3 build_nvdsanalytics_config_production.py \
  --csv tracking.csv \
  --video input.mp4 \
  --output-config nvdsanalytics_config.txt \
  --output-viz lanes_debug.png
```

### Step 3: Inspect lane debug output

Verify:

- roads are correctly separated
- lane numbering matches the intended convention
- lane polygons do not overlap incorrectly
- entry and exit lines sit where vehicles truly cross

### Step 4: Run full analytics

```bash
python3 full_analytics_pipeline_production.py input.mp4 \
  --pgie-config dstest1_pgie_config.txt \
  --tracker-config tracker_config.txt \
  --analytics-config nvdsanalytics_config.txt \
  --output-video analytics_output.mp4 \
  --output-csv traffic_metrics.csv
```

---

## Resolution Independence

All three scripts are designed to be resolution-independent.

They achieve this by:

- reading width and height from the input video at runtime
- setting `nvstreammux` width and height dynamically
- generating analytics geometry in the same coordinate space as the actual pipeline run
- avoiding hardcoded 960x600 assumptions in the runtime scripts

Important:

- if `--enable-padding` is off, the frame is resized directly to the mux resolution
- if `--enable-padding` is on, aspect ratio is preserved and padding is introduced

For best consistency, use the same input video in all three stages.

---

## Industry Standard Practices Used Here

- modular multi-stage pipeline design
- explicit intermediate artifacts for QA and reproducibility
- dynamic video-resolution handling
- absolute-path rewriting for DeepStream config portability
- separation of debug visualization from production analytics
- summary metrics and time series both exported
- optional rendering to reduce compute when visual output is unnecessary
- road and lane inference derived from actual tracked motion instead of manual hardcoding

---

## Troubleshooting

## PGIE config path issues

If model loading fails, verify:

- `dstest1_pgie_config.txt` exists
- referenced ONNX/engine/label files exist
- relative paths are valid

The runtime scripts rewrite common DeepStream path fields to absolute paths automatically.

## Tracker init failures

Check:

- `tracker_config.txt` exists
- `ll-lib-file` points to `libnvds_nvmultiobjecttracker.so`
- `ll-config-file` is valid

## No lanes or bad lane splits

Check `lanes_debug.png` and adjust:

- `--min-track-len`
- `--min-displacement`
- `--num-roads`
- `--lanes-per-road`
- `REVERSE_LANE_ORDER` inside the lane builder script

## Cluttered output video

Use the full analytics script without `--render-boxes`.

## Metric speed not filled

Provide calibration:

```bash
--meters-per-pixel 0.05
```

---

## Recommended Production Operating Mode

For batch processing:

- Stage 1 without rendered video
- Stage 2 with debug image saved
- Stage 3 with clean final output, boxes disabled

For debugging:

- Stage 1 with rendered tracking video
- Stage 2 with lane debug visualization
- Stage 3 with `--render-boxes`

---

## Suggested Future Enhancements

- automatic lane-count selection
- confidence scores for road and lane assignments
- anomaly detection for lane-change-heavy scenes
- perspective-based real-world speed calibration
- dashboard layer for real-time monitoring
- scene registration for multi-camera deployments

