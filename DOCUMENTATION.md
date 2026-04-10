# MDaaS Traffic Analytics — Comprehensive Documentation

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Directory & File Structure](#3-directory--file-structure)
4. [Prerequisites & Environment Setup](#4-prerequisites--environment-setup)
5. [Technology Stack](#5-technology-stack)
6. [Pipeline Stages — Deep Dive](#6-pipeline-stages--deep-dive)
   - [Stage 1: Detection & Tracking](#61-stage-1-detection--tracking)
   - [Stage 2: Lane & Road Geometry Inference](#62-stage-2-lane--road-geometry-inference)
   - [Stage 3: Full Analytics Pipeline](#63-stage-3-full-analytics-pipeline)
   - [Utility: Speed Calibration](#64-utility-speed-calibration)
7. [Configuration Files](#7-configuration-files)
8. [Data Flow & Intermediate Artifacts](#8-data-flow--intermediate-artifacts)
9. [Output Schema Reference](#9-output-schema-reference)
10. [Lane Generation Algorithm — Technical Detail](#10-lane-generation-algorithm--technical-detail)
11. [Speed Calibration — Technical Detail](#11-speed-calibration--technical-detail)
12. [CLI Reference](#12-cli-reference)
13. [End-to-End Workflow](#13-end-to-end-workflow)
14. [AWS Deployment Guide](#14-aws-deployment-guide)
15. [Troubleshooting Guide](#15-troubleshooting-guide)
16. [Current Strengths](#16-current-strengths)
17. [Known Limitations](#17-known-limitations)
18. [Possible Improvements & Future Enhancements](#18-possible-improvements--future-enhancements)
19. [Glossary](#19-glossary)

---

## 1. Project Overview

**MDaaS Traffic Analytics** is a production-grade, GPU-accelerated traffic analytics pipeline built on NVIDIA DeepStream. It processes fixed-camera road video to automatically:

- Detect and track vehicles frame-by-frame using a deep neural network
- Infer road and lane geometry from tracked vehicle trajectories — without manual annotation
- Produce enriched analytics outputs: per-vehicle data, lane/road flow counts, speed metrics, and time-series statistics

The system is designed for deployment on NVIDIA GPU hardware (typically AWS EC2 GPU instances), and its modular architecture separates inference, geometry inference, and final analytics into independent, reproducible stages.

**Target use cases:**
- Highway monitoring cameras
- Arterial road traffic analysis
- Multi-lane bidirectional road analytics
- Traffic management dashboards requiring per-lane flow and speed data

---

## 2. System Architecture

The pipeline is intentionally split into three sequential, independently-runnable stages:

```
┌────────────────────────────────────────────────────────────┐
│                        INPUT VIDEO                         │
└──────────────────────────┬─────────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────────┐
│  STAGE 1 — detect_and_track.py                             │
│  • DeepStream inference (ResNet18 TrafficCamNet)           │
│  • NvMultiObjectTracker                                    │
│  • GStreamer pad probe → CSV writer                        │
│  OUTPUT: tracking.csv  [+ optional tracking_output.mp4]   │
└──────────────────────────┬─────────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────────┐
│  STAGE 2 — build_nvdsanalytics_config.py                   │
│  • Load & filter trajectories                              │
│  • KMeans road splitting (direction + position)            │
│  • OpenCV fitLine road axis fitting                        │
│  • KMeans lane clustering (lateral offsets)                │
│  • Non-overlapping ROI polygon generation                  │
│  OUTPUT: nvdsanalytics_config.txt + lanes_debug.png        │
└──────────────────────────┬─────────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────────┐
│  STAGE 3 — full_analytics_pipeline.py                      │
│  • DeepStream re-inference + nvdsanalytics                 │
│  • Analytics probe: road/lane/direction/line-crossing      │
│  • Flow counting + speed computation                       │
│  • Time-series aggregation                                 │
│  OUTPUT: traffic_metrics.csv, lane_stats.csv,              │
│          road_stats.csv, lane_timeseries.csv,              │
│          road_timeseries.csv  [+ analytics_output.mp4]     │
└────────────────────────────────────────────────────────────┘
```

**Design rationale:** Each stage writes explicit intermediate artifacts. This means:
- Stage 2 can be re-run without re-running the expensive DeepStream inference
- Lane config can be tuned (different `--num-roads`, `--lanes-per-road`) and Stage 3 re-run immediately
- Each stage can be quality-checked independently

---

## 3. Directory & File Structure

```
MDaaS-TrafficAnalytics-master/
│
├── detect_and_track.py               # Stage 1 entry point
├── build_nvdsanalytics_config.py     # Stage 2 entry point
├── full_analytics_pipeline.py        # Stage 3 entry point
├── calibrate_speed.py                # Speed calibration utility
│
├── dstest1_pgie_config.txt           # Neural network inference config (PGIE)
├── tracker_config.txt                # NvMultiObjectTracker config
├── nvdsanalytics_config.txt          # Auto-generated analytics geometry config
│
├── input_files.py                    # Development sample video paths (not for production)
│
├── README_TECHNICAL_SOLUTION.md      # Internal technical architecture document
├── README_PIPELINE.md                # User-facing pipeline guide
└── README_AWS_DEPLOYMENT.md          # AWS/Docker deployment guide
```

**Total: 11 files.** The flat layout keeps all scripts and configs in one directory for straightforward Docker volume mounting and path management.

---

## 4. Prerequisites & Environment Setup

### 4.1 Hardware Requirements

| Component | Requirement |
|---|---|
| GPU | NVIDIA GPU with CUDA support (CUDA 11.x or 12.x) |
| Recommended instances | AWS `g4dn.xlarge` (T4 GPU) or `g5.xlarge` (A10G GPU) |
| Storage | Minimum 100 GB (for DeepStream container image + model + video) |
| RAM | 16 GB minimum |

### 4.2 Software Requirements

| Software | Version |
|---|---|
| NVIDIA DeepStream | 8.x |
| Python | 3.8+ |
| GStreamer | 1.0 |
| Docker | 20.10+ |
| NVIDIA Container Toolkit | Latest |

### 4.3 Python Package Dependencies

```
opencv-python
numpy
pandas
scikit-learn
matplotlib
pyds              # DeepStream Python bindings (pre-installed in DeepStream container)
gi                # GObject Introspection (GStreamer Python bindings)
```

### 4.4 Environment Validation

Run these checks before starting the pipeline:

```bash
nvidia-smi                                          # GPU driver check
python3 -c "import pyds; print('pyds OK')"         # DeepStream Python bindings
gst-inspect-1.0 nvstreammux                        # GStreamer DeepStream plugins
gst-inspect-1.0 nvinfer                            # Inference plugin
gst-inspect-1.0 nvtracker                          # Tracker plugin
gst-inspect-1.0 nvdsanalytics                      # Analytics plugin
```

---

## 5. Technology Stack

### Core Framework

| Layer | Technology | Role |
|---|---|---|
| Video pipeline | NVIDIA DeepStream 8.x | GPU-accelerated video analytics framework |
| Multimedia engine | GStreamer 1.0 | Pipeline construction, element linking, pad probing |
| GPU compute | NVIDIA CUDA | Inference acceleration, video decode |
| Python bindings | `pyds` | Access DeepStream metadata from Python |
| Python GStreamer | `gi` (PyGObject) | GStreamer element control from Python |

### ML & Computer Vision

| Library | Role |
|---|---|
| `scikit-learn` (KMeans) | Road splitting, lane clustering |
| `opencv-python` (fitLine) | Road axis fitting, video info, speed calibration homography |
| `numpy` | Array operations, vector math, lateral offset computation |

### Data & Visualization

| Library | Role |
|---|---|
| `pandas` | CSV loading, trajectory grouping |
| `matplotlib` | `lanes_debug.png` visualization |

### Neural Network Model

- **Model:** ResNet18 TrafficCamNet (pruned)
- **Format:** ONNX → TensorRT engine (auto-built on first run)
- **Precision:** FP16 (`network-mode=2`)
- **Classes:** 4 — `car`, `bicycle`, `person`, `road_sign`
- **Downstream use:** Only `car` (class ID 0) is retained for analytics
- **Input scale:** `net-scale-factor = 0.00392156` (1/255 normalization)
- **Clustering:** Group Rectangles mode (`cluster-mode=2`)
- **NMS IoU threshold:** 0.5
- **Pre-cluster confidence threshold:** 0.2

---

## 6. Pipeline Stages — Deep Dive

### 6.1 Stage 1: Detection & Tracking

**Script:** `detect_and_track.py`

**Purpose:** Run DeepStream inference and tracking on the input video. Write per-frame vehicle tracking data to CSV.

#### GStreamer Pipeline

```
filesrc
  → decodebin
  → nvvideoconvert
  → capsfilter [video/x-raw(memory:NVMM), format=NV12]
  → nvstreammux  [batch-size=1, width=<video_w>, height=<video_h>]
  → nvinfer      [ResNet18 TrafficCamNet, FP16]
  → nvtracker    [NvMultiObjectTracker]
  → [fakesink]   ← default (no render)
     OR
  → nvvideoconvert → nvdsosd → nvvideoconvert → nvv4l2h264enc → h264parse → mp4mux → filesink
     ← when --render-output is passed
```

#### Key Functions

| Function | Description |
|---|---|
| `get_video_info(video_path)` | Opens video with OpenCV, reads width, height, FPS. Falls back to 30 FPS if unreadable. |
| `rewrite_config_with_absolute_paths(config_path, path_keys)` | Resolves relative paths in config files to absolute paths; writes to a temp file. Essential for Docker portability. |
| `set_tracker_properties(tracker, config_path)` | Parses `tracker_config.txt` and sets GObject properties on the `nvtracker` element directly. |
| `CsvWriterState` | Manages the CSV file handle, writer, FPS reference, and per-object tracking history for speed calculation. |
| `tracker_probe(pad, info, user_data)` | GStreamer pad probe on tracker's `src` pad. Extracts bounding boxes, computes pixel speed from displacement, writes CSV rows. |
| `cb_newpad(decodebin, pad, target)` | Handles dynamic pad creation from `decodebin`, links to `nvvideoconvert`. |

#### Speed Calculation Logic (Stage 1)

For each object ID, the probe maintains a `track_history` dict storing the last `(cx, cy, timestamp)`. On each new frame:

```
dt = current_ts - prev_ts
displacement = sqrt((cx - prev_cx)^2 + (cy - prev_cy)^2)
speed_px_per_sec = displacement / dt
```

This is a raw pixel displacement speed — it is not calibrated to real-world units at this stage.

#### Output: `tracking.csv` Schema

| Column | Type | Description |
|---|---|---|
| `frame_num` | int | Frame index (0-based) |
| `timestamp_sec` | float | Frame time in seconds (`frame_num / fps`) |
| `object_id` | int | Unique tracker-assigned vehicle ID |
| `class_id` | int | Class index (0 = car) |
| `label` | str | Always `"car"` |
| `bbox_left` | float | Left edge of bounding box (pixels) |
| `bbox_top` | float | Top edge of bounding box (pixels) |
| `bbox_width` | float | Bounding box width (pixels) |
| `bbox_height` | float | Bounding box height (pixels) |
| `center_x` | float | Bounding box center X (`left + width/2`) |
| `center_y` | float | Bounding box center Y (`top + height/2`) |
| `speed_px_per_sec` | float | Pixel displacement speed. Empty for first frame of each track. |

---

### 6.2 Stage 2: Lane & Road Geometry Inference

**Script:** `build_nvdsanalytics_config.py`

**Purpose:** Read `tracking.csv`, cluster vehicle trajectories into roads and lanes, build non-overlapping ROI polygons, and write a complete `nvdsanalytics_config.txt`.

#### Processing Pipeline

```
tracking.csv
  → load_csv()          : handle both compact {frame,id,cx,cy} and full DeepStream CSV
  → build_tracks()      : group rows by object_id, sort by frame, compute foot-point positions
  → filter_tracks()     : drop tracks shorter than min_track_len or with displacement < min_displacement
  → extract_features()  : compute (mean_pos, direction_norm) per track
  → split_roads()       : KMeans on direction angles + x-position normalization
  → cluster_lanes_per_road() : KMeans on near-camera lateral offsets per road
  → build_geometry()    : generate lane/road ROI polygons, entry/exit lines, direction vectors
  → write_config()      : serialize to nvdsanalytics INI format
  → visualize()         : draw all geometry on a matplotlib figure → lanes_debug.png
```

#### Key Algorithm Steps — Detailed

**Step 1 — Track point extraction:**
For the full DeepStream CSV format, trajectory points use the bounding box foot point (bottom-center) rather than the centroid:
```python
x = bbox_left + bbox_width / 2.0
y = bbox_top + bbox_height          # foot point
```
This is more stable for lane lateral offset measurement since the vehicle base is closer to the road surface.

**Step 2 — Road splitting (2-road bidirectional case):**
- Direction angles are converted to unit circle representation: `[cos(θ), sin(θ)]`
- KMeans (k=2, n_init=20) is applied on direction vectors
- Labels are then normalized: road 0 = lower mean x (left carriageway), road 1 = higher mean x (right carriageway)
- A hard spatial gate (`median_x_frac`, default 0.40 of frame width) is applied to prevent cross-contamination between carriageways

**Step 3 — Road axis fitting:**
- Only points in the lower portion of the frame (y > `lower_y_frac * frame_height`, default 13%) are used
- This suppresses perspective vanishing-point contamination near the horizon
- `cv2.fitLine` (L2 norm) produces a road tangent vector and a point on the axis
- Road normal = perpendicular to tangent = lateral direction for lane separation

**Step 4 — Lane clustering:**
- For each track, the near-camera section (percentile 80th–100th of longitudinal distance) is selected
- Lateral offsets (projection onto road normal) are computed for these anchor points
- Outlier tracks are removed using 3×MAD (Median Absolute Deviation) filtering
- KMeans (k=`lanes_per_road`, n_init=20) clusters on these 1D lateral offsets
- Lane order is sorted by mean lateral offset (left-to-right or right-to-left per `REVERSE_LANE_ORDER`)

**Step 5 — Non-overlapping lane boundary construction:**
```
boundaries[0]   = lane_offsets[0] - (lane_offsets[1] - lane_offsets[0]) / 2
boundaries[i]   = (lane_offsets[i-1] + lane_offsets[i]) / 2
boundaries[-1]  = lane_offsets[-1] + (lane_offsets[-1] - lane_offsets[-2]) / 2
```
Each lane ROI is a trapezoid: `build_strip_polygon(road_pt, road_dir, road_normal, along_near, along_far, left_off, right_off)`

**Step 6 — Entry/exit line placement:**
- Entry line = 55th longitudinal percentile (near-camera side)
- Exit line = 82nd longitudinal percentile (far-camera side)
- These percentiles are flipped for roads moving in the opposite longitudinal direction

#### Key Data Structures

```python
@dataclass
class Track:
    object_id: int
    points: np.ndarray      # shape (N, 2) — [x, y] trajectory
    frames: np.ndarray      # shape (N,) — frame indices

@dataclass
class TrackFeature:
    object_id: int
    points: np.ndarray
    mean_pos: np.ndarray    # mean [x, y]
    direction_norm: np.ndarray  # unit direction vector

@dataclass
class LaneCluster:
    road_id: int
    lane_index: int         # 1-based lane number
    object_ids: List[int]
    points: np.ndarray
    fit_dir: np.ndarray     # lane direction vector
    fit_pt: np.ndarray      # point on lane axis
    offset: float           # mean lateral offset from road axis
```

#### Output: `nvdsanalytics_config.txt` Format

```ini
[property]
enable=1
config-width=<video_width>
config-height=<video_height>
osd-mode=0
display-font-size=16

[roi-filtering-stream-0]
enable=1
class-id=-1
roi-road0=x1;y1;x2;y2;x3;y3;x4;y4
roi-road0_lane1=x1;y1;x2;y2;x3;y3;x4;y4
...

[direction-detection-stream-0]
enable=1
class-id=-1
direction-road0=entry_x;entry_y;exit_x;exit_y
...

[line-crossing-stream-0]
enable=1
class-id=-1
extended=0
mode=loose
line-crossing-road0_entry=dir_x1;dir_y1;dir_x2;dir_y2;line_x1;line_y1;line_x2;line_y2
...
```

The included sample config (`nvdsanalytics_config.txt`) encodes:
- 2 roads (road0 = left carriageway, road1 = right carriageway)
- 4 lanes per road (road0_lane1 through road0_lane4, road1_lane1 through road1_lane4)
- Entry and exit line crossings per lane and road
- All coordinates in 960×600 pixel space

---

### 6.3 Stage 3: Full Analytics Pipeline

**Script:** `full_analytics_pipeline.py`

**Purpose:** Re-run DeepStream with `nvdsanalytics` enabled using the generated config. Extract per-object road/lane/direction/crossing metadata. Aggregate and export all traffic metrics.

#### GStreamer Pipeline

```
filesrc
  → decodebin
  → nvvideoconvert
  → capsfilter [video/x-raw(memory:NVMM), format=NV12]
  → nvstreammux
  → nvinfer          [PGIE — ResNet18 TrafficCamNet]
  → nvtracker        [NvMultiObjectTracker]
  → nvdsanalytics    [Generated analytics config]
  → nvvideoconvert
  → nvdsosd          [Optional overlay rendering]
  → nvvideoconvert
  → nvv4l2h264enc    [H.264 @ 4 Mbps]
  → h264parse
  → mp4mux
  → filesink         [analytics_output.mp4]
```

#### Probes Used

**PGIE filter probe** (after `nvinfer`):
- Iterates the object metadata list
- Removes all non-car objects (`class_id != 0`) from the metadata list
- Prevents bicycles, persons, and road signs from entering tracker and analytics

**Analytics probe** (after `nvdsanalytics`):
- Extracts `NvDsAnalyticsObjInfo` from each object's user metadata
- Reads: `roiStatus` (road/lane assignment), `dirStatus` (direction), `lcStatus` (line crossings)
- Computes per-frame speed (pixel-based fallback or real-world if calibration JSON provided)
- Updates running flow counters and speed accumulators per lane and road
- Writes enriched rows to `traffic_metrics.csv`
- At end-of-stream: flushes `lane_stats.csv`, `road_stats.csv`, `lane_timeseries.csv`, `road_timeseries.csv`

#### `CalibrationModel` Class

Loads `calibration.json` produced by `calibrate_speed.py`. For each road:
- Stores a 3×3 perspective homography matrix `H`
- Provides a method to transform image-space displacement vectors to world-space distances (meters)
- Used to convert `speed_px_per_sec` → `speed_kmh`

#### `AnalyticsState` Class

Manages all per-lane and per-road state:
- `flow_counts[lane_key]` — total vehicles that crossed the entry line
- `speed_accum[lane_key]` — running sum and count for average speed
- `timeseries_buckets[lane_key][bucket]` — flow and speed per time bucket
- Default bucket size: **5 seconds** (configurable)

#### Flow Counting Strategy

Primary: line-crossing events from `nvdsanalytics` (`lcStatus` contains the crossing line name)

Fallback: If line-crossing geometry is imperfect (e.g., lines placed outside typical trajectory range), a distance-based fallback counts a vehicle when its longitudinal progress through the lane ROI exceeds a threshold.

#### Output: `traffic_metrics.csv` Schema

| Column | Description |
|---|---|
| `frame_num` | Frame index |
| `timestamp_sec` | Frame timestamp |
| `object_id` | Tracker vehicle ID |
| `bbox_left`, `bbox_top`, `bbox_width`, `bbox_height` | Bounding box |
| `center_x`, `center_y` | Object center |
| `road` | Assigned road label (e.g., `road0`) |
| `lane` | Assigned lane label (e.g., `road0_lane2`) |
| `direction` | Detected direction label |
| `crossing_lines` | Comma-separated list of crossed line names |
| `speed_px_per_sec` | Pixel displacement speed |
| `speed_kmh` | Real-world speed in km/h (if calibration provided) |

---

### 6.4 Utility: Speed Calibration

**Script:** `calibrate_speed.py`

**Purpose:** Auto-generate a `calibration.json` file containing per-road perspective homography matrices. These transform image-space coordinates to bird's-eye world coordinates (in meters), enabling real-world speed calculation.

#### Method

1. Runs the same road/lane clustering as Stage 2 on `tracking.csv`
2. For each road, identifies the 4-corner road quad in image space using road axis + lane boundaries
3. Defines a corresponding world quad in meters: `lane_width_m × lanes` wide, `birdseye_length_m` long
4. Computes `H = cv2.getPerspectiveTransform(image_quad, world_quad)` per road
5. Saves `H`, image quad, world quad, and assumptions to JSON

#### `calibration.json` Structure

```json
{
  "version": 3,
  "method": "trajectory_based_position_gated",
  "frame_size": {"width": 960, "height": 600},
  "assumptions": {
    "lane_width_m": 3.5,
    "birdseye_length_m": 60.0,
    "num_roads": 2,
    "lanes_per_road": 4
  },
  "per_road": {
    "road0": {
      "image_quad": [[x1,y1],[x2,y2],[x3,y3],[x4,y4]],
      "world_quad_m": [[0,0],[0,60],[14,60],[14,0]],
      "homography": [[...3x3 matrix...]],
      "lane_width_m": 3.5,
      "lane_count": 4
    }
  }
}
```

**Default assumptions:** lane width = 3.5 m, road stretch = 60 m. These can be overridden with `--lane-width-m` and `--birdseye-length-m`.

---

## 7. Configuration Files

### 7.1 `dstest1_pgie_config.txt` — Primary Inference Config

```ini
[property]
gpu-id=0
net-scale-factor=0.00392156862745098    # 1/255 normalization
onnx-file=<path_to_resnet18_trafficcamnet_pruned.onnx>
model-engine-file=<path_to_.engine>
labelfile-path=<path_to_labels.txt>
int8-calib-file=<path_to_cal_trt.bin>
batch-size=1
network-mode=2                          # FP16
num-detected-classes=4
interval=0
gie-unique-id=1
cluster-mode=2                          # Group Rectangles

[class-attrs-all]
pre-cluster-threshold=0.2
topk=20
nms-iou-threshold=0.5
```

> **Note:** All relative paths (`onnx-file`, `model-engine-file`, `labelfile-path`, `int8-calib-file`) are rewritten to absolute paths at runtime by `rewrite_config_with_absolute_paths()`. The rewritten config is written to a temporary file and used for the pipeline run only.

### 7.2 `tracker_config.txt` — Object Tracker Config

Key properties set on the `nvtracker` GObject:

| Property | Type | Description |
|---|---|---|
| `tracker-width` | int | Input frame width for the tracker (e.g., 640) |
| `tracker-height` | int | Input frame height for the tracker (e.g., 384) |
| `gpu-id` | int | GPU index (0) |
| `ll-lib-file` | str | Path to `libnvds_nvmultiobjecttracker.so` |
| `ll-config-file` | str | Path to tracker algorithm config YAML |
| `tracking-id-reset-mode` | int | ID reassignment behavior |

Like the PGIE config, `ll-lib-file` and `ll-config-file` are rewritten to absolute paths at runtime.

### 7.3 `nvdsanalytics_config.txt` — Analytics Geometry Config (Auto-generated)

This file is **not manually edited**. It is generated by Stage 2 for each input video. It encodes:

- **Frame dimensions** (`config-width`, `config-height`) — must match the mux resolution
- **ROI polygons** — trapezoid coordinates (pixel space) for each road and lane
- **Direction vectors** — entry/exit point pairs defining vehicle flow direction per road/lane
- **Line-crossing rules** — direction vector + crossing line pairs for entry/exit counting

---

## 8. Data Flow & Intermediate Artifacts

```
INPUT VIDEO (.mp4)
        │
        ▼
┌─────────────────────────────────────────────────────┐
│  Stage 1: detect_and_track.py                       │
│  Reads: input.mp4, dstest1_pgie_config.txt,         │
│         tracker_config.txt                          │
│  Writes: tracking.csv                               │
│          [tracking_output.mp4  ← optional]          │
└───────────────────────┬─────────────────────────────┘
                        │ tracking.csv
                        ▼
┌─────────────────────────────────────────────────────┐
│  Stage 2: build_nvdsanalytics_config.py             │
│  Reads: tracking.csv, input.mp4 (resolution only)   │
│  Writes: nvdsanalytics_config.txt                   │
│          lanes_debug.png       ← QA validation      │
└───────────────────────┬─────────────────────────────┘
                        │ nvdsanalytics_config.txt
                        ▼
┌─────────────────────────────────────────────────────┐
│  Stage 3: full_analytics_pipeline.py                │
│  Reads: input.mp4, dstest1_pgie_config.txt,         │
│         tracker_config.txt, nvdsanalytics_config.txt│
│         [calibration.json ← optional]               │
│  Writes: traffic_metrics.csv                        │
│          lane_stats.csv                             │
│          road_stats.csv                             │
│          lane_timeseries.csv                        │
│          road_timeseries.csv                        │
│          [analytics_output.mp4 ← optional]          │
└─────────────────────────────────────────────────────┘
```

**Artifact persistence:** All intermediate files persist on disk after each stage completes. This means:
- `tracking.csv` can be inspected to validate tracker stability before proceeding
- `lanes_debug.png` **must be reviewed** before running Stage 3 — it shows whether road/lane geometry was inferred correctly
- `nvdsanalytics_config.txt` can be re-generated with different parameters without re-running Stage 1

---

## 9. Output Schema Reference

### `tracking.csv`

| Column | Type | Notes |
|---|---|---|
| `frame_num` | int | 0-based frame counter |
| `timestamp_sec` | float | `frame_num / fps` |
| `object_id` | int | Tracker-assigned unique ID |
| `class_id` | int | Always 0 (car) |
| `label` | str | Always `"car"` |
| `bbox_left` | float | Left edge (px) |
| `bbox_top` | float | Top edge (px) |
| `bbox_width` | float | Width (px) |
| `bbox_height` | float | Height (px) |
| `center_x` | float | `bbox_left + bbox_width/2` |
| `center_y` | float | `bbox_top + bbox_height/2` |
| `speed_px_per_sec` | float | Pixel displacement speed; blank on first appearance |

---

### `traffic_metrics.csv`

| Column | Type | Notes |
|---|---|---|
| `frame_num` | int | Frame index |
| `timestamp_sec` | float | Timestamp in seconds |
| `object_id` | int | Tracker ID |
| `bbox_left/top/width/height` | float | Bounding box |
| `center_x`, `center_y` | float | Object center |
| `road` | str | e.g., `road0`, `road1` |
| `lane` | str | e.g., `road0_lane2` |
| `direction` | str | Detected direction label |
| `crossing_lines` | str | Comma-separated crossed lines |
| `speed_px_per_sec` | float | Pixel speed |
| `speed_kmh` | float | Real-world speed (if calibration available) |

---

### `lane_stats.csv` / `road_stats.csv`

| Column | Description |
|---|---|
| `lane` / `road` | Label identifier |
| `total_flow` | Total vehicle count (line crossings or fallback) |
| `avg_flow_per_bucket` | Average vehicles per time bucket |
| `avg_speed_px_per_sec` | Mean pixel speed across all observations |
| `avg_speed_kmh` | Mean real-world speed (if calibration available) |

---

### `lane_timeseries.csv` / `road_timeseries.csv`

| Column | Description |
|---|---|
| `lane` / `road` | Label identifier |
| `bucket_start_sec` | Time bucket start (seconds) |
| `bucket_end_sec` | Time bucket end (seconds) |
| `flow` | Vehicles counted in this bucket |
| `avg_speed_px_per_sec` | Mean pixel speed in this bucket |
| `avg_speed_kmh` | Mean real-world speed in this bucket (if calibration available) |

Default bucket size: **5 seconds**. Configurable via pipeline argument.

---

## 10. Lane Generation Algorithm — Technical Detail

This section explains the mathematical foundations of Stage 2.

### 10.1 Why Vehicle Trajectories, Not Manual ROIs

Manual ROI drawing is:
- Time-consuming across many camera deployments
- Scene-specific and brittle to camera reconfiguration
- Inconsistent across operators
- Not adaptive to actual vehicle behavior (vehicles may not use full lane width uniformly)

Vehicle trajectories directly encode:
- Road direction (from net displacement vectors)
- Lane centerlines (from lateral clustering of trajectory positions)
- Lane usage patterns
- Entry/exit behavior at the camera field of view

### 10.2 Road-Aligned Coordinate System

After fitting a road axis with `cv2.fitLine`, two perpendicular axes are established:
- **Longitudinal axis** (`road_dir`): along the direction of travel
- **Lateral axis** (`road_normal`): perpendicular, across the carriageway

Any trajectory point `p` is projected as:
```
along   = (p - road_pt) · road_dir     # distance along road
lateral = (p - road_pt) · road_normal  # distance across road (lane separation)
```

Lane clustering operates entirely in the **lateral** dimension, reducing it to a 1D problem.

### 10.3 Near-Camera Anchor Selection

Perspective projection compresses lane separation near the horizon. Using full-trajectory lateral positions degrades clustering. Instead, the near-camera section of each trajectory is selected:

```
For near-is-max roads (camera at bottom):
    mask = along >= percentile(along, 80)   # bottom 20% of trajectory length
```

This provides the widest lateral separation between lanes, giving KMeans the cleanest signal.

### 10.4 Outlier Removal (MAD Filter)

Before lane clustering, outlier tracks (e.g., from erratic trajectories or tracker glitches) are removed:

```python
median = median(anchor_offsets)
MAD    = median(|anchor_offsets - median|)
keep   = |anchor_offset - median| <= 3 × MAD
```

This is more robust than z-score filtering for non-normal distributions typical in traffic data.

### 10.5 Lane Boundary Construction

Given `N` lane centers at lateral offsets `o_1 < o_2 < ... < o_N`:

```
boundary_0 = o_1 - (o_2 - o_1) / 2
boundary_i = (o_{i-1} + o_i) / 2    for i = 1..N-1
boundary_N = o_N + (o_N - o_{N-1}) / 2
```

Lane `i` occupies `[boundary_{i-1}, boundary_i]` in lateral offset space. This guarantees:
- Zero overlap between lanes
- Complete coverage with no gaps
- Consistent road ROI as union of all lane strips

---

## 11. Speed Calibration — Technical Detail

### 11.1 Pixel Speed (Always Available)

Computed in both Stage 1 and Stage 3:
```
speed_px_per_sec = sqrt((Δcx)² + (Δcy)²) / Δt
```

This is a raw image-space metric. Not comparable across cameras or zoom levels.

### 11.2 Real-World Speed (Requires `calibration.json`)

The homography `H` maps image coordinates to world coordinates in meters:

```
[X_world, Y_world, 1]ᵀ = H · [x_image, y_image, 1]ᵀ
```

For displacement-based speed:
```
p1_world = H(p1_image)
p2_world = H(p2_image)
distance_m = ||p1_world - p2_world||
speed_kmh  = (distance_m / Δt) × 3.6
```

### 11.3 Calibration Assumptions

The auto-calibration makes these geometric assumptions (configurable):
- Lane width: **3.5 m** (standard highway lane — adjust for local standards)
- Road stretch covered: **60 m** (from near-camera entry line to far-camera exit line)
- Lane count per road: matches `--lanes-per-road`

If actual lane widths differ significantly (e.g., narrow urban lanes at 2.8 m), override with `--lane-width-m 2.8`.

---

## 12. CLI Reference

### Stage 1: `detect_and_track.py`

```bash
python3 detect_and_track.py <input_video> [OPTIONS]
```

| Argument | Default | Description |
|---|---|---|
| `input_video` | — | Path to input MP4 video (required) |
| `--pgie-config` | `dstest1_pgie_config.txt` | Path to PGIE config |
| `--tracker-config` | `tracker_config.txt` | Path to tracker config |
| `--output-csv` | `tracking.csv` | Path for output tracking CSV |
| `--output-video` | `tracking_output.mp4` | Path for output tracking video (only used with `--render-output`) |
| `--render-output` | False | Enable video rendering (adds OSD overlay) |
| `--enable-padding` | False | Preserve aspect ratio in `nvstreammux` (adds letterboxing) |
| `--label-font-size` | 12 | Font size for OSD labels (only with `--render-output`) |

---

### Stage 2: `build_nvdsanalytics_config.py`

```bash
python3 build_nvdsanalytics_config.py --csv <csv> --video <video> [OPTIONS]
```

| Argument | Default | Description |
|---|---|---|
| `--csv` | — | Path to `tracking.csv` from Stage 1 (required) |
| `--video` | — | Path to input video (for resolution only) (required) |
| `--num-roads` | 2 | Number of roads/carriageways to cluster |
| `--lanes-per-road` | 4 | Number of lanes per road |
| `--min-track-len` | 30 | Minimum frames required per track |
| `--min-displacement` | 50.0 | Minimum pixel displacement required per track |
| `--median-x-frac` | 0.40 | Horizontal split fraction for 2-road spatial gate |
| `--lower-y-frac` | 0.13 | Ignore points above this y-fraction when fitting road axes |
| `--output-config` | `nvdsanalytics_config.txt` | Output analytics config path |
| `--output-viz` | `lanes_debug.png` | Output debug visualization path |
| `--no-roi` | False | Skip ROI section in output config |

---

### Stage 3: `full_analytics_pipeline.py`

```bash
python3 full_analytics_pipeline.py <input_video> [OPTIONS]
```

| Argument | Default | Description |
|---|---|---|
| `input_video` | — | Path to input MP4 video (required) |
| `--pgie-config` | `dstest1_pgie_config.txt` | Path to PGIE config |
| `--tracker-config` | `tracker_config.txt` | Path to tracker config |
| `--analytics-config` | `nvdsanalytics_config.txt` | Path to generated analytics config |
| `--output-video` | `analytics_output.mp4` | Output video path |
| `--output-csv` | `traffic_metrics.csv` | Per-frame enriched analytics CSV |
| `--lane-stats-csv` | `lane_stats.csv` | Lane summary stats |
| `--road-stats-csv` | `road_stats.csv` | Road summary stats |
| `--lane-timeseries-csv` | `lane_timeseries.csv` | Lane time-series metrics |
| `--road-timeseries-csv` | `road_timeseries.csv` | Road time-series metrics |
| `--calibration-json` | None | Path to `calibration.json` for real-world speed |
| `--meters-per-pixel` | None | Simple scalar fallback for speed conversion |
| `--render-boxes` | False | Draw bounding boxes on output video |
| `--enable-padding` | False | Preserve aspect ratio in `nvstreammux` |

---

### Utility: `calibrate_speed.py`

```bash
python3 calibrate_speed.py --csv <csv> --video <video> [OPTIONS]
```

| Argument | Default | Description |
|---|---|---|
| `--csv` | — | Path to `tracking.csv` (required) |
| `--video` | — | Path to input video (required) |
| `--num-roads` | 2 | Number of roads |
| `--lanes-per-road` | 4 | Lanes per road |
| `--min-track-len` | 30 | Minimum track length |
| `--min-displacement` | 50.0 | Minimum displacement |
| `--median-x-frac` | 0.40 | Horizontal split fraction |
| `--lower-y-frac` | 0.13 | Lower y fraction for road fitting |
| `--lane-width-m` | 3.5 | Assumed lane width in meters |
| `--birdseye-length-m` | 60.0 | Assumed road stretch length in meters |
| `--frame-index` | 0 | Frame to use for debug visualization |
| `--output-json` | `calibration.json` | Output calibration JSON |
| `--output-debug` | `calibration_debug.png` | Debug overlay visualization |

---

## 13. End-to-End Workflow

### Standard Production Run

**Step 1 — Run tracking (without rendering for speed):**
```bash
python3 detect_and_track.py input.mp4 \
  --pgie-config dstest1_pgie_config.txt \
  --tracker-config tracker_config.txt \
  --output-csv tracking.csv
```

**Step 2 — Generate lane/road geometry:**
```bash
python3 build_nvdsanalytics_config.py \
  --csv tracking.csv \
  --video input.mp4 \
  --output-config nvdsanalytics_config.txt \
  --output-viz lanes_debug.png \
  --num-roads 2 \
  --lanes-per-road 4
```

**Step 3 — Review `lanes_debug.png`** before proceeding.
Verify: roads are cleanly separated, lane polygons are non-overlapping, entry/exit lines sit within the typical vehicle crossing zone.

**Step 4 (Optional) — Generate speed calibration:**
```bash
python3 calibrate_speed.py \
  --csv tracking.csv \
  --video input.mp4 \
  --lane-width-m 3.5 \
  --birdseye-length-m 60 \
  --output-json calibration.json
```

**Step 5 — Run full analytics:**
```bash
python3 full_analytics_pipeline.py input.mp4 \
  --pgie-config dstest1_pgie_config.txt \
  --tracker-config tracker_config.txt \
  --analytics-config nvdsanalytics_config.txt \
  --calibration-json calibration.json \
  --output-video analytics_output.mp4 \
  --output-csv traffic_metrics.csv \
  --lane-stats-csv lane_stats.csv \
  --road-stats-csv road_stats.csv \
  --lane-timeseries-csv lane_timeseries.csv \
  --road-timeseries-csv road_timeseries.csv
```

### Debug Run (with video rendering)

```bash
# Stage 1 with tracking overlay
python3 detect_and_track.py input.mp4 \
  --pgie-config dstest1_pgie_config.txt \
  --tracker-config tracker_config.txt \
  --output-csv tracking.csv \
  --render-output \
  --output-video tracking_output.mp4

# Stage 3 with bounding boxes
python3 full_analytics_pipeline.py input.mp4 \
  --analytics-config nvdsanalytics_config.txt \
  --output-video analytics_output.mp4 \
  --output-csv traffic_metrics.csv \
  --render-boxes
```

### Processing Multiple Videos

```bash
for VIDEO in /workspace/input/*.mp4; do
  NAME=$(basename $VIDEO .mp4)
  python3 detect_and_track.py $VIDEO \
    --output-csv /workspace/output/${NAME}_tracking.csv

  python3 build_nvdsanalytics_config.py \
    --csv /workspace/output/${NAME}_tracking.csv \
    --video $VIDEO \
    --output-config /workspace/output/${NAME}_analytics.txt \
    --output-viz /workspace/output/${NAME}_lanes.png

  python3 full_analytics_pipeline.py $VIDEO \
    --analytics-config /workspace/output/${NAME}_analytics.txt \
    --output-csv /workspace/output/${NAME}_metrics.csv \
    --lane-stats-csv /workspace/output/${NAME}_lane_stats.csv \
    --road-stats-csv /workspace/output/${NAME}_road_stats.csv
done
```

---

## 14. AWS Deployment Guide

### Recommended Instances

| Instance | GPU | Use Case |
|---|---|---|
| `g4dn.xlarge` | NVIDIA T4 (16 GB) | Cheapest option; suitable for 1080p video |
| `g5.xlarge` | NVIDIA A10G (24 GB) | Better throughput; recommended for batch |

### Setup Steps

**1. Launch EC2 instance:**
- AMI: Ubuntu Server 22.04 LTS
- Instance: `g4dn.xlarge` or `g5.xlarge`
- Storage: 100 GB gp3
- Security Group: inbound SSH (port 22) from your IP only

**2. Install dependencies:**
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3-pip python3-venv python3-opencv git wget curl unzip ffmpeg
```

**3. Install Docker:**
```bash
sudo apt install -y docker.io
sudo systemctl enable docker && sudo systemctl start docker
sudo usermod -aG docker ubuntu
# Log out and reconnect
```

**4. Install NVIDIA Container Toolkit:**
```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt update && sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

**5. Pull DeepStream container:**
```bash
docker pull nvcr.io/nvidia/deepstream:8.0-triton-multiarch
```

**6. Prepare directories:**
```bash
mkdir -p ~/traffic-analytics/{app,input,output,configs,logs}
```

**7. Upload files:**
```bash
scp -i /path/to/key.pem \
  detect_and_track.py \
  build_nvdsanalytics_config.py \
  full_analytics_pipeline.py \
  calibrate_speed.py \
  dstest1_pgie_config.txt \
  tracker_config.txt \
  input.mp4 \
  ubuntu@<EC2_IP>:~/traffic-analytics/
```

**8. Run in container:**
```bash
docker run --rm -it --gpus all \
  -v ~/traffic-analytics:/workspace \
  -w /workspace \
  nvcr.io/nvidia/deepstream:8.0-triton-multiarch \
  bash

# Inside container:
pip3 install pandas numpy scikit-learn matplotlib
python3 detect_and_track.py /workspace/input.mp4 --output-csv /workspace/tracking.csv
```

**9. Copy results back:**
```bash
scp -i /path/to/key.pem -r \
  ubuntu@<EC2_IP>:~/traffic-analytics/output \
  ./results
```

---

## 15. Troubleshooting Guide

### Pipeline/Startup Issues

| Problem | Cause | Fix |
|---|---|---|
| `Unable to create element nvinfer` | DeepStream plugins not found | Ensure running inside DeepStream container; check `gst-inspect-1.0 nvinfer` |
| `Cannot open video` | Bad path or unsupported codec | Verify path; test with `ffprobe input.mp4` |
| `PGIE config path failed` | Relative model paths unresolved | Scripts auto-rewrite paths; verify `onnx-file` exists at expected location |
| `Failed to start pipeline` | GPU not accessible in container | Use `--gpus all` in `docker run`; verify `nvidia-smi` inside container |
| `pyds import error` | Not inside DeepStream container | Run scripts inside `nvcr.io/nvidia/deepstream` container |

### Tracking Issues

| Problem | Cause | Fix |
|---|---|---|
| Empty `tracking.csv` | All objects filtered (non-car) | Confirm video has cars; check `class_id` filter in probe |
| Very short tracks | Tracker ID instability | Tune `tracker_config.txt`; increase `min-track-len` to filter fragments |
| Missing `speed_px_per_sec` | Only first frame of each track | Expected — speed requires two consecutive frames |

### Lane Inference Issues

| Problem | Cause | Fix |
|---|---|---|
| Bad road splits | Direction clustering ambiguous | Adjust `--median-x-frac`; try `--num-roads 1` if single carriageway |
| Lanes overlap or merge | Too few tracks or wrong `lanes_per_road` | Increase `--min-track-len`; reduce `--lanes-per-road`; inspect `lanes_debug.png` |
| All vehicles on one road | Hard spatial gate too strict | Adjust `--median-x-frac` to match carriageway split |
| `Too few valid tracks after filtering` | Aggressive filter, sparse video | Decrease `--min-track-len` and `--min-displacement` |
| Lane numbering wrong | `REVERSE_LANE_ORDER` mismatch | Edit `REVERSE_LANE_ORDER` in `build_nvdsanalytics_config.py` |

### Analytics Issues

| Problem | Cause | Fix |
|---|---|---|
| Zero flow counts | Entry/exit lines outside trajectory zone | Regenerate config; inspect `lanes_debug.png` for line placement |
| `speed_kmh` column empty | No calibration provided | Run `calibrate_speed.py` and pass `--calibration-json` or use `--meters-per-pixel` |
| Cluttered output video | `--render-boxes` enabled | Remove `--render-boxes` flag |
| `display_meta.line_params` index error | Old pipeline version | Use latest `full_analytics_pipeline.py` with bounded line index check |

---

## 16. Current Strengths

### Architecture

1. **Modular 3-stage design** — each stage is independently runnable, testable, and re-executable without repeating expensive inference. This dramatically reduces iteration time when tuning lane geometry.

2. **Explicit intermediate artifacts** — `tracking.csv`, `nvdsanalytics_config.txt`, and `lanes_debug.png` are all written to disk, enabling QA at every stage and reproducibility without full re-runs.

3. **Resolution independence** — video dimensions are read dynamically at runtime; `nvstreammux`, lane geometry, and analytics configs are all generated in the same coordinate space. No hardcoded 960×600 assumptions.

4. **Config portability** — relative paths in PGIE and tracker configs are auto-rewritten to absolute paths at runtime. The pipeline works correctly regardless of working directory.

### Lane Geometry Inference

5. **Data-driven, no manual ROI** — lane and road geometry is derived entirely from actual vehicle trajectories. No per-camera manual annotation is required.

6. **Robust 2-road splitting** — direction-first KMeans followed by x-position normalization and a hard spatial gate handles ambiguous direction overlap in image space (common on perspective-foreshortened highways).

7. **Near-camera lane anchoring** — using the near-camera section of trajectories for lane clustering exploits maximum visual lane separation, reducing false lane merges near the horizon.

8. **MAD-based outlier removal** — Median Absolute Deviation filtering removes erratic trajectories before lane clustering without assuming a normal distribution.

9. **Non-overlapping lane boundaries** — midpoint-based boundary construction guarantees zero overlap and complete coverage, preventing analytics from assigning a vehicle to multiple lanes simultaneously.

10. **Deterministic lane numbering** — `REVERSE_LANE_ORDER` allows per-road lane ordering to match operational convention (e.g., lane 1 = leftmost vs rightmost).

### Analytics & Metrics

11. **Dual flow counting** — primary line-crossing events from `nvdsanalytics`, with a distance-based fallback for scenes where line geometry is imperfect.

12. **Dual speed metrics** — pixel-based speed always available; real-world speed in km/h when calibration homography is provided.

13. **Time-series output** — configurable bucket aggregation produces lane and road flow/speed time series, directly usable for dashboard integration or congestion detection algorithms.

14. **Clean production video** — output video contains no OSD overlays by default, keeping files clean for downstream use. Debug overlays enabled optionally.

15. **GPU-accelerated end-to-end** — DeepStream's use of NVMM memory for inter-element transfers minimizes PCIe overhead. FP16 inference halves memory bandwidth vs FP32.

---

## 17. Known Limitations

### Scene Type Limitations

| Limitation | Description | Impact |
|---|---|---|
| Intersections not supported | KMeans road clustering assumes distinct unidirectional flow. Crossing flows at intersections produce ambiguous direction clusters. | Incorrect road/lane assignments; flow counts unreliable |
| Ramps and weaving zones | Heavy lateral movement and lane changes cause trajectory anchors to span multiple lanes, degrading lane cluster separation | Lane assignments unstable; flow double-counting possible |
| Sparse traffic | Lane clustering requires sufficient trajectory density. Very sparse traffic (< ~5–10 vehicles per lane) may produce empty or merged clusters | Stage 2 may fail with `Too few valid tracks` |
| Curved roads | Road axis fitting uses a straight line. Strongly curved roads produce poor lateral offset computation along the curved section | Lane boundaries skew, especially far from camera |
| Single-lane roads | `--lanes-per-road 1` untested; boundary construction assumes at least 2 lanes for midpoint calculation | May require `--lanes-per-road 1` code path validation |

### Tracker Limitations

| Limitation | Description | Impact |
|---|---|---|
| ID fragmentation | NvMultiObjectTracker may assign new IDs when a vehicle is occluded or exits and re-enters frame | Trajectory length underestimated; short fragments increase filtering noise |
| ID switches | Two vehicles passing close may swap IDs | Speed spikes in tracking CSV; incorrect lane assignment in analytics |
| No re-identification | No appearance-based re-ID is used; purely geometric tracking | Long occlusions always result in new IDs |

### Speed Calibration Limitations

| Limitation | Description | Impact |
|---|---|---|
| Assumption-based homography | Calibration uses assumed lane widths and road lengths, not physical measurement | Speed accuracy ±15–30% depending on actual vs assumed geometry |
| No lens distortion correction | Radial distortion in wide-angle cameras is not modeled | Speed error increases toward frame edges |
| Pixel speed instability | Per-frame displacement is noisy at low FPS or when objects move slowly | Speed values show high variance at low speeds |

### Operational Limitations

| Limitation | Description |
|---|---|
| No REST API or streaming interface | Batch-only; no real-time streaming input (RTSP, etc.) |
| No multi-GPU or multi-stream scaling | Single GPU, single stream per process |
| No automatic lane count selection | User must specify `--lanes-per-road` correctly |
| No drift monitoring | No mechanism to detect when live traffic distribution drifts from generated ROIs |
| No confidence scoring on lane assignments | A vehicle near a lane boundary will be assigned to one lane with no uncertainty indication |
| Platform dependency | Requires NVIDIA GPU + DeepStream; not portable to CPU-only or non-NVIDIA systems |

---

## 18. Possible Improvements & Future Enhancements

### Short-Term (Incremental Improvements)

**A. Automatic lane count selection**
Currently `--lanes-per-road` must be set manually. The silhouette score or elbow method could be applied to KMeans fitting across a range of k values (1–8) to automatically select the optimal lane count per road.

```python
from sklearn.metrics import silhouette_score
best_k = max(range(2, 9), key=lambda k: silhouette_score(offsets, KMeans(k).fit_predict(offsets)))
```

**B. Confidence scores for lane assignments**
Each vehicle's distance from its assigned lane center (in lateral offset units) could be stored as a `lane_confidence` field in `traffic_metrics.csv`. Assignments near lane boundaries would receive lower confidence and could be optionally excluded from aggregation.

**C. RTSP / live stream input**
Replace `filesrc → decodebin` with `rtspsrc → rtph264depay → h264parse → avdec_h264 → nvvideoconvert` (or the NVMM variant) to enable live camera processing without batch video files.

**D. Batch shell script automation**
A single wrapper script (`run_pipeline.sh <video>`) that chains all three stages, with early exit on error and summary logging. The AWS deployment guide explicitly recommends this as a next step.

**E. `--lanes-per-road` per-road specification**
Currently all roads use the same lane count. A per-road specification (e.g., `--lanes-per-road road0:3,road1:4`) would handle asymmetric road layouts (e.g., highway exit ramp + main carriageway).

---

### Medium-Term (Architecture Enhancements)

**F. ROI drift monitoring**
After lane geometry is generated, a periodic background job could re-cluster a rolling window of fresh tracking data and compare new cluster centers to the generated ROIs. A drift alert would trigger re-generation of `nvdsanalytics_config.txt` when camera alignment, traffic pattern, or scene content has changed significantly.

**G. Perspective-corrected real-world speed (proper homography calibration)**
Replace the assumption-based homography in `calibrate_speed.py` with physical measurement inputs: known road markings (lane line spacing, road sign distances) or GPS ground truth from instrumented vehicles. This would reduce speed error from ±30% to ±5–10%.

**H. Lens distortion correction**
Add an OpenCV camera calibration step (`cv2.calibrateCamera` or a pre-calibrated distortion matrix) applied to trajectory coordinates before road/lane clustering and speed calculation. This improves accuracy for wide-angle cameras.

**I. Multi-stream batch processing**
DeepStream supports `nvstreammux` with `batch-size > 1`. Restructuring the pipeline to process multiple input streams simultaneously would significantly increase GPU utilization and throughput for large camera deployments.

**J. Confidence-weighted flow aggregation**
Currently all line-crossing events contribute equally to flow counts. Weighting by detection confidence (`obj_meta.confidence`) would reduce counting errors from low-quality detections (partially occluded, small, or blurry vehicles).

---

### Long-Term (Platform Features)

**K. Dashboard integration layer**
A lightweight REST API (e.g., FastAPI) wrapping the time-series CSVs would enable direct integration with traffic management dashboards (Grafana, custom web UIs). Endpoints: `/lane/{id}/current`, `/road/{id}/timeseries?from=<ts>&to=<ts>`.

**L. Anomaly and congestion detection**
Using the time-series outputs already generated, a simple threshold-based or ML-based anomaly detector could:
- Detect sudden flow drops (potential incident or blockage)
- Detect sustained below-average speed (congestion)
- Detect abnormal lane flow imbalance (lane blockage or construction)

**M. Scene registration for multi-camera deployments**
For traffic networks with many cameras, a registration mechanism would:
- Store per-camera generated configs in a database keyed by camera ID
- Enable automatic config selection when processing archived video by camera ID
- Support versioning of configs as camera positions change over time

**N. Vehicle class expansion**
Currently only cars are retained. Extending to `bicycle` (class 1), `person` (class 2), and `truck` (via a secondary classifier) would enable multi-modal traffic analytics — useful for pedestrian flow, cycling infrastructure assessment, or freight analysis.

**O. Track re-identification**
Integrating an appearance-based re-ID module (e.g., NVIDIA Re-ID sample in DeepStream) would reduce ID fragmentation from occlusion, improving trajectory length and per-vehicle time-in-lane estimates.

**P. Intersection support**
Handling intersections would require replacing the linear road model with a node-edge graph model. Trajectory clustering would need to identify approach/departure lanes as separate edges connected at intersection nodes, with turn movement counts as primary metrics.

---

## 19. Glossary

| Term | Definition |
|---|---|
| **DeepStream** | NVIDIA's SDK for GPU-accelerated video analytics pipelines, built on GStreamer |
| **GStreamer** | Open-source multimedia pipeline framework; DeepStream plugins are GStreamer elements |
| **PGIE** | Primary GIE (GPU Inference Engine) — the first inference stage in a DeepStream pipeline |
| **nvinfer** | DeepStream GStreamer element that runs TensorRT inference |
| **nvtracker** | DeepStream element for multi-object tracking across frames |
| **nvdsanalytics** | DeepStream element providing ROI filtering, direction detection, and line-crossing counting |
| **nvstreammux** | DeepStream element that batches input frames for downstream GPU processing |
| **NVMM** | NVIDIA Memory Manager — GPU-accessible memory used for zero-copy transfers between DeepStream elements |
| **NV12** | YUV 4:2:0 pixel format used natively by DeepStream pipelines |
| **Pad probe** | GStreamer mechanism to intercept and inspect buffer data passing through an element's pad |
| **TrafficCamNet** | NVIDIA-trained ResNet18 model for vehicle detection from traffic cameras |
| **TensorRT** | NVIDIA's inference optimization library; DeepStream auto-builds TensorRT engines from ONNX models |
| **FP16** | 16-bit floating point precision — reduces memory and compute vs FP32 with minimal accuracy loss |
| **ROI** | Region of Interest — a polygon defining a spatial zone for analytics (road or lane boundary) |
| **KMeans** | Unsupervised clustering algorithm used for road and lane separation |
| **fitLine** | OpenCV function for robust line fitting using least-squares or other distance norms |
| **MAD** | Median Absolute Deviation — robust measure of statistical dispersion used for outlier removal |
| **Homography** | 3×3 perspective transformation matrix mapping image coordinates to world coordinates |
| **Bird's-eye view** | Top-down overhead projection of the scene, produced by applying the homography to image coordinates |
| **Lateral offset** | Distance measured perpendicular to the road axis — used to determine lane position |
| **Longitudinal** | Along the direction of travel (parallel to road axis) |
| **Line crossing** | Event recorded when a tracked object transitions from one side of a defined line to the other |
| **Flow count** | Number of vehicles passing a reference line within a time period |
| **Time-series bucket** | A fixed-duration time interval (default 5 s) used for aggregating flow and speed metrics |
| **Foot point** | Bottom-center of a bounding box — the estimated ground contact point of a vehicle |
