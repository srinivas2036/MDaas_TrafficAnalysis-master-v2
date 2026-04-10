# Technical Solution Document

## 1. Objective

This document explains the technical design of the traffic analytics solution built on NVIDIA DeepStream. It covers:

- the DeepStream pipeline design
- the role of each Python script
- data flow between stages
- lane-generation logic
- analytics generation
- metrics computation
- production-oriented design decisions

---

## 2. High-Level Solution Design

The solution is split into three execution layers:

## Layer A: Detection and Tracking

Input video is processed through a DeepStream inference and tracking pipeline.

Output:

- tracked detections in CSV form
- optional rendered tracking video

## Layer B: Lane and Road Model Generation

The tracking CSV is processed offline using Python and machine-learning-based clustering.

Output:

- inferred road model
- inferred lane model
- generated `nvdsanalytics_config.txt`
- debug visualization

## Layer C: Full Analytics Pipeline

DeepStream is run again with `nvdsanalytics` enabled using the generated configuration.

Output:

- final analytics-enriched CSV
- road/lane summary metrics
- road/lane time-series metrics
- optional clean analytics video

---

## 3. DeepStream Pipeline Design

## 3.1 Common runtime principles

All runtime scripts use the same design principles:

- dynamic input video resolution using OpenCV
- `filesrc -> decodebin` for video input
- `nvvideoconvert + capsfilter` to ensure NVMM/NV12 compatibility
- `nvstreammux` for unified downstream resolution
- `nvinfer` for primary detection
- `nvtracker` for object association across frames
- optional `nvdsanalytics` for road/lane/direction/line-crossing metadata
- optional rendering branch to H.264/MP4 output

## 3.2 Why dynamic resolution matters

DeepStream analytics and metadata are sensitive to coordinate space. If mux resolution and analytics geometry are built in different spaces, road/lane assignments become unstable.

Therefore:

- video width and height are read at runtime
- `nvstreammux` uses that runtime resolution
- lane generation also uses that same video resolution

This keeps the tracking coordinate system, analytics geometry, and final output consistent.

---

## 4. Script-by-Script Technical Breakdown

## 4.1 `detect_and_track_production.py`

### Purpose

Produce a clean tracking CSV from DeepStream detection and tracking.

### Core pipeline

```text
filesrc
  -> decodebin
  -> nvvideoconvert
  -> capsfilter (video/x-raw(memory:NVMM), format=NV12)
  -> nvstreammux
  -> nvinfer
  -> nvtracker
  -> fakesink or render branch
```

### Render branch (optional)

If `--render-output` is enabled:

```text
nvtracker
  -> nvvideoconvert
  -> nvdsosd
  -> nvvideoconvert
  -> nvv4l2h264enc
  -> h264parse
  -> mp4mux
  -> filesink
```

### CSV generation logic

A pad probe is attached on the tracker output.

For each tracked object:

- bounding box coordinates are read from `obj_meta.rect_params`
- object center is computed
- frame timestamp is derived from `frame_num / fps`
- pixel speed is estimated from displacement over time
- a CSV row is written

### Why this stage is kept separate

- it isolates inference and tracking quality from lane-generation quality
- you can regenerate lane models from saved tracks without rerunning DeepStream
- it simplifies debugging and QA

---

## 4.2 `build_nvdsanalytics_config_production.py`

### Purpose

Infer road and lane geometry from tracked vehicle trajectories and generate `nvdsanalytics` configuration.

### Input

Tracking CSV from stage 1.

Supported CSV styles:

- compact tracking CSV (`frame`, `id`, `cx`, `cy`)
- richer DeepStream CSV with bbox fields

### Main steps

#### Step 1: Load and build trajectories

Tracks are grouped by object ID and sorted by frame order.

Each trajectory is a sequence of 2D points.

#### Step 2: Filter invalid trajectories

Tracks are filtered by:

- minimum number of frames
- minimum displacement magnitude

This suppresses noise, stationary objects, and short fragments.

#### Step 3: Extract trajectory features

For each track, the script computes:

- start point
- end point
- direction vector
- normalized direction
- mean position
- total displacement

These features are later used for road splitting and lane clustering.

#### Step 4: Split into roads

Tracks are clustered into roads using KMeans on a feature vector containing:

- mean x
- mean y
- normalized dx
- normalized dy

This is more stable than splitting on direction alone because opposite carriageways may have overlapping directional patterns in image space.

#### Step 5: Fit road axis

For each road cluster, a line is fitted using OpenCV `fitLine`.

This yields:

- road tangent vector
- point on road axis
- road normal vector

The road-normal direction becomes the lateral axis used for lane separation.

#### Step 6: Cluster lanes per road

For each road:

- the near-camera section of each track is selected
- lateral offsets from the road axis are computed
- KMeans is applied on those lateral offsets

This is more robust than clustering on the full track mean because lanes visually converge near the horizon.

#### Step 7: Reverse lane numbering if needed

Per-road lane order can be reversed using `REVERSE_LANE_ORDER`.

This is useful when the mathematically sorted order does not match the desired operational lane numbering convention.

#### Step 8: Build lane boundaries

Instead of using overlapping convex hulls, the script builds lane boundaries from midpoints between adjacent lane center offsets.

This creates:

- non-overlapping lane ROIs
- stable road ROI
- lane entry and exit lines
- road entry and exit lines
- direction vectors for roads and lanes

### Why this method works

It combines:

- actual vehicle behavior
- road-aligned coordinates
- lane-center inference
- deterministic geometry generation

This is far more robust than manually hardcoding lane polygons for every scene.

---

## 4.3 `full_analytics_pipeline_production.py`

### Purpose

Run the final DeepStream analytics pipeline with `nvdsanalytics` enabled.

### Core pipeline

```text
filesrc
  -> decodebin
  -> nvvideoconvert
  -> capsfilter
  -> nvstreammux
  -> nvinfer
  -> nvtracker
  -> nvdsanalytics
  -> nvvideoconvert
  -> nvdsosd
  -> nvvideoconvert
  -> nvv4l2h264enc
  -> h264parse
  -> mp4mux
  -> filesink
```

### Probes used

#### PGIE filter probe

A probe after `nvinfer` removes unwanted classes so only cars continue downstream.

#### Analytics probe

A probe after `nvdsanalytics` extracts:

- road label
- lane label
- direction label
- line-crossing events
- per-frame speed

This same probe also writes:

- enriched object-level CSV
- lane and road flow statistics
- lane and road speed statistics
- lane and road time-series metrics

### Clean-video strategy

The script supports cleaner production output by default:

- boxes/labels are optional
- overlay clutter is reduced
- road/lane metrics are exported to CSV rather than drawn on every frame

---

## 5. Lane Generation Logic in Detail

## 5.1 Why not manual ROI drawing

Manual ROI definition is brittle because:

- it does not adapt to actual traffic behavior
- it is time-consuming for many cameras
- it is sensitive to scene changes
- it is hard to keep road/lane definitions consistent across deployments

## 5.2 Why trajectories are a strong signal

Vehicle tracks inherently encode:

- the road direction
- lane usage patterns
- lane centerlines
- entry and exit behavior

Thus, trajectories are a natural basis for generating analytics geometry.

## 5.3 Road-aligned coordinate system

A fitted road axis provides two coordinates:

- longitudinal distance along the road
- lateral distance across the road

Lane clustering becomes a 1D lateral clustering problem in that transformed space.

## 5.4 Near-camera anchor offsets

Lane inference uses the near-camera section of the trajectory because:

- near-camera positions are visually more separated
- horizon-area compression makes far-field lane clustering unstable
- it reduces false merging of adjacent lanes

## 5.5 Mid-boundary lane polygons

The generated lane polygons are trapezoids bounded by midpoints between adjacent lane centers.

Advantages:

- no overlap between lane ROIs
- lane polygons remain well ordered
- road ROI is consistent with lane structure
- easier analytics interpretation

---

## 6. Metrics Produced

## 6.1 Object-level enriched CSV

`traffic_metrics.csv` contains per-frame records with:

- object identity
- bounding box
- road assignment
- lane assignment
- direction
- crossed analytics lines
- pixel speed
- optional real-world speed if calibration is provided

## 6.2 Lane-level summary metrics

`lane_stats.csv` includes:

- total flow count
- average flow per time bucket
- average speed in px/s
- average speed in km/h when `meters_per_pixel` is provided

## 6.3 Road-level summary metrics

`road_stats.csv` provides the same metrics at road level.

## 6.4 Lane-level and road-level time series

The pipeline groups metrics into configurable time buckets.

Default bucket size is 5 seconds.

This produces:

- `lane_timeseries.csv`
- `road_timeseries.csv`

These can feed dashboards, congestion logic, or downstream analytics.

---

## 7. Rendering and Overlay Strategy

## 7.1 Detection/tracking stage

Rendering is optional.

Use it when:

- validating tracker behavior
- creating QA videos

Disable it when:

- generating data at scale
- minimizing compute overhead

## 7.2 Full analytics stage

The final analytics video is kept clean by default.

Object boxes and labels are optional because heavy overlays become unreadable in dense traffic scenes.

This is aligned with common production practice: store detailed analytics in CSV, not as dense OSD text.

---

## 8. Configuration Handling

## 8.1 PGIE config

The scripts rewrite model and resource paths to absolute paths at runtime for portability.

This reduces failures caused by changing working directories.

## 8.2 Tracker config

Tracker config paths such as:

- `ll-lib-file`
- `ll-config-file`

are also rewritten to absolute paths.

## 8.3 Analytics config

The generated analytics config is scene-specific and resolution-specific, but generated dynamically for the current input video.

---

## 9. Resolution Independence

The solution is designed to avoid hardcoded runtime resolution dependence.

All stages:

- read input video width and height dynamically
- configure `nvstreammux` accordingly
- generate analytics coordinates in the same space

This ensures consistency between:

- tracked coordinates
- generated lane polygons
- final analytics execution

---

## 10. Production-Grade Practices Used

- modular 3-stage design
- explicit intermediate artifacts
- dynamic video-resolution support
- absolute-path config rewriting
- optional rendering for compute efficiency
- time-series metrics for operational monitoring
- clean defaults for final output video
- deterministic lane numbering control
- non-overlapping lane ROI generation

---

## 11. Limitations

Current lane inference is strongest for:

- fixed cameras
- stable road geometry
- moderate traffic density

Known weak cases:

- intersections
- ramps and merges
- scenes with heavy lane changes
- extremely sparse traffic
- poor tracker ID stability

---

## 12. Recommended Future Enhancements

- confidence scoring for lane assignments
- automatic lane-count estimation
- drift monitoring between track distribution and configured ROIs
- real-world speed from homography instead of scalar `meters_per_pixel`
- dashboard integration
- batch multi-camera orchestration

---

## 13. Conclusion

This solution provides a practical production-oriented workflow for traffic analytics on DeepStream:

- inference and tracking are isolated from lane generation
- lane generation is data-driven and resolution-aware
- final analytics are exported both as enriched per-object data and as operational metrics

The architecture is designed for maintainability, debuggability, and deployment scaling rather than being a single monolithic script.

