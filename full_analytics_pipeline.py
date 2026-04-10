#!/usr/bin/env python3

import argparse
import csv
import importlib.util
import math
import os
import sys
import tempfile
from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple

import cv2
import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst, GLib

import numpy as np
import pyds

Gst.init(None)

CAR_CLASS_ID = 0
MUXER_BATCH_TIMEOUT_USEC = 4000000
FPS_FALLBACK = 30.0

# Speed calculation methods available via --speed-method
SPEED_METHODS = ("frame2frame", "rolling", "kalman", "longitudinal", "linecrossing")


def parse_args(argv):
    p = argparse.ArgumentParser(description="Run DeepStream analytics pipeline using generated nvdsanalytics config.")
    p.add_argument("input_video")
    p.add_argument("--pgie-config", default="dstest1_pgie_config.txt")
    p.add_argument("--tracker-config", default="tracker_config.txt")
    p.add_argument("--analytics-config", default="nvdsanalytics_config.txt")
    p.add_argument("--output-video", default="analytics_output.mp4")
    p.add_argument("--output-csv", default="traffic_metrics.csv")
    p.add_argument("--lane-stats-csv", default="lane_stats.csv")
    p.add_argument("--road-stats-csv", default="road_stats.csv")
    p.add_argument("--lane-timeseries-csv", default="lane_timeseries.csv")
    p.add_argument("--road-timeseries-csv", default="road_timeseries.csv")
    p.add_argument("--meters-per-pixel", type=float, default=None,
                   help="Fallback global scene scale. Example: 0.05 means 1 pixel ~= 0.05 meters.")
    p.add_argument("--calibration-json", default=None, help="Optional calibration.json with per-road homographies")
    p.add_argument("--auto-calibrate", action="store_true",
                   help="If calibration JSON is not supplied, build one automatically from tracking CSV")
    p.add_argument("--calibration-tracking-csv", default=None,
                   help="Tracking CSV used for automatic calibration")
    p.add_argument("--calibration-script", default="auto_calibrate_speed_v2.py",
                   help="Path to auto calibration script")
    p.add_argument("--calibration-output-json", default="calibration.json",
                   help="Where to save generated calibration when --auto-calibrate is used")
    p.add_argument("--calibration-output-debug", default="calibration_debug.png")
    p.add_argument("--calibration-num-roads", type=int, default=2)
    p.add_argument("--calibration-lanes-per-road", type=int, default=4)
    p.add_argument("--calibration-min-track-len", type=int, default=30)
    p.add_argument("--calibration-min-displacement", type=float, default=50.0)
    p.add_argument("--calibration-lane-width-m", type=float, default=3.5)
    p.add_argument("--calibration-birdseye-length-m", type=float, default=60.0)
    p.add_argument("--enable-padding", action="store_true")
    p.add_argument("--draw-roi-overlay", action="store_true", help="Draw road/lane ROI polygons on output video")
    p.add_argument("--render-boxes", action="store_true", help="Render object text labels; off by default for cleaner video")
    p.add_argument("--timeseries-bucket-sec", type=float, default=5.0)

    # Flow fallback: useful when nvdsanalytics lcStatus is sparse or line geometry is imperfect.
    p.add_argument("--disable-flow-fallback", action="store_true",
                   help="Disable fallback flow counting based on track progression within road/lane")
    p.add_argument("--flow-fallback-distance-px", type=float, default=80.0,
                   help="Fallback progression distance in pixels when calibration is unavailable")
    p.add_argument("--flow-fallback-distance-m", type=float, default=8.0,
                   help="Fallback progression distance in meters when calibration is available")
    p.add_argument("--flow-fallback-min-age-sec", type=float, default=0.5,
                   help="Minimum time an object must persist in a road/lane before fallback flow can be counted")

    # Speed calculation method selection
    p.add_argument(
        "--speed-method",
        choices=SPEED_METHODS,
        default="rolling",
        help=(
            "Speed estimation method. Choices:\n"
            "  frame2frame  : raw consecutive-frame displacement (noisy, original behaviour)\n"
            "  rolling      : average displacement over a sliding N-frame window (default)\n"
            "  kalman       : Kalman filter constant-velocity model — velocity from state vector\n"
            "  longitudinal : displacement projected onto road direction axis (removes lateral noise)\n"
            "  linecrossing : speed = known_distance / time between entry and exit line crossings\n"
        ),
    )
    p.add_argument(
        "--rolling-window-frames",
        type=int,
        default=7,
        help="Number of frames in the rolling window (used by 'rolling' method). Default: 7.",
    )
    p.add_argument(
        "--max-speed-kmph",
        type=float,
        default=250.0,
        help="Discard any speed reading above this value (km/h) as a spike. Default: 250.",
    )
    p.add_argument(
        "--line-crossing-distance-m",
        type=float,
        default=None,
        help=(
            "Physical distance in metres between the entry and exit analytics lines "
            "(used by 'linecrossing' method when no calibration homography is available). "
            "If calibration.json is provided the distance is computed automatically."
        ),
    )
    return p.parse_args(argv[1:])


def get_video_info(video_path: str) -> Tuple[int, int, float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Failed to read video resolution: {video_path}")
    if fps <= 0:
        fps = FPS_FALLBACK
    return width, height, fps


def make_element(factory_name: str, element_name: str):
    elem = Gst.ElementFactory.make(factory_name, element_name)
    if not elem:
        raise RuntimeError(f"Unable to create element {factory_name}")
    return elem


def _resolve_path(config_dir: str, value: str) -> str:
    value = value.strip()
    if not value or value.startswith(("http://", "https://")):
        return value
    if os.path.isabs(value):
        return value
    return os.path.abspath(os.path.join(config_dir, value))


def rewrite_config_with_absolute_paths(config_path: str, path_keys) -> str:
    config_path = os.path.abspath(config_path)
    config_dir = os.path.dirname(config_path)
    out_lines = []
    with open(config_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                out_lines.append(line)
                continue
            key, value = [x.strip() for x in line.split("=", 1)]
            if key in path_keys:
                value = _resolve_path(config_dir, value)
                line = f"{key}={value}"
            out_lines.append(line)
    tmp = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8")
    tmp.write("\n".join(out_lines) + "\n")
    tmp.close()
    return tmp.name


def set_tracker_properties(tracker, tracker_config_path: str) -> None:
    with open(tracker_config_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or line.startswith("[") or "=" not in line:
                continue
            key, value = [x.strip() for x in line.split("=", 1)]
            try:
                if key in {
                    "tracker-width",
                    "tracker-height",
                    "gpu-id",
                    "tracking-surface-type",
                    "compute-hw",
                    "tracking-id-reset-mode",
                    "display-tracking-id",
                }:
                    tracker.set_property(key, int(value))
                elif key in {"ll-lib-file", "ll-config-file"}:
                    tracker.set_property(key, value)
            except Exception as e:
                print(f"Warning: could not set tracker property {key}={value}: {e}")


def parse_roi_labels(roi_labels):
    road_label = ""
    lane_label = ""
    for label in roi_labels:
        s = str(label)
        low = s.lower()
        if "_lane" in low:
            lane_label = s
            road_label = s.split("_lane", 1)[0]
        elif low.startswith("lane") and not lane_label:
            lane_label = s
        elif low.startswith("road") and not road_label:
            road_label = s
    if not road_label and lane_label and "_lane" in lane_label.lower():
        road_label = lane_label.split("_lane", 1)[0]
    return road_label, lane_label


def load_road_directions(analytics_config_path: str) -> Dict[str, np.ndarray]:
    """
    Parse road-level direction vectors from nvdsanalytics_config.txt.

    Lines look like:
        direction-road0=281;158;270;295
    which encodes (entry_x, entry_y, exit_x, exit_y).  The direction vector
    is (exit - entry) normalised to a unit vector.

    Returns {road_label: np.array([dx, dy])} — only road-level entries,
    lane-level entries (containing '_lane') are skipped.
    """
    directions: Dict[str, np.ndarray] = {}
    try:
        with open(analytics_config_path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line.startswith("direction-road") or "=" not in line:
                    continue
                name, value = line.split("=", 1)
                road_label = name.replace("direction-", "")
                if "_lane" in road_label:
                    continue  # skip lane-level entries
                parts = [p.strip() for p in value.strip().split(";") if p.strip()]
                if len(parts) < 4:
                    continue
                x1, y1, x2, y2 = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
                dx = float(x2 - x1)
                dy = float(y2 - y1)
                mag = math.hypot(dx, dy)
                if mag > 1e-6:
                    directions[road_label] = np.array([dx / mag, dy / mag], dtype=np.float32)
    except Exception as exc:
        print(f"Warning: could not parse road directions from analytics config: {exc}")
    return directions


class CalibrationModel:
    def __init__(self, calibration: Optional[dict]):
        self.calibration = calibration or {}
        self.per_road = self.calibration.get("per_road", {})

    @staticmethod
    def load(path: Optional[str]):
        import json
        if not path:
            return CalibrationModel(None)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Calibration JSON not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return CalibrationModel(data)

    def has_road(self, road_label: str) -> bool:
        return bool(road_label and road_label in self.per_road and "homography" in self.per_road[road_label])

    def image_to_world(self, road_label: str, x: float, y: float) -> Optional[Tuple[float, float]]:
        if not self.has_road(road_label):
            return None
        H = np.array(self.per_road[road_label]["homography"], dtype=np.float32)
        pt = np.array([[[float(x), float(y)]]], dtype=np.float32)
        warped = cv2.perspectiveTransform(pt, H)[0][0]
        return float(warped[0]), float(warped[1])


class SpeedCalculator:
    """
    Pluggable per-object speed estimator.

    Select a method with --speed-method:

    frame2frame  : Raw consecutive-frame Euclidean displacement ÷ dt.
                   Original behaviour.  Noisy at any FPS.

    rolling      : Displacement from N frames ago ÷ elapsed time.
                   Single-frame jitter is smoothed over the window.
                   Window size set with --rolling-window-frames (default 7).

    kalman       : Constant-velocity Kalman filter [x, y, vx, vy].
                   Speed is read directly from the state vector — not from
                   noisy position differences.  Handles bounding-box jitter
                   and brief detector misses gracefully.

    longitudinal : Displacement is projected onto the road's unit-direction
                   vector before dividing by dt.  Removes all lateral
                   bounding-box wobble from the speed signal.  Falls back
                   to Euclidean when no direction vector is available.

    linecrossing : speed = physical_distance ÷ (t_exit − t_entry).
                   Uses the entry/exit analytics lines already defined in
                   nvdsanalytics_config.txt.  When calibration.json is
                   present the distance is computed automatically from the
                   homography.  Otherwise supply --line-crossing-distance-m.
                   Produces one accurate speed sample per vehicle pass —
                   identical in principle to radar speed guns.
    """

    def __init__(
        self,
        method: str,
        fps: float,
        window_frames: int = 7,
        max_speed_kmph: float = 250.0,
        road_directions: Optional[Dict[str, np.ndarray]] = None,
        line_crossing_distance_m: Optional[float] = None,
        calibration: Optional["CalibrationModel"] = None,
    ):
        if method not in SPEED_METHODS:
            raise ValueError(f"Unknown speed method '{method}'. Choose from {SPEED_METHODS}")
        self.method = method
        self.fps = fps
        self.window_frames = max(2, window_frames)
        self.max_speed_kmph = max_speed_kmph
        self.road_directions: Dict[str, np.ndarray] = road_directions or {}
        self.line_crossing_distance_m = line_crossing_distance_m
        self.calibration = calibration

        # Per-object state dictionaries keyed by object_id (int)
        self._hist: Dict[int, dict] = {}
        self._kf: Dict[int, "cv2.KalmanFilter"] = {}

        method_labels = {
            "frame2frame": "Frame-to-frame displacement",
            "rolling": f"Rolling window ({self.window_frames} frames)",
            "kalman": "Kalman filter (constant-velocity)",
            "longitudinal": "Longitudinal projection onto road axis",
            "linecrossing": "Line-crossing travel time",
        }
        print(f"[SpeedCalculator] Method: {method_labels[method]}")
        if method == "longitudinal" and not self.road_directions:
            print("  Warning: no road direction vectors found — will fall back to Euclidean.")
        if method == "linecrossing":
            if calibration and calibration.per_road:
                print("  Line-crossing distance will be computed from calibration homography.")
            elif line_crossing_distance_m:
                print(f"  Line-crossing distance: {line_crossing_distance_m} m (manual).")
            else:
                print("  Warning: no calibration and no --line-crossing-distance-m. "
                      "Speed will be empty unless one is provided.")

    # ------------------------------------------------------------------ helpers

    def _clamp(self, speed_mps: Optional[float]) -> Optional[float]:
        """Return None if the speed exceeds the physical ceiling (spike filter)."""
        if speed_mps is None:
            return None
        if speed_mps * 3.6 > self.max_speed_kmph:
            return None
        return speed_mps

    def _make_kf(self, bcx: float, bcy: float) -> "cv2.KalmanFilter":
        """Create and initialise a constant-velocity Kalman filter."""
        kf = cv2.KalmanFilter(4, 2)
        kf.measurementMatrix = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32
        )
        # processNoiseCov and measurementNoiseCov control the trade-off between
        # responsiveness and smoothness.  Values tuned for 25–30 FPS traffic video.
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.5
        kf.errorCovPost = np.eye(4, dtype=np.float32)
        kf.statePost = np.array([[bcx], [bcy], [0.0], [0.0]], dtype=np.float32)
        return kf

    def _new_history(
        self, bcx: float, bcy: float, ts: float,
        world_xy: Optional[Tuple[float, float]],
    ) -> dict:
        return {
            "bcx": bcx, "bcy": bcy, "ts": ts,
            "road": "",
            "window_px": deque(maxlen=self.window_frames),   # (bcx, bcy, ts)
            "window_w":  deque(maxlen=self.window_frames),   # (wx, wy, ts)
            "lc_entry_ts": None,
            "lc_entry_world": None,
            "lc_exit_ts": None,
            "lc_exit_world": None,
            "lc_reported": False,
        }

    # ------------------------------------------------------------------ public API

    def notify_line_crossing(
        self,
        object_id: int,
        line_name: str,
        timestamp_sec: float,
        road_label: str,
        world_xy: Optional[Tuple[float, float]],
    ) -> None:
        """
        Must be called for every lcStatus crossing event before compute().
        Only meaningful for the 'linecrossing' method; harmless for others.
        """
        if self.method != "linecrossing":
            return
        oid = int(object_id)
        if oid not in self._hist:
            return
        h = self._hist[oid]
        lname = str(line_name).lower()
        if "_entry" in lname:
            # New entry crossing — reset the pass state
            h["lc_entry_ts"] = timestamp_sec
            h["lc_entry_world"] = world_xy
            h["lc_exit_ts"] = None
            h["lc_exit_world"] = None
            h["lc_reported"] = False
        elif "_exit" in lname:
            h["lc_exit_ts"] = timestamp_sec
            h["lc_exit_world"] = world_xy

    def compute(
        self,
        object_id: int,
        bcx: float,
        bcy: float,
        timestamp_sec: float,
        road_label: str,
        world_xy: Optional[Tuple[float, float]],
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Compute speed for one object at one frame.

        Returns (speed_px_per_sec, speed_m_per_sec).
        Either value may be None when not yet computable.
        For 'linecrossing' speed_px is always None.
        """
        oid = int(object_id)

        # First appearance — initialise history, no speed yet.
        if oid not in self._hist:
            self._hist[oid] = self._new_history(bcx, bcy, timestamp_sec, world_xy)
            self._hist[oid]["road"] = road_label
            if self.method == "kalman":
                self._kf[oid] = self._make_kf(bcx, bcy)
            # Seed the pixel window with the first point so rolling/longitudinal
            # can start accumulating immediately.
            self._hist[oid]["window_px"].append((bcx, bcy, timestamp_sec))
            if world_xy is not None:
                self._hist[oid]["window_w"].append((world_xy[0], world_xy[1], timestamp_sec))
            return None, None

        h = self._hist[oid]
        dt = timestamp_sec - h["ts"]

        if dt <= 0:
            return None, None

        # Dispatch to selected method
        if self.method == "linecrossing":
            spx, smps = self._method_linecrossing(oid, road_label)
        elif self.method == "frame2frame":
            spx, smps = self._method_frame2frame(h, bcx, bcy, dt, road_label, world_xy)
        elif self.method == "rolling":
            spx, smps = self._method_rolling(h, bcx, bcy, timestamp_sec, road_label, world_xy)
        elif self.method == "kalman":
            spx, smps = self._method_kalman(oid, h, bcx, bcy, dt, road_label, world_xy)
        elif self.method == "longitudinal":
            spx, smps = self._method_longitudinal(h, bcx, bcy, dt, road_label, world_xy)
        else:
            spx, smps = None, None

        # Update rolling windows and scalar history
        h["window_px"].append((bcx, bcy, timestamp_sec))
        if world_xy is not None and road_label == h.get("road"):
            h["window_w"].append((world_xy[0], world_xy[1], timestamp_sec))
        elif road_label != h.get("road"):
            # Road changed — clear stale world window to avoid cross-road projection
            h["window_w"].clear()

        h["bcx"] = bcx
        h["bcy"] = bcy
        h["ts"] = timestamp_sec
        h["road"] = road_label

        return spx, self._clamp(smps)

    # ------------------------------------------------------------------ method implementations

    def _method_frame2frame(
        self, h: dict, bcx: float, bcy: float, dt: float,
        road_label: str, world_xy: Optional[Tuple[float, float]],
    ) -> Tuple[Optional[float], Optional[float]]:
        """Consecutive-frame displacement — original behaviour."""
        spx = math.hypot(bcx - h["bcx"], bcy - h["bcy"]) / dt
        smps = self._world_speed_from_last(h, road_label, world_xy, dt)
        return spx, smps

    def _method_rolling(
        self, h: dict, bcx: float, bcy: float, timestamp_sec: float,
        road_label: str, world_xy: Optional[Tuple[float, float]],
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Displacement from the oldest point in the rolling pixel window.
        Single-frame jitter is diluted across window_frames frames.
        """
        win = h["window_px"]
        if not win:
            return None, None
        ox, oy, ots = win[0]
        dt_win = timestamp_sec - ots
        if dt_win <= 0:
            return None, None
        spx = math.hypot(bcx - ox, bcy - oy) / dt_win

        smps: Optional[float] = None
        wwin = h["window_w"]
        if world_xy is not None and wwin and road_label == h.get("road"):
            owx, owy, owts = wwin[0]
            dt_w = timestamp_sec - owts
            if dt_w > 0:
                smps = math.hypot(world_xy[0] - owx, world_xy[1] - owy) / dt_w

        return spx, smps

    def _method_kalman(
        self, oid: int, h: dict, bcx: float, bcy: float, dt: float,
        road_label: str, world_xy: Optional[Tuple[float, float]],
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Constant-velocity Kalman filter.
        State = [x, y, vx, vy].  vx/vy are in px/sec.
        The transition matrix is rebuilt each frame to handle variable dt.
        """
        kf = self._kf.get(oid)
        if kf is None:
            kf = self._make_kf(bcx, bcy)
            self._kf[oid] = kf

        kf.transitionMatrix = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1,  0],
            [0, 0, 0,  1],
        ], dtype=np.float32)

        kf.predict()
        kf.correct(np.array([[bcx], [bcy]], dtype=np.float32))

        # vx, vy are px/sec directly from the state vector
        vx = float(kf.statePost[2])
        vy = float(kf.statePost[3])
        spx = math.hypot(vx, vy)

        # World-space: still use rolling window positions (the Kalman-smoothed
        # image positions produce smoother world points via homography)
        smps = self._world_speed_from_last(h, road_label, world_xy, dt)
        return spx, smps

    def _method_longitudinal(
        self, h: dict, bcx: float, bcy: float, dt: float,
        road_label: str, world_xy: Optional[Tuple[float, float]],
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Project pixel displacement onto the road's unit direction vector.
        This removes all cross-road (lateral) bounding-box wobble from the
        speed signal.  Falls back to Euclidean when no direction is known.
        """
        dx_px = bcx - h["bcx"]
        dy_px = bcy - h["bcy"]
        road_dir = self.road_directions.get(road_label)
        if road_dir is not None:
            longitudinal_px = abs(float(dx_px) * float(road_dir[0]) +
                                  float(dy_px) * float(road_dir[1]))
            spx = longitudinal_px / dt
        else:
            spx = math.hypot(dx_px, dy_px) / dt

        smps = self._world_speed_from_last(h, road_label, world_xy, dt)
        return spx, smps

    def _method_linecrossing(
        self, oid: int, road_label: str,
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        speed = distance_between_lines / (t_exit - t_entry).

        Distance source priority:
          1. Computed from calibration homography (entry_world → exit_world).
          2. Manual --line-crossing-distance-m argument.
          3. Nothing — returns (None, None).
        """
        h = self._hist.get(oid, {})
        entry_ts = h.get("lc_entry_ts")
        exit_ts  = h.get("lc_exit_ts")

        if entry_ts is None or exit_ts is None:
            return None, None
        if exit_ts <= entry_ts:
            return None, None
        if h.get("lc_reported"):
            return None, None  # already emitted for this pass

        dt = exit_ts - entry_ts
        entry_world = h.get("lc_entry_world")
        exit_world  = h.get("lc_exit_world")

        smps: Optional[float] = None
        if entry_world is not None and exit_world is not None:
            dist_m = math.hypot(exit_world[0] - entry_world[0],
                                exit_world[1] - entry_world[1])
            if dist_m > 0.5:  # sanity: ignore sub-metre phantom crossings
                smps = dist_m / dt
        elif self.line_crossing_distance_m and self.line_crossing_distance_m > 0:
            smps = self.line_crossing_distance_m / dt

        if smps is not None:
            h["lc_reported"] = True  # prevent repeated emission for same pass

        return None, smps  # pixel speed is not meaningful for this method

    # ------------------------------------------------------------------ shared helper

    def _world_speed_from_last(
        self, h: dict, road_label: str,
        world_xy: Optional[Tuple[float, float]], dt: float,
    ) -> Optional[float]:
        """
        Compute world-space speed from the most recent world position stored
        in the per-object history.  Returns None if unavailable.
        """
        if world_xy is None:
            return None
        if road_label != h.get("road"):
            return None  # road changed mid-track — skip to avoid cross-road error
        wwin = h.get("window_w")
        if not wwin:
            return None
        prev_wx, prev_wy, _ = wwin[-1]
        dx_m = world_xy[0] - prev_wx
        dy_m = world_xy[1] - prev_wy
        return math.hypot(dx_m, dy_m) / dt


class AnalyticsState:
    def __init__(
        self,
        output_csv: str,
        lane_stats_csv: str,
        road_stats_csv: str,
        lane_timeseries_csv: str,
        road_timeseries_csv: str,
        fps: float,
        meters_per_pixel,
        timeseries_bucket_sec: float,
    ):
        self.csv_file = open(output_csv, "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.csv_file)
        self.writer.writerow([
            "frame_num",
            "timestamp_sec",
            "object_id",
            "class_id",
            "label",
            "road",
            "lane",
            "direction",
            "crossed_lines",
            "flow_source",
            "bbox_left",
            "bbox_top",
            "bbox_width",
            "bbox_height",
            "center_x",
            "center_y",
            "bottom_center_x",
            "bottom_center_y",
            "speed_px_per_sec",
            "speed_m_per_sec",
            "speed_kmph",
        ])

        self.lane_stats_csv = lane_stats_csv
        self.road_stats_csv = road_stats_csv
        self.lane_timeseries_csv = lane_timeseries_csv
        self.road_timeseries_csv = road_timeseries_csv
        self.fps = fps
        self.meters_per_pixel = meters_per_pixel
        self.timeseries_bucket_sec = max(0.1, timeseries_bucket_sec)

        self.track_history: Dict[int, Dict[str, float]] = {}
        self.seen_crossing_events = set()
        self.flow_counted_keys = set()

        self.lane_flow_counts = defaultdict(int)
        self.road_flow_counts = defaultdict(int)

        self.lane_speed_px_sum = defaultdict(float)
        self.lane_speed_px_count = defaultdict(int)
        self.road_speed_px_sum = defaultdict(float)
        self.road_speed_px_count = defaultdict(int)

        self.lane_speed_mps_sum = defaultdict(float)
        self.lane_speed_mps_count = defaultdict(int)
        self.road_speed_mps_sum = defaultdict(float)
        self.road_speed_mps_count = defaultdict(int)

        self.lane_timeseries = defaultdict(lambda: {
            "flow": 0,
            "speed_px_sum": 0.0,
            "speed_px_count": 0,
            "speed_mps_sum": 0.0,
            "speed_mps_count": 0,
        })
        self.road_timeseries = defaultdict(lambda: {
            "flow": 0,
            "speed_px_sum": 0.0,
            "speed_px_count": 0,
            "speed_mps_sum": 0.0,
            "speed_mps_count": 0,
        })

        self.total_flow_count = 0

    def _bucket_key(self, timestamp_sec: float) -> float:
        return math.floor(timestamp_sec / self.timeseries_bucket_sec) * self.timeseries_bucket_sec

    def add_flow_event(self, timestamp_sec: float, road_label: str, lane_label: str):
        bucket = self._bucket_key(timestamp_sec)
        if road_label:
            self.road_flow_counts[road_label] += 1
            self.road_timeseries[(bucket, road_label)]["flow"] += 1
        if lane_label:
            self.lane_flow_counts[lane_label] += 1
            self.lane_timeseries[(bucket, lane_label)]["flow"] += 1
        self.total_flow_count += 1

    def add_speed_sample(
        self,
        timestamp_sec: float,
        road_label: str,
        lane_label: str,
        speed_px: Optional[float],
        speed_mps: Optional[float],
    ):
        # speed_px may be None for methods like linecrossing that only produce
        # real-world speed.  Guard every px accumulator against None.
        bucket = self._bucket_key(timestamp_sec)
        if road_label:
            if speed_px is not None:
                self.road_speed_px_sum[road_label] += speed_px
                self.road_speed_px_count[road_label] += 1
                self.road_timeseries[(bucket, road_label)]["speed_px_sum"] += speed_px
                self.road_timeseries[(bucket, road_label)]["speed_px_count"] += 1
            if speed_mps is not None:
                self.road_speed_mps_sum[road_label] += speed_mps
                self.road_speed_mps_count[road_label] += 1
                self.road_timeseries[(bucket, road_label)]["speed_mps_sum"] += speed_mps
                self.road_timeseries[(bucket, road_label)]["speed_mps_count"] += 1
        if lane_label:
            if speed_px is not None:
                self.lane_speed_px_sum[lane_label] += speed_px
                self.lane_speed_px_count[lane_label] += 1
                self.lane_timeseries[(bucket, lane_label)]["speed_px_sum"] += speed_px
                self.lane_timeseries[(bucket, lane_label)]["speed_px_count"] += 1
            if speed_mps is not None:
                self.lane_speed_mps_sum[lane_label] += speed_mps
                self.lane_speed_mps_count[lane_label] += 1
                self.lane_timeseries[(bucket, lane_label)]["speed_mps_sum"] += speed_mps
                self.lane_timeseries[(bucket, lane_label)]["speed_mps_count"] += 1

    def close(self):
        self.csv_file.close()
        self._write_summary_csvs()
        self._write_timeseries_csvs()

    def _write_summary_csvs(self):
        with open(self.lane_stats_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["lane", "flow_count_total", "flow_count_avg_per_bucket", "avg_speed_px_per_sec", "avg_speed_kmph"])
            lanes = sorted(set(self.lane_flow_counts.keys()) | set(self.lane_speed_px_count.keys()) | set(self.lane_speed_mps_count.keys()))
            for lane in lanes:
                flow_total = self.lane_flow_counts[lane]
                buckets = [k for (k, label) in self.lane_timeseries.keys() if label == lane]
                num_buckets = max(1, len(set(buckets)))
                flow_avg = round(flow_total / num_buckets, 3)
                avg_px = ""
                avg_kmph = ""
                if self.lane_speed_px_count[lane] > 0:
                    avg_px_val = self.lane_speed_px_sum[lane] / self.lane_speed_px_count[lane]
                    avg_px = round(avg_px_val, 3)
                if self.lane_speed_mps_count[lane] > 0:
                    avg_kmph = round((self.lane_speed_mps_sum[lane] / self.lane_speed_mps_count[lane]) * 3.6, 3)
                elif self.meters_per_pixel is not None and self.lane_speed_px_count[lane] > 0:
                    avg_kmph = round((self.lane_speed_px_sum[lane] / self.lane_speed_px_count[lane]) * self.meters_per_pixel * 3.6, 3)
                writer.writerow([lane, flow_total, flow_avg, avg_px, avg_kmph])

        with open(self.road_stats_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["road", "flow_count_total", "flow_count_avg_per_bucket", "avg_speed_px_per_sec", "avg_speed_kmph"])
            roads = sorted(set(self.road_flow_counts.keys()) | set(self.road_speed_px_count.keys()) | set(self.road_speed_mps_count.keys()))
            for road in roads:
                flow_total = self.road_flow_counts[road]
                buckets = [k for (k, label) in self.road_timeseries.keys() if label == road]
                num_buckets = max(1, len(set(buckets)))
                flow_avg = round(flow_total / num_buckets, 3)
                avg_px = ""
                avg_kmph = ""
                if self.road_speed_px_count[road] > 0:
                    avg_px_val = self.road_speed_px_sum[road] / self.road_speed_px_count[road]
                    avg_px = round(avg_px_val, 3)
                if self.road_speed_mps_count[road] > 0:
                    avg_kmph = round((self.road_speed_mps_sum[road] / self.road_speed_mps_count[road]) * 3.6, 3)
                elif self.meters_per_pixel is not None and self.road_speed_px_count[road] > 0:
                    avg_kmph = round((self.road_speed_px_sum[road] / self.road_speed_px_count[road]) * self.meters_per_pixel * 3.6, 3)
                writer.writerow([road, flow_total, flow_avg, avg_px, avg_kmph])

    def _write_timeseries_csvs(self):
        with open(self.lane_timeseries_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["bucket_start_sec", "lane", "flow_count", "avg_speed_px_per_sec", "avg_speed_kmph"])
            for (bucket, lane), vals in sorted(self.lane_timeseries.items()):
                avg_px = ""
                avg_kmph = ""
                if vals["speed_px_count"] > 0:
                    avg_px_val = vals["speed_px_sum"] / vals["speed_px_count"]
                    avg_px = round(avg_px_val, 3)
                if vals["speed_mps_count"] > 0:
                    avg_kmph = round((vals["speed_mps_sum"] / vals["speed_mps_count"]) * 3.6, 3)
                elif self.meters_per_pixel is not None and vals["speed_px_count"] > 0:
                    avg_kmph = round((vals["speed_px_sum"] / vals["speed_px_count"]) * self.meters_per_pixel * 3.6, 3)
                writer.writerow([bucket, lane, vals["flow"], avg_px, avg_kmph])

        with open(self.road_timeseries_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["bucket_start_sec", "road", "flow_count", "avg_speed_px_per_sec", "avg_speed_kmph"])
            for (bucket, road), vals in sorted(self.road_timeseries.items()):
                avg_px = ""
                avg_kmph = ""
                if vals["speed_px_count"] > 0:
                    avg_px_val = vals["speed_px_sum"] / vals["speed_px_count"]
                    avg_px = round(avg_px_val, 3)
                if vals["speed_mps_count"] > 0:
                    avg_kmph = round((vals["speed_mps_sum"] / vals["speed_mps_count"]) * 3.6, 3)
                elif self.meters_per_pixel is not None and vals["speed_px_count"] > 0:
                    avg_kmph = round((vals["speed_px_sum"] / vals["speed_px_count"]) * self.meters_per_pixel * 3.6, 3)
                writer.writerow([bucket, road, vals["flow"], avg_px, avg_kmph])


class OverlayGeometry:
    def __init__(self, analytics_config_path: str):
        self.rois = []
        try:
            self._load(analytics_config_path)
        except Exception:
            self.rois = []

    def _load(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line.startswith("roi-road") and not ("_lane" in line and line.startswith("roi-")):
                    continue
                if "=" not in line:
                    continue
                name, value = line.split("=", 1)
                pts = [int(x) for x in value.split(";") if x.strip()]
                poly = []
                for i in range(0, len(pts), 2):
                    if i + 1 < len(pts):
                        poly.append((pts[i], pts[i + 1]))
                if len(poly) >= 3:
                    self.rois.append((name.replace("roi-", ""), poly))

    def draw(self, frame_meta):
        if not self.rois:
            return
        batch_meta = frame_meta.base_meta.batch_meta
        display_meta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
        max_lines = len(display_meta.line_params)
        line_count = 0
        for _, poly in self.rois:
            if len(poly) < 2:
                continue
            for i in range(len(poly)):
                if line_count >= max_lines:
                    break
                p1 = poly[i]
                p2 = poly[(i + 1) % len(poly)]
                lp = display_meta.line_params[line_count]
                lp.x1 = int(p1[0])
                lp.y1 = int(p1[1])
                lp.x2 = int(p2[0])
                lp.y2 = int(p2[1])
                lp.line_width = 2
                lp.line_color.set(0.0, 1.0, 0.0, 0.6)
                line_count += 1
            if line_count >= max_lines:
                break
        display_meta.num_lines = line_count
        if line_count > 0:
            pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta)


def cb_newpad(decodebin, pad, target):
    caps = pad.get_current_caps()
    if not caps:
        caps = pad.query_caps(None)
    if not caps or caps.get_size() == 0:
        return
    name = caps.get_structure(0).get_name()
    if not name.startswith("video/"):
        return
    sinkpad = target.get_static_pad("sink")
    if sinkpad and not sinkpad.is_linked():
        pad.link(sinkpad)


def bus_call(bus, message, loop):
    t = message.type
    if t == Gst.MessageType.EOS:
        print("End-of-stream")
        loop.quit()
    elif t == Gst.MessageType.ERROR:
        err, debug = message.parse_error()
        print("ERROR:", err)
        if debug:
            print("DEBUG:", debug)
        loop.quit()
    return True


def pgie_filter_probe(pad, info, user_data):
    gst_buffer = info.get_buffer()
    if not gst_buffer:
        return Gst.PadProbeReturn.OK
    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
    if not batch_meta:
        return Gst.PadProbeReturn.OK

    l_frame = batch_meta.frame_meta_list
    while l_frame:
        try:
            frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
        except StopIteration:
            break
        l_obj = frame_meta.obj_meta_list
        while l_obj:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration:
                break
            try:
                next_obj = l_obj.next
            except StopIteration:
                next_obj = None
            if int(obj_meta.class_id) != CAR_CLASS_ID:
                pyds.nvds_remove_obj_meta_from_frame(frame_meta, obj_meta)
            l_obj = next_obj
        try:
            l_frame = l_frame.next
        except StopIteration:
            break
    return Gst.PadProbeReturn.OK


def maybe_generate_calibration(args):
    if args.calibration_json and os.path.exists(args.calibration_json):
        return os.path.abspath(args.calibration_json)
    if not args.auto_calibrate:
        return None
    if not args.calibration_tracking_csv:
        raise RuntimeError("--auto-calibrate requires --calibration-tracking-csv")

    script_path = os.path.abspath(args.calibration_script)
    if not os.path.exists(script_path):
        raise FileNotFoundError(f"Calibration script not found: {script_path}")

    spec = importlib.util.spec_from_file_location("auto_calibrate_speed", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import calibration script: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    output_json = os.path.abspath(args.calibration_output_json)
    output_debug = os.path.abspath(args.calibration_output_debug)

    module.generate_calibration(
        csv_path=os.path.abspath(args.calibration_tracking_csv),
        video_path=os.path.abspath(args.input_video),
        num_roads=args.calibration_num_roads,
        lanes_per_road=args.calibration_lanes_per_road,
        min_track_len=args.calibration_min_track_len,
        min_displacement=args.calibration_min_displacement,
        lane_width_m=args.calibration_lane_width_m,
        birdseye_length_m=args.calibration_birdseye_length_m,
        frame_index=0,
        output_json=output_json,
        output_debug=output_debug,
    )
    return output_json


def maybe_count_flow_fallback(state, args, timestamp_sec, object_id, road_label, lane_label, flow_source, history):
    if args.disable_flow_fallback:
        return flow_source

    if not road_label:
        return flow_source

    flow_key = (int(object_id), road_label, lane_label)
    if flow_key in state.flow_counted_keys:
        return flow_source

    age_sec = timestamp_sec - history.get("segment_start_ts", timestamp_sec)
    if age_sec < args.flow_fallback_min_age_sec:
        return flow_source

    progressed = False
    if history.get("segment_start_wx") is not None and history.get("wx") is not None:
        dx = history["wx"] - history["segment_start_wx"]
        dy = history["wy"] - history["segment_start_wy"]
        dist_m = math.hypot(dx, dy)
        progressed = dist_m >= args.flow_fallback_distance_m
    else:
        dx = history["bcx"] - history["segment_start_bcx"]
        dy = history["bcy"] - history["segment_start_bcy"]
        dist_px = math.hypot(dx, dy)
        progressed = dist_px >= args.flow_fallback_distance_px

    if progressed:
        state.flow_counted_keys.add(flow_key)
        state.add_flow_event(timestamp_sec, road_label, lane_label)
        return "fallback"
    return flow_source


def analytics_probe(pad, info, user_data):
    state, overlay, args, calibration, speed_calc = user_data
    gst_buffer = info.get_buffer()
    if not gst_buffer:
        return Gst.PadProbeReturn.OK
    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
    if not batch_meta:
        return Gst.PadProbeReturn.OK

    l_frame = batch_meta.frame_meta_list
    while l_frame:
        try:
            frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
        except StopIteration:
            break

        frame_num = int(frame_meta.frame_num)
        timestamp_sec = frame_num / state.fps

        if args.draw_roi_overlay:
            overlay.draw(frame_meta)

        l_obj = frame_meta.obj_meta_list
        while l_obj:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration:
                break
            try:
                next_obj = l_obj.next
            except StopIteration:
                next_obj = None

            if int(obj_meta.class_id) != CAR_CLASS_ID:
                l_obj = next_obj
                continue

            rect = obj_meta.rect_params
            left = float(rect.left)
            top = float(rect.top)
            width = float(rect.width)
            height = float(rect.height)
            cx = left + width / 2.0
            cy = top + height / 2.0
            bcx = left + width / 2.0
            bcy = top + height

            road_label = ""
            lane_label = ""
            direction_label = ""
            crossed_lines = []
            flow_source = ""

            l_user = obj_meta.obj_user_meta_list
            while l_user:
                try:
                    user_meta = pyds.NvDsUserMeta.cast(l_user.data)
                except StopIteration:
                    break
                try:
                    analytics_info = pyds.NvDsAnalyticsObjInfo.cast(user_meta.user_meta_data)
                    if analytics_info:
                        if hasattr(analytics_info, "roiStatus") and analytics_info.roiStatus:
                            roi_labels = [str(x) for x in analytics_info.roiStatus]
                            rlab, llab = parse_roi_labels(roi_labels)
                            if rlab and not road_label:
                                road_label = rlab
                            if llab and not lane_label:
                                lane_label = llab
                        if hasattr(analytics_info, "dirStatus") and analytics_info.dirStatus:
                            direction_label = str(analytics_info.dirStatus)
                        if hasattr(analytics_info, "lcStatus") and analytics_info.lcStatus:
                            for line_name in analytics_info.lcStatus:
                                s = str(line_name)
                                crossed_lines.append(s)
                                event_key = (int(obj_meta.object_id), s)
                                if event_key not in state.seen_crossing_events:
                                    state.seen_crossing_events.add(event_key)
                                    flow_key = (int(obj_meta.object_id), road_label, lane_label)
                                    if flow_key not in state.flow_counted_keys:
                                        state.flow_counted_keys.add(flow_key)
                                        state.add_flow_event(timestamp_sec, road_label, lane_label)
                                        flow_source = "lcStatus"
                except Exception:
                    pass
                try:
                    l_user = l_user.next
                except StopIteration:
                    break

            speed_px = ""
            speed_m = ""
            speed_kmph = ""

            world_now = calibration.image_to_world(road_label, bcx, bcy) if calibration else None

            # --- Speed calculation via SpeedCalculator ----------------------------
            # For linecrossing: notify crossing events BEFORE computing speed so
            # the entry/exit timestamps are available inside compute().
            for lc_name in crossed_lines:
                speed_calc.notify_line_crossing(
                    int(obj_meta.object_id), lc_name, timestamp_sec, road_label, world_now
                )

            speed_px_val, speed_mps_val = speed_calc.compute(
                int(obj_meta.object_id), bcx, bcy, timestamp_sec, road_label, world_now
            )

            # Scalar fallback: if no calibration homography, apply meters_per_pixel
            if speed_mps_val is None and speed_px_val is not None and state.meters_per_pixel is not None:
                speed_mps_val = speed_px_val * state.meters_per_pixel

            if speed_px_val is not None or speed_mps_val is not None:
                state.add_speed_sample(timestamp_sec, road_label, lane_label, speed_px_val, speed_mps_val)

            if speed_px_val is not None:
                speed_px = round(speed_px_val, 3)
            if speed_mps_val is not None:
                speed_m = round(speed_mps_val, 3)
                speed_kmph = round(speed_mps_val * 3.6, 3)
            # ----------------------------------------------------------------------

            # Maintain track_history for flow-fallback only (separate from SpeedCalculator)
            prev = state.track_history.get(int(obj_meta.object_id))
            if prev is None:
                history = {
                    "bcx": bcx,
                    "bcy": bcy,
                    "ts": timestamp_sec,
                    "road_label": road_label,
                    "lane_label": lane_label,
                    "segment_start_ts": timestamp_sec,
                    "segment_start_bcx": bcx,
                    "segment_start_bcy": bcy,
                    "segment_start_wx": world_now[0] if world_now is not None else None,
                    "segment_start_wy": world_now[1] if world_now is not None else None,
                    "wx": world_now[0] if world_now is not None else None,
                    "wy": world_now[1] if world_now is not None else None,
                }
            else:
                history = prev.copy()
                if history.get("road_label") != road_label or history.get("lane_label") != lane_label:
                    history["segment_start_ts"] = timestamp_sec
                    history["segment_start_bcx"] = bcx
                    history["segment_start_bcy"] = bcy
                    history["segment_start_wx"] = world_now[0] if world_now is not None else None
                    history["segment_start_wy"] = world_now[1] if world_now is not None else None
                history["bcx"] = bcx
                history["bcy"] = bcy
                history["ts"] = timestamp_sec
                history["road_label"] = road_label
                history["lane_label"] = lane_label
                history["wx"] = world_now[0] if world_now is not None else None
                history["wy"] = world_now[1] if world_now is not None else None

            flow_source = maybe_count_flow_fallback(
                state=state,
                args=args,
                timestamp_sec=timestamp_sec,
                object_id=int(obj_meta.object_id),
                road_label=road_label,
                lane_label=lane_label,
                flow_source=flow_source,
                history=history,
            )

            state.track_history[int(obj_meta.object_id)] = history

            if args.render_boxes:
                label_text = f"ID:{int(obj_meta.object_id)}"
                if height > 25 and lane_label:
                    label_text += f" | {lane_label}"
                if height > 25 and speed_kmph != "":
                    label_text += f" | {int(round(float(speed_kmph)))} km/h"
                obj_meta.text_params.display_text = label_text
            else:
                obj_meta.text_params.display_text = ""

            state.writer.writerow([
                frame_num,
                round(timestamp_sec, 3),
                int(obj_meta.object_id),
                int(obj_meta.class_id),
                "car",
                road_label,
                lane_label,
                direction_label,
                "|".join(crossed_lines),
                flow_source,
                round(left, 2),
                round(top, 2),
                round(width, 2),
                round(height, 2),
                round(cx, 2),
                round(cy, 2),
                round(bcx, 2),
                round(bcy, 2),
                speed_px,
                speed_m,
                speed_kmph,
            ])

            l_obj = next_obj

        try:
            l_frame = l_frame.next
        except StopIteration:
            break

    return Gst.PadProbeReturn.OK


def main(argv=None):
    args = parse_args(sys.argv if argv is None else argv)

    input_video = os.path.abspath(args.input_video)
    pgie_config = os.path.abspath(args.pgie_config)
    tracker_config = os.path.abspath(args.tracker_config)
    analytics_config = os.path.abspath(args.analytics_config)
    output_video = os.path.abspath(args.output_video)
    output_csv = os.path.abspath(args.output_csv)
    lane_stats_csv = os.path.abspath(args.lane_stats_csv)
    road_stats_csv = os.path.abspath(args.road_stats_csv)
    lane_timeseries_csv = os.path.abspath(args.lane_timeseries_csv)
    road_timeseries_csv = os.path.abspath(args.road_timeseries_csv)

    for pth, label in [
        (input_video, "Input video"),
        (pgie_config, "PGIE config"),
        (tracker_config, "Tracker config"),
        (analytics_config, "Analytics config"),
    ]:
        if not os.path.exists(pth):
            print(f"{label} not found: {pth}", file=sys.stderr)
            return 1

    width, height, fps = get_video_info(input_video)
    print(f"Video resolution: {width} x {height} @ {fps:.2f} FPS")

    calibration_json = maybe_generate_calibration(args)
    calibration = CalibrationModel.load(calibration_json) if calibration_json else CalibrationModel(None)
    if calibration_json:
        print(f"Using calibration: {os.path.abspath(calibration_json)}")

    # Build speed calculator — parse road direction vectors for 'longitudinal' method
    road_directions = load_road_directions(analytics_config)
    speed_calc = SpeedCalculator(
        method=args.speed_method,
        fps=fps,
        window_frames=args.rolling_window_frames,
        max_speed_kmph=args.max_speed_kmph,
        road_directions=road_directions,
        line_crossing_distance_m=args.line_crossing_distance_m,
        calibration=calibration,
    )

    pgie_cfg_abs = rewrite_config_with_absolute_paths(
        pgie_config,
        {
            "onnx-file",
            "model-engine-file",
            "labelfile-path",
            "int8-calib-file",
            "proto-file",
            "model-file",
            "uff-file",
            "tlt-encoded-model",
            "custom-lib-path",
            "mean-file",
        },
    )
    tracker_cfg_abs = rewrite_config_with_absolute_paths(tracker_config, {"ll-lib-file", "ll-config-file"})

    state = AnalyticsState(
        output_csv=output_csv,
        lane_stats_csv=lane_stats_csv,
        road_stats_csv=road_stats_csv,
        lane_timeseries_csv=lane_timeseries_csv,
        road_timeseries_csv=road_timeseries_csv,
        fps=fps,
        meters_per_pixel=args.meters_per_pixel,
        timeseries_bucket_sec=args.timeseries_bucket_sec,
    )
    overlay = OverlayGeometry(analytics_config)

    pipeline = Gst.Pipeline.new("analytics-pipeline")

    source = make_element("filesrc", "source")
    decodebin = make_element("decodebin", "decodebin")
    preconv = make_element("nvvideoconvert", "preconv")
    capsfilter = make_element("capsfilter", "capsfilter")
    capsfilter.set_property("caps", Gst.Caps.from_string("video/x-raw(memory:NVMM), format=NV12"))

    streammux = make_element("nvstreammux", "streammux")
    streammux.set_property("width", width)
    streammux.set_property("height", height)
    streammux.set_property("enable-padding", 1 if args.enable_padding else 0)
    streammux.set_property("batch-size", 1)
    streammux.set_property("batched-push-timeout", MUXER_BATCH_TIMEOUT_USEC)

    pgie = make_element("nvinfer", "pgie")
    pgie.set_property("config-file-path", pgie_cfg_abs)

    tracker = make_element("nvtracker", "tracker")
    set_tracker_properties(tracker, tracker_cfg_abs)
    if tracker.find_property("display-tracking-id"):
        tracker.set_property("display-tracking-id", 0)

    analytics = make_element("nvdsanalytics", "analytics")
    analytics.set_property("config-file", analytics_config)

    nvvidconv = make_element("nvvideoconvert", "nvvidconv")
    nvosd = make_element("nvdsosd", "nvosd")
    postconv = make_element("nvvideoconvert", "postconv")
    encoder = make_element("nvv4l2h264enc", "encoder")
    h264parse = make_element("h264parse", "h264parse")
    mp4mux = make_element("mp4mux", "mp4mux")
    sink = make_element("filesink", "filesink")

    encoder.set_property("bitrate", 4000000)
    if encoder.find_property("iframeinterval"):
        encoder.set_property("iframeinterval", 30)
    if encoder.find_property("control-rate"):
        encoder.set_property("control-rate", 1)
    sink.set_property("location", output_video)
    sink.set_property("sync", False)

    for elem in [
        source, decodebin, preconv, capsfilter, streammux, pgie, tracker, analytics,
        nvvidconv, nvosd, postconv, encoder, h264parse, mp4mux, sink,
    ]:
        pipeline.add(elem)

    source.set_property("location", input_video)
    if not source.link(decodebin):
        print("Failed to link source -> decodebin", file=sys.stderr)
        return 1
    decodebin.connect("pad-added", cb_newpad, preconv)

    if not preconv.link(capsfilter):
        print("Failed to link preconv -> capsfilter", file=sys.stderr)
        return 1

    sinkpad = streammux.request_pad_simple("sink_0")
    srcpad = capsfilter.get_static_pad("src")
    if not sinkpad or not srcpad or srcpad.link(sinkpad) != Gst.PadLinkReturn.OK:
        print("Failed to link capsfilter -> streammux", file=sys.stderr)
        return 1

    for a, b, label in [
        (streammux, pgie, "streammux -> pgie"),
        (pgie, tracker, "pgie -> tracker"),
        (tracker, analytics, "tracker -> analytics"),
        (analytics, nvvidconv, "analytics -> nvvidconv"),
        (nvvidconv, nvosd, "nvvidconv -> nvosd"),
        (nvosd, postconv, "nvosd -> postconv"),
        (postconv, encoder, "postconv -> encoder"),
        (encoder, h264parse, "encoder -> h264parse"),
        (h264parse, mp4mux, "h264parse -> mp4mux"),
        (mp4mux, sink, "mp4mux -> sink"),
    ]:
        if not a.link(b):
            print(f"Failed to link {label}", file=sys.stderr)
            return 1

    pgie_src = pgie.get_static_pad("src")
    analytics_src = analytics.get_static_pad("src")
    if not pgie_src or not analytics_src:
        print("Failed to get required probe pads", file=sys.stderr)
        return 1

    pgie_src.add_probe(Gst.PadProbeType.BUFFER, pgie_filter_probe, None)
    analytics_src.add_probe(Gst.PadProbeType.BUFFER, analytics_probe, (state, overlay, args, calibration, speed_calc))

    loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", bus_call, loop)

    print("Starting analytics pipeline...")
    ret = pipeline.set_state(Gst.State.PLAYING)
    print(f"Pipeline set_state returned: {ret.value_nick}")
    if ret == Gst.StateChangeReturn.FAILURE:
        print("Failed to start pipeline", file=sys.stderr)
        pipeline.set_state(Gst.State.NULL)
        state.close()
        return 1

    try:
        loop.run()
    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        pipeline.set_state(Gst.State.NULL)
        state.close()
        for tmp in [pgie_cfg_abs, tracker_cfg_abs]:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    print(f"Analytics video written to: {output_video}")
    print(f"Analytics CSV written to: {output_csv}")
    print(f"Lane stats written to: {lane_stats_csv}")
    print(f"Road stats written to: {road_stats_csv}")
    print(f"Lane time series written to: {lane_timeseries_csv}")
    print(f"Road time series written to: {road_timeseries_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
