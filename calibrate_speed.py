#!/usr/bin/env python3
"""
calibrate_speed.py

Generate approximate trajectory-based calibration JSON aligned with the final
road/lane geometry logic used by build_nvdsanalytics_config.py.
"""

import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

Point = Tuple[float, float]


@dataclass
class Track:
    object_id: int
    points: np.ndarray
    frames: np.ndarray


@dataclass
class TrackFeature:
    object_id: int
    points: np.ndarray
    mean_pos: np.ndarray
    direction_norm: np.ndarray


@dataclass
class LaneCluster:
    road_id: int
    lane_index: int
    points: np.ndarray
    fit_dir: np.ndarray
    fit_pt: np.ndarray
    offset: float


def parse_args():
    p = argparse.ArgumentParser(description="Trajectory-based calibration aligned with final road/lane geometry.")
    p.add_argument("--csv", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--num-roads", type=int, default=2)
    p.add_argument("--lanes-per-road", type=int, default=4)
    p.add_argument("--min-track-len", type=int, default=30)
    p.add_argument("--min-displacement", type=float, default=50.0)
    p.add_argument("--median-x-frac", type=float, default=0.40)
    p.add_argument("--lower-y-frac", type=float, default=0.13)
    p.add_argument("--lane-width-m", type=float, default=3.5)
    p.add_argument("--birdseye-length-m", type=float, default=60.0)
    p.add_argument("--frame-index", type=int, default=0)
    p.add_argument("--output-json", default="calibration.json")
    p.add_argument("--output-debug", default="calibration_debug.png")
    return p.parse_args()


def get_video_resolution_and_frame(video_path: str, frame_index: int = 0):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Failed to read video resolution from: {video_path}")
    if not ok or frame is None:
        frame = np.zeros((height, width, 3), dtype=np.uint8)
    return width, height, frame


def load_csv(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    cols = set(df.columns)
    if {"frame", "id", "cx", "cy"}.issubset(cols):
        return df
    if {"frame_num", "object_id", "bbox_left", "bbox_top", "bbox_width", "bbox_height"}.issubset(cols):
        return df
    raise ValueError("Unsupported tracking CSV format")


def build_tracks(df: pd.DataFrame) -> Dict[int, Track]:
    tracks: Dict[int, Track] = {}
    cols = set(df.columns)

    if {"frame", "id", "cx", "cy"}.issubset(cols):
        for oid, g in df.groupby("id"):
            g = g.sort_values("frame")
            tracks[int(oid)] = Track(
                object_id=int(oid),
                points=g[["cx", "cy"]].to_numpy(dtype=np.float32),
                frames=g["frame"].to_numpy(dtype=np.int32),
            )
        return tracks

    for oid, g in df.groupby("object_id"):
        g = g.sort_values("frame_num")
        x = g["bbox_left"].to_numpy(dtype=np.float32) + g["bbox_width"].to_numpy(dtype=np.float32) / 2.0
        y = g["bbox_top"].to_numpy(dtype=np.float32) + g["bbox_height"].to_numpy(dtype=np.float32)
        tracks[int(oid)] = Track(
            object_id=int(oid),
            points=np.stack([x, y], axis=1),
            frames=g["frame_num"].to_numpy(dtype=np.int32),
        )
    return tracks


def filter_tracks(tracks: Dict[int, Track], min_track_len: int, min_displacement: float) -> Dict[int, Track]:
    kept = {}
    for oid, trk in tracks.items():
        if len(trk.points) < min_track_len:
            continue
        if float(np.linalg.norm(trk.points[-1] - trk.points[0])) < min_displacement:
            continue
        kept[oid] = trk
    return kept


def extract_features(tracks: Dict[int, Track]) -> List[TrackFeature]:
    feats = []
    for oid, trk in tracks.items():
        direction = trk.points[-1] - trk.points[0]
        disp = float(np.linalg.norm(direction))
        if disp < 1e-6:
            continue
        feats.append(
            TrackFeature(
                object_id=oid,
                points=trk.points,
                mean_pos=np.mean(trk.points, axis=0),
                direction_norm=(direction / disp).astype(np.float32),
            )
        )
    return feats


def fit_line(points: np.ndarray):
    pts = points.astype(np.float32).reshape(-1, 1, 2)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    d = np.array([vx, vy], dtype=np.float32)
    n = np.linalg.norm(d)
    if n < 1e-8:
        raise ValueError("Degenerate line fit")
    return d / n, np.array([x0, y0], dtype=np.float32)


def split_roads(features: List[TrackFeature], num_roads: int) -> np.ndarray:
    if num_roads != 2:
        X = np.array(
            [[f.mean_pos[0], f.mean_pos[1], f.direction_norm[0], f.direction_norm[1]] for f in features],
            dtype=np.float32,
        )
        std = np.std(X, axis=0)
        std[std < 1e-6] = 1.0
        km = KMeans(n_clusters=num_roads, n_init=20, random_state=42)
        return km.fit_predict(X / std)

    dirs = []
    for f in features:
        dx, dy = f.direction_norm
        ang = np.arctan2(dy, dx)
        dirs.append([np.cos(ang), np.sin(ang)])
    X = np.array(dirs, dtype=np.float32)

    km = KMeans(n_clusters=2, n_init=20, random_state=42)
    raw = km.fit_predict(X)

    x_means = []
    for rid in range(2):
        xs = [f.mean_pos[0] for f, lab in zip(features, raw) if int(lab) == rid]
        x_means.append(float(np.mean(xs)) if xs else 0.0)

    if x_means[0] <= x_means[1]:
        return raw.astype(np.int32)
    return (1 - raw).astype(np.int32)


def remove_offset_outliers(lane_inputs, anchor_offsets):
    if not anchor_offsets:
        return lane_inputs, anchor_offsets
    vals = np.array([a[0] for a in anchor_offsets], dtype=np.float32)
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) + 1e-6
    filtered_inputs = []
    filtered_offsets = []
    for item, arr in zip(lane_inputs, anchor_offsets):
        if abs(arr[0] - med) <= 3.0 * mad:
            filtered_inputs.append(item)
            filtered_offsets.append(arr)
    return filtered_inputs, filtered_offsets


def cluster_lanes_per_road(
    features: List[TrackFeature],
    road_labels: np.ndarray,
    num_roads: int,
    lanes_per_road: int,
    frame_width: int,
    frame_height: int,
    median_x_frac: float,
    lower_y_frac: float,
) -> List[LaneCluster]:
    out = []
    median_x = frame_width * median_x_frac
    min_fit_y = frame_height * lower_y_frac

    for road_id in range(num_roads):
        road_feats = [f for f, lab in zip(features, road_labels) if int(lab) == road_id]

        if num_roads == 2:
            if road_id == 0:
                road_feats = [f for f in road_feats if f.mean_pos[0] < median_x]
            elif road_id == 1:
                road_feats = [f for f in road_feats if f.mean_pos[0] > median_x]

        if len(road_feats) < lanes_per_road:
            continue

        road_points_all = np.vstack([f.points for f in road_feats])
        road_points = road_points_all[road_points_all[:, 1] > min_fit_y]
        if len(road_points) < max(20, lanes_per_road * 5):
            road_points = road_points_all

        road_dir, road_pt = fit_line(road_points)
        mean_motion = np.mean(np.vstack([f.direction_norm for f in road_feats]), axis=0)
        if np.dot(road_dir, mean_motion) < 0:
            road_dir = -road_dir
        road_normal = np.array([-road_dir[1], road_dir[0]], dtype=np.float32)

        centered_all = road_points_all - road_pt
        along_all = centered_all @ road_dir
        near_is_max = (road_pt + road_dir * np.percentile(along_all, 95))[1] > (road_pt + road_dir * np.percentile(along_all, 5))[1]

        anchor_offsets = []
        lane_inputs = []
        for feat in road_feats:
            centered = feat.points - road_pt
            along = centered @ road_dir
            lateral = centered @ road_normal

            if near_is_max:
                thresh = np.percentile(along, 80)
                mask = along >= thresh
            else:
                thresh = np.percentile(along, 20)
                mask = along <= thresh

            if np.count_nonzero(mask) < 3:
                mask = np.ones_like(along, dtype=bool)

            anchor = float(np.mean(lateral[mask]))
            anchor_offsets.append([anchor])
            lane_inputs.append((feat, anchor))

        lane_inputs, anchor_offsets = remove_offset_outliers(lane_inputs, anchor_offsets)
        if len(lane_inputs) < lanes_per_road:
            continue

        km = KMeans(n_clusters=lanes_per_road, n_init=20, random_state=42)
        raw = km.fit_predict(np.array(anchor_offsets, dtype=np.float32))

        lane_order = []
        for lid in range(lanes_per_road):
            vals = [off for (_, off), lab in zip(lane_inputs, raw) if int(lab) == lid]
            lane_order.append((float(np.mean(vals)) if vals else 0.0, lid))
        lane_order.sort(key=lambda z: z[0])
        lane_id_map = {old: idx + 1 for idx, (_, old) in enumerate(lane_order)}

        for old_lane_id in range(lanes_per_road):
            members = [fi[0] for fi, lab in zip(lane_inputs, raw) if int(lab) == old_lane_id]
            if len(members) < 2:
                continue

            points = np.vstack([m.points for m in members])
            fit_dir, fit_pt = fit_line(points)
            if np.dot(fit_dir, road_dir) < 0:
                fit_dir = -fit_dir

            offsets = [off for (_, off), lab in zip(lane_inputs, raw) if int(lab) == old_lane_id]
            out.append(
                LaneCluster(
                    road_id=road_id,
                    lane_index=lane_id_map[old_lane_id],
                    points=points,
                    fit_dir=fit_dir,
                    fit_pt=fit_pt,
                    offset=float(np.mean(offsets)),
                )
            )
    return out


def clip_point(p: np.ndarray, width: int, height: int) -> Point:
    return float(np.clip(p[0], 0, width - 1)), float(np.clip(p[1], 0, height - 1))


def build_calibration_from_lanes(
    lane_clusters: List[LaneCluster],
    frame_width: int,
    frame_height: int,
    num_roads: int,
    lower_y_frac: float,
    lane_width_m: float,
    birdseye_length_m: float,
):
    per_road = {}
    min_fit_y = frame_height * lower_y_frac

    for road_id in range(num_roads):
        road_lanes = sorted([l for l in lane_clusters if l.road_id == road_id], key=lambda x: x.lane_index)
        if len(road_lanes) < 2:
            continue

        all_points_all = np.vstack([l.points for l in road_lanes])
        all_points = all_points_all[all_points_all[:, 1] > min_fit_y]
        if len(all_points) < max(20, len(road_lanes) * 5):
            all_points = all_points_all

        road_dir, road_pt = fit_line(all_points)

        mean_lane_dir = np.mean(np.vstack([l.fit_dir for l in road_lanes]), axis=0)
        if np.dot(road_dir, mean_lane_dir) < 0:
            road_dir = -road_dir
        road_normal = np.array([-road_dir[1], road_dir[0]], dtype=np.float32)

        centered = all_points_all - road_pt
        along = centered @ road_dir
        near_is_max = (road_pt + road_dir * np.percentile(along, 90))[1] > (road_pt + road_dir * np.percentile(along, 10))[1]
        if near_is_max:
            along_near = float(np.percentile(along, 55))
            along_far = float(np.percentile(along, 82))
        else:
            along_near = float(np.percentile(along, 45))
            along_far = float(np.percentile(along, 18))

        lane_offsets = [l.offset for l in road_lanes]
        boundaries = []
        for i in range(len(lane_offsets) + 1):
            if i == 0:
                delta = (lane_offsets[1] - lane_offsets[0]) / 2.0 if len(lane_offsets) > 1 else 30.0
                boundaries.append(lane_offsets[0] - delta)
            elif i == len(lane_offsets):
                delta = (lane_offsets[-1] - lane_offsets[-2]) / 2.0 if len(lane_offsets) > 1 else 30.0
                boundaries.append(lane_offsets[-1] + delta)
            else:
                boundaries.append((lane_offsets[i - 1] + lane_offsets[i]) / 2.0)

        road_quad = [
            clip_point(road_pt + road_dir * along_near + road_normal * boundaries[0], frame_width, frame_height),
            clip_point(road_pt + road_dir * along_far + road_normal * boundaries[0], frame_width, frame_height),
            clip_point(road_pt + road_dir * along_far + road_normal * boundaries[-1], frame_width, frame_height),
            clip_point(road_pt + road_dir * along_near + road_normal * boundaries[-1], frame_width, frame_height),
        ]

        road_width_m = max(1, len(road_lanes)) * lane_width_m
        world_quad_m = [
            [0.0, 0.0],
            [0.0, birdseye_length_m],
            [road_width_m, birdseye_length_m],
            [road_width_m, 0.0],
        ]

        H = cv2.getPerspectiveTransform(
            np.array(road_quad, dtype=np.float32),
            np.array(world_quad_m, dtype=np.float32),
        )

        per_road[f"road{road_id}"] = {
            "image_quad": [[float(x), float(y)] for x, y in road_quad],
            "world_quad_m": world_quad_m,
            "homography": [[float(v) for v in row] for row in H.tolist()],
            "lane_width_m": float(lane_width_m),
            "birdseye_length_m": float(birdseye_length_m),
            "lane_count": int(len(road_lanes)),
        }

    return per_road


def generate_calibration(
    csv_path: str,
    video_path: str,
    num_roads: int,
    lanes_per_road: int,
    min_track_len: int,
    min_displacement: float,
    median_x_frac: float,
    lower_y_frac: float,
    lane_width_m: float,
    birdseye_length_m: float,
    frame_index: int,
    output_json: str,
    output_debug: str,
):
    width, height, frame = get_video_resolution_and_frame(video_path, frame_index)
    tracks = filter_tracks(build_tracks(load_csv(csv_path)), min_track_len, min_displacement)
    features = extract_features(tracks)
    if len(features) < num_roads * lanes_per_road:
        raise RuntimeError("Too few valid tracks for calibration")

    road_labels = split_roads(features, num_roads)
    lane_clusters = cluster_lanes_per_road(
        features,
        road_labels,
        num_roads,
        lanes_per_road,
        width,
        height,
        median_x_frac,
        lower_y_frac,
    )
    per_road = build_calibration_from_lanes(
        lane_clusters,
        width,
        height,
        num_roads,
        lower_y_frac,
        lane_width_m,
        birdseye_length_m,
    )

    calibration = {
        "version": 3,
        "method": "trajectory_based_position_gated",
        "video_path": os.path.abspath(video_path),
        "tracking_csv": os.path.abspath(csv_path),
        "frame_size": {"width": width, "height": height},
        "frame_index": frame_index,
        "assumptions": {
            "lane_width_m": lane_width_m,
            "birdseye_length_m": birdseye_length_m,
            "num_roads": num_roads,
            "lanes_per_road": lanes_per_road,
            "median_x_frac": median_x_frac,
            "lower_y_frac": lower_y_frac,
        },
        "per_road": per_road,
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(calibration, f, indent=2)

    vis = frame.copy()
    colors = [(0, 255, 0), (0, 255, 255), (255, 0, 0), (255, 0, 255)]
    for ridx, (road_name, road) in enumerate(per_road.items()):
        poly = np.array(road["image_quad"], dtype=np.int32)
        cv2.polylines(vis, [poly], True, colors[ridx % len(colors)], 3)
        for x, y in road["image_quad"]:
            cv2.circle(vis, (int(x), int(y)), 5, (0, 0, 255), -1)
        cv2.putText(
            vis,
            road_name,
            (int(poly[0][0]), int(poly[0][1])),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            colors[ridx % len(colors)],
            2,
            cv2.LINE_AA,
        )
    cv2.imwrite(output_debug, vis)
    return calibration


def main():
    args = parse_args()
    generate_calibration(
        csv_path=args.csv,
        video_path=args.video,
        num_roads=args.num_roads,
        lanes_per_road=args.lanes_per_road,
        min_track_len=args.min_track_len,
        min_displacement=args.min_displacement,
        median_x_frac=args.median_x_frac,
        lower_y_frac=args.lower_y_frac,
        lane_width_m=args.lane_width_m,
        birdseye_length_m=args.birdseye_length_m,
        frame_index=args.frame_index,
        output_json=args.output_json,
        output_debug=args.output_debug,
    )
    print(f"Saved calibration JSON: {os.path.abspath(args.output_json)}")
    print(f"Saved debug visualization: {os.path.abspath(args.output_debug)}")


if __name__ == "__main__":
    main()
