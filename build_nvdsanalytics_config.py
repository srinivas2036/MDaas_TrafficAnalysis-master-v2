#!/usr/bin/env python3
"""
build_nvdsanalytics_config.py

Generate DeepStream nvdsanalytics config from tracked trajectories.

Key improvements:
- Robust 2-road split: direction clustering first, then label normalization by x-position.
- Hard spatial gate between carriageways for 960-wide highway-like scenes, scaled by frame width.
- Road fitting uses lower-road support points first to avoid vanishing-point contamination.
- Road ROI is built as union of stacked lane strips, never convex hull.
- Entry/exit lines are anchored to the visible lower/mid road region.
"""

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

Point = Tuple[float, float]

REVERSE_LANE_ORDER = {
    "road0": True,
    "road1": False,
}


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
    object_ids: List[int]
    points: np.ndarray
    fit_dir: np.ndarray
    fit_pt: np.ndarray
    offset: float


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build nvdsanalytics config from tracking CSV.")
    p.add_argument("--csv", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--num-roads", type=int, default=2)
    p.add_argument("--lanes-per-road", type=int, default=4)
    p.add_argument("--min-track-len", type=int, default=30)
    p.add_argument("--min-displacement", type=float, default=50.0)
    p.add_argument("--median-x-frac", type=float, default=0.40, help="Horizontal split between left/right roads as fraction of frame width")
    p.add_argument("--lower-y-frac", type=float, default=0.13, help="Ignore points above this y-fraction when fitting road axes")
    p.add_argument("--output-config", default="nvdsanalytics_config.txt")
    p.add_argument("--output-viz", default="lanes_debug.png")
    p.add_argument("--no-roi", action="store_true")
    return p.parse_args()


def get_video_resolution(video_path: str) -> Tuple[int, int]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Failed to read video resolution from: {video_path}")
    return width, height


def load_csv(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    cols = set(df.columns)
    legacy = {"frame", "id", "cx", "cy"}
    ds = {"frame_num", "object_id", "bbox_left", "bbox_top", "bbox_width", "bbox_height"}
    if legacy.issubset(cols) or ds.issubset(cols):
        return df
    raise ValueError("Unsupported CSV format")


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
    kept: Dict[int, Track] = {}
    for oid, trk in tracks.items():
        if len(trk.points) < min_track_len:
            continue
        if float(np.linalg.norm(trk.points[-1] - trk.points[0])) < min_displacement:
            continue
        kept[oid] = trk
    return kept


def extract_features(tracks: Dict[int, Track]) -> List[TrackFeature]:
    feats: List[TrackFeature] = []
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


def fit_line(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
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
    out: List[LaneCluster] = []
    median_x = frame_width * median_x_frac
    min_fit_y = frame_height * lower_y_frac

    for road_id in range(num_roads):
        road_name = f"road{road_id}"
        road_feats = [f for f, lab in zip(features, road_labels) if int(lab) == road_id]

        # Hard spatial gate for 2-road scenes.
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
        raw_labels = km.fit_predict(np.array(anchor_offsets, dtype=np.float32))

        lane_order = []
        for lid in range(lanes_per_road):
            vals = [off for (_, off), lab in zip(lane_inputs, raw_labels) if int(lab) == lid]
            lane_order.append((float(np.mean(vals)) if vals else 0.0, lid))
        lane_order.sort(key=lambda z: z[0])

        if REVERSE_LANE_ORDER.get(road_name, False):
            lane_order = list(reversed(lane_order))

        lane_id_map = {old: new_idx + 1 for new_idx, (_, old) in enumerate(lane_order)}

        for old_lane_id in range(lanes_per_road):
            member_feats = [fi[0] for fi, lab in zip(lane_inputs, raw_labels) if int(lab) == old_lane_id]
            if len(member_feats) < 2:
                continue

            points = np.vstack([f.points for f in member_feats])
            fit_dir, fit_pt = fit_line(points)
            if np.dot(fit_dir, road_dir) < 0:
                fit_dir = -fit_dir

            member_offsets = [off for (_, off), lab in zip(lane_inputs, raw_labels) if int(lab) == old_lane_id]
            out.append(
                LaneCluster(
                    road_id=road_id,
                    lane_index=lane_id_map[old_lane_id],
                    object_ids=[f.object_id for f in member_feats],
                    points=points,
                    fit_dir=fit_dir,
                    fit_pt=fit_pt,
                    offset=float(np.mean(member_offsets)),
                )
            )

    return out


def clip_point(p: np.ndarray, width: int, height: int) -> Point:
    return float(np.clip(p[0], 0, width - 1)), float(np.clip(p[1], 0, height - 1))


def build_strip_polygon(
    road_pt: np.ndarray,
    road_dir: np.ndarray,
    road_normal: np.ndarray,
    along_near: float,
    along_far: float,
    off_left: float,
    off_right: float,
    width: int,
    height: int,
) -> List[Point]:
    return [
        clip_point(road_pt + road_dir * along_near + road_normal * off_left, width, height),   # near-left
        clip_point(road_pt + road_dir * along_far + road_normal * off_left, width, height),    # far-left
        clip_point(road_pt + road_dir * along_far + road_normal * off_right, width, height),   # far-right
        clip_point(road_pt + road_dir * along_near + road_normal * off_right, width, height),  # near-right
    ]


def build_geometry(
    lane_clusters: List[LaneCluster],
    frame_width: int,
    frame_height: int,
    num_roads: int,
    lower_y_frac: float,
) -> List[dict]:
    roads: List[dict] = []
    min_fit_y = frame_height * lower_y_frac

    for road_id in range(num_roads):
        road_lanes = sorted([l for l in lane_clusters if l.road_id == road_id], key=lambda x: x.lane_index)
        if not road_lanes:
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
            along_entry = float(np.percentile(along, 55))
            along_exit = float(np.percentile(along, 82))
        else:
            along_entry = float(np.percentile(along, 45))
            along_exit = float(np.percentile(along, 18))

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

        lane_entries = []
        lane_polys = []
        for idx, lane in enumerate(road_lanes):
            left_off = boundaries[idx]
            right_off = boundaries[idx + 1]
            center_off = lane_offsets[idx]

            lane_roi = build_strip_polygon(
                road_pt, road_dir, road_normal,
                along_entry, along_exit,
                left_off, right_off,
                frame_width, frame_height,
            )
            lane_polys.append(lane_roi)

            entry_center = road_pt + road_dir * along_entry + road_normal * center_off
            exit_center = road_pt + road_dir * along_exit + road_normal * center_off

            lane_entry_line = (lane_roi[0], lane_roi[3])
            lane_exit_line = (lane_roi[1], lane_roi[2])

            lane_entries.append(
                {
                    "name": f"road{road_id}_lane{lane.lane_index}",
                    "lane_index": lane.lane_index,
                    "direction": (
                        clip_point(entry_center, frame_width, frame_height),
                        clip_point(exit_center, frame_width, frame_height),
                    ),
                    "entry": lane_entry_line,
                    "exit": lane_exit_line,
                    "roi": lane_roi,
                }
            )

        road_roi = [
            lane_polys[0][0],
            lane_polys[0][1],
            lane_polys[-1][2],
            lane_polys[-1][3],
        ]

        road_entry = (road_roi[0], road_roi[3])
        road_exit = (road_roi[1], road_roi[2])

        roads.append(
            {
                "road_id": road_id,
                "direction": (
                    clip_point(road_pt + road_dir * along_entry, frame_width, frame_height),
                    clip_point(road_pt + road_dir * along_exit, frame_width, frame_height),
                ),
                "entry": road_entry,
                "exit": road_exit,
                "roi": road_roi,
                "lanes": lane_entries,
            }
        )

    return roads


def fmt_point(p: Point) -> str:
    return f"{int(round(p[0]))};{int(round(p[1]))}"


def direction_value(direction_line: Tuple[Point, Point]) -> str:
    p1, p2 = direction_line
    return f"{fmt_point(p1)};{fmt_point(p2)}"


def line_crossing_value(direction_line: Tuple[Point, Point], crossing_line: Tuple[Point, Point]) -> str:
    d1, d2 = direction_line
    c1, c2 = crossing_line
    return f"{fmt_point(d1)};{fmt_point(d2)};{fmt_point(c1)};{fmt_point(c2)}"


def roi_value(poly: List[Point]) -> str:
    vals = []
    for x, y in poly:
        vals.extend([str(int(round(x))), str(int(round(y)))])
    return ";".join(vals)


def write_config(roads: List[dict], output_path: str, frame_width: int, frame_height: int, include_roi: bool = True) -> None:
    lines: List[str] = [
        "[property]",
        "enable=1",
        f"config-width={frame_width}",
        f"config-height={frame_height}",
        "osd-mode=0",
        "display-font-size=16",
        "",
    ]

    if include_roi:
        lines += ["[roi-filtering-stream-0]", "enable=1", "class-id=-1"]
        for road in roads:
            lines.append(f"roi-road{road['road_id']}={roi_value(road['roi'])}")
            for lane in road["lanes"]:
                lines.append(f"roi-{lane['name']}={roi_value(lane['roi'])}")
        lines.append("")

    lines += ["[direction-detection-stream-0]", "enable=1", "class-id=-1"]
    for road in roads:
        lines.append(f"direction-road{road['road_id']}={direction_value(road['direction'])}")
        for lane in road["lanes"]:
            lines.append(f"direction-{lane['name']}={direction_value(lane['direction'])}")
    lines.append("")

    lines += ["[line-crossing-stream-0]", "enable=1", "class-id=-1", "extended=0", "mode=loose"]
    for road in roads:
        lines.append(f"line-crossing-road{road['road_id']}_entry={line_crossing_value(road['direction'], road['entry'])}")
        lines.append(f"line-crossing-road{road['road_id']}_exit={line_crossing_value(road['direction'], road['exit'])}")
        for lane in road["lanes"]:
            lines.append(f"line-crossing-{lane['name']}_entry={line_crossing_value(lane['direction'], lane['entry'])}")
            lines.append(f"line-crossing-{lane['name']}_exit={line_crossing_value(lane['direction'], lane['exit'])}")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def visualize(lane_clusters: List[LaneCluster], roads: List[dict], frame_width: int, frame_height: int, output_path: str) -> None:
    plt.figure(figsize=(14, 9))

    for i, lane in enumerate(sorted(lane_clusters, key=lambda x: (x.road_id, x.lane_index))):
        pts = lane.points
        plt.scatter(pts[:, 0], pts[:, 1], s=2, alpha=0.35, color=plt.cm.tab10(i % 10))

    for road in roads:
        roi = np.array(road["roi"] + [road["roi"][0]])
        plt.plot(roi[:, 0], roi[:, 1], "k--", linewidth=2)

        e = road["entry"]
        x = road["exit"]
        d = road["direction"]
        plt.plot([e[0][0], e[1][0]], [e[0][1], e[1][1]], "g", linewidth=2)
        plt.plot([x[0][0], x[1][0]], [x[0][1], x[1][1]], "r", linewidth=2)
        plt.plot([d[0][0], d[1][0]], [d[0][1], d[1][1]], "b:", linewidth=1.5)

        for lane in road["lanes"]:
            poly = np.array(lane["roi"] + [lane["roi"][0]])
            plt.plot(poly[:, 0], poly[:, 1], linewidth=1)

    plt.xlim(0, frame_width)
    plt.ylim(frame_height, 0)
    plt.xlabel("x (pixels)")
    plt.ylabel("y (pixels)")
    plt.title("Road and lane-level analytics geometry")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def main() -> None:
    args = parse_args()
    frame_width, frame_height = get_video_resolution(args.video)

    df = load_csv(args.csv)
    tracks = filter_tracks(build_tracks(df), args.min_track_len, args.min_displacement)
    features = extract_features(tracks)
    if len(features) < args.num_roads * args.lanes_per_road:
        raise RuntimeError("Too few valid tracks after filtering.")

    road_labels = split_roads(features, args.num_roads)
    lane_clusters = cluster_lanes_per_road(
        features,
        road_labels,
        args.num_roads,
        args.lanes_per_road,
        frame_width,
        frame_height,
        args.median_x_frac,
        args.lower_y_frac,
    )
    if not lane_clusters:
        raise RuntimeError("No lane clusters generated.")

    roads = build_geometry(
        lane_clusters,
        frame_width,
        frame_height,
        args.num_roads,
        args.lower_y_frac,
    )
    write_config(roads, args.output_config, frame_width, frame_height, include_roi=not args.no_roi)
    visualize(lane_clusters, roads, frame_width, frame_height, args.output_viz)

    print(f"Saved config: {os.path.abspath(args.output_config)}")
    print(f"Saved visualization: {os.path.abspath(args.output_viz)}")


if __name__ == "__main__":
    main()
