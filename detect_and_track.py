#!/usr/bin/env python3
import argparse
import csv
import math
import os
import sys
import tempfile
from typing import Dict, Tuple

import cv2
import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst, GLib

import pyds

Gst.init(None)

CAR_CLASS_ID = 0  # TrafficCamNet: car, bicycle, person, road_sign
MUXER_BATCH_TIMEOUT_USEC = 4000000
FPS_FALLBACK = 30.0


def parse_args(argv):
    p = argparse.ArgumentParser(description="Detect and track cars with DeepStream, save tracking CSV.")
    p.add_argument("input_video")
    p.add_argument("--pgie-config", default="dstest1_pgie_config.txt")
    p.add_argument("--tracker-config", default="tracker_config.txt")
    p.add_argument("--output-csv", default="tracking.csv")
    p.add_argument("--output-video", default="tracking_output.mp4")
    p.add_argument("--render-output", action="store_true", help="Render and save tracking video.")
    p.add_argument("--enable-padding", action="store_true", help="Preserve aspect ratio in nvstreammux.")
    p.add_argument("--label-font-size", type=int, default=12)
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
                    "tracker-width", "tracker-height", "gpu-id", "tracking-surface-type",
                    "compute-hw", "tracking-id-reset-mode", "display-tracking-id"
                }:
                    tracker.set_property(key, int(value))
                elif key in {"ll-lib-file", "ll-config-file"}:
                    tracker.set_property(key, value)
            except Exception as e:
                print(f"Warning: could not set tracker property {key}={value}: {e}")


class CsvWriterState:
    def __init__(self, csv_path: str, fps: float):
        self.csv_file = open(csv_path, "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.csv_file)
        self.writer.writerow([
            "frame_num", "timestamp_sec", "object_id", "class_id", "label",
            "bbox_left", "bbox_top", "bbox_width", "bbox_height",
            "center_x", "center_y", "speed_px_per_sec"
        ])
        self.fps = fps
        self.track_history: Dict[int, Dict[str, float]] = {}

    def close(self):
        self.csv_file.close()


def tracker_probe(pad, info, user_data):
    state, font_size = user_data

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

            if int(obj_meta.class_id) == CAR_CLASS_ID:
                rect = obj_meta.rect_params
                left = float(rect.left)
                top = float(rect.top)
                width = float(rect.width)
                height = float(rect.height)
                cx = left + width / 2.0
                cy = top + height / 2.0

                speed_px_per_sec = ""
                prev = state.track_history.get(int(obj_meta.object_id))
                if prev is not None:
                    dt = timestamp_sec - prev["ts"]
                    if dt > 0:
                        dx = cx - prev["cx"]
                        dy = cy - prev["cy"]
                        speed_px_per_sec = round(math.hypot(dx, dy) / dt, 3)

                state.track_history[int(obj_meta.object_id)] = {"cx": cx, "cy": cy, "ts": timestamp_sec}

                state.writer.writerow([
                    frame_num, round(timestamp_sec, 3), int(obj_meta.object_id), int(obj_meta.class_id), "car",
                    round(left, 2), round(top, 2), round(width, 2), round(height, 2),
                    round(cx, 2), round(cy, 2), speed_px_per_sec,
                ])

                if font_size > 0:
                    label_text = f"ID:{int(obj_meta.object_id)}"
                    if speed_px_per_sec != "":
                        label_text += f" | {int(round(float(speed_px_per_sec)))} px/s"
                    obj_meta.text_params.display_text = label_text
                    obj_meta.text_params.font_params.font_size = font_size

            l_obj = next_obj

        try:
            l_frame = l_frame.next
        except StopIteration:
            break

    return Gst.PadProbeReturn.OK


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


def main(argv=None):
    args = parse_args(sys.argv if argv is None else argv)

    input_video = os.path.abspath(args.input_video)
    pgie_config = os.path.abspath(args.pgie_config)
    tracker_config = os.path.abspath(args.tracker_config)
    output_csv = os.path.abspath(args.output_csv)
    output_video = os.path.abspath(args.output_video)

    for pth, label in [(input_video, "Input video"), (pgie_config, "PGIE config"), (tracker_config, "Tracker config")]:
        if not os.path.exists(pth):
            print(f"{label} not found: {pth}", file=sys.stderr)
            return 1

    width, height, fps = get_video_info(input_video)
    print(f"Video resolution: {width} x {height} @ {fps:.2f} FPS")

    pgie_cfg_abs = rewrite_config_with_absolute_paths(
        pgie_config,
        {
            "onnx-file", "model-engine-file", "labelfile-path", "int8-calib-file",
            "proto-file", "model-file", "uff-file", "tlt-encoded-model",
            "custom-lib-path", "mean-file"
        },
    )
    tracker_cfg_abs = rewrite_config_with_absolute_paths(
        tracker_config,
        {"ll-lib-file", "ll-config-file"},
    )

    csv_state = CsvWriterState(output_csv, fps)

    pipeline = Gst.Pipeline.new("detect-track-pipeline")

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

    elements = [source, decodebin, preconv, capsfilter, streammux, pgie, tracker]

    if args.render_output:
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
        elements += [nvvidconv, nvosd, postconv, encoder, h264parse, mp4mux, sink]
    else:
        sink = make_element("fakesink", "sink")
        sink.set_property("sync", False)
        elements += [sink]

    for elem in elements:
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

    if not streammux.link(pgie):
        print("Failed to link streammux -> pgie", file=sys.stderr)
        return 1
    if not pgie.link(tracker):
        print("Failed to link pgie -> tracker", file=sys.stderr)
        return 1

    if args.render_output:
        for a, b, label in [
            (tracker, nvvidconv, "tracker -> nvvidconv"),
            (nvvidconv, nvosd, "nvvidconv -> nvosd"),
            (nvosd, postconv, "nvosd -> postconv"),
            (postconv, encoder, "postconv -> encoder"),
            (encoder, h264parse, "encoder -> h264parse"),
            (h264parse, mp4mux, "mp4mux -> sink"),
            (mp4mux, sink, "mp4mux -> sink"),
        ]:
            if not a.link(b):
                print(f"Failed to link {label}", file=sys.stderr)
                return 1
    else:
        if not tracker.link(sink):
            print("Failed to link tracker -> sink", file=sys.stderr)
            return 1

    tracker_src = tracker.get_static_pad("src")
    if not tracker_src:
        print("Failed to get tracker src pad", file=sys.stderr)
        return 1
    tracker_src.add_probe(Gst.PadProbeType.BUFFER, tracker_probe, (csv_state, args.label_font_size if args.render_output else 0))

    loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", bus_call, loop)

    print("Starting detection + tracking pipeline...")
    ret = pipeline.set_state(Gst.State.PLAYING)
    print(f"Pipeline set_state returned: {ret.value_nick}")
    if ret == Gst.StateChangeReturn.FAILURE:
        print("Failed to start pipeline", file=sys.stderr)
        pipeline.set_state(Gst.State.NULL)
        csv_state.close()
        return 1

    try:
        loop.run()
    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        pipeline.set_state(Gst.State.NULL)
        csv_state.close()
        for tmp in [pgie_cfg_abs, tracker_cfg_abs]:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    print(f"Tracking CSV written to: {output_csv}")
    if args.render_output:
        print(f"Tracking video written to: {output_video}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
