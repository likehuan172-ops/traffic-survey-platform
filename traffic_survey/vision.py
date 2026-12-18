"""Video metadata and vehicle track analysis for the traffic survey app."""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np


VEHICLE_LABELS = {
    2: "小汽车",
    3: "其他",
    5: "公交车",
    7: "货车",
}


def inspect_video(path: str | Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("视频无法读取。请换成 MP4/H.264 或常见的 MOV、AVI 视频。")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration = frame_count / fps if fps > 0 and frame_count > 0 else 0.0
    ok, frame = cap.read()
    cap.release()

    if duration <= 0 or not ok or frame is None:
        raise ValueError("视频时长或首帧无法读取，无法开始分析。")

    preview = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return {
        "fps": fps,
        "frame_count": frame_count,
        "duration_seconds": duration,
        "width": width,
        "height": height,
        "preview": preview,
    }


def read_video_frame(path: str | Path, second: float) -> np.ndarray:
    """Read the frame nearest to a selected video time and return RGB pixels."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("无法打开视频，不能读取所选时刻的画面。")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0 or frame_count <= 0:
            raise ValueError("视频帧率或总帧数无效，不能定位所选画面。")
        frame_index = min(frame_count - 1, max(0, round(max(0.0, float(second)) * fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError(f"无法读取视频第 {second:g} 秒附近的画面。")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def _side(point: tuple[float, float], line: dict[str, Any]) -> float:
    x1, y1 = float(line["x1"]), float(line["y1"])
    x2, y2 = float(line["x2"]), float(line["y2"])
    x, y = point
    return (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)


def _crossing(
    previous: tuple[float, float],
    current: tuple[float, float],
    line: dict[str, Any],
) -> tuple[float, str] | None:
    """Return interpolation fraction and sign direction for a finite line crossing."""
    old_side = _side(previous, line)
    new_side = _side(current, line)
    if old_side == 0 or new_side == 0 or old_side * new_side >= 0:
        return None

    fraction = old_side / (old_side - new_side)
    x = previous[0] + fraction * (current[0] - previous[0])
    y = previous[1] + fraction * (current[1] - previous[1])
    x1, y1 = float(line["x1"]), float(line["y1"])
    x2, y2 = float(line["x2"]), float(line["y2"])
    dx, dy = x2 - x1, y2 - y1
    length_sq = dx * dx + dy * dy
    if length_sq <= 0:
        return None
    projection = ((x - x1) * dx + (y - y1) * dy) / length_sq
    if not 0 <= projection <= 1:
        return None
    return fraction, "正向" if new_side > old_side else "反向"


def _track_box_data(result: Any) -> list[tuple[int, int, float, tuple[float, float]]]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0 or boxes.id is None:
        return []

    coordinates = boxes.xyxy.cpu().numpy()
    class_ids = boxes.cls.cpu().numpy().astype(int)
    scores = boxes.conf.cpu().numpy()
    track_ids = boxes.id.cpu().numpy().astype(int)
    items = []
    for box, class_id, score, track_id in zip(coordinates, class_ids, scores, track_ids):
        if class_id not in VEHICLE_LABELS:
            continue
        x1, y1, x2, y2 = box
        # Bottom-centre is closer to the vehicle's road contact point than box-centre.
        center = (float((x1 + x2) / 2), float(y2))
        items.append((int(track_id), int(class_id), float(score), center))
    return items


def _inside_roi(point: tuple[float, float], roi: dict[str, float] | None) -> bool:
    if not roi:
        return False
    x, y = point
    left, right = sorted((float(roi["x1"]), float(roi["x2"])))
    top, bottom = sorted((float(roi["y1"]), float(roi["y2"])))
    return left <= x <= right and top <= y <= bottom


def analyze_video(
    video_path: str | Path,
    model: Any,
    metadata: dict[str, Any],
    count_lines: list[dict[str, Any]],
    speed_pairs: list[dict[str, Any]],
    density_roi: dict[str, float] | None,
    confidence_threshold: float,
    tracker_name: str,
    imgsz: int = 960,
    frame_stride: int = 1,
    progress_callback: Callable[[int, int], None] | None = None,
    clip_start_seconds: float = 0.0,
    clip_end_seconds: float | None = None,
) -> dict[str, Any]:
    """Track vehicles and derive line crossings, speeds, headways and density snapshots.

    Coordinates on all lines and ROIs are normalized to the interval [0, 1].
    """
    fps = float(metadata["fps"])
    total_frames = int(metadata["frame_count"])
    frame_stride = max(1, int(frame_stride))
    width = int(metadata["width"])
    height = int(metadata["height"])
    if fps <= 0 or width <= 0 or height <= 0:
        raise ValueError("视频帧率或分辨率无效。")
    clip_start_seconds = max(0.0, float(clip_start_seconds))
    clip_end_seconds = min(
        float(metadata["duration_seconds"]),
        float(clip_end_seconds) if clip_end_seconds is not None else float(metadata["duration_seconds"]),
    )
    if clip_end_seconds <= clip_start_seconds:
        raise ValueError("视频片段结束时间必须晚于开始时间。")

    absolute_lines: list[dict[str, Any]] = []
    for line in count_lines:
        if not line.get("enabled", True):
            continue
        if not all(k in line for k in ("x1", "y1", "x2", "y2")):
            continue
        absolute_lines.append(
            {
                **line,
                "x1": float(line["x1"]) * width,
                "y1": float(line["y1"]) * height,
                "x2": float(line["x2"]) * width,
                "y2": float(line["y2"]) * height,
            }
        )

    absolute_pairs: list[dict[str, Any]] = []
    for pair in speed_pairs:
        if not pair.get("enabled", True):
            continue
        line_a = pair.get("line_a")
        line_b = pair.get("line_b")
        distance_m = float(pair.get("distance_m") or 0)
        if not line_a or not line_b or distance_m <= 0:
            continue
        absolute_pairs.append(
            {
                **pair,
                "line_a": {
                    k: float(line_a[k]) * (width if k.startswith("x") else height)
                    for k in ("x1", "y1", "x2", "y2")
                },
                "line_b": {
                    k: float(line_b[k]) * (width if k.startswith("x") else height)
                    for k in ("x1", "y1", "x2", "y2")
                },
            }
        )

    absolute_roi = None
    if density_roi:
        absolute_roi = {
            "x1": float(density_roi["x1"]) * width,
            "y1": float(density_roi["y1"]) * height,
            "x2": float(density_roi["x2"]) * width,
            "y2": float(density_roi["y2"]) * height,
        }

    tracks: dict[int, dict[str, Any]] = {}
    events: list[dict[str, Any]] = []
    density_samples: list[dict[str, Any]] = []
    next_density_second = 0
    frame_index = 0
    expected_frames = min(
        math.ceil(total_frames / frame_stride),
        max(1, math.ceil(clip_end_seconds * fps / frame_stride)),
    )

    results = model.track(
        source=str(video_path),
        stream=True,
        persist=False,
        tracker=tracker_name,
        conf=confidence_threshold,
        classes=[2, 3, 5, 7],
        imgsz=int(imgsz),
        vid_stride=frame_stride,
        verbose=False,
    )
    for result in results:
        second = frame_index * frame_stride / fps
        if second >= clip_end_seconds:
            break
        detections = _track_box_data(result)
        sampled_density_count = 0

        for track_id, class_id, score, point in detections:
            track = tracks.setdefault(
                track_id,
                {
                    "class_votes": Counter(),
                    "scores": [],
                    "observations": 0,
                    "previous": None,
                    "crossed_lines": set(),
                "counted_count_line": None,
                    "line_times": {},
                    "first_seen": second,
                    "last_seen": second,
                },
            )
            track["class_votes"][class_id] += 1
            track["scores"].append(score)
            track["observations"] += 1
            track["last_seen"] = second

            if _inside_roi(point, absolute_roi):
                sampled_density_count += 1

            previous = track["previous"]
            if previous:
                for line in absolute_lines:
                    line_id = str(line["line_id"])
                    if line_id in track["crossed_lines"] or track["counted_count_line"] is not None:
                        continue
                    crossing = _crossing(previous, point, line)
                    if crossing is None:
                        continue
                    fraction, sign = crossing
                    crossing_second = max(
                        0.0,
                        ((frame_index - 1) * frame_stride + fraction * frame_stride) / fps,
                    )
                    track["crossed_lines"].add(line_id)
                    track["counted_count_line"] = line_id
                    track["line_times"][line_id] = (crossing_second, sign)
                    events.append(
                        {
                            "track_id": track_id,
                            "line_id": line_id,
                            "line_label": str(line.get("label", line_id)),
                            "approach": str(line.get("approach", "")),
                            "movement": str(line.get("movement", "")),
                            "survey_direction": str(line.get("survey_direction", "")),
                            "lane": str(line.get("lane", "")),
                            "direction": str(line.get("survey_direction") or sign),
                            "crossing_sign": sign,
                            "second": crossing_second,
                        }
                    )

                for pair in absolute_pairs:
                    for suffix in ("a", "b"):
                        line_id = f"{pair['pair_id']}:{suffix}"
                        if line_id in track["crossed_lines"]:
                            continue
                        crossing = _crossing(previous, point, pair[f"line_{suffix}"])
                        if crossing is None:
                            continue
                        fraction, sign = crossing
                        crossing_second = max(
                            0.0,
                            ((frame_index - 1) * frame_stride + fraction * frame_stride) / fps,
                        )
                        track["crossed_lines"].add(line_id)
                        track["line_times"][line_id] = (crossing_second, sign)

            track["previous"] = point

        if absolute_roi is not None and second >= next_density_second:
            density_samples.append(
                {"second": second, "vehicle_count": sampled_density_count}
            )
            next_density_second = int(second) + 60

        frame_index += 1
        if progress_callback and frame_index % 50 == 0:
            progress_callback(frame_index, expected_frames)

    if progress_callback:
        progress_callback(frame_index, expected_frames)

    final_tracks: dict[int, dict[str, Any]] = {}
    for track_id, track in tracks.items():
        class_id, class_count = track["class_votes"].most_common(1)[0]
        consistency = class_count / max(1, sum(track["class_votes"].values()))
        average_score = float(np.mean(track["scores"])) if track["scores"] else 0.0
        observations = int(track["observations"])
        final_tracks[track_id] = {
            "vehicle_type": VEHICLE_LABELS.get(class_id, "其他"),
            "average_score": average_score,
            "class_consistency": consistency,
            "observations": observations,
            "low_confidence": average_score < 0.45 or consistency < 0.70 or observations < 4,
        }

    for event in events:
        vehicle = final_tracks.get(event["track_id"], {})
        event.update(vehicle)

    speed_records: list[dict[str, Any]] = []
    for track_id, track in tracks.items():
        for pair in absolute_pairs:
            a_id = f"{pair['pair_id']}:a"
            b_id = f"{pair['pair_id']}:b"
            if a_id not in track["line_times"] or b_id not in track["line_times"]:
                continue
            a_second, a_direction = track["line_times"][a_id]
            b_second, b_direction = track["line_times"][b_id]
            travel_seconds = abs(b_second - a_second)
            if travel_seconds <= 0:
                continue
            vehicle = final_tracks[track_id]
            speed_records.append(
                {
                    "track_id": track_id,
                    "pair_id": pair["pair_id"],
                    "label": pair.get("label", pair["pair_id"]),
                    "vehicle_type": vehicle["vehicle_type"],
                    "start_second": min(a_second, b_second),
                    "end_second": max(a_second, b_second),
                    "travel_seconds": travel_seconds,
                    "distance_m": float(pair["distance_m"]),
                    "speed_kmh": float(pair["distance_m"]) / travel_seconds * 3.6,
                    "direction": a_direction if a_second < b_second else b_direction,
                    "average_score": vehicle["average_score"],
                    "low_confidence": vehicle["low_confidence"],
                }
            )

    speed_records = [
        item
        for item in speed_records
        if item["start_second"] >= clip_start_seconds and item["end_second"] < clip_end_seconds
    ]
    for item in speed_records:
        item["start_second"] -= clip_start_seconds
        item["end_second"] -= clip_start_seconds

    # B-line crossings form the time series used for mean headway. They become
    # a capacity estimate only after the user confirms saturated discharge.
    b_line_ids = {str(line["line_id"]) for line in absolute_lines}
    b_events = []
    for track_id, track in tracks.items():
        for line_id in b_line_ids:
            if line_id in track["line_times"]:
                second, direction = track["line_times"][line_id]
                b_events.append(
                    {
                        "track_id": track_id,
                        "line_id": line_id,
                        "second": second,
                        "direction": direction,
                        "vehicle_type": final_tracks[track_id]["vehicle_type"],
                        **final_tracks[track_id],
                    }
                )
    b_events.sort(key=lambda item: item["second"])
    b_events = [
        {**item, "second": item["second"] - clip_start_seconds}
        for item in b_events
        if clip_start_seconds <= item["second"] < clip_end_seconds
    ]
    headway_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for event in b_events:
        headway_groups.setdefault((event["line_id"], event["direction"]), []).append(event)
    headways = []
    for group in headway_groups.values():
        for previous, current in zip(group, group[1:]):
            headway = current["second"] - previous["second"]
            if 0 < headway <= 30:
                headways.append(
                    {
                        "from_track_id": previous["track_id"],
                        "to_track_id": current["track_id"],
                        "second": current["second"],
                        "headway_seconds": headway,
                        "direction": current["direction"],
                        "vehicle_type": current["vehicle_type"],
                        "line_id": current["line_id"],
                    }
                )
    headways.sort(key=lambda item: item["second"])

    selected_events = [
        {**event, "second": event["second"] - clip_start_seconds}
        for event in events
        if clip_start_seconds <= event["second"] < clip_end_seconds
    ]
    selected_density = [
        {**item, "second": item["second"] - clip_start_seconds}
        for item in density_samples
        if clip_start_seconds <= item["second"] < clip_end_seconds
    ]

    return {
        "events": selected_events,
        "tracks": final_tracks,
        "speeds": speed_records,
        "b_events": b_events,
        "headways": headways,
        "density_samples": selected_density,
        "processed_frames": frame_index,
        "duration_seconds": clip_end_seconds - clip_start_seconds,
        "fps": fps,
    }


