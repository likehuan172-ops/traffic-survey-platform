from __future__ import annotations

import hashlib
import base64
import io
import json
import math
import shutil
import tempfile
import time as clock_time
import uuid
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from traffic_survey.exporter import TYPE_LABELS, create_filled_workbook
from traffic_survey.vision import analyze_video, inspect_video, read_video_frame


st.set_page_config(
    page_title="道路交通视频调查",
    page_icon=":material/traffic:",
    layout="wide",
)

try:
    import streamlit.elements.image as _streamlit_image
    if not hasattr(_streamlit_image, "image_to_url"):
        def _canvas_image_to_url(
            image: Any,
            width: int,
            clamp: bool,
            channels: str,
            output_format: str,
            image_id: str,
        ) -> str:
            # streamlit-drawable-canvas 0.9.3 expects the removed private
            # Streamlit helper to return a URL. A data URL keeps the frame
            # available inside the component iframe on Streamlit Cloud/mobile.
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            return f"data:image/png;base64,{encoded}"

        _streamlit_image.image_to_url = _canvas_image_to_url
    from streamlit_drawable_canvas import st_canvas
    CANVAS_IMPORT_ERROR = ""
except Exception as exc:
    st_canvas = None
    CANVAS_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

TYPE_CHOICES = {
    "主要交叉口": "major_intersection",
    "次要交叉口": "minor_intersection",
    "主要路段": "major_road",
    "次要路段": "minor_road",
}
VEHICLE_TYPES = ["小汽车", "公交车", "货车", "其他"]
TRACKERS = {"ByteTrack（遮挡较少、速度优先）": "bytetrack.yaml", "BoT-SORT（适合有一定遮挡）": "botsort.yaml"}
PROCESSING_MODES = {
    "均衡（640，逐帧识别）": (640, 1),
    "精细（960，逐帧识别）": (960, 1),
    "快速预览（640，每 2 帧识别 1 帧）": (640, 2),
}
UPLOAD_LIMIT_MB = 1500
UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024


@st.cache_resource(show_spinner="载入车辆识别模型…")
def load_detector(model_name: str) -> Any:
    from ultralytics import YOLO

    return YOLO(model_name)


def cleanup_staged_upload() -> None:
    temp_dir = st.session_state.pop("_traffic_upload_temp_dir", None)
    st.session_state.pop("_traffic_upload_video_path", None)
    st.session_state.pop("_traffic_upload_signature", None)
    if temp_dir:
        shutil.rmtree(temp_dir, ignore_errors=True)


def update_upload_record(video_hash: str, **updates: Any) -> None:
    if not video_hash:
        return
    records = list(st.session_state.get("_traffic_upload_history", []))
    existing = next((item for item in records if item.get("id") == video_hash), {})
    record = {**existing, "id": video_hash, **updates}
    if not existing.get("uploaded_at"):
        record["uploaded_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    records = [item for item in records if item.get("id") != video_hash]
    records.insert(0, record)
    st.session_state["_traffic_upload_history"] = records[:20]


def render_upload_history(records: list[dict[str, Any]]) -> None:
    records_json = json.dumps(records, ensure_ascii=False)
    records_json = records_json.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    component_html = f"""
    <!doctype html>
    <html><head><meta charset="utf-8">
    <style>
      body {{ margin: 0; font: 14px sans-serif; color: #1b292d; background: #f6f8f7; }}
      .list {{ max-height: 230px; overflow-y: auto; }}
      .item {{ padding: 10px 12px; margin: 0 0 8px; border: 1px solid #d5dfdd; border-radius: 9px; background: white; }}
      .name {{ font-weight: 600; overflow-wrap: anywhere; }}
      .meta {{ margin-top: 4px; color: #667579; font-size: 12px; }}
      .status {{ margin-top: 5px; color: #176b51; font-size: 12px; }}
      .empty {{ padding: 12px; color: #667579; border: 1px dashed #b7c5c2; border-radius: 9px; }}
      .note {{ margin: 7px 2px 0; color: #667579; font-size: 11px; }}
    </style></head><body>
    <div class="list" id="records"></div>
    <div class="note">这里只保留文件信息和处理状态，不保存视频；记录保存在当前浏览器。</div>
    <script>
      const incoming = {records_json};
      const storageKey = "traffic-survey-platform-upload-history-v1";
      let saved = [];
      let storageWorks = true;
      try {{ saved = JSON.parse(localStorage.getItem(storageKey) || "[]"); }}
      catch (_) {{ storageWorks = false; }}
      const merged = new Map();
      for (const item of (Array.isArray(saved) ? saved : [])) merged.set(String(item.id), item);
      for (const item of incoming) merged.set(String(item.id), {{ ...(merged.get(String(item.id)) || {{}}), ...item }});
      const history = Array.from(merged.values())
        .sort((a, b) => String(b.uploaded_at || "").localeCompare(String(a.uploaded_at || "")))
        .slice(0, 20);
      try {{ localStorage.setItem(storageKey, JSON.stringify(history)); }}
      catch (_) {{ storageWorks = false; }}
      const root = document.getElementById("records");
      function formatSize(bytes) {{
        const value = Number(bytes || 0);
        return value >= 1073741824 ? (value / 1073741824).toFixed(2) + " GB" : (value / 1048576).toFixed(0) + " MB";
      }}
      function formatDuration(seconds) {{
        const value = Math.max(0, Math.round(Number(seconds || 0)));
        return Math.floor(value / 60) + "分" + String(value % 60).padStart(2, "0") + "秒";
      }}
      if (!history.length) {{
        const empty = document.createElement("div");
        empty.className = "empty";
        empty.textContent = "还没有上传记录";
        root.appendChild(empty);
      }} else {{
        for (const record of history) {{
          const card = document.createElement("div");
          card.className = "item";
          const name = document.createElement("div");
          name.className = "name";
          name.textContent = record.filename || "未命名视频";
          const meta = document.createElement("div");
          meta.className = "meta";
          meta.textContent = `${{record.uploaded_at || ""}} · ${{formatSize(record.size_bytes)}} · ${{formatDuration(record.duration_seconds)}}`;
          const status = document.createElement("div");
          status.className = "status";
          status.textContent = [record.status || "已上传", record.survey_type || ""].filter(Boolean).join(" · ");
          card.append(name, meta, status);
          root.appendChild(card);
        }}
      }}
      if (!storageWorks) {{
        const note = document.querySelector(".note");
        note.textContent = "浏览器暂不允许保存本地记录；当前页面中的记录仍可查看。";
      }}
    </script></body></html>
    """
    st.components.v1.html(component_html, height=280, scrolling=False)


def stage_uploaded_video(uploaded: Any, progress_callback: Any = None) -> tuple[Path, dict[str, Any], str, bool]:
    signature = (getattr(uploaded, "file_id", None), uploaded.name, int(uploaded.size))
    existing_path = st.session_state.get("_traffic_upload_video_path")
    if (
        signature == st.session_state.get("_traffic_upload_signature")
        and existing_path
        and Path(existing_path).is_file()
    ):
        return Path(existing_path), st.session_state["_traffic_upload_meta"], st.session_state["_traffic_upload_hash"], False

    cleanup_staged_upload()
    st.session_state.pop("analysis_bundle", None)
    st.session_state.pop("export_bytes", None)
    st.session_state.pop("export_name", None)

    temp_dir = Path(tempfile.mkdtemp(prefix="traffic-upload-"))
    video_path = temp_dir / f"upload{Path(uploaded.name).suffix or '.mp4'}"
    digest = hashlib.sha256()
    try:
        uploaded.seek(0)
        bytes_written = 0
        total_bytes = max(int(uploaded.size), 1)
        with video_path.open("wb") as destination:
            while chunk := uploaded.read(UPLOAD_CHUNK_BYTES):
                destination.write(chunk)
                digest.update(chunk)
                bytes_written += len(chunk)
                if progress_callback:
                    progress_callback(bytes_written, total_bytes)
        uploaded.seek(0)
        meta = inspect_video(video_path)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        uploaded.seek(0)
        raise

    video_hash = digest.hexdigest()
    st.session_state["_traffic_upload_signature"] = signature
    st.session_state["_traffic_upload_temp_dir"] = str(temp_dir)
    st.session_state["_traffic_upload_video_path"] = str(video_path)
    st.session_state["_traffic_upload_meta"] = meta
    st.session_state["_traffic_upload_hash"] = video_hash
    return video_path, meta, video_hash, True


def calibration_identity(video_hash: str, kind: str, table_name: str) -> str:
    return f"{video_hash[:16]}_{kind}_{table_name}"


def restore_calibration_rows(identity: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    saved = st.session_state.get(f"_calibration_rows_{identity}", [])
    saved_by_id = {str(row.get("线ID")): row for row in saved if isinstance(row, dict)}
    return [{**row, **saved_by_id.get(str(row["线ID"]), {})} for row in rows]


def draw_calibration_canvas(
    frame: pd.DataFrame,
    preview_frame: Any,
    preview_second: float,
    video_hash: str,
    kind: str,
    table_name: str,
) -> pd.DataFrame:
    if frame is None or frame.empty:
        return frame
    if st_canvas is None:
        st.warning("绘线组件没有正常加载；应用仍可使用，请在下方坐标表手动填写。")
        with st.expander("查看绘线组件错误"):
            st.code(CANVAS_IMPORT_ERROR or "未获取到具体错误")
        return frame

    identity = calibration_identity(video_hash, kind, table_name)
    records = frame.to_dict(orient="records")
    labels = {
        str(row["线ID"]): str(
            row.get("标记")
            or f"{row.get('进口方向', '')}-{row.get('转向', '')}"
            or row.get("线ID", "")
        )
        for row in records
    }
    line_ids = list(labels)
    st.markdown("**在首帧上直接画标定线**")
    st.caption("先在上方选择要标定的方向、车道或速度线，再按住鼠标或手指拖动；彩色线是已启用的标定线。")
    selected_line_id = st.selectbox(
        "这条新画的线对应",
        options=line_ids,
        format_func=lambda line_id: f"{line_id} · {labels[line_id]}",
        key=f"calibration_target_{identity}",
    )

    preview = Image.fromarray(preview_frame)
    scale = min(1.0, 720 / max(preview.width, 1), 720 / max(preview.height, 1))
    canvas_width = max(1, round(preview.width * scale))
    canvas_height = max(1, round(preview.height * scale))
    background = preview.resize((canvas_width, canvas_height))
    painter = ImageDraw.Draw(background)
    palette = ["#ff4b4b", "#ffb000", "#00a86b", "#a855f7", "#168cff", "#e83e8c"]
    for index, row in enumerate(records):
        if not row.get("启用", False):
            continue
        coords = [row.get(name, 0) for name in ("x1%", "y1%", "x2%", "y2%")]
        if any(pd.isna(value) for value in coords):
            continue
        x1, y1, x2, y2 = [float(value) for value in coords]
        if abs(x2 - x1) + abs(y2 - y1) < 0.1:
            continue
        points = (
            (round(x1 * canvas_width / 100), round(y1 * canvas_height / 100)),
            (round(x2 * canvas_width / 100), round(y2 * canvas_height / 100)),
        )
        color = palette[index % len(palette)]
        painter.line(points, fill=color, width=3)
        painter.text((points[0][0] + 3, points[0][1] + 3), str(row.get("线ID", "")), fill=color)

    canvas_version_key = f"_calibration_canvas_version_{identity}"
    canvas_version = int(st.session_state.get(canvas_version_key, 0))
    try:
        canvas_result = st_canvas(
            background_image=background,
            width=canvas_width,
            height=canvas_height,
            drawing_mode="line",
            stroke_width=4,
            stroke_color="#00e5ff",
            update_streamlit=True,
            key=f"calibration_canvas_{identity}_{selected_line_id}_{canvas_version}_{preview_second:g}",
        )
    except Exception as exc:
        st.warning("绘线组件运行失败；应用仍可使用，请在下方坐标表手动填写。")
        with st.expander("查看绘线组件错误"):
            st.code(f"{type(exc).__name__}: {exc}")
        return frame
    objects = (canvas_result.json_data or {}).get("objects", []) if canvas_result else []
    drawn_lines = [obj for obj in objects if str(obj.get("type", "")).lower() == "line"]
    st.caption("青色线是当前画出的线；点击下方按钮保存后，坐标百分比会自动写入表格。")
    if st.button(
        "保存线并自动填写坐标",
        key=f"save_calibration_{identity}_{selected_line_id}_{canvas_version}",
        disabled=not drawn_lines,
        type="secondary",
    ):
        obj = drawn_lines[-1]
        center_x = float(obj.get("left", 0)) + float(obj.get("width", 0)) / 2
        center_y = float(obj.get("top", 0)) + float(obj.get("height", 0)) / 2
        angle = math.radians(float(obj.get("angle", 0)))
        scale_x = float(obj.get("scaleX", 1)) * (-1 if obj.get("flipX") else 1)
        scale_y = float(obj.get("scaleY", 1)) * (-1 if obj.get("flipY") else 1)

        def canvas_point(x_name: str, y_name: str) -> tuple[float, float]:
            local_x = float(obj.get(x_name, 0)) * scale_x
            local_y = float(obj.get(y_name, 0)) * scale_y
            return (
                center_x + local_x * math.cos(angle) - local_y * math.sin(angle),
                center_y + local_x * math.sin(angle) + local_y * math.cos(angle),
            )

        start_x, start_y = canvas_point("x1", "y1")
        end_x, end_y = canvas_point("x2", "y2")
        if abs(end_x - start_x) + abs(end_y - start_y) < 8:
            st.warning("这条线太短，请重新画一条更长的线。")
        else:
            coords = {
                "x1%": round(max(0.0, min(100.0, start_x / canvas_width * 100)), 1),
                "y1%": round(max(0.0, min(100.0, start_y / canvas_height * 100)), 1),
                "x2%": round(max(0.0, min(100.0, end_x / canvas_width * 100)), 1),
                "y2%": round(max(0.0, min(100.0, end_y / canvas_height * 100)), 1),
            }
            updated_rows = frame.to_dict(orient="records")
            for row in updated_rows:
                if str(row.get("线ID")) == str(selected_line_id):
                    row.update(coords)
                    row["启用"] = True
                    break
            st.session_state[f"_calibration_rows_{identity}"] = updated_rows
            editor_version_key = f"_calibration_editor_version_{identity}"
            st.session_state[editor_version_key] = int(st.session_state.get(editor_version_key, 0)) + 1
            st.session_state[canvas_version_key] = canvas_version + 1
            st.rerun()

    return frame


def select_calibration_preview(
    meta: dict[str, Any],
    video_path: Path | None,
    video_hash: str,
) -> tuple[Any, float]:
    fps = float(meta.get("fps") or 0)
    duration = float(meta.get("duration_seconds") or 0)
    max_second = max(0.0, duration - (1 / fps if fps > 0 else 0.0))
    can_seek = bool(video_path and Path(video_path).is_file())
    frame_second = float(
        st.number_input(
            "选取标定帧时间（秒）",
            min_value=0.0,
            max_value=max_second,
            value=0.0,
            step=1.0,
            key=f"calibration_second_{video_hash[:16]}",
            disabled=not can_seek,
            help="输入视频中的秒数，画线底图会切换到该秒对应的一帧。",
        )
    )
    cache_key = f"_calibration_frame_cache_{video_hash[:16]}"
    cached = st.session_state.get(cache_key)
    if cached and abs(float(cached["second"]) - frame_second) < 0.001:
        preview = cached["frame"]
    elif can_seek:
        if frame_second <= 0:
            preview = meta["preview"]
        else:
            try:
                preview = read_video_frame(video_path, frame_second)
            except Exception as exc:
                st.warning(f"读取第 {frame_second:g} 秒的画面失败，暂时显示首帧：{exc}")
                preview = meta["preview"]
                frame_second = 0.0
        st.session_state[cache_key] = {"second": frame_second, "frame": preview}
    else:
        preview = meta["preview"]
        st.caption("视频已清理，当前只能查看首帧；重新上传后可选择其他时刻。")

    st.image(preview, caption=f"画线底图：视频第 {frame_second:g} 秒", alt="标定视频帧", width=640)
    return preview, frame_second


def line_records(frame: pd.DataFrame, line_type: str) -> list[dict[str, Any]]:
    output = []
    for row in frame.to_dict(orient="records"):
        if not row.get("启用", False):
            continue
        coords = [row.get(name, 0) for name in ("x1%", "y1%", "x2%", "y2%")]
        if any(pd.isna(value) for value in coords):
            continue
        x1, y1, x2, y2 = [float(value) / 100 for value in coords]
        if abs(x2 - x1) + abs(y2 - y1) < 0.01:
            continue
        output.append(
            {
                "line_id": str(row["线ID"]),
                "label": str(row.get("标记") or f"{row.get('进口方向', '')}-{row.get('转向', '')}"),
                "approach": str(row.get("进口方向") or ""),
                "movement": str(row.get("转向") or ""),
                "survey_direction": str(row.get("方向") or ""),
                "lane": str(row.get("车道") or ""),
                "enabled": True,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "type": line_type,
            }
        )
    return output


def speed_pair(pair_id: str, label: str, frame: pd.DataFrame, distance_m: float) -> dict[str, Any] | None:
    rows = {str(row["线ID"]): row for row in frame.to_dict(orient="records")}
    a = rows.get(f"{pair_id}_A")
    b = rows.get(f"{pair_id}_B")
    if not a or not b or not a.get("启用") or not b.get("启用") or distance_m <= 0:
        return None

    def normalized(row: dict[str, Any]) -> dict[str, float]:
        return {key: float(row[column]) / 100 for key, column in zip(("x1", "y1", "x2", "y2"), ("x1%", "y1%", "x2%", "y2%"))}

    return {
        "pair_id": pair_id,
        "label": label,
        "distance_m": float(distance_m),
        "line_a": normalized(a),
        "line_b": normalized(b),
    }


def make_fingerprint(video_hash: str, kind: str, model_name: str, tracker_name: str, clip_start: float, clip_end: float, lines: list[dict[str, Any]], pairs: list[dict[str, Any]], density_roi: dict[str, float] | None, imgsz: int, frame_stride: int) -> str:
    payload = {
        "video": video_hash,
        "type": kind,
        "model": model_name,
        "tracker": tracker_name,
        "imgsz": imgsz,
        "frame_stride": frame_stride,
        "clip_start": clip_start,
        "clip_end": clip_end,
        "lines": lines,
        "pairs": pairs,
        "density_roi": density_roi,
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


st.title("道路交通视频调查")
st.write("上传固定机位视频，选择调查类型，核对识别结果，再导出一个包含对应模板的 Excel 工作簿。")
st.caption("当前程序使用 YOLO26 车辆检测与 ByteTrack / BoT-SORT 轨迹跟踪。检测分数用于提示复核，不是识别准确率保证。")

with st.container(border=True):
    left, right = st.columns([1, 1], vertical_alignment="center")
    with left:
        type_label = st.selectbox("调查类型", list(TYPE_CHOICES), key="survey_kind")
    kind = TYPE_CHOICES[type_label]
    with right:
        st.markdown(f"**本类型指标**：{TYPE_LABELS[kind]}")
        if kind == "major_intersection":
            st.caption("交通量按方向、转向和车型统计；延误与信号通行能力需要对应样本及信号周期数据。")
        elif kind == "minor_intersection":
            st.caption("交通量按 10 分钟记录；可按进口方向和转向配置计数线。")
        elif kind == "major_road":
            st.caption("目标 1 小时；短视频可选择对交通量扩样，估算会单独标注。")
        else:
            st.caption("按 10 分钟统计交通量，并按标定距离计算地点车速和区间车速。")

if "_traffic_upload_widget_key" not in st.session_state:
    st.session_state["_traffic_upload_widget_key"] = uuid.uuid4().hex
if st.session_state.pop("_traffic_upload_reset_pending", False):
    st.session_state["_traffic_upload_widget_key"] = uuid.uuid4().hex

uploaded = st.file_uploader(
    "上传交通调查视频",
    type=["mp4", "mov", "avi", "mkv", "m4v"],
    max_upload_size=UPLOAD_LIMIT_MB,
    key=st.session_state["_traffic_upload_widget_key"],
    help="固定机位、画面清晰、车辆轨迹无遮挡的视频更适合统计。单文件上限为 1,500 MB；上传数据暂用云端内存，识别完成后会清除视频。",
)

meta = None
video_hash = ""
video_path = None
if uploaded is not None:
    if uploaded.size >= 900 * 1024 * 1024:
        st.warning("大视频会占用云端内存。Community Cloud 的资源有限，约 1.2 GB 的视频可能触发内存限制；若部署实例重启，需要改用独立处理后端。")
    try:
        upload_signature = (getattr(uploaded, "file_id", None), uploaded.name, int(uploaded.size))
        staged_path = st.session_state.get("_traffic_upload_video_path")
        already_staged = (
            upload_signature == st.session_state.get("_traffic_upload_signature")
            and staged_path
            and Path(staged_path).is_file()
        )
        progress_bar = None
        if not already_staged:
            st.caption("浏览器网络上传由上传控件显示；文件到达后，下面显示服务器暂存进度。")
            progress_bar = st.progress(0.0, text="服务器暂存 0%")
            last_percent = [-1]

            def update_staging_progress(current_bytes: int, total_bytes: int) -> None:
                percent = min(100, round(current_bytes / max(total_bytes, 1) * 100))
                if percent != last_percent[0]:
                    progress_bar.progress(percent / 100, text=f"服务器暂存 {percent}%")
                    last_percent[0] = percent
        else:
            update_staging_progress = None

        video_path, meta, video_hash, changed = stage_uploaded_video(
            uploaded,
            progress_callback=update_staging_progress,
        )
        if progress_bar:
            progress_bar.progress(1.0, text="服务器暂存完成 100%")
        st.session_state["_traffic_saved_meta"] = meta
        st.session_state["_traffic_saved_hash"] = video_hash
    except Exception as exc:
        cleanup_staged_upload()
        st.error(str(exc), icon=":material/error:")
elif st.session_state.get("analysis_bundle"):
    meta = st.session_state.get("_traffic_saved_meta")
    video_hash = st.session_state.get("_traffic_saved_hash", "")
else:
    cleanup_staged_upload()
    st.session_state.pop("_traffic_saved_meta", None)
    st.session_state.pop("_traffic_saved_hash", None)

if uploaded is not None and meta and video_hash:
    update_upload_record(
        video_hash,
        filename=uploaded.name,
        size_bytes=int(uploaded.size),
        duration_seconds=float(meta["duration_seconds"]),
        status="待识别",
    )

st.subheader("上传记录")
render_upload_history(st.session_state.get("_traffic_upload_history", []))

if meta:
    mins = meta["duration_seconds"] / 60
    duration_col, fps_col, size_col = st.columns(3)
    duration_col.metric("视频时长", f"{mins:.2f} 分钟")
    fps_col.metric("帧率", f"{meta['fps']:.2f} fps")
    size_col.metric("画面尺寸", f"{meta['width']} × {meta['height']}")

    target_minutes = 60 if kind in ("major_intersection", "major_road") else 10
    with st.form("survey_details", border=True):
        st.subheader("调查信息")
        c1, c2, c3 = st.columns(3)
        site = c1.text_input("调查地点", placeholder="例如：某路口 / 某路段")
        survey_date = c2.date_input("调查日期", value=date.today())
        peak = c3.selectbox("调查时段", ["早高峰", "晚高峰", "平峰", "其他"])
        c4, c5, c6 = st.columns(3)
        default_start = time(17, 30) if peak == "晚高峰" else time(7, 30)
        default_end = time(18, 30) if peak == "晚高峰" and target_minutes == 60 else time(17, 40) if peak == "晚高峰" else time(8, 30) if target_minutes == 60 else time(7, 40)
        start_time = c4.time_input("调查开始时间", value=default_start)
        end_time = c5.time_input("调查结束时间", value=default_end)
        model_label = c6.selectbox("识别模型", ["YOLO26s（较快）", "YOLO26m（识别优先）"])
        c7, c8 = st.columns(2)
        tracker_label = c7.selectbox("轨迹跟踪器", list(TRACKERS))
        confidence_threshold = c8.slider("单帧检测阈值", min_value=0.10, max_value=0.80, value=0.25, step=0.05)
        processing_label = st.selectbox(
            "识别速度模式",
            list(PROCESSING_MODES),
            index=0,
            help="均衡模式逐帧识别，适合正式统计；快速预览会跳过一半视频帧，速度更快但可能漏掉车辆，不建议用于最终交通量或车速结果。",
        )
        analysis_imgsz, frame_stride = PROCESSING_MODES[processing_label]

        st.subheader("视频片段")
        c9, c10 = st.columns(2)
        clip_start = c9.number_input("从上传视频第几秒开始", min_value=0.0, max_value=float(meta["duration_seconds"]), value=0.0, step=5.0)
        available_minutes = max(0.1, (meta["duration_seconds"] - clip_start) / 60)
        analysis_limit_minutes = min(float(target_minutes), available_minutes)
        default_minutes = analysis_limit_minutes
        analysis_minutes = c10.number_input(
            "分析时长（分钟）",
            min_value=0.1,
            max_value=float(analysis_limit_minutes),
            value=float(default_minutes),
            step=1.0,
        )
        st.caption(f"本类型要求的统计时长为 {target_minutes} 分钟。视频实际时长 {mins:.2f} 分钟；分析片段超过视频范围时会自动截到视频末尾。")
        submitted = st.form_submit_button("保存调查信息", type="primary", icon=":material/save:")

    if submitted:
        st.session_state["survey_form"] = {
            "site": site,
            "date": survey_date,
            "peak": peak,
            "start_time": start_time,
            "end_time": end_time,
            "model_name": "yolo26s.pt" if model_label.startswith("YOLO26s") else "yolo26m.pt",
            "model_label": model_label,
            "tracker_name": TRACKERS[tracker_label],
            "tracker_label": tracker_label,
            "processing_label": processing_label,
            "imgsz": int(analysis_imgsz),
            "frame_stride": int(frame_stride),
            "confidence_threshold": float(confidence_threshold),
            "clip_start": float(clip_start),
            "analysis_minutes": float(analysis_minutes),
            "target_minutes": target_minutes,
            "kind": kind,
        }

    survey = st.session_state.get("survey_form")
    if survey and survey.get("kind") != kind:
        survey = None
    if survey:
        st.subheader("标定识别区域")
        st.caption("可选择视频中的任意秒数作为标定画面；画线坐标会按画面尺寸自动换算为百分比。")
        calibration_preview, calibration_frame_second = select_calibration_preview(meta, video_path, video_hash)

        movement_frame = None
        road_frame = None
        roi = None
        if kind in ("major_intersection", "minor_intersection"):
            movement_rows = [
                {"启用": False, "线ID": f"m{index:02d}", "进口方向": approach, "转向": movement, "x1%": 0.0, "y1%": 0.0, "x2%": 0.0, "y2%": 0.0}
                for index, (approach, movement) in enumerate(
                    [(a, m) for a in ["北进口", "南进口", "东进口", "西进口"] for m in ["左转", "直行", "右转"]], start=1
                )
            ]
            movement_identity = calibration_identity(video_hash, kind, "movement")
            movement_rows = restore_calibration_rows(movement_identity, movement_rows)
            movement_editor_version = int(st.session_state.get(f"_calibration_editor_version_{movement_identity}", 0))
            movement_frame = st.data_editor(
                pd.DataFrame(movement_rows),
                hide_index=True,
                num_rows="fixed",
                disabled=["线ID", "进口方向", "转向"],
                column_config={
                    "启用": st.column_config.CheckboxColumn("启用", help="开启此进口方向/转向的计数线"),
                    "x1%": st.column_config.NumberColumn("x1%", min_value=0, max_value=100, step=0.1),
                    "y1%": st.column_config.NumberColumn("y1%", min_value=0, max_value=100, step=0.1),
                    "x2%": st.column_config.NumberColumn("x2%", min_value=0, max_value=100, step=0.1),
                    "y2%": st.column_config.NumberColumn("y2%", min_value=0, max_value=100, step=0.1),
                },
                key=f"movement_lines_{movement_identity}_{movement_editor_version}",
                alt="交叉口进口方向、转向和计数线坐标",
            )
            movement_frame = draw_calibration_canvas(movement_frame, calibration_preview, calibration_frame_second, video_hash, kind, "movement")
        else:
            if kind == "minor_road":
                st.caption("次要路段按10分钟调查：请给实际存在的每条车道启用一条计数线，并在首帧中把线放在对应车道内；结果会按方向、车道和车型分别列出。")
            road_rows = []
            if kind == "minor_road":
                lane_col1, lane_col2 = st.columns(2)
                positive_lane_count = lane_col1.number_input("正向车道数", min_value=1, max_value=8, value=2, step=1)
                negative_lane_count = lane_col2.number_input("反向车道数", min_value=1, max_value=8, value=2, step=1)
                for direction, lane_count in (("正向", positive_lane_count), ("反向", negative_lane_count)):
                    for lane_number in range(1, int(lane_count) + 1):
                        lane_label = f"{direction}车道{lane_number}"
                        road_rows.append(
                            {
                                "启用": False,
                                "线ID": f"lane_{direction}_{lane_number}",
                                "标记": lane_label,
                                "方向": direction,
                                "车道": lane_label,
                                "x1%": 0.0,
                                "y1%": 0.0,
                                "x2%": 0.0,
                                "y2%": 0.0,
                            }
                        )
            else:
                road_rows.append(
                    {"启用": True, "线ID": "count", "标记": "交通量计数线", "方向": "", "车道": "", "x1%": 10.0, "y1%": 50.0, "x2%": 90.0, "y2%": 50.0}
                )
            road_rows.extend(
                [
                    {"启用": False, "线ID": "spot_A", "标记": "地点车速 A 线", "方向": "", "车道": "", "x1%": 10.0, "y1%": 42.0, "x2%": 90.0, "y2%": 42.0},
                    {"启用": False, "线ID": "spot_B", "标记": "地点车速 B 线", "方向": "", "车道": "", "x1%": 10.0, "y1%": 48.0, "x2%": 90.0, "y2%": 48.0},
                    {"启用": False, "线ID": "section_A", "标记": "区间车速 A 线", "方向": "", "车道": "", "x1%": 10.0, "y1%": 35.0, "x2%": 90.0, "y2%": 35.0},
                    {"启用": False, "线ID": "section_B", "标记": "区间车速 B 线", "方向": "", "车道": "", "x1%": 10.0, "y1%": 65.0, "x2%": 90.0, "y2%": 65.0},
                ]
            )
            road_identity = calibration_identity(video_hash, kind, "road")
            road_rows = restore_calibration_rows(road_identity, road_rows)
            road_editor_version = int(st.session_state.get(f"_calibration_editor_version_{road_identity}", 0))
            road_frame = st.data_editor(
                pd.DataFrame(road_rows),
                hide_index=True,
                num_rows="fixed",
                disabled=["线ID", "标记", "车道"],
                column_config={
                    "启用": st.column_config.CheckboxColumn("启用"),
                    "方向": st.column_config.SelectboxColumn("方向", options=["", "正向", "反向"]),
                    "x1%": st.column_config.NumberColumn("x1%", min_value=0, max_value=100, step=0.1),
                    "y1%": st.column_config.NumberColumn("y1%", min_value=0, max_value=100, step=0.1),
                    "x2%": st.column_config.NumberColumn("x2%", min_value=0, max_value=100, step=0.1),
                    "y2%": st.column_config.NumberColumn("y2%", min_value=0, max_value=100, step=0.1),
                },
                key=f"road_lines_{road_identity}_{road_editor_version}",
                alt="路段交通量、地点车速和区间车速的标定线",
            )
            road_frame = draw_calibration_canvas(road_frame, calibration_preview, calibration_frame_second, video_hash, kind, "road")
            d1, d2, d3 = st.columns(3)
            spot_distance = d1.number_input("地点车速 A/B 线间距（米）", min_value=0.0, value=20.0, step=1.0)
            section_distance = d2.number_input("区间车速 A/B 线间距（米）", min_value=0.0, value=100.0, step=5.0)
            density_length = d3.number_input("密度观测区长度（米）", min_value=0.0, value=0.0, step=5.0)
            density_enabled = st.checkbox("启用密度观测范围", value=False)
            if density_enabled:
                r1, r2, r3, r4 = st.columns(4)
                roi = {
                    "x1": r1.number_input("范围 x1%", min_value=0.0, max_value=100.0, value=20.0),
                    "y1": r2.number_input("范围 y1%", min_value=0.0, max_value=100.0, value=35.0),
                    "x2": r3.number_input("范围 x2%", min_value=0.0, max_value=100.0, value=80.0),
                    "y2": r4.number_input("范围 y2%", min_value=0.0, max_value=100.0, value=70.0),
                }
            else:
                roi = None

        supplement_label = st.selectbox(
            "识别后是否补齐缺失数据？",
            ["请选择", "不需要，只导出识别到的结果", "需要，按规则补充并标明估算"],
            index=0,
            help="主要路段仅对至少10分钟的实测交通量做小时估算；延误、速度和通行能力不会用交通量系数代替。",
        )
        positive_direction = "方向一"
        negative_direction = "方向二"
        if kind in ("major_road", "minor_road"):
            d1, d2 = st.columns(2)
            positive_direction = d1.text_input("计数线正向对应", value="方向一")
            negative_direction = d2.text_input("计数线反向对应", value="方向二")
        saturated = False
        baseline_seconds = None
        if kind == "major_road":
            saturated = st.checkbox("确认所分析片段的车头时距样本均来自连续饱和排队放行", value=False, help="只有确认后，程序才按 Q=3600/平均饱和车头时距计算路段通行能力。")
            capacity_direction = st.selectbox(
                "通行能力计算方向",
                ["正向", "反向"],
                format_func=lambda value: f"{value}（{positive_direction if value == '正向' else negative_direction}）",
                help="双向交通要分方向计算，不能把两个方向的车头时距混合。",
            )
            baseline_value = st.number_input("计算方向的平峰基准行程时间（秒；无数据可留 0）", min_value=0.0, value=0.0, step=1.0)
            baseline_seconds = float(baseline_value) if baseline_value > 0 else None
        else:
            capacity_direction = "正向"

        geometry_lines = line_records(movement_frame, "movement") if movement_frame is not None else line_records(road_frame, "road")
        count_lines = geometry_lines if movement_frame is not None else [
            line for line in geometry_lines
            if line["line_id"] == "count" or line["line_id"].startswith("lane_")
        ]
        speed_pairs = []
        if road_frame is not None:
            spot = speed_pair("spot", "地点车速", road_frame, float(spot_distance))
            section = speed_pair("section", "区间车速", road_frame, float(section_distance))
            speed_pairs = [pair for pair in (spot, section) if pair]
        clip_start_seconds = float(survey["clip_start"])
        clip_end_seconds = min(meta["duration_seconds"], clip_start_seconds + float(survey["analysis_minutes"]) * 60)
        analysis_imgsz = int(survey.get("imgsz", 640))
        frame_stride = int(survey.get("frame_stride", 1))
        fingerprint = make_fingerprint(
            video_hash,
            kind,
            survey["model_name"],
            survey["tracker_name"],
            clip_start_seconds,
            clip_end_seconds,
            count_lines,
            speed_pairs,
            roi,
            analysis_imgsz,
            frame_stride,
        )
        frames_before_clip_end = min(
            int(meta["frame_count"]),
            max(1, math.ceil(clip_end_seconds * float(meta["fps"]))),
        )
        expected_analysis_frames = math.ceil(frames_before_clip_end / frame_stride)
        st.caption(
            f"本次约需识别 {expected_analysis_frames:,} 帧（{survey.get('processing_label', '均衡模式')}）；"
            "处理时长取决于云端算力和视频编码。"
        )

        if uploaded is None:
            st.caption("识别完成后，视频已从云端临时目录和上传控件中清除；当前识别结果仍可查看和导出。")

        if st.button("开始识别视频", type="primary", icon=":material/analytics:", width="stretch", disabled=uploaded is None):
            if supplement_label == "请选择":
                st.error("请先选择是否补齐缺失数据。")
            elif not count_lines:
                st.error("请至少启用一条有效计数线。")
            elif kind == "minor_road" and any(not line.get("survey_direction") or not line.get("lane") for line in count_lines):
                st.error("次要路段的每条计数线都要指定方向和车道。")
            elif clip_end_seconds <= clip_start_seconds:
                st.error("分析片段长度必须大于 0。")
            else:
                st.session_state.pop("export_bytes", None)
                st.session_state.pop("export_name", None)
                analysis_completed = False
                with st.status("正在分析视频", expanded=True) as status:
                    try:
                        if video_path is None or not Path(video_path).is_file():
                            raise ValueError("视频临时文件已清理，请重新上传后再识别。")
                        progress = st.progress(0.0, text="载入车辆识别模型…")
                        model = load_detector(survey["model_name"])
                        progress.progress(0.0, text=f"模型已载入，准备处理约 {expected_analysis_frames:,} 帧…")
                        analysis_started_at = clock_time.perf_counter()

                        def update_progress(current: int, total: int) -> None:
                            if total > 0:
                                ratio = min(current / total, 0.99)
                                elapsed = max(clock_time.perf_counter() - analysis_started_at, 0.001)
                                rate = current / elapsed
                                remaining = max(0.0, (total - current) / rate) if rate > 0 else 0.0
                                eta_text = f"约剩 {remaining:.0f} 秒" if remaining < 60 else f"约剩 {remaining / 60:.1f} 分钟"
                                progress.progress(
                                    ratio,
                                    text=f"已处理 {current:,} / {total:,} 帧 · {rate:.1f} 帧/秒 · {eta_text}",
                                )

                        analysis = analyze_video(
                            video_path=video_path,
                            model=model,
                            metadata=meta,
                            count_lines=count_lines,
                            speed_pairs=speed_pairs,
                            density_roi=({key: value / 100 for key, value in roi.items()} if roi else None),
                            confidence_threshold=survey["confidence_threshold"],
                            tracker_name=survey["tracker_name"],
                            imgsz=analysis_imgsz,
                            frame_stride=frame_stride,
                            progress_callback=update_progress,
                            clip_start_seconds=clip_start_seconds,
                            clip_end_seconds=clip_end_seconds,
                        )
                        progress.progress(1.0, text="分析完成")
                        status.update(label="分析完成", state="complete", expanded=False)

                        review_events = analysis["events"]
                        survey_output = {
                            **survey,
                            "site": site or survey.get("site", ""),
                            "date": survey_date,
                            "peak": peak,
                            "start_time": start_time,
                            "end_time": end_time,
                            "model_name": survey["model_name"],
                            "tracker_name": survey["tracker_name"],
                            "positive_direction": positive_direction,
                            "negative_direction": negative_direction,
                            "capacity_direction": capacity_direction,
                        }
                        st.session_state["analysis_bundle"] = {
                            "fingerprint": fingerprint,
                            "video_hash": video_hash,
                            "kind": kind,
                            "analysis": analysis,
                            "survey": survey_output,
                            "supplement": supplement_label == "需要，按规则补充并标明估算",
                            "density_length": float(density_length) if kind in ("major_road", "minor_road") else 0.0,
                            "saturated": saturated,
                            "baseline_seconds": baseline_seconds,
                            "movement_lines": count_lines,
                            "speed_pairs": speed_pairs,
                        }
                        update_upload_record(
                            video_hash,
                            status="识别完成",
                            survey_type=TYPE_LABELS[kind],
                            processed_frames=int(analysis.get("processed_frames", 0)),
                            vehicle_count=len(analysis.get("events", [])),
                            processed_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
                        )
                        analysis_completed = True
                    except Exception as exc:
                        update_upload_record(video_hash, status="识别失败（请查看页面错误信息）")
                        status.update(label="识别失败", state="error", expanded=True)
                        st.exception(exc)

                if analysis_completed:
                    cleanup_staged_upload()
                    st.session_state["_traffic_upload_reset_pending"] = True
                    st.rerun()

        bundle = st.session_state.get("analysis_bundle")
        if bundle and bundle.get("fingerprint") == fingerprint:
            analysis = bundle["analysis"]
            st.subheader("识别结果")
            c1, c2, c3 = st.columns(3)
            c1.metric("计数线通过记录", f"{len(analysis['events']):,}")
            c2.metric("可计算速度样本", f"{len(analysis['speeds']):,}")
            c3.metric("低置信度待复核", f"{sum(1 for e in analysis['events'] if e.get('low_confidence')):,}")
            if analysis["events"]:
                counts = pd.DataFrame(analysis["events"]).groupby(
                    ["line_label", "approach", "movement", "lane", "survey_direction", "vehicle_type", "direction"], dropna=False
                ).size().reset_index(name="车辆数")
                st.dataframe(counts, hide_index=True, alt="按计数线、方向和车型汇总的识别结果")

                editable_rows = []
                for index, event in enumerate(analysis["events"][:1000]):
                    elapsed = float(event["second"])
                    editable_rows.append(
                        {
                            "记录号": index,
                            "视频时间（秒）": round(elapsed, 2),
                            "进口方向": event.get("approach", ""),
                            "转向": event.get("movement", ""),
                            "车道": event.get("lane", ""),
                            "车型": event.get("vehicle_type", "其他"),
                            "通过方向": event.get("direction", ""),
                            "轨迹编号": f"轨迹-{int(event['track_id']):05d}",
                            "检测分数": round(float(event.get("average_score", 0)), 3),
                            "类别一致度": round(float(event.get("class_consistency", 0)), 3),
                            "复核": "待复核" if event.get("low_confidence") else "",
                        }
                    )
                if len(analysis["events"]) > 1000:
                    st.caption("复核表最多显示前 1,000 条；全部记录仍写入 Excel。")
                disabled_review_columns = ["记录号", "视频时间（秒）", "车道", "轨迹编号", "检测分数", "类别一致度", "复核"]
                if kind == "minor_road":
                    disabled_review_columns.append("通过方向")
                review_frame = st.data_editor(
                    pd.DataFrame(editable_rows),
                    hide_index=True,
                    disabled=disabled_review_columns,
                    column_order=["视频时间（秒）", "进口方向", "转向", "车道", "车型", "通过方向", "轨迹编号", "检测分数", "类别一致度", "复核"],
                    column_config={
                        "车型": st.column_config.SelectboxColumn("车型", options=VEHICLE_TYPES),
                        "通过方向": st.column_config.SelectboxColumn("通过方向", options=["正向", "反向", positive_direction, negative_direction]),
                        "检测分数": st.column_config.NumberColumn("检测分数", format="%.3f"),
                        "类别一致度": st.column_config.NumberColumn("类别一致度", format="%.3f"),
                    },
                    key=f"review_{fingerprint}",
                    alt="可修正车型、方向、进口方向和转向的识别记录，车道来源于计数线标定",
                )
                reviewed_events = list(analysis["events"])
                for row in review_frame.to_dict(orient="records"):
                    index = int(row["记录号"])
                    if index < len(reviewed_events):
                        reviewed_events[index] = {
                            **reviewed_events[index],
                            "approach": str(row.get("进口方向", "")),
                            "movement": str(row.get("转向", "")),
                            "vehicle_type": str(row.get("车型", "其他")),
                            "direction": str(row.get("通过方向", "")),
                        }
            else:
                reviewed_events = []
                st.warning("没有检测到可追踪的车辆跨线记录。请检查摄像角度和计数线位置。")

            current_supplement = supplement_label == "需要，按规则补充并标明估算"
            if current_supplement:
                st.info("缺项补充已开启。只有允许说明依据的项目会补充；主要路段的短视频只对交通量扩样。", title="补缺规则")
            else:
                st.info("按你的选择，仅导出识别结果和可由视频直接计算的指标，不进行扩样或估算。", title="补缺规则")

            if st.button("生成单个 Excel 工作簿", type="primary", icon=":material/download:"):
                try:
                    export_analysis = {**analysis, "events": reviewed_events}
                    export_analysis["count_lines"] = bundle.get("movement_lines", [])
                    export_survey = {
                        **bundle["survey"],
                        "site": site or bundle["survey"].get("site", ""),
                        "date": survey_date,
                        "peak": peak,
                        "start_time": start_time,
                        "end_time": end_time,
                        "positive_direction": positive_direction,
                        "negative_direction": negative_direction,
                        "capacity_direction": capacity_direction,
                    }
                    xlsx_bytes = create_filled_workbook(
                        kind=bundle["kind"],
                        survey=export_survey,
                        analysis=export_analysis,
                        supplement=current_supplement,
                        density_length_m=float(density_length) if kind in ("major_road", "minor_road") else 0.0,
                        saturated_flow_confirmed=bool(saturated),
                        capacity_direction=export_survey.get("capacity_direction", "正向"),
                        spot_distance_m=float(spot_distance) if kind in ("major_road", "minor_road") else 20.0,
                        section_distance_m=float(section_distance) if kind in ("major_road", "minor_road") else 100.0,
                        free_flow_baseline_seconds=baseline_seconds,
                    )
                    st.session_state["export_bytes"] = xlsx_bytes
                    st.session_state["export_name"] = f"{TYPE_LABELS[kind]}_交通调查结果.xlsx"
                except Exception as exc:
                    st.error(f"Excel 生成失败：{exc}")
            if st.session_state.get("export_bytes") and st.session_state.get("export_name"):
                st.download_button(
                    "下载 Excel",
                    data=st.session_state["export_bytes"],
                    file_name=st.session_state["export_name"],
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary",
                    icon=":material/download:",
                    width="stretch",
                )

    else:
        st.info("先填写调查地点、日期、早晚高峰和起止时间，再开始视频识别。", icon=":material/info:")
else:
    st.info("请先上传视频。系统会读取实际时长，再询问是否补齐缺失指标。", icon=":material/upload:")

with st.expander("指标和识别限制", icon=":material/info:"):
    st.markdown(
        """
        - 交通量：按跟踪目标穿越计数线统计；交叉口需要为每个进口方向和转向分别标定计数线。
        - 车速：需要在画面中标定 A/B 两条线并输入实测间距。地点车速建议按课件布设 15–20 米。
        - 路段通行能力：按用户提供的课件公式 `Q = 3600 / 平均饱和车头时距`；必须确认样本处于连续饱和放行状态。
        - 交叉口延误与交叉口通行能力：需要课件指定的延误公式、信号周期、有效绿灯时间和有效饱和周期。缺少时会留空并说明。
        - 路段行程延误：需要同一路段的平峰基准行程时间。车牌不写入输出，Excel 使用临时轨迹编号。
        - 检测模型在通用车辆类别上预训练；不同视角、夜间、遮挡和车型口径仍需用实际视频人工核对。
        """
    )


