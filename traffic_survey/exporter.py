"""Build one Excel file from the supplied survey templates and video results."""

from __future__ import annotations

from collections import defaultdict
from copy import copy
from datetime import date, datetime, time, timedelta
from io import BytesIO
from math import ceil
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "assets" / "templates"

TYPE_LABELS = {
    "major_intersection": "主要交叉口",
    "minor_intersection": "次要交叉口",
    "major_road": "主要路段",
    "minor_road": "次要路段",
}

TYPE_TEMPLATES = {
    "major_intersection": ["交叉口晚高峰调查表_延误交通量饱和流量法.xlsx"],
    "minor_intersection": ["交叉口晚高峰调查表_延误交通量饱和流量法.xlsx"],
    "major_road": [
        "路段交通量单断面调查记录表.xlsx",
        "路段地点车速记录表.xlsx",
        "路段交通密度调查记录表.xlsx",
        "路段区间车速记录表.xlsx",
        "路段通行能力记录表.xlsx",
        "路程行程延误.xlsx",
    ],
    "minor_road": [
        "路段交通量单断面调查记录表.xlsx",
        "路段地点车速记录表.xlsx",
        "路段区间车速记录表.xlsx",
    ],
}

CLASS_ORDER = ["小汽车", "公交车", "货车", "其他"]


def _copy_sheet(source: Any, target: Any) -> None:
    """Copy the visible worksheet structure while keeping cell formulas/styles."""
    for row in source.iter_rows():
        for cell in row:
            new_cell = target.cell(row=cell.row, column=cell.column, value=cell.value)
            if cell.has_style:
                new_cell._style = copy(cell._style)
            if cell.number_format:
                new_cell.number_format = cell.number_format
            if cell.alignment:
                new_cell.alignment = copy(cell.alignment)
            if cell.protection:
                new_cell.protection = copy(cell.protection)
            if cell.hyperlink:
                new_cell._hyperlink = copy(cell.hyperlink)
            if cell.comment:
                new_cell.comment = copy(cell.comment)

    for merged_range in source.merged_cells.ranges:
        target.merge_cells(str(merged_range))
    for key, dimension in source.column_dimensions.items():
        target.column_dimensions[key] = copy(dimension)
    for key, dimension in source.row_dimensions.items():
        target.row_dimensions[key] = copy(dimension)
    target.sheet_format = copy(source.sheet_format)
    target.sheet_properties = copy(source.sheet_properties)
    target.page_margins = copy(source.page_margins)
    target.page_setup = copy(source.page_setup)
    target.print_options = copy(source.print_options)
    target.freeze_panes = source.freeze_panes
    target.sheet_view.showGridLines = source.sheet_view.showGridLines
    if source.auto_filter.ref:
        target.auto_filter.ref = source.auto_filter.ref
    if source.print_area:
        target.print_area = source.print_area


def _new_template_book(kind: str) -> Workbook:
    filenames = TYPE_TEMPLATES[kind]
    first = load_workbook(TEMPLATES / filenames[0])
    if kind in ("major_intersection", "minor_intersection"):
        return first

    used = set(first.sheetnames)
    for filename in filenames[1:]:
        source_book = load_workbook(TEMPLATES / filename)
        for source_sheet in source_book.worksheets:
            title = source_sheet.title[:31]
            if title in used:
                suffix = 2
                while f"{title[:27]}_{suffix}" in used:
                    suffix += 1
                title = f"{title[:27]}_{suffix}"
            target_sheet = first.create_sheet(title)
            _copy_sheet(source_sheet, target_sheet)
            used.add(title)

    return first


def _day_fraction(start: time | None, elapsed: float) -> float:
    base = 0
    if start:
        base = start.hour * 3600 + start.minute * 60 + start.second
    return ((base + elapsed) % 86400) / 86400


def _time_range(start: time | None, elapsed: float, interval: int) -> str:
    base = datetime.combine(date(2000, 1, 1), start or time(0, 0))
    left = base + timedelta(seconds=elapsed)
    right = left + timedelta(seconds=interval)
    return f"{left:%H:%M}—{right:%H:%M}"


def _summary_sheet(
    wb: Workbook,
    kind: str,
    survey: dict[str, Any],
    analysis: dict[str, Any],
    supplement: bool,
    density_length_m: float,
    saturated_flow_confirmed: bool,
    capacity_direction: str,
    free_flow_baseline_seconds: float | None,
) -> Any:
    ws = wb.create_sheet("识别结果", 0)
    ws.sheet_view.showGridLines = False
    ws.merge_cells("A1:F1")
    ws["A1"] = f"{TYPE_LABELS[kind]}视频识别结果"
    ws["A1"].font = Font(name="Microsoft YaHei", size=16, bold=True, color="FFFFFF")
    ws["A1"].fill = PatternFill("solid", fgColor="204B63")
    ws["A1"].alignment = Alignment(horizontal="left", vertical="center")
    ws.row_dimensions[1].height = 30

    metadata_rows = [
        ("调查地点", survey.get("site", "")),
        ("调查日期", str(survey.get("date", ""))),
        ("时段类型", survey.get("peak", "")),
        ("调查时段", f"{survey.get('start_time', '')}—{survey.get('end_time', '')}"),
        ("视频时长（分钟）", round(float(analysis.get("duration_seconds", 0)) / 60, 2)),
        ("补缺模式", "按规则补充估算" if supplement else "仅输出识别结果"),
        ("检测模型", survey.get("model_name", "YOLO26")),
        ("跟踪器", survey.get("tracker_name", "")),
    ]
    for index, (label, value) in enumerate(metadata_rows, start=3):
        ws.cell(index, 1, label).font = Font(name="Microsoft YaHei", bold=True)
        ws.cell(index, 2, value)

    table_header_row = 13
    headers = ["指标", "识别/计算值", "单位", "结果状态", "依据与说明", "备注"]
    for column, value in enumerate(headers, start=1):
        cell = ws.cell(table_header_row, column, value)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="356A81")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    event_count = len(analysis.get("events", []))
    speed_rows = analysis.get("speeds", [])
    spot_speed_rows = [item for item in speed_rows if item.get("pair_id") == "spot"]
    section_speed_rows = [item for item in speed_rows if item.get("pair_id") == "section"]
    observed_seconds = float(analysis.get("duration_seconds", 0))
    rows = [
        ("有效计数线通过车辆", event_count, "辆次", "视频识别", "跟踪轨迹跨越用户标定计数线", "每条轨迹只按首次有效计数线通过记录一次"),
        ("可计算车速样本", len(speed_rows), "辆", "视频识别", "同一车辆跨越标定的 A/B 测量线", "需输入两线实测间距"),
        ("地点车速平均值", mean([r["speed_kmh"] for r in spot_speed_rows]) if spot_speed_rows else "", "km/h", "公式计算" if spot_speed_rows else "缺少数据", "按地点车速 A/B 实测间距 ÷ 通过时间", ""),
        ("区间车速平均值", mean([r["speed_kmh"] for r in section_speed_rows]) if section_speed_rows else "", "km/h", "公式计算" if section_speed_rows else "缺少数据", "按区间车速 A/B 实测间距 ÷ 通过时间", ""),
        ("平均车头时距", mean([r["headway_seconds"] for r in analysis.get("headways", [])]) if analysis.get("headways") else "", "秒", "视频识别" if analysis.get("headways") else "缺少数据", "同一计数线、同一方向连续通过时间差", "仅作观测值"),
    ]
    if kind == "major_road" and supplement and 600 <= observed_seconds < 3600:
        rows.append(("小时交通量扩样", event_count * 3600 / observed_seconds, "辆/小时", "估算", f"视频实测 {observed_seconds / 60:.2f} 分钟，按 3600 ÷ 实测秒数扩样", "仅扩样交通量，非 1 小时实测"))
    elif kind == "major_road" and supplement and 0 < observed_seconds < 600:
        rows.append(("小时交通量扩样", "", "辆/小时", "样本不足，不扩样", "本次视频不足10分钟，不生成小时估算", "可补传更长视频后再估算"))
    elif kind == "major_road" and observed_seconds >= 3600:
        rows.append(("小时交通量", event_count, "辆/小时", "完整1小时实测", "视频覆盖完整1小时，未使用扩样系数", ""))
    elif kind == "major_road":
        rows.append(("小时交通量扩样", "", "辆/小时", "未扩样", "只输出视频实测结果", ""))
    if kind in ("major_intersection", "minor_intersection"):
        rows.extend(
            [
                ("交叉口控制延误", "", "秒/辆", "需补充方法", "需要确认课件公式，并识别进口道停驶样本", "当前不会凭空补值"),
                ("交叉口通行能力", "", "辆/小时", "需补充信号数据", "需信号周期、有效绿灯时间及有效饱和周期", "饱和流量法按模板/课件计算"),
            ]
        )
    elif kind == "major_road":
        selected_headways = [
            float(item["headway_seconds"])
            for item in analysis.get("headways", [])
            if item.get("direction") == capacity_direction
        ]
        capacity_value = 3600 / mean(selected_headways) if saturated_flow_confirmed and selected_headways else ""
        density_values = [
            float(item["vehicle_count"]) / density_length_m * 1000
            for item in analysis.get("density_samples", [])
            if density_length_m > 0
        ]
        average_trip_delay = (
            mean(
                float(item["travel_seconds"]) - free_flow_baseline_seconds
                for item in section_speed_rows
                if item.get("direction") == capacity_direction
            )
            if free_flow_baseline_seconds and any(item.get("direction") == capacity_direction for item in section_speed_rows)
            else ""
        )
        rows.extend(
            [
                ("路段通行能力", capacity_value, "辆/小时", "按方向估算" if capacity_value != "" else "缺少饱和样本", f"方向：{capacity_direction}；按 Q=3600/平均饱和车头时距", "仅在确认连续饱和放行后计算"),
                ("路段密度", mean(density_values) if density_values else "", "辆/公里", "视频截帧计算" if density_values else "缺少范围标定", "观测区车辆数 ÷ 实测长度 × 1000", "需提供观测区长度"),
                ("路段行程延误", average_trip_delay, "秒/辆", "视频计算" if average_trip_delay != "" else "缺少基准/区间车速", "区间行程时间减平峰基准行程时间", "需提供平峰基准和区间车速线"),
            ]
        )
    else:
        rows.append(("次要路段统计口径", "分方向、分车道、分车型", "", "视频识别", "仅统计实际启用并标定的车道计数线", "10分钟调查；未配置车道线的车道不会出现在结果中"))

    for row_index, row in enumerate(rows, start=table_header_row + 1):
        for column, value in enumerate(row, start=1):
            ws.cell(row_index, column, value)
            ws.cell(row_index, column).alignment = Alignment(vertical="top", wrap_text=True)

    notes_row = table_header_row + len(rows) + 3
    notes = [
        "识别置信提示：模型分数是单帧检测得分，不等同于统计结果准确率。低分、车型不一致、短轨迹或跟踪中断会标记为待复核。",
        "视频文件只在本次处理的临时目录中使用；处理结束后删除临时视频。",
        "低置信度记录见“复核明细”工作表；未标定或无法从视频确认的指标留空，不以任意数值填补。",
    ]
    for offset, note in enumerate(notes):
        ws.cell(notes_row + offset, 1, note)
        ws.merge_cells(start_row=notes_row + offset, start_column=1, end_row=notes_row + offset, end_column=6)
        ws.cell(notes_row + offset, 1).alignment = Alignment(wrap_text=True, vertical="top")

    widths = {"A": 25, "B": 22, "C": 14, "D": 18, "E": 52, "F": 30}
    for column, width in widths.items():
        ws.column_dimensions[column].width = width
    ws.freeze_panes = "A14"
    return ws


def _add_review_sheet(wb: Workbook, events: list[dict[str, Any]], start_time: time | None, bin_minutes: int) -> None:
    ws = wb.create_sheet("复核明细")
    headers = ["视频时间", "线/进口方向", "转向", "车道", "车辆类型", "通过方向", "跟踪编号", "平均检测分数", "类别一致度", "复核标记"]
    for col, value in enumerate(headers, start=1):
        cell = ws.cell(1, col, value)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="356A81")
    for row_num, event in enumerate(sorted(events, key=lambda e: e.get("second", 0)), start=2):
        elapsed = float(event.get("second", 0))
        ws.cell(row_num, 1, _time_range(start_time, elapsed, 1).split("—")[0])
        ws.cell(row_num, 2, event.get("approach") or event.get("line_label", ""))
        ws.cell(row_num, 3, event.get("movement", ""))
        ws.cell(row_num, 4, event.get("lane", ""))
        ws.cell(row_num, 5, event.get("vehicle_type", "其他"))
        ws.cell(row_num, 6, event.get("direction", ""))
        ws.cell(row_num, 7, f"轨迹-{int(event.get('track_id', 0)):05d}")
        ws.cell(row_num, 8, round(float(event.get("average_score", 0)), 3))
        ws.cell(row_num, 9, round(float(event.get("class_consistency", 0)), 3))
        ws.cell(row_num, 10, "待复核" if event.get("low_confidence") else "")
    for col, width in enumerate([16, 24, 14, 18, 14, 14, 18, 18, 16, 16], start=1):
        ws.column_dimensions[get_column_letter(col)].width = width
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:J{max(1, len(events) + 1)}"


def _fill_intersection_volume(wb: Workbook, events: list[dict[str, Any]], start_time: time | None, duration: float, kind: str, survey: dict[str, Any]) -> None:
    if "交通量原始记录" not in wb.sheetnames:
        return
    ws = wb["交通量原始记录"]
    for row in range(5, ws.max_row + 1):
        for column in range(1, 9):
            ws.cell(row, column).value = None
    instruction = wb["填写说明"] if "填写说明" in wb.sheetnames else None
    if instruction:
        instruction["B3"] = survey.get("site", "")
        instruction["E3"] = str(survey.get("date", ""))
        instruction["B4"] = f"{survey.get('start_time', start_time) or ''}—{survey.get('end_time', '')}（{survey.get('peak', '')}）"
    if kind == "minor_intersection":
        for title in ["延误点样本", "延误统计", "通行能力饱和流量法"]:
            if title in wb.sheetnames:
                del wb[title]
        ws["A1"] = "次要交叉口10分钟交通量原始记录表"
        ws["A2"] = f"调查地点：{survey.get('site', '________________')}    日期：{survey.get('date', '')}    视频实测：{_time_range(start_time, 0, duration)}（目标10分钟）"
        summary = wb["交通量汇总"] if "交通量汇总" in wb.sheetnames else None
        if summary:
            summary["A1"] = "次要交叉口10分钟交通量汇总表"

    else:
        ws["A2"] = f"调查地点：{survey.get('site', '')}    日期：{survey.get('date', '')}    调查时段：{start_time or ''}—{survey.get('end_time', '')}"
        if "延误点样本" in wb.sheetnames:
            delay_sample = wb["延误点样本"]
            delay_sample["A2"] = f"交叉口：{survey.get('site', '')}    调查方向/进口道需人工指定"
            delay_sample["A3"] = f"日期：{survey.get('date', '')}    调查时段：{start_time or ''}—{survey.get('end_time', '')}；当前未识别停驶状态，延误数据留空"
            delay_sample["A69"] = "视频识别尚未标定停车线及停驶判定方法；延误统计未生成，不能用空值解释为零延误。"
        if "通行能力饱和流量法" in wb.sheetnames:
            capacity_sheet = wb["通行能力饱和流量法"]
            capacity_sheet["A2"] = f"调查地点：{survey.get('site', '')}    日期：{survey.get('date', '')}    调查时段：{start_time or ''}—{survey.get('end_time', '')}"
            capacity_sheet["A3"] = "尚未录入信号周期、有效绿灯时间、饱和周期和进口车道组；通行能力结果留空。"

    approaches = ["北进口", "南进口", "东进口", "西进口"]
    movements = ["左转", "直行", "右转"]
    classes = ["小汽车", "公交车", "货车", "其他"]
    interval_count = 12 if kind == "major_intersection" else 2
    observed_intervals = min(interval_count, ceil(max(0.0, duration) / 300))
    counts: dict[tuple[int, str, str, str], int] = defaultdict(int)
    for event in events:
        approach = event.get("approach")
        movement = event.get("movement")
        if approach not in approaches or movement not in movements:
            continue
        interval = int(float(event.get("second", 0)) // 300)
        if 0 <= interval < interval_count:
            counts[(interval, approach, movement, event.get("vehicle_type", "其他"))] += 1

    for interval in range(observed_intervals):
        label = _time_range(start_time, interval * 300, 300)
        for approach_index, approach in enumerate(approaches):
            for movement_index, movement in enumerate(movements):
                row = 5 + interval * 12 + approach_index * 3 + movement_index
                if row > ws.max_row:
                    break
                ws.cell(row, 1, label)
                ws.cell(row, 2, approach)
                ws.cell(row, 4, movement)
                for class_index, vehicle_class in enumerate(classes, start=5):
                    ws.cell(row, class_index, counts[(interval, approach, movement, vehicle_class)])

    if duration < interval_count * 300:
        ws["A3"] = f"视频仅覆盖 {duration / 60:.1f} 分钟；未拍摄时段留空，不扩成实测值。"


def _road_direction(event: dict[str, Any], survey: dict[str, Any]) -> str:
    raw = event.get("survey_direction") or event.get("direction", "")
    if raw == "正向":
        return str(survey.get("positive_direction", "方向一"))
    if raw == "反向":
        return str(survey.get("negative_direction", "方向二"))
    return str(raw)


def _fill_road_volume(wb: Workbook, events: list[dict[str, Any]], start_time: time | None, duration: float, kind: str, survey: dict[str, Any]) -> None:
    if "单断面原始记录" not in wb.sheetnames:
        return
    ws = wb["单断面原始记录"]
    for row in range(5, min(ws.max_row, 44) + 1):
        for column in range(1, min(ws.max_column, 6) + 1):
            ws.cell(row, column).value = None
    ws["B2"] = survey.get("site", "")
    ws["F2"] = survey.get("road_section", "单断面")
    target_minutes = 10 if kind == "minor_road" else 60
    ws["B3"] = f"目标{target_minutes}分钟；视频实测{duration / 60:.1f}分钟"
    ws["F3"] = f"正向：{survey.get('positive_direction', '方向一')}；反向：{survey.get('negative_direction', '方向二')}"
    if duration > 25 * 60:
        ws["A1"] = "路段交通量记录表（表内为前25分钟；完整分时结果见“交通量补充明细”）"
    classes = CLASS_ORDER
    counts: dict[tuple[int, str, str], int] = defaultdict(int)
    for event in events:
        direction = _road_direction(event, survey)
        vehicle_class = event.get("vehicle_type", "其他")
        if not direction:
            continue
        interval = int(float(event.get("second", 0)) // 300)
        counts[(interval, direction, vehicle_class)] += 1

    max_intervals = 2 if kind == "minor_road" else 5
    observed_intervals = min(max_intervals, ceil(max(0.0, duration) / 300))
    for interval in range(observed_intervals):
        time_label = _time_range(start_time, interval * 300, 300)
        direction_labels = (survey.get("positive_direction", "方向一"), survey.get("negative_direction", "方向二"))
        for direction_index, direction in enumerate(direction_labels):
            for class_index, vehicle_class in enumerate(classes):
                row = 5 + interval * 8 + direction_index * 4 + class_index
                if row > ws.max_row:
                    continue
                ws.cell(row, 1, f"第{interval + 1}时段（{time_label}）")
                ws.cell(row, 2, direction)
                ws.cell(row, 3, vehicle_class)
                ws.cell(row, 4, counts[(interval, direction, vehicle_class)])
                if interval == observed_intervals - 1 and duration % 300:
                    ws.cell(row, 6, f"末段实测 {duration % 300:.0f} 秒")


def _append_lane_volume(
    wb: Workbook,
    events: list[dict[str, Any]],
    count_lines: list[dict[str, Any]],
    start_time: time | None,
    duration: float,
    survey: dict[str, Any],
) -> None:
    lane_lines = [line for line in count_lines if str(line.get("line_id", "")).startswith("lane_")]
    if not lane_lines:
        return
    ws = wb.create_sheet("分车道交通量")
    headers = ["5分钟时段", "方向", "车道", "车型", "识别车辆数"]
    for col, value in enumerate(headers, start=1):
        cell = ws.cell(1, col, value)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="356A81")
    counts: dict[tuple[int, str, str, str], int] = defaultdict(int)
    for event in events:
        lane = str(event.get("lane", ""))
        direction = _road_direction(event, survey)
        interval = int(float(event.get("second", 0)) // 300)
        if lane:
            counts[(interval, direction, lane, event.get("vehicle_type", "其他"))] += 1
    intervals = min(2, ceil(max(0.0, duration) / 300))
    row = 2
    for interval in range(intervals):
        label = _time_range(start_time, interval * 300, 300)
        for line in lane_lines:
            direction = _road_direction({"survey_direction": line.get("survey_direction", "")}, survey)
            lane = str(line.get("lane") or line.get("label") or line.get("line_id"))
            for vehicle_class in CLASS_ORDER:
                ws.cell(row, 1, label)
                ws.cell(row, 2, direction)
                ws.cell(row, 3, lane)
                ws.cell(row, 4, vehicle_class)
                ws.cell(row, 5, counts.get((interval, direction, lane, vehicle_class), 0))
                row += 1
    for col, width in enumerate([24, 14, 20, 14, 16], start=1):
        ws.column_dimensions[get_column_letter(col)].width = width
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:E{max(1, row - 1)}"


def _fill_speed_sheets(
    wb: Workbook,
    speeds: list[dict[str, Any]],
    start_time: time | None,
    survey: dict[str, Any],
    spot_distance_m: float,
    section_distance_m: float,
) -> None:
    spot_speeds = [item for item in speeds if item.get("pair_id") == "spot"]
    section_speeds = [item for item in speeds if item.get("pair_id") == "section"]
    if "地点车速记录" in wb.sheetnames:
        ws = wb["地点车速记录"]
        ws["A1"] = "路段地点车速记录表（视频测量）"
        ws["B2"] = survey.get("date", "")
        ws["E2"] = survey.get("date").strftime("%A") if hasattr(survey.get("date"), "strftime") else ""
        ws["B3"] = survey.get("site", "")
        ws["E3"] = _day_fraction(start_time, 0)
        ws["E3"].number_format = "hh:mm"
        ws["B4"] = spot_distance_m
        for row in range(7, 27):
            for column in (1, 2, 3, 6, 7, 8):
                ws.cell(row, column).value = None
        for index, item in enumerate(spot_speeds[:40]):
            if index < 20:
                row, class_col, t1_col, t2_col = 7 + index, 1, 2, 3
            else:
                row, class_col, t1_col, t2_col = 7 + index - 20, 6, 7, 8
            ws.cell(row, class_col, item["vehicle_type"])
            ws.cell(row, t1_col, _day_fraction(start_time, float(item["start_second"])))
            ws.cell(row, t2_col, _day_fraction(start_time, float(item["end_second"])))
            ws.cell(row, t1_col).number_format = "hh:mm:ss.00"
            ws.cell(row, t2_col).number_format = "hh:mm:ss.00"

    section_sheet = next((name for name in wb.sheetnames if name.startswith("区间车速记录")), None)
    if section_sheet:
        ws = wb[section_sheet]
        ws["A1"] = "路段区间车速记录表（视频轨迹法）"
        ws["B2"] = survey.get("site", "")
        ws["E2"] = _day_fraction(start_time, 0)
        ws["E2"].number_format = "hh:mm"
        ws["H2"] = survey.get("date", "")
        ws["B3"] = survey.get("site", "")
        ws["B4"] = section_distance_m
        for row in range(7, min(ws.max_row, 106) + 1):
            for column in range(1, 5):
                ws.cell(row, column).value = None
        for index, item in enumerate(section_speeds[:100], start=7):
            ws.cell(index, 1, item["vehicle_type"])
            ws.cell(index, 2, f"轨迹-{int(item['track_id']):05d}")
            ws.cell(index, 3, _day_fraction(start_time, float(item["start_second"])))
            ws.cell(index, 4, _day_fraction(start_time, float(item["end_second"])))
            ws.cell(index, 3).number_format = "hh:mm:ss.00"
            ws.cell(index, 4).number_format = "hh:mm:ss.00"


def _fill_density_sheet(
    wb: Workbook,
    samples: list[dict[str, Any]],
    length_m: float,
    start_time: time | None,
    survey: dict[str, Any],
) -> None:
    if "密度照相记录" not in wb.sheetnames or length_m <= 0:
        return
    ws = wb["密度照相记录"]
    ws["A1"] = "路段交通密度调查记录表（视频截帧法）"
    ws["B2"] = survey.get("site", "")
    ws["E2"] = f"{survey.get('positive_direction', '方向一')} / {survey.get('negative_direction', '方向二')}"
    ws["B3"] = f"观测区长度 {length_m:.1f} 米"
    ws["E3"] = "上传视频截帧"
    ws["B4"] = _day_fraction(start_time, 0)
    ws["B4"].number_format = "hh:mm"
    for row in range(7, min(ws.max_row, 36) + 1):
        for column in range(2, 6):
            ws.cell(row, column).value = None
    for index, sample in enumerate(samples[:30], start=7):
        elapsed = float(sample["second"])
        ws.cell(index, 2, _day_fraction(start_time, elapsed))
        ws.cell(index, 2).number_format = "hh:mm:ss"
        ws.cell(index, 3, length_m)
        ws.cell(index, 4, int(sample["vehicle_count"]))
        # Repair the source template's circular/wrong-column formula in the output copy.
        ws.cell(index, 5, f'=IFERROR(D{index}/C{index}*1000,"")')


def _fill_capacity_sheet(
    wb: Workbook,
    analysis: dict[str, Any],
    start_time: time | None,
    saturated: bool,
    capacity_direction: str,
    survey: dict[str, Any],
    spot_distance_m: float,
) -> None:
    raw_name = "车头时距原始记录"
    if raw_name not in wb.sheetnames:
        return
    ws = wb[raw_name]
    ws["B2"] = survey.get("site", "")
    ws["D2"] = survey.get("date", "")
    for row in range(5, min(ws.max_row, 104) + 1):
        for column in (2, 3, 5, 6):
            ws.cell(row, column).value = None
    events = [event for event in analysis.get("b_events", []) if event.get("direction") == capacity_direction][:100]
    for index, event in enumerate(events, start=5):
        ws.cell(index, 1, index - 4)
        ws.cell(index, 2, event.get("vehicle_type", "其他"))
        ws.cell(index, 3, _day_fraction(start_time, float(event["second"])))
        ws.cell(index, 3).number_format = "hh:mm:ss.00"
        ws.cell(index, 5, "是" if saturated else "否")

    layout_name = "调查布设与车速测定"
    if layout_name in wb.sheetnames:
        layout = wb[layout_name]
        layout["B2"] = survey.get("site", "")
        layout["D2"] = survey.get("date", "")
        layout["F2"] = f"{survey.get('start_time', start_time) or ''}—{survey.get('end_time', '')}"
        direction_label = survey.get("positive_direction", "方向一") if capacity_direction == "正向" else survey.get("negative_direction", "方向二")
        layout["B3"] = direction_label
        layout["D3"] = spot_distance_m
        spot_samples = [
            item for item in analysis.get("speeds", [])
            if item.get("pair_id") == "spot" and item.get("direction") == capacity_direction
        ]
        if spot_samples:
            first = min(spot_samples, key=lambda item: item["start_second"])
            layout["A5"] = _day_fraction(start_time, float(first["start_second"]))
            layout["B5"] = _day_fraction(start_time, float(first["end_second"]))
            layout["A5"].number_format = "hh:mm:ss.00"
            layout["B5"].number_format = "hh:mm:ss.00"
    if "车型统计与通行能力" not in wb.sheetnames:
        return
    calc = wb["车型统计与通行能力"]
    calc["B8"] = ""
    calc["B9"] = ""
    if not saturated:
        calc["A11"] = "未确认饱和放行，本表只记录车头时距，不将其解释为通行能力。"
        return
    by_class: dict[str, list[float]] = defaultdict(list)
    selected_headways = [
        item for item in analysis.get("headways", [])
        if item.get("direction") == capacity_direction
    ]
    for item in selected_headways:
        current = item.get("vehicle_type", "其他")
        template_class = {"小汽车": "小", "公交车": "大", "货车": "大"}.get(current)
        if template_class:
            by_class[template_class].append(float(item["headway_seconds"]))
    for row, template_class in ((3, "大"), (4, "中"), (5, "小")):
        values = by_class.get(template_class, [])
        calc.cell(row, 2, len(values))
        calc.cell(row, 3, mean(values) if values else "")
        calc.cell(row, 4, stdev(values) if len(values) > 1 else 0 if values else "")
        calc.cell(row, 7, len(values) / max(1, sum(map(len, by_class.values()))))
    all_headways = [float(item["headway_seconds"]) for item in selected_headways]
    if all_headways:
        avg_headway = mean(all_headways)
        calc["B8"] = avg_headway
        calc["B9"] = 3600 / avg_headway
        calc["A11"] = f"{capacity_direction}：按课件 Q=3600/平均饱和车头时距。其他车型未强行归入大/中/小，已纳入总平均车头时距。"
    else:
        calc["A11"] = f"{capacity_direction}方向缺少连续通过样本，无法计算通行能力。"


def _fill_trip_delay(
    wb: Workbook,
    speeds: list[dict[str, Any]],
    start_time: time | None,
    baseline_seconds: float | None,
    survey: dict[str, Any],
    capacity_direction: str,
) -> None:
    if "起点观测记录" not in wb.sheetnames or "终点观测记录" not in wb.sheetnames or "行程延误匹配" not in wb.sheetnames:
        return
    origin = wb["起点观测记录"]
    destination = wb["终点观测记录"]
    match = wb["行程延误匹配"]
    for sheet in (origin, destination):
        for row in range(7, min(sheet.max_row, 106) + 1):
            for column in range(1, 5):
                sheet.cell(row, column).value = None
        sheet["B2"] = survey.get("site", "")
        sheet["E2"] = survey.get("date", "")
    origin["B4"] = _day_fraction(start_time, 0)
    origin["B4"].number_format = "hh:mm"
    end_time = survey.get("end_time")
    destination["B4"] = _day_fraction(end_time, 0) if isinstance(end_time, time) else _day_fraction(start_time, 0)
    destination["B4"].number_format = "hh:mm"
    match["B2"] = survey.get("site", "")
    match["E2"] = survey.get("date", "")
    if baseline_seconds and baseline_seconds > 0:
        match["H3"] = baseline_seconds
        match["H3"].number_format = "0.00"
    section_speeds = [
        item for item in speeds
        if item.get("pair_id") == "section" and item.get("direction") == capacity_direction
    ]
    for index, item in enumerate(section_speeds[:100], start=7):
        pseudo_id = f"轨迹-{int(item['track_id']):05d}"
        start_value = _day_fraction(start_time, float(item["start_second"]))
        end_value = _day_fraction(start_time, float(item["end_second"]))
        for sheet, moment in ((origin, start_value), (destination, end_value)):
            sheet.cell(index, 1, index - 6)
            sheet.cell(index, 2, item["vehicle_type"])
            sheet.cell(index, 3, pseudo_id)
            sheet.cell(index, 4, moment)
            sheet.cell(index, 4).number_format = "hh:mm:ss.00"
        if baseline_seconds is None or baseline_seconds <= 0:
            match.cell(index, 9, "缺少平峰基准；只记录实际行程时间")


def _append_speed_details(
    wb: Workbook,
    speeds: list[dict[str, Any]],
    start_time: time | None,
    survey: dict[str, Any],
) -> None:
    ws = wb.create_sheet("车速明细")
    headers = ["车速类型", "方向", "车型", "临时轨迹编号", "起点时间", "终点时间", "间距（米）", "通过时间（秒）", "车速（km/h）", "复核提示"]
    for col, value in enumerate(headers, start=1):
        cell = ws.cell(1, col, value)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="356A81")
    direction_map = {
        "正向": survey.get("positive_direction", "方向一"),
        "反向": survey.get("negative_direction", "方向二"),
    }
    for row, item in enumerate(speeds, start=2):
        ws.cell(row, 1, "地点车速" if item.get("pair_id") == "spot" else "区间车速")
        ws.cell(row, 2, direction_map.get(item.get("direction", ""), item.get("direction", "")))
        ws.cell(row, 3, item.get("vehicle_type", "其他"))
        ws.cell(row, 4, f"轨迹-{int(item.get('track_id', 0)):05d}")
        ws.cell(row, 5, _day_fraction(start_time, float(item["start_second"])))
        ws.cell(row, 6, _day_fraction(start_time, float(item["end_second"])))
        ws.cell(row, 7, float(item["distance_m"]))
        ws.cell(row, 8, float(item["travel_seconds"]))
        ws.cell(row, 9, float(item["speed_kmh"]))
        ws.cell(row, 10, "待复核" if item.get("low_confidence") else "")
        ws.cell(row, 5).number_format = "hh:mm:ss.00"
        ws.cell(row, 6).number_format = "hh:mm:ss.00"
    for col, width in enumerate([14, 18, 14, 18, 18, 18, 14, 18, 16, 14], start=1):
        ws.column_dimensions[get_column_letter(col)].width = width
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:J{max(1, len(speeds) + 1)}"


def _append_extended_volume(wb: Workbook, events: list[dict[str, Any]], start_time: time | None, duration: float, supplement: bool, survey: dict[str, Any]) -> None:
    if duration <= 0 or (duration <= 25 * 60 and not supplement):
        return
    ws = wb.create_sheet("交通量补充明细")
    headers = ["实测时间段", "方向", "车型", "实测车辆数", "记录类型", "说明"]
    for col, value in enumerate(headers, start=1):
        cell = ws.cell(1, col, value)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="356A81")
    bins: dict[tuple[int, str, str], int] = defaultdict(int)
    for event in events:
        direction = _road_direction(event, survey)
        bins[(int(float(event.get("second", 0)) // 300), direction, event.get("vehicle_type", "其他"))] += 1
    interval_count = ceil(duration / 300)
    row = 2
    for interval in range(interval_count):
        label = _time_range(start_time, interval * 300, 300)
        for direction in (survey.get("positive_direction", "方向一"), survey.get("negative_direction", "方向二")):
            for vehicle_class in CLASS_ORDER:
                count = bins.get((interval, direction, vehicle_class), 0)
                ws.cell(row, 1, label)
                ws.cell(row, 2, direction)
                ws.cell(row, 3, vehicle_class)
                ws.cell(row, 4, count)
                ws.cell(row, 5, "视频实测")
                ws.cell(row, 6, "最后一段可能不足5分钟" if interval == interval_count - 1 and duration % 300 else "")
                row += 1
    row += 2
    summary_headers = ["统计方向", "车型", "实测合计", "扩样系数", "小时交通量估算", "结果类型"]
    for col, value in enumerate(summary_headers, start=1):
        cell = ws.cell(row, col, value)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="356A81")
    row += 1
    factor = 3600 / duration if supplement and 600 <= duration < 3600 else None
    for direction in (survey.get("positive_direction", "方向一"), survey.get("negative_direction", "方向二")):
        for vehicle_class in CLASS_ORDER:
            total = sum(bins.get((interval, direction, vehicle_class), 0) for interval in range(interval_count))
            ws.cell(row, 1, direction)
            ws.cell(row, 2, vehicle_class)
            ws.cell(row, 3, total)
            ws.cell(row, 4, round(factor, 4) if factor else "")
            ws.cell(row, 5, round(total * factor, 2) if factor else (total if duration >= 3600 else ""))
            ws.cell(row, 6, "估算" if factor else ("实测满1小时" if duration >= 3600 else "未扩样"))
            row += 1
    if factor:
        note = "小时交通量估算=本片段实测合计×3600/片段秒数；假设调查期间流率稳定，属于估算，不代表完整1小时实测。"
    elif supplement and duration < 600:
        note = "视频不足10分钟，未进行小时扩样；本页分时数均为视频实测。"
    else:
        note = "小时交通量估算仅在本片段达到完整1小时后显示；本页分时数均为视频实测。"
    ws.cell(row + 1, 1, note)
    ws.merge_cells(start_row=row + 1, start_column=1, end_row=row + 1, end_column=6)
    ws.cell(row + 1, 1).alignment = Alignment(wrap_text=True, vertical="top")
    for col, width in enumerate([24, 14, 14, 16, 14, 14], start=1):
        ws.column_dimensions[get_column_letter(col)].width = width
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:F{max(1, row - 1)}"


def create_filled_workbook(
    kind: str,
    survey: dict[str, Any],
    analysis: dict[str, Any],
    supplement: bool,
    density_length_m: float = 0,
    saturated_flow_confirmed: bool = False,
    capacity_direction: str = "正向",
    spot_distance_m: float = 20,
    section_distance_m: float = 100,
    free_flow_baseline_seconds: float | None = None,
) -> bytes:
    """Return a single .xlsx containing the relevant supplied template sheets."""
    wb = _new_template_book(kind)
    _summary_sheet(
        wb,
        kind,
        survey,
        analysis,
        supplement,
        density_length_m,
        saturated_flow_confirmed,
        capacity_direction,
        free_flow_baseline_seconds,
    )
    _add_review_sheet(wb, analysis.get("events", []), survey.get("start_time"), 5)

    if kind in ("major_intersection", "minor_intersection"):
        _fill_intersection_volume(
            wb,
            analysis.get("events", []),
            survey.get("start_time"),
            float(analysis.get("duration_seconds", 0)),
            kind,
            survey,
        )
    else:
        if kind == "minor_road":
            _append_lane_volume(
                wb,
                analysis.get("events", []),
                analysis.get("count_lines", []),
                survey.get("start_time"),
                float(analysis.get("duration_seconds", 0)),
                survey,
            )
        _fill_road_volume(
            wb,
            analysis.get("events", []),
            survey.get("start_time"),
            float(analysis.get("duration_seconds", 0)),
            kind,
            survey,
        )
        _fill_speed_sheets(
            wb,
            analysis.get("speeds", []),
            survey.get("start_time"),
            survey,
            spot_distance_m,
            section_distance_m,
        )
        _append_speed_details(wb, analysis.get("speeds", []), survey.get("start_time"), survey)
        _fill_density_sheet(
            wb,
            analysis.get("density_samples", []),
            density_length_m,
            survey.get("start_time"),
            survey,
        )
        _fill_capacity_sheet(
            wb,
            analysis,
            survey.get("start_time"),
            saturated_flow_confirmed,
            capacity_direction,
            survey,
            spot_distance_m,
        )
        _fill_trip_delay(
            wb,
            analysis.get("speeds", []),
            survey.get("start_time"),
            free_flow_baseline_seconds,
            survey,
            capacity_direction,
        )
        _append_extended_volume(
            wb,
            analysis.get("events", []),
            survey.get("start_time"),
            float(analysis.get("duration_seconds", 0)),
            supplement and kind == "major_road",
            survey,
        )

    # Ask Excel to recalculate formulas when the user opens the workbook.
    if hasattr(wb, "calculation"):
        wb.calculation.fullCalcOnLoad = True
        wb.calculation.forceFullCalc = True
        wb.calculation.calcMode = "auto"
    output = BytesIO()
    wb.save(output)
    return output.getvalue()

