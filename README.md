---
title: 道路交通视频调查
emoji: 🚦
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
license: agpl-3.0
---

# 道路交通视频调查

用于从固定机位交通视频中识别车辆轨迹、统计计数线通过量、估算车速，并把结果写入用户提供的交通调查 Excel 模板。

## 当前功能

- 主要交叉口、次要交叉口、主要路段、次要路段四种调查流程。
- 上传后读取视频实际时长，再选择“只导出识别结果”或“按规则补缺”。
- YOLO26 识别小汽车、公交车、货车和其他车辆；ByteTrack 或 BoT-SORT 关联跨帧轨迹。
- 交叉口可设置进口方向/转向计数线；路段可设置交通量计数线、地点车速线、区间车速线和密度区域。
- 次要路段按10分钟调查，逐条车道设置计数线，导出方向、车道和车型分表；主要类型最多分析60分钟。
- 对车型、方向、进口道、转向提供人工复核表；低检测分数、类别不一致或轨迹过短的记录标记待复核。
- 下载单个 `.xlsx` 工作簿，里面包含对应模板、识别汇总和复核明细。
- 主要路段至少有10分钟实测时，才可按 `3600 / 实测秒数` 对交通量扩样；扩样结果标“估算”。不足10分钟不扩样，也不把该系数套用到速度、延误、密度或通行能力。
- 用户提供的路段通行能力课件公式 `Q = 3600 / 平均饱和车头时距` 已纳入；只有确认样本为连续饱和放行时才计算。
- 主路段的通行能力和行程延误按用户选择的调查方向分别计算；车速明细保留车型、方向和临时轨迹编号。
- 交叉口延误与信号通行能力在缺少课件公式、停驶判据和信号参数时会留空并标注原因。
- 单文件上传上限为 1,500 MB。视频以分块方式写入临时文件，避免在 Python 代码中额外复制整段视频；识别完成后删除临时视频并重置上传控件。

## 本地运行

需要 Python 3.11 或更新版本。首次识别时会从模型仓库下载 YOLO26 权重，因此首次启动识别需要网络访问。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## 从 GitHub 部署

代码仓库保存源代码和模板；视频识别必须运行在 Python 后端，不能只用 GitHub Pages。

1. 把此项目推送到一个 GitHub 仓库。
2. 在 Streamlit Community Cloud 或具备 Python 运行环境的服务上选择该仓库。
3. 将入口文件设为 `streamlit_app.py`，依赖文件设为 `requirements.txt`。
4. 发布前确认实例的内存、运行时长和 CPU/GPU 配额能处理预期的视频长度；长视频建议使用 GPU 后端。

## Hugging Face Spaces 试用部署

项目已包含供 Spaces 使用的 `Dockerfile`，入口运行在 7860 端口。创建 Space 时选择 **Docker SDK**；内置 Streamlit SDK 已弃用。试用可先选 CPU Basic，约 2 vCPU、16 GB RAM 和 50 GB 非持久磁盘；CPU 推理长视频会比较慢，Space 重启后临时文件会消失。

创建 Space 后，将项目推送到它的仓库：

```bash
git clone https://github.com/likehuan172-ops/traffic-survey-platform.git
cd traffic-survey-platform
git remote add hf https://huggingface.co/spaces/<你的HF用户名>/<Space名称>
git push hf main
```

推送时按 Hugging Face 提示认证；请勿把访问令牌写进仓库文件。Space 的 README 元数据已设为 Docker SDK 和 7860 端口，上传上限为 1,500 MB。

## 数据要求与边界

- 摄像机应固定；计数线、距离和密度范围由使用者根据实测现场标定。输入坐标使用画面宽、高的百分比。
- 交叉口控制延误需要课程指定公式和停驶样本；交叉口通行能力还需要信号周期、有效绿灯和有效饱和周期数据。未提供时结果留空。
- 路段行程延误需要同一路段的平峰基准时间；缺少基准时不推测。
- 车辆检测分数不是统计准确率。摄像角度、遮挡、夜间、天气和车型口径都会影响结果；低置信记录需要人工核验。
- Streamlit 上传数据在服务端内存中暂存。大约 1.2 GB 的视频会占用云端内存；Hugging Face CPU Basic 的资源余量适合试用，但 CPU 推理会比较慢。识别成功后，程序会删除临时视频并重置上传控件；导出的 Excel 会保留在会话中供下载。
- 模板中的路段密度公式在输出副本中修正为 `车辆数 / 区间长度 × 1000`；原始模板不会被改写。

## 许可证

项目使用 Ultralytics YOLO 及其模型，源代码按 AGPL-3.0 发布。Ultralytics 的许可说明要求 AGPL 使用者公开完整对应源代码；若不接受这一要求，应在部署前替换为 Apache-2.0 许可的检测模型并重新评估模型精度。

模型许可说明：[Ultralytics license](https://www.ultralytics.com/license)。

