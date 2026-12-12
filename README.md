# vision-toolkit

轻量 Windows 视觉工具包：**屏幕采集 + 分层窗口绘制 + ONNX 目标检测解码 + 多目标跟踪**。

只做底层技术组件，不含任何业务逻辑 —— 适合做监控看板、桌面标注工具、屏幕分析、游戏自动化研究等场景。

## 组件

| 模块 | 作用 | 依赖 |
|---|---|---|
| `capture.py` | 屏幕采集：优先 DXGI（dxcam），失败退回 GDI；统一输出 BGR ndarray | numpy（可选 dxcam） |
| `overlay.py` | 分层透明窗口：画框、线、圆、文字；支持置顶、点击穿透、录屏隐藏 | ctypes（零第三方依赖） |
| `models.py` | ONNX 目标检测解码：自动识别 YOLOv5 / YOLOv8 / YOLOv8-DFL 三种输出布局，含 letterbox、NMS、fp16 输入 | onnxruntime、numpy、Pillow |
| `tracker.py` | 多目标跟踪：IoU + 速度预测匹配，稳定 ID、去抖 | numpy |

## 安装

```bash
pip install numpy pillow onnxruntime-directml   # Windows 推荐 DirectML
pip install dxcam                                # 可选，DXGI 采集快 4 倍
```

或者：

```bash
pip install -r requirements.txt
```

## 快速上手

### 1. 采集 + 叠加层

```python
from vision_toolkit.capture import Grabber
from vision_toolkit.overlay import Overlay, rgb

grab = Grabber()                       # 主屏
frame = grab.grab()                    # BGR ndarray
l, t, w, h = grab.region

ov = Overlay(grab.region)              # 透明置顶窗口
ov.begin()
ov.outline(100, 100, 300, 400, rgb(0, 0, 255), 2)
ov.text(100, 80, "hello", rgb(255, 255, 255))
ov.present()
```

### 2. ONNX 检测

```python
from vision_toolkit.models import YoloModel

model = YoloModel("yolov8n.onnx", conf=0.25)
det = model.infer(frame)               # det.xyxy / det.conf / det.cls
for box, score, cls in zip(det.xyxy, det.conf, det.cls):
    print(model.label(cls), box.round(1).tolist(), round(float(score), 3))
```

### 3. 跟踪

```python
from vision_toolkit.tracker import Tracker
import time

tracker = Tracker(hold_s=1.0)
tracks = tracker.update(det.xyxy, det.conf, det.cls, heads_empty, time.perf_counter())
for tr in tracks:
    print(tr.id, tr.body, tr.vel)      # 稳定 ID + 速度
```

完整示例见 `examples/`。

## 设计说明

- **零依赖的叠加层**：只用 ctypes 调 GDI，不需要 PyQt / tkinter，启动快、体积小。
- **三种 YOLO 布局自动识别**：按输出张量形状推断 `v5`（4+1+nc）、`v8`（4+nc）、`v8-DFL`（64+nc），无需改代码换模型。
- **按时间而非帧数保持**：跟踪的 hold 基于秒，帧率变化时行为稳定。
- **速度预测匹配**：快速移动时 IoU 会瞬间归零，用速度外推的中心距续上轨迹，ID 不乱跳。

## 已知限制

- 仅支持 Windows（GDI/DXGI 与 Win32 窗口 API）
- `overlay.hide_capture` 需要 Windows 10 2004+
- 模型解码支持单 batch、静态输入尺寸

## License

MIT
