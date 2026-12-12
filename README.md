# vision-toolkit

Lightweight Windows vision toolkit: **screen capture + layered overlay drawing + ONNX object-detection decoding + multi-object tracking**.

Pure building blocks, no application logic. Useful for monitoring dashboards, desktop annotation tools, screen analysis pipelines and computer-vision research on Windows.

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![Platform](https://img.shields.io/badge/platform-Windows-lightgrey)
![License](https://img.shields.io/badge/license-MIT-green)

## Modules

| Module | Purpose | Dependencies |
|---|---|---|
| `capture.py` | Screen capture. DXGI (dxcam) when available, falls back to GDI. Returns BGR `ndarray`. | numpy (optional: dxcam) |
| `overlay.py` | Layered transparent topmost window: rectangles, lines, circles, text, click-through, exclusion from screen recording. | ctypes only (no third-party deps) |
| `models.py` | ONNX detection decoding with automatic layout detection: YOLOv5 (`4+1+nc`), YOLOv8 (`4+nc`), YOLOv8-DFL (`64+nc`). Includes letterbox, NMS, fp16 input handling. | onnxruntime, numpy, Pillow |
| `tracker.py` | Multi-object tracking: IoU plus velocity-predicted matching for stable IDs under fast motion. | numpy |
| `winmem/` | User-mode process memory inspection: read/write, module enumeration, pointer chains, wildcard signature scanning. Same category of tool as [pymem](https://github.com/srounet/Pymem). | ctypes only |

## Install

```bash
pip install -r requirements.txt
```

or, for the core only:

```bash
pip install numpy pillow
pip install onnxruntime-directml      # Windows: DirectML backend, no CUDA required
pip install dxcam                     # optional, much faster DXGI capture
```

## Quick start

### Capture + overlay

```python
from vision_toolkit.capture import Grabber
from vision_toolkit.overlay import Overlay, rgb

grab = Grabber()                    # primary display
frame = grab.grab()                 # BGR ndarray

ov = Overlay(grab.region)           # transparent, topmost, click-through
ov.begin()
ov.outline(100, 100, 300, 400, rgb(0, 0, 255), 2)
ov.text(100, 80, "hello", rgb(255, 255, 255))
ov.present()
```

### ONNX detection

```python
from vision_toolkit.models import YoloModel

model = YoloModel("yolov8n.onnx", conf=0.25)
det = model.infer(frame)            # det.xyxy / det.conf / det.cls
for box, score, cls in zip(det.xyxy, det.conf, det.cls):
    print(model.label(cls), box.round(1).tolist(), round(float(score), 3))
```

### Tracking

```python
import time
from vision_toolkit.tracker import Tracker

tracker = Tracker(hold_s=1.0)
tracks = tracker.update(det.xyxy, det.conf, det.cls, heads, time.perf_counter())
for tr in tracks:
    print(tr.id, tr.body, tr.vel)   # stable id + velocity (px/s)
```

Runnable example: [`examples/demo_overlay.py`](examples/demo_overlay.py).


## Process memory inspection

`winmem` is a small, dependency-free wrapper around the Win32 memory APIs for
debugging and reverse-engineering scripts (the same category of tool as
`pymem`). It is **user mode only** — no driver, no kernel component.

```python
from winmem import Process, find_pids

with Process(find_pids("mygame.exe")[0]) as p:
    module = p.module("mygame.exe")
    print(hex(module["base"]), module["size"])

    value = p.i32(module["base"] + 0x12F0A8)     # read a 32-bit field
    obj   = p.ptr(module["base"] + 0x12F0A0)     # follow a pointer
    loc   = p.vec3(obj + 0x150)                  # read three floats

    hits = p.scan("48 8B 05 ?? ?? ?? ?? 48 85 C0")   # wildcard signature

# writing requires opting in explicitly
with Process(pid, write=True) as p:
    p.write(addr, b"\x01\x00\x00\x00")
```

API surface:

| Method | Purpose |
|---|---|
| `read / write` | raw bytes |
| `u8 / i32 / u32 / i64 / f32 / ptr / vec3` | typed reads |
| `chain(base, [offsets])` | follow a pointer chain |
| `modules() / module(name)` | module base and size |
| `regions()` | committed readable regions |
| `scan(pattern, module=...)` | wildcard signature scan |

## Design notes

- **Zero-dependency overlay.** GDI through `ctypes`; no Qt/tkinter, fast startup, small footprint.
- **Three YOLO layouts auto-detected.** The decoder inspects the output tensor shape, so swapping models requires no code change.
- **Time-based retention.** Track hold is measured in seconds, not frames, so behaviour is stable across frame rates.
- **Velocity-predicted association.** When a target moves fast enough that IoU collapses to zero, the tracker matches on the extrapolated centre distance instead, avoiding ID churn.

## Limitations

- Windows only (GDI/DXGI and Win32 window APIs).
- `overlay` requires Windows 10 2004+ for capture exclusion.
- Detection decoding assumes a single batch item and static input shape.

## Testing

```bash
pip install pytest
pytest -q tests
```

## 中文说明

轻量 Windows 视觉工具包：**屏幕采集 + 分层窗口绘制 + ONNX 检测解码 + 多目标跟踪**。

只提供底层组件，不含业务逻辑，可用于监控看板、桌面标注工具、屏幕分析、视觉算法研究等场景。

```python
from vision_toolkit.capture import Grabber
from vision_toolkit.overlay import Overlay, rgb
from vision_toolkit.tracker import Tracker
import time

grab, ov, tracker = Grabber(), None, Tracker(hold_s=1.0)
frame = grab.grab()
```

- `capture`：DXGI 优先，失败退回 GDI，统一输出 BGR
- `overlay`：纯 ctypes 实现的置顶透明层，支持画框/线/圆/文字、点击穿透、录屏隐藏
- `models`：自动识别 YOLOv5 / v8 / v8-DFL 三种输出布局
- `tracker`：IoU + 速度预测，快速移动时 ID 不乱跳
- `winmem`：用户态进程内存读写/模块枚举/指针链/特征码扫描（与 pymem 同类工具，不含任何内核组件）

## License

MIT — see [LICENSE](LICENSE).
