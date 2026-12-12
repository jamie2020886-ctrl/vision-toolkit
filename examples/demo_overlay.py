"""采集 + 叠加层 + 跟踪的最小示例：在屏幕上画你检测到的所有目标。

    python examples/demo_overlay.py                 # 只画随机框（验证叠加层）
    python examples/demo_overlay.py --model a.onnx  # 用模型真实检测
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

sys.path.insert(0, ".")

from vision_toolkit.capture import Grabber
from vision_toolkit.overlay import Overlay, rgb
from vision_toolkit.tracker import Tracker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="onnx 模型路径（不给就画假框）")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--frames", type=int, default=0, help="跑多少帧后退出（0=一直跑）")
    a = ap.parse_args()

    grab = Grabber()
    ov = Overlay(grab.region)
    tracker = Tracker(hold_s=1.0)
    model = None
    if a.model:
        from vision_toolkit.models import YoloModel

        model = YoloModel(a.model, conf=a.conf)

    n = 0
    t0 = time.perf_counter()
    try:
        while True:
            frame = grab.grab()
            if model is not None:
                det = model.infer(frame)
                boxes, confs, clss = det.xyxy, det.conf, det.cls
            else:
                h, w = frame.shape[:2]
                boxes = np.array([[w * 0.3, h * 0.3, w * 0.6, h * 0.8]], np.float32)
                confs = np.array([1.0], np.float32)
                clss = np.zeros(1, np.int32)

            tracks = tracker.update(boxes, confs, clss, np.zeros((0, 4), np.float32),
                                    time.perf_counter())
            ov.begin()
            for tr in tracks:
                x1, y1, x2, y2 = tr.body
                ov.outline(x1, y1, x2, y2, rgb(0, 200, 255), 2)
                ov.text(x1 + 2, y1 - 16, "#%d %.2f" % (tr.id, tr.conf), rgb(0, 200, 255))
            fps = n / max(time.perf_counter() - t0, 1e-6)
            ov.text(12, 10, "%.1f fps  tracks=%d" % (fps, len(tracks)), rgb(240, 240, 240))
            ov.present()

            n += 1
            if a.frames and n >= a.frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        ov.close()
        grab.close()


if __name__ == "__main__":
    main()
