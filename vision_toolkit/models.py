"""ONNX 推理核心：自动识别 v5 / v8 / v8-DFL 三种输出布局，自带 letterbox 与 NMS。

不依赖 ultralytics / opencv，只用 onnxruntime + numpy + Pillow。
"""
from __future__ import annotations

import ast
import os
import threading
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from PIL import Image

# DirectML 同一设备上并发 Run 会崩（0xC0000005），所有会话共用一把锁
INFER_LOCK = threading.Lock()

PROVIDER_PRIORITY = (
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "DmlExecutionProvider",
    "CPUExecutionProvider",
)

REG_MAX = 16
STRIDES = (8, 16, 32)


# ----------------------------------------------------------------------------
# 数据结构
# ----------------------------------------------------------------------------
@dataclass
class Det:
    """一张图上的全部检测结果，坐标已还原到输入图像（屏幕）像素。"""

    xyxy: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    conf: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))
    cls: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.int32))

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])

    def filter_cls(self, keep: Sequence[int]) -> "Det":
        if len(self) == 0:
            return self
        m = np.isin(self.cls, np.asarray(list(keep), np.int32))
        return Det(self.xyxy[m], self.conf[m], self.cls[m])

    def append(self, other: "Det") -> "Det":
        return Det(
            np.concatenate([self.xyxy, other.xyxy], 0),
            np.concatenate([self.conf, other.conf], 0),
            np.concatenate([self.cls, other.cls], 0),
        )


# ----------------------------------------------------------------------------
# 工具函数
# ----------------------------------------------------------------------------
try:  # cv2 只是加速项，缺了也能跑
    import cv2  # type: ignore

    _HAS_CV2 = True
except Exception:  # noqa: BLE001
    cv2 = None
    _HAS_CV2 = False


def letterbox(img: np.ndarray, new_w: int, new_h: int, color: int = 114):
    """等比缩放 + 居中填充。返回 (图, scale, pad_x, pad_y)。"""
    h, w = img.shape[:2]
    r = min(new_h / h, new_w / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if (nw, nh) != (w, h):
        if _HAS_CV2:
            interp = cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR
            resized = cv2.resize(img, (nw, nh), interpolation=interp)
        else:
            resized = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
    else:
        resized = img
    canvas = np.full((new_h, new_w, 3), color, np.uint8)
    px, py = (new_w - nw) // 2, (new_h - nh) // 2
    canvas[py : py + nh, px : px + nw] = resized
    return canvas, r, px, py


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> np.ndarray:
    """纯 numpy 的类内 NMS，返回保留索引。"""
    if boxes.shape[0] == 0:
        return np.zeros((0,), np.int64)
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return np.asarray(keep, np.int64)


def _parse_names(meta: dict) -> dict[int, str]:
    raw = meta.get("names") or meta.get("classes") or ""
    try:
        val = ast.literal_eval(raw) if isinstance(raw, str) else raw
        if isinstance(val, dict):
            return {int(k): str(v) for k, v in val.items()}
        if isinstance(val, (list, tuple)):
            return {i: str(v) for i, v in enumerate(val)}
    except Exception:
        pass
    return {}


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


# ----------------------------------------------------------------------------
# 模型封装
# ----------------------------------------------------------------------------
class YoloModel:
    """一个 onnx 文件 = 一个检测器。自动适配三类输出格式。"""

    def __init__(
        self,
        path: str,
        providers: Optional[Sequence[str]] = None,
        conf: float = 0.25,
        iou: float = 0.45,
        max_det: int = 64,
        imgsz: Optional[int] = None,
    ) -> None:
        import onnxruntime as ort

        self.path = path
        self.conf, self.iou, self.max_det = conf, iou, max_det
        self.name = os.path.basename(path)

        avail = ort.get_available_providers()
        want = [p for p in (providers or PROVIDER_PRIORITY) if p in avail]
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 0
        if "TensorrtExecutionProvider" in want:
            opts.enable_mem_pattern = False
        self.session = ort.InferenceSession(path, sess_options=opts, providers=want or avail)
        self.providers = self.session.get_providers()

        inp = self.session.get_inputs()[0]
        self.in_name = inp.name
        self.in_dtype = np.float16 if "float16" in inp.type else np.float32
        shape = list(inp.shape)
        self.dyn = any(isinstance(d, str) for d in shape[2:])
        hs = imgsz or 640
        self.in_h = shape[2] if isinstance(shape[2], int) else hs
        self.in_w = shape[3] if isinstance(shape[3], int) else hs

        meta = dict(self.session.get_modelmeta().custom_metadata_map or {})
        self.names = _parse_names(meta)
        self.meta = meta
        # v5 的 anchor 网格 cache：(grid_x, grid_y, stride_per_anchor)
        self._grid: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.kind = "?"  # 首次推理时确定

    # -- 元信息 --------------------------------------------------------------
    @property
    def nc(self) -> int:
        return len(self.names) if self.names else 0

    def label(self, cls_id: int) -> str:
        return self.names.get(int(cls_id), str(int(cls_id)))

    def info(self) -> dict:
        return {
            "model": self.name,
            "input": f"{self.in_h}x{self.in_w}",
            "dtype": np.dtype(self.in_dtype).name,
            "dynamic": self.dyn,
            "classes": self.names or "(metadata 无类名)",
            "providers": ",".join(p.replace("ExecutionProvider", "") for p in self.providers),
            "kind": self.kind,
        }

    # -- 前向 ----------------------------------------------------------------
    def _preprocess(self, img_rgb: np.ndarray):
        lb, scale, px, py = letterbox(img_rgb, self.in_w, self.in_h)
        # 归一化与精度无关：fp16 模型同样要 [0,1]，否则 0~255 在 fp16 里直接溢出成 inf
        scale_f = 1.0 / 255.0
        if _HAS_CV2:
            # NCHW + BGR + 归一化一步到位
            # 采集层统一给 BGR，所以这里不再 swapRB（省一次整图重排）
            x = cv2.dnn.blobFromImage(
                lb, scale_f, (self.in_w, self.in_h), (0, 0, 0), swapRB=False, crop=False
            )
        else:
            x = lb.transpose(2, 0, 1)[None].astype(np.float32) * scale_f
            x = np.ascontiguousarray(x)
        if self.in_dtype is np.float16:
            x = x.astype(np.float16)
        return x, scale, px, py

    def _raw(self, x: np.ndarray) -> np.ndarray:
        with INFER_LOCK:          # 串行化：主线程(队友模型) 与 推理线程 不能同时跑 DML
            outs = self.session.run(None, {self.in_name: x})
        # 取主输出：优先名字含 output 的张量，其次最长的那条
        names = [o.name for o in self.session.get_outputs()]
        idx = 0
        for i, n in enumerate(names):
            if n in ("output", "output0", "preds", "detect_out"):
                idx = i
                break
        return np.asarray(outs[idx])

    def infer_raw(self, x: np.ndarray):
        return self._raw(x)

    def infer(self, img_rgb: np.ndarray) -> Det:
        x, scale, px, py = self._preprocess(img_rgb)
        return self.postprocess(self._raw(x), scale, px, py)

    # -- 解码 ----------------------------------------------------------------
    def _grids(self, h: int, w: int):
        key = (h, w)
        if key not in self._grid:
            gx, gy, st = [], [], []
            for s in STRIDES:
                ny, nx = h // s, w // s
                y, xx = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
                gx.append(xx.reshape(-1).astype(np.float32))
                gy.append(y.reshape(-1).astype(np.float32))
                st.append(np.full(nx * ny, float(s), np.float32))
            self._grid[key] = (
                np.concatenate(gx),
                np.concatenate(gy),
                np.concatenate(st),
            )
        return self._grid[key]

    def _layout(self, c: int) -> str:
        """判定通道布局：v5(4+1+nc) / v8(4+nc) / dfl(64+nc)。"""
        if self.nc:
            if c == 5 + self.nc:
                return "v5"
            if c == 4 + self.nc:
                return "v8"
            if c == 4 * REG_MAX + self.nc:
                return "dfl"
        # metadata 缺类名时按容量猜
        if c - 5 in (1, 2, 3, 4, 8, 10):
            return "v5"
        if c - 4 * REG_MAX in (1, 2, 3, 4, 8, 10):
            return "dfl"
        if c - 4 in (1, 2, 3, 4, 8, 10):
            return "v8"
        return "v5"

    def postprocess(self, raw: np.ndarray, scale: float, pad_x: int, pad_y: int) -> Det:
        arr = np.asarray(raw)
        if arr.ndim == 5:
            # 少数导出只吐原始网格 (1,na,ny,nx,5+nc)，没有 anchor 配置就无法还原坐标
            raise ValueError(
                "该模型输出为原始特征网格（%s），缺少 anchor 配置，改用其它同档模型" % (arr.shape,)
            )
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2:
            return Det()
        if arr.shape[0] < arr.shape[1]:  # (C, N) → (N, C)
            arr = arr.T
        arr = arr.astype(np.float32, copy=False)
        n, c = arr.shape
        kind = self._layout(c)
        self.kind = kind

        if kind == "dfl":
            reg = arr[:, : 4 * REG_MAX].reshape(n, 4, REG_MAX)
            dist = (_softmax(reg, -1) * np.arange(REG_MAX, dtype=np.float32)).sum(-1)
            gx, gy, st = self._grids(self.in_h, self.in_w)
            if gx.shape[0] != n:  # 网格与输出对不上，退回 v5 布局重解
                kind = "v5"
            else:
                cx0 = (gx + 0.5) * st
                cy0 = (gy + 0.5) * st
                boxes = np.stack(
                    [
                        cx0 - dist[:, 0] * st,
                        cy0 - dist[:, 1] * st,
                        cx0 + dist[:, 2] * st,
                        cy0 + dist[:, 3] * st,
                    ],
                    1,
                )
                scores = arr[:, 4 * REG_MAX :]

        if kind == "v5":
            obj = arr[:, 4]
            scores = arr[:, 5:] * obj[:, None]
            cx, cy, w, h = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
            boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        elif kind == "v8":
            scores = arr[:, 4:]
            cx, cy, w, h = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
            boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)

        # 反 letterbox：letterbox 空间 → 原图/屏幕像素
        s = max(scale, 1e-6)
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / s
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / s

        conf = scores.max(1)
        cls = scores.argmax(1).astype(np.int32)
        keep = conf >= self.conf
        boxes, conf, cls = boxes[keep], conf[keep], cls[keep]
        if boxes.shape[0] == 0:
            return Det()

        # 类内 NMS
        out_idx = []
        for cid in np.unique(cls):
            idx = np.nonzero(cls == cid)[0]
            out_idx.append(idx[nms(boxes[idx], conf[idx], self.iou)])
        sel = np.concatenate(out_idx) if out_idx else np.zeros((0,), np.int64)
        sel = sel[np.argsort(conf[sel])[::-1][: self.max_det]]

        xyxy = boxes[sel]
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, None)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, None)
        return Det(xyxy.astype(np.float32), conf[sel].astype(np.float32), cls[sel])


def list_models(root: str) -> list[str]:
    return sorted(
        os.path.join(root, f) for f in os.listdir(root) if f.lower().endswith(".onnx")
    )
