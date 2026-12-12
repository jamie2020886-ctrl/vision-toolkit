"""轻量跟踪：给每个目标一个稳定 ID + 速度估计，供自瞄做提前量与去抖。"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def pair_head_body(bodies: np.ndarray, heads: np.ndarray) -> list[int | None]:
    """每个 body 配一个 head：头中心落在身体上半部、且面积明显更小。"""
    out: list[int | None] = []
    for b in bodies:
        best, best_d = None, 1e9
        bw, bh = b[2] - b[0], b[3] - b[1]
        for i, h in enumerate(heads):
            hx, hy = (h[0] + h[2]) / 2, (h[1] + h[3]) / 2
            inside = b[0] - 0.1 * bw <= hx <= b[2] + 0.1 * bw and b[1] - 0.25 * bh <= hy <= b[1] + 0.65 * bh
            small = (h[2] - h[0]) * (h[3] - h[1]) < 0.7 * bw * bh
            if inside and small:
                d = abs(hy - (b[1] + 0.22 * bh))
                if d < best_d:
                    best, best_d = i, d
        out.append(best)
    return out


@dataclass
class Track:
    id: int
    body: np.ndarray
    cls: int
    conf: float
    head: np.ndarray | None = None
    age: int = 0
    hits: int = 1
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2, np.float32))
    last_t: float = 0.0
    mate: bool = False      # 队友（三分类 mate 类 / 头顶蓝白标）
    dist: float = 0.0       # 平滑距离（米）

    @property
    def point(self) -> np.ndarray:
        """瞄准点：有头锁头（头中心），否则身体上沿中点。"""
        if self.head is not None:
            return np.array([(self.head[0] + self.head[2]) / 2, (self.head[1] + self.head[3]) / 2], np.float32)
        return np.array([(self.body[0] + self.body[2]) / 2, self.body[1] + 0.12 * (self.body[3] - self.body[1])], np.float32)

    @property
    def center(self) -> np.ndarray:
        return np.array([(self.body[0] + self.body[2]) / 2, (self.body[1] + self.body[3]) / 2], np.float32)

    def size(self) -> float:
        return float((self.body[2] - self.body[0]) * (self.body[3] - self.body[1]))


class Tracker:
    def __init__(self, iou_thr: float = 0.25, max_age: int = 9999, hold_s: float = 2.0,
                 box_smooth: float = 0.45):
        self.iou_thr = iou_thr
        self.max_age = max_age
        # 按秒保持：检测断掉后框继续显示这么久（帧数在不同帧率下不可靠）
        self.hold_s = float(hold_s)
        self.box_smooth = float(box_smooth)   # 框平滑：越大越稳、越滞后
        self._now = 0.0
        self.tracks: list[Track] = []
        self._next_id = 1

    def _match_score(self, tr: "Track", box: np.ndarray, now: float = 0.0) -> float:
        """IoU 或中心距（取更好的一路）：快速横移时 IoU 会瞬间归零，只靠 IoU 会不停换 ID。"""
        v = _iou(tr.body, box)
        bsz = max(tr.body[2] - tr.body[0], tr.body[3] - tr.body[1], 8.0)
        # 用"按速度外推到当前时刻"的位置去比，高速横移时 IoU 会归零，靠这个续上
        dtx = min(max(now - tr.last_t, 0.0), 0.2) if now else 0.0
        shift = tr.vel * dtx
        ref_cx = (tr.body[0] + tr.body[2]) / 2 + float(shift[0])
        ref_cy = (tr.body[1] + tr.body[3]) / 2 + float(shift[1])
        d = float(np.linalg.norm(((box[0] + box[2]) / 2 - ref_cx,
                                  (box[1] + box[3]) / 2 - ref_cy)))
        near = max(0.0, 1.0 - d / (2.2 * bsz))
        return max(v, near * 0.99)

    def update(self, bodies: np.ndarray, confs: np.ndarray, clss: np.ndarray, heads: np.ndarray, now: float) -> list[Track]:
        pairs = pair_head_body(bodies, heads)
        used = set()
        for tr in self.tracks:
            best, best_iou = None, 0.35
            for i, b in enumerate(bodies):
                if i in used or int(clss[i]) != int(tr.cls):
                    continue
                v = self._match_score(tr, b, now)
                if v >= best_iou:
                    best, best_iou = i, v
            if best is not None:
                used.add(best)
                newc = np.array([(bodies[best][0] + bodies[best][2]) / 2, (bodies[best][1] + bodies[best][3]) / 2], np.float32)
                dt = max(now - tr.last_t, 1e-3)
                inst = (newc - tr.center) / dt
                tr.vel = 0.6 * tr.vel + 0.4 * inst
                # 框尺寸/位置平滑：抑制检测抖动，让框看起来"贴"住人而不是来回跳
                w = min(max(self.box_smooth, 0.0), 0.85)
                tr.body = (1.0 - w) * bodies[best] + w * tr.body if tr.hits > 1 else bodies[best]
                tr.conf = float(confs[best])
                hi = pairs[best]
                tr.head = heads[hi] if hi is not None else None
                tr.hits += 1
                tr.age = 0
                tr.last_t = now
            else:
                tr.age += 1
        self.tracks = [t for t in self.tracks if t.age <= self.max_age and (now - t.last_t) <= self.hold_s]
        for i, b in enumerate(bodies):
            if i in used:
                continue
            hi = pairs[i]
            self.tracks.append(
                Track(
                    id=self._next_id,
                    body=b,
                    cls=int(clss[i]),
                    conf=float(confs[i]),
                    head=heads[hi] if hi is not None else None,
                    last_t=now,
                )
            )
            self._next_id += 1
        return sorted(self.tracks, key=lambda t: (t.age, t.id))


def select_target(tracks: list[Track], crosshair: np.ndarray, fov: float, prefer_head: bool = True) -> Track | None:
    """准心附近挑威胁 highest 的一个：距离越近、框越大、置信越高越优先。"""
    best, best_score = None, -1e18
    for tr in tracks:
        if getattr(tr, "mate", False):   # 队友永远不锁
            continue
        p = tr.point if prefer_head else tr.center
        d = float(np.linalg.norm(p - crosshair))
        if d > fov:
            continue
        area_bonus = min(tr.size() / 20000.0, 1.5)
        score = -d / max(fov, 1.0) * 2.0 + area_bonus + tr.conf
        if tr.head is not None:
            score += 0.25
        if score > best_score:
            best, best_score = tr, score
    return best
