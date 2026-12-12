"""单元测试：跟踪器（纯 numpy，无需模型/显卡）。"""
import time

import numpy as np

from vision_toolkit.tracker import Tracker, pair_head_body, _iou


def box(x, y, w=40, h=80):
    return np.array([x, y, x + w, y + h], np.float32)


def test_iou_basic():
    a = box(0, 0)
    assert _iou(a, a) > 0.99
    assert _iou(a, box(500, 500)) == 0.0


def test_pair_head_body_matches_upper_part():
    bodies = np.array([[100, 100, 140, 220]], np.float32)
    heads = np.array([[112, 104, 128, 124], [10, 10, 20, 20]], np.float32)
    assert pair_head_body(bodies, heads) == [0]


def test_tracker_keeps_id_on_fast_motion():
    tr = Tracker(hold_s=1.0)
    t = 0.0
    for i in range(6):
        x = 100 + i * 100          # 每帧横移 100px，IoU 归零，靠速度预测续上
        d = tr.update(np.array([box(x, 100)], np.float32),
                      np.array([0.9], np.float32),
                      np.array([0], np.int32),
                      np.zeros((0, 4), np.float32), t)
        t += 0.016
    assert len(d) == 1 and d[0].id == 1


def test_tracker_expires_after_hold():
    tr = Tracker(hold_s=0.5)
    tr.update(np.array([box(10, 10)], np.float32), np.array([0.9], np.float32),
              np.array([0], np.int32), np.zeros((0, 4), np.float32), 0.0)
    out = tr.update(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32),
                    np.zeros((0,), np.int32), np.zeros((0, 4), np.float32), 0.2)
    assert len(out) == 1          # 0.2s < 0.5s，还在保持期
    out2 = tr.update(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32),
                     np.zeros((0,), np.int32), np.zeros((0, 4), np.float32), 0.9)
    assert len(out2) == 0         # 超过保持期，丢弃


def test_velocity_estimate_direction():
    tr = Tracker(hold_s=1.0)
    t = 0.0
    for i in range(8):
        tr.update(np.array([box(100 + i * 30, 100)], np.float32),
                  np.array([0.9], np.float32), np.array([0], np.int32),
                  np.zeros((0, 4), np.float32), t)
        t += 0.02
    assert tr.tracks[0].vel[0] > 0
