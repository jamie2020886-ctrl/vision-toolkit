"""vision_toolkit: 轻量 Windows 屏幕采集 / 叠加层 / ONNX 推理 / 多目标跟踪。

纯技术组件，无业务逻辑：
    capture  —— DXGI 或 GDI 抓屏
    models   —— ONNX 目标检测解码（YOLOv5 / YOLOv8 / YOLOv8-DFL 三种布局）
    tracker  —— IoU + 速度预测的多目标跟踪
    overlay  —— 分层窗口绘制（框、线、文字、圆）
"""
__version__ = "0.1.0"
