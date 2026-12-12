"""屏幕采集：默认 GDI BitBlt（零依赖），有 dxcam 时走 DXGI 桌面复制（更快）。"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt

import numpy as np

user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)

SRCCOPY = 0x00CC0020
DIB_RGB_COLORS = 0
CAPTUREBLT = 0x40000000


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wt.DWORD),
        ("biWidth", wt.LONG),
        ("biHeight", wt.LONG),
        ("biPlanes", wt.WORD),
        ("biBitCount", wt.WORD),
        ("biCompression", wt.DWORD),
        ("biSizeImage", wt.DWORD),
        ("biXPelsPerMeter", wt.LONG),
        ("biYPelsPerMeter", wt.LONG),
        ("biClrUsed", wt.DWORD),
        ("biClrImportant", wt.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wt.DWORD * 3)]


# --- 原型声明：64 位下句柄不声明就会被截断成 int，直接访问冲突 ---------------
user32.GetDC.restype = wt.HDC
user32.GetDC.argtypes = [wt.HWND]
user32.ReleaseDC.argtypes = [wt.HWND, wt.HDC]
gdi32.CreateCompatibleDC.restype = wt.HDC
gdi32.CreateCompatibleDC.argtypes = [wt.HDC]
gdi32.CreateDIBSection.restype = wt.HBITMAP
gdi32.CreateDIBSection.argtypes = [
    wt.HDC,
    ctypes.POINTER(BITMAPINFO),
    wt.UINT,
    ctypes.POINTER(ctypes.c_void_p),
    wt.HANDLE,
    wt.DWORD,
]
gdi32.SelectObject.restype = wt.HGDIOBJ
gdi32.SelectObject.argtypes = [wt.HDC, wt.HGDIOBJ]
gdi32.DeleteObject.argtypes = [wt.HGDIOBJ]
gdi32.DeleteDC.argtypes = [wt.HDC]
gdi32.BitBlt.argtypes = [wt.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                         wt.HDC, ctypes.c_int, ctypes.c_int, wt.DWORD]


def primary_size() -> tuple[int, int]:
    return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)


WNDENUMPROC = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)


PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.OpenProcess.restype = wt.HANDLE
kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
kernel32.QueryFullProcessImageNameW.argtypes = [wt.HANDLE, wt.DWORD, wt.LPWSTR, ctypes.POINTER(wt.DWORD)]
kernel32.CloseHandle.argtypes = [wt.HANDLE]
user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]

GAME_EXES = ("tslgame.exe", "tslgame_be.exe", "pubg.exe", "tslgame_launcher.exe")
GAME_CLASSES = ("unrealwindow", "tslgame")


def _exe_name(hwnd: int) -> str:
    pid = wt.DWORD(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if not pid.value:
        return ""
    h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not h:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wt.DWORD(1024)
        if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            return buf.value.rsplit("\\", 1)[-1].lower()
        return ""
    finally:
        kernel32.CloseHandle(h)


def find_game_window(probe_process: bool = False):
    """按进程名 / 窗口类名找 PUBG 窗口，返回 (hwnd, (l, t, w, h))。找不到返回 None。

    只认 TslGame.exe 这类进程名和 UnrealWindow 类名，不用标题模糊匹配，
    否则浏览器标签里带 "PUBG" 的窗口会被误抓。
    """
    hits: list[int] = []

    def cb(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        cls = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, cls, 256)
        by_class = cls.value.lower() in GAME_CLASSES
        # 进程名探测要 OpenProcess 游戏进程，会留下句柄访问痕迹 —— 默认关闭
        if not by_class and (not probe_process or _exe_name(hwnd) not in GAME_EXES):
            return True
        r = wt.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(r))
        if r.right - r.left > 320 and r.bottom - r.top > 240:
            hits.append(hwnd)
        return True

    user32.EnumWindows(WNDENUMPROC(cb), 0)
    if not hits:
        return None
    hwnd = hits[0]
    r = wt.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(r))
    pt = wt.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    return hwnd, (pt.x, pt.y, r.right - r.left, r.bottom - r.top)


def is_foreground(hwnd: int) -> bool:
    """游戏窗口是否在前台——前台不是游戏时一律不锁不点。"""
    return user32.GetForegroundWindow() == hwnd


def window_title(hwnd: int) -> str:
    n = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


class Grabber:
    """region = (left, top, width, height)；None 表示整个主屏。"""

    def __init__(self, region=None, backend: str = "auto", capture_layered: bool = False):
        self.cam = None

        # 打包版里 comtypes/DXGI 容易在冻结环境崩（access violation），默认退回 GDI
        want_dxgi = backend in ("dxgi", "auto")
        if want_dxgi:
            try:
                import dxcam  # type: ignore

                self.cam = dxcam.create(output_color="BGR")  # 与 GDI 路径统一成 BGR，免得每帧翻通道
            except Exception:
                self.cam = None
        self._ready = False
        self.region = (0, 0, 0, 0)
        self.set_region(region)
        self.backend = "dxgi" if self.cam is not None else "gdi"
        self.capture_layered = capture_layered

    def set_region(self, region):
        if region is None:
            w, h = primary_size()
            region = (0, 0, w, h)
        l, t, w, h = (int(v) for v in region)
        self.region = (l, t, w - w % 4, h)
        self._ready = False

    # -- GDI 后端 ---------------------------------------------------------
    def _init_gdi(self):
        l, t, w, h = self.region
        self._hdc = user32.GetDC(None)
        self._memdc = gdi32.CreateCompatibleDC(self._hdc)
        bi = BITMAPINFO()
        bi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bi.bmiHeader.biWidth = w
        bi.bmiHeader.biHeight = -h  # 自顶向下
        bi.bmiHeader.biPlanes = 1
        bi.bmiHeader.biBitCount = 24  # 24bpp：BGR 连续内存，比 32bpp 少 25% 拷贝且免转通道
        bi.bmiHeader.biCompression = 0  # BI_RGB
        ppv = ctypes.c_void_p()
        self._bmp = gdi32.CreateDIBSection(self._hdc, ctypes.byref(bi), DIB_RGB_COLORS, ctypes.byref(ppv), None, 0)
        if not self._bmp or not ppv:
            raise OSError("CreateDIBSection 失败: %s" % ctypes.get_last_error())
        self._old = gdi32.SelectObject(self._memdc, self._bmp)
        # DIB 位就是帧缓冲：BitBlt 直接写进来，省掉 GetDIBits 拷贝
        buf = (ctypes.c_ubyte * (w * h * 3)).from_address(ppv.value)
        self._view = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        self._ready = True

    def _grab_gdi(self) -> np.ndarray:
        if not self._ready:
            self._init_gdi()
        l, t, w, h = self.region
        flags = SRCCOPY | (CAPTUREBLT if self.capture_layered else 0)
        gdi32.BitBlt(self._memdc, 0, 0, w, h, self._hdc, l, t, flags)
        # 24bpp DIB 本身就是连续 BGR，零拷贝直接喂模型
        self._last = self._view
        return self._last

    # -- 对外 -------------------------------------------------------------
    def grab(self) -> np.ndarray:
        """返回 HxWx3 RGB uint8。"""
        if self.cam is not None:
            l, t, w, h = self.region
            try:
                frame = self.cam.grab(region=(l, t, l + w, t + h))
                self._dxgi_fails = 0
            except Exception:  # DXGI 掉设备：连续失败 5 次就永久降级
                self._dxgi_fails = getattr(self, "_dxgi_fails", 0) + 1
                if self._dxgi_fails >= 5:
                    print("[capture] DXGI 连续失败，降级为 GDI")
                    try:
                        self.cam.release()
                    except Exception:
                        pass
                    self.cam = None
                    self.backend = "gdi"
                frame = None
            if frame is not None:
                self._last = frame
                return self._last
            if getattr(self, "_last", None) is not None:  # 画面静止时复用上一帧，别掉到 27ms 的 GDI
                return self._last
            return self._grab_gdi()
        return self._grab_gdi()

    def close(self):
        if self.cam is not None:
            try:
                self.cam.release()
            except Exception:
                pass
            self.cam = None
        if getattr(self, "_memdc", None):
            gdi32.SelectObject(self._memdc, self._old)
            gdi32.DeleteObject(self._bmp)
            gdi32.DeleteDC(self._memdc)
            user32.ReleaseDC(None, self._hdc)
            self._memdc = None
            self._ready = False
