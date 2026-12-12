"""游戏上层叠加窗口：分层 + 点击穿透 + 置顶，纯 GDI 双缓冲绘制。"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt

user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WS_POPUP = 0x80000000
SW_SHOWNOACTIVATE = 4
LWA_COLORKEY = 0x1
HWND_TOPMOST = -1
SRCCOPY = 0x00CC0020
PS_SOLID = 0
TRANSPARENT = 1
NULL_BRUSH = 5
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010
SWP_SHOWWINDOW = 0x0040

WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)


class MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", wt.HWND),
        ("message", wt.UINT),
        ("wParam", wt.WPARAM),
        ("lParam", wt.LPARAM),
        ("time", wt.DWORD),
        ("pt_x", wt.LONG),
        ("pt_y", wt.LONG),
    ]


PM_REMOVE = 0x0001
user32.PeekMessageW.argtypes = [ctypes.POINTER(MSG), wt.HWND, wt.UINT, wt.UINT, wt.UINT]
user32.TranslateMessage.argtypes = [ctypes.POINTER(MSG)]
user32.DispatchMessageW.argtypes = [ctypes.POINTER(MSG)]


class WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wt.UINT),
        ("style", wt.UINT),
        ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wt.HINSTANCE),
        ("hIcon", wt.HICON),
        ("hCursor", wt.HANDLE),
        ("hbrBackground", wt.HBRUSH),
        ("lpszMenuName", wt.LPCWSTR),
        ("lpszClassName", wt.LPCWSTR),
        ("hIconSm", wt.HICON),
    ]


# --- 原型 ----------------------------------------------------------------
user32.DefWindowProcW.restype = ctypes.c_ssize_t
user32.DefWindowProcW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
user32.CreateWindowExW.restype = wt.HWND
user32.CreateWindowExW.argtypes = [wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID]
user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
user32.SetLayeredWindowAttributes.argtypes = [wt.HWND, wt.COLORREF, ctypes.c_ubyte, wt.DWORD]
user32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]
user32.SetWindowPos.argtypes = [wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.UINT]
user32.GetDC.restype = wt.HDC
user32.GetDC.argtypes = [wt.HWND]
user32.ReleaseDC.argtypes = [wt.HWND, wt.HDC]
user32.DestroyWindow.argtypes = [wt.HWND]
kernel32.GetModuleHandleW.restype = wt.HMODULE
kernel32.GetModuleHandleW.argtypes = [wt.LPCWSTR]

gdi32.CreateCompatibleDC.restype = wt.HDC
gdi32.CreateCompatibleDC.argtypes = [wt.HDC]
gdi32.CreateCompatibleBitmap.restype = wt.HBITMAP
gdi32.CreateCompatibleBitmap.argtypes = [wt.HDC, ctypes.c_int, ctypes.c_int]
gdi32.CreateSolidBrush.restype = wt.HBRUSH
gdi32.CreateSolidBrush.argtypes = [wt.COLORREF]
gdi32.CreatePen.restype = wt.HPEN
gdi32.CreatePen.argtypes = [ctypes.c_int, ctypes.c_int, wt.COLORREF]
gdi32.CreateFontW.restype = wt.HFONT
gdi32.CreateFontW.argtypes = [ctypes.c_int] * 5 + [wt.DWORD] * 8 + [wt.LPCWSTR]
gdi32.SelectObject.restype = wt.HGDIOBJ
gdi32.SelectObject.argtypes = [wt.HDC, wt.HGDIOBJ]
gdi32.GetStockObject.restype = wt.HGDIOBJ
gdi32.GetStockObject.argtypes = [ctypes.c_int]
gdi32.DeleteObject.argtypes = [wt.HGDIOBJ]
gdi32.DeleteDC.argtypes = [wt.HDC]
user32.FillRect.argtypes = [wt.HDC, ctypes.POINTER(wt.RECT), wt.HBRUSH]
gdi32.Rectangle.argtypes = [wt.HDC] + [ctypes.c_int] * 4
gdi32.Ellipse.argtypes = [wt.HDC] + [ctypes.c_int] * 4
gdi32.MoveToEx.argtypes = [wt.HDC, ctypes.c_int, ctypes.c_int, ctypes.POINTER(wt.POINT)]
gdi32.LineTo.argtypes = [wt.HDC, ctypes.c_int, ctypes.c_int]
gdi32.SetTextColor.argtypes = [wt.HDC, wt.COLORREF]
gdi32.SetBkMode.argtypes = [wt.HDC, ctypes.c_int]
gdi32.TextOutW.argtypes = [wt.HDC, ctypes.c_int, ctypes.c_int, wt.LPCWSTR, ctypes.c_int]
gdi32.BitBlt.argtypes = [wt.HDC] + [ctypes.c_int] * 4 + [wt.HDC] + [ctypes.c_int] * 2 + [wt.DWORD]


def _rgb(r: int, g: int, b: int) -> int:
    return (b << 16) | (g << 8) | r


def rgb(r: int, g: int, b: int) -> int:
    """把 (r, g, b) 打包成 GDI 需要的 COLORREF。"""
    return _rgb(r, g, b)


KEY = _rgb(1, 2, 3)  # 颜色键：接近纯黑，画面上几乎不会出现



def rand_class(prefix: str = "") -> str:
    """随机窗口类名，避免留下可枚举的固定指纹。"""
    import random
    import string
    tail = "".join(random.choice(string.ascii_letters + string.digits) for _ in range(10))
    return (prefix + "_" if prefix else "") + tail


def hide_from_capture(hwnd, hide: bool = True) -> bool:
    """让自己这个窗口不出现在屏幕录制/截屏里（Win10 2004+）。"""
    try:
        WDA_EXCLUDEFROMCAPTURE = 0x00000011
        WDA_NONE = 0x00000000
        return bool(user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE if hide else WDA_NONE))
    except Exception:  # noqa: BLE001
        return False


class Overlay:
    def __init__(self, rect: tuple[int, int, int, int], class_name: str | None = None, hide_capture: bool = True):
        l, t, w, h = (int(v) for v in rect)
        self.rect = (l, t, w, h)

        # 类名/标题随机化：topmost 窗口会被反作弊枚举，别留工具指纹
        self._cls = class_name or rand_class()
        self._proc = WNDPROC(lambda hwnd, msg, wp, lp: user32.DefWindowProcW(hwnd, msg, wp, lp))
        wc = WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
        wc.lpfnWndProc = self._proc
        wc.hInstance = kernel32.GetModuleHandleW(None)
        wc.lpszClassName = self._cls
        if not user32.RegisterClassExW(ctypes.byref(wc)):
            err = ctypes.get_last_error()
            if err not in (0, 1410):  # 1410 = 类已注册
                raise OSError("RegisterClassExW 失败: %d" % err)
        ex = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
        self.hwnd = user32.CreateWindowExW(ex, self._cls, rand_class("Frame"), WS_POPUP, l, t, w, h,
                                           None, None, wc.hInstance, None)
        if not self.hwnd:
            raise OSError("CreateWindowExW 失败: %d" % ctypes.get_last_error())
        user32.SetLayeredWindowAttributes(self.hwnd, KEY, 0, LWA_COLORKEY)
        user32.ShowWindow(self.hwnd, SW_SHOWNOACTIVATE)
        user32.SetWindowPos(self.hwnd, HWND_TOPMOST, l, t, w, h, SWP_NOACTIVATE | SWP_SHOWWINDOW)
        if hide_capture:
            hide_from_capture(self.hwnd, True)  # 自己不抓自己，外部录屏也看不到框
        self._font = gdi32.CreateFontW(-15, 0, 0, 0, 600, 0, 0, 0, 1, 0, 0, 0, 0, "Consolas")
        self._memdc = None
        self._bmp = None
        self._old = None
        self._dc = None
        self._pens: dict[tuple[int, int], int] = {}
        self._brushes: dict[int, int] = {}

    def _ensure_buffers(self):
        if self._memdc:
            return
        _, _, w, h = self.rect
        self._dc = user32.GetDC(self.hwnd)
        self._memdc = gdi32.CreateCompatibleDC(self._dc)
        self._bmp = gdi32.CreateCompatibleBitmap(self._dc, w, h)
        self._old = gdi32.SelectObject(self._memdc, self._bmp)
        gdi32.SelectObject(self._memdc, self._font)
        gdi32.SetBkMode(self._memdc, TRANSPARENT)

    def _pen(self, color: int, width: int = 2) -> int:
        k = (color, width)
        if k not in self._pens:
            self._pens[k] = gdi32.CreatePen(PS_SOLID, width, color)
        return self._pens[k]

    def _brush(self, color: int) -> int:
        if color not in self._brushes:
            self._brushes[color] = gdi32.CreateSolidBrush(color)
        return self._brushes[color]

    # -- 绘制 -------------------------------------------------------------
    def begin(self):
        """每帧铺满颜色键（=全透明）。"""
        self._ensure_buffers()
        _, _, w, h = self.rect
        user32.FillRect(self._memdc, ctypes.byref(wt.RECT(0, 0, w, h)), self._brush(KEY))

    def outline(self, x1, y1, x2, y2, color: int, width: int = 2):
        gdi32.SelectObject(self._memdc, self._pen(color, width))
        gdi32.SelectObject(self._memdc, gdi32.GetStockObject(NULL_BRUSH))
        gdi32.Rectangle(self._memdc, int(x1), int(y1), int(x2), int(y2))

    def circle(self, cx, cy, r, color: int, width: int = 1):
        gdi32.SelectObject(self._memdc, self._pen(color, width))
        gdi32.SelectObject(self._memdc, gdi32.GetStockObject(NULL_BRUSH))
        gdi32.Ellipse(self._memdc, int(cx - r), int(cy - r), int(cx + r), int(cy + r))

    def line(self, x1, y1, x2, y2, color: int, width: int = 1):
        gdi32.SelectObject(self._memdc, self._pen(color, width))
        gdi32.MoveToEx(self._memdc, int(x1), int(y1), None)
        gdi32.LineTo(self._memdc, int(x2), int(y2))

    def dot(self, cx, cy, r, color: int):
        gdi32.SelectObject(self._memdc, self._pen(color, 1))
        gdi32.SelectObject(self._memdc, self._brush(color))
        gdi32.Ellipse(self._memdc, int(cx - r), int(cy - r), int(cx + r), int(cy + r))

    def text(self, x, y, s: str, color: int):
        gdi32.SetTextColor(self._memdc, color)
        gdi32.TextOutW(self._memdc, int(x), int(y), s, len(s))

    def show(self):
        if getattr(self, "hwnd", None):
            user32.ShowWindow(self.hwnd, SW_SHOWNOACTIVATE)

    def hide(self):
        if getattr(self, "hwnd", None):
            user32.ShowWindow(self.hwnd, 0)  # SW_HIDE

    def pump(self):
        """必须每帧抽一次消息队列：窗口不处理消息会被 Windows 判为无响应并杀掉进程。"""
        msg = MSG()
        while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

    def present(self):
        _, _, w, h = self.rect
        gdi32.BitBlt(self._dc, 0, 0, w, h, self._memdc, 0, 0, SRCCOPY)
        self.pump()

    def close(self):
        if self._memdc:
            gdi32.SelectObject(self._memdc, self._old)
            gdi32.DeleteObject(self._bmp)
            gdi32.DeleteDC(self._memdc)
            user32.ReleaseDC(self.hwnd, self._dc)
            self._memdc = None
        for h in list(self._pens.values()) + list(self._brushes.values()) + [self._font]:
            gdi32.DeleteObject(h)
        self._pens.clear()
        self._brushes.clear()
        if getattr(self, "hwnd", None):
            user32.DestroyWindow(self.hwnd)
            self.hwnd = None
