"""User-mode Windows process memory inspection (read-only by default).

This is a small, dependency-free companion to tools such as `pymem` and
`PyMemoryEditor`: it wraps `ReadProcessMemory` / module enumeration /
pointer chains / signature scanning behind a tidy API so that debugging and
reverse-engineering scripts stay short.

Typical use cases:

    * inspecting your own application's data structures,
    * writing trainers or debug overlays for single-player/sandbox software,
    * teaching materials about Windows virtual memory.

Only user mode. No kernel components, no driver, no anti-cheat interaction.

    from winmem import Process, find_pids
    p = Process(find_pids("notepad.exe")[0])
    print(p.module("notepad.exe"))
    print(p.read(p.base + 0x1000, 64).hex())
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import struct

__all__ = ["Process", "find_pids", "PROCESS_VM_READ", "PROCESS_VM_WRITE"]

k32 = ctypes.WinDLL("kernel32", use_last_error=True)

PROCESS_QUERY_INFORMATION = 0x0400
PROCESS_VM_READ = 0x0010
PROCESS_VM_WRITE = 0x0020
PROCESS_VM_OPERATION = 0x0008

TH32CS_SNAPPROCESS = 0x00000002
TH32CS_SNAPMODULE = 0x00000008
MAX_PATH = 260
INVALID_HANDLE = wt.HANDLE(-1).value

MEM_COMMIT = 0x1000
PAGE_READABLE = (0x02, 0x04, 0x20, 0x40, 0x80, 0x08)


class PROCESSENTRY32(ctypes.Structure):
    _fields_ = [
        ("dwSize", wt.DWORD), ("cntUsage", wt.DWORD), ("th32ProcessID", wt.DWORD),
        ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)), ("th32ModuleID", wt.DWORD),
        ("cntThreads", wt.DWORD), ("th32ParentProcessID", wt.DWORD),
        ("pcPriClassBase", wt.LONG), ("dwFlags", wt.DWORD),
        ("szExeFile", ctypes.c_char * MAX_PATH),
    ]


class MODULEENTRY32(ctypes.Structure):
    _fields_ = [
        ("dwSize", wt.DWORD), ("th32ModuleID", wt.DWORD), ("th32ProcessID", wt.DWORD),
        ("GlblcntUsage", wt.DWORD), ("ProccntUsage", wt.DWORD),
        ("modBaseAddr", ctypes.POINTER(ctypes.c_byte)), ("modBaseSize", wt.DWORD),
        ("hModule", wt.HMODULE), ("szModule", ctypes.c_char * 256),
        ("szExePath", ctypes.c_char * MAX_PATH),
    ]


class MEMORY_BASIC_INFORMATION64(ctypes.Structure):
    _fields_ = [
        ("BaseAddress", ctypes.c_ulonglong), ("AllocationBase", ctypes.c_ulonglong),
        ("AllocationProtect", wt.DWORD), ("__alignment1", wt.DWORD),
        ("RegionSize", ctypes.c_ulonglong), ("State", wt.DWORD),
        ("Protect", wt.DWORD), ("Type", wt.DWORD), ("__alignment2", wt.DWORD),
    ]


find_pids = None  # 由下方函数赋值，保持 from winmem import find_pids 可用


def find_pids(name: str) -> list[int]:
    """Return all PIDs whose executable name matches `name` (case-insensitive)."""
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snap == INVALID_HANDLE:
        return []
    entry = PROCESSENTRY32()
    entry.dwSize = ctypes.sizeof(entry)
    out: list[int] = []
    try:
        ok = k32.Process32First(snap, ctypes.byref(entry))
        target = name.lower()
        while ok:
            exe = entry.szExeFile.decode("mbcs", "ignore").lower()
            if exe == target:
                out.append(int(entry.th32ProcessID))
            ok = k32.Process32Next(snap, ctypes.byref(entry))
    finally:
        k32.CloseHandle(snap)
    return out


class Process:
    """A thin, safe wrapper around a target process."""

    def __init__(self, pid: int, write: bool = False):
        self.pid = int(pid)
        access = PROCESS_QUERY_INFORMATION | PROCESS_VM_READ
        if write:
            access |= PROCESS_VM_WRITE | PROCESS_VM_OPERATION
        k32.OpenProcess.restype = wt.HANDLE
        self.h = k32.OpenProcess(access, False, self.pid)
        if not self.h or self.h == INVALID_HANDLE:
            raise OSError("OpenProcess failed (pid=%d, err=%d)" % (self.pid, ctypes.get_last_error()))
        self.writable = bool(write)

    # -- lifetime ---------------------------------------------------------
    def close(self):
        if getattr(self, "h", None):
            k32.CloseHandle(self.h)
            self.h = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- memory -----------------------------------------------------------
    def read(self, addr: int, size: int) -> bytes | None:
        buf = (ctypes.c_char * size)()
        got = ctypes.c_size_t(0)
        if k32.ReadProcessMemory(self.h, ctypes.c_void_p(addr), buf, size, ctypes.byref(got)) \
                and got.value == size:
            return buf.raw
        return None

    def write(self, addr: int, data: bytes) -> bool:
        if not self.writable:
            raise PermissionError("Process opened read-only; pass write=True")
        buf = ctypes.create_string_buffer(data, len(data))
        put = ctypes.c_size_t(0)
        return bool(k32.WriteProcessMemory(self.h, ctypes.c_void_p(addr), buf, len(data),
                                           ctypes.byref(put))) and put.value == len(data)

    def u8(self, addr: int) -> int | None:
        d = self.read(addr, 1)
        return d[0] if d else None

    def i32(self, addr: int) -> int | None:
        d = self.read(addr, 4)
        return struct.unpack("<i", d)[0] if d else None

    def u32(self, addr: int) -> int | None:
        d = self.read(addr, 4)
        return struct.unpack("<I", d)[0] if d else None

    def i64(self, addr: int) -> int | None:
        d = self.read(addr, 8)
        return struct.unpack("<q", d)[0] if d else None

    def f32(self, addr: int) -> float | None:
        d = self.read(addr, 4)
        return struct.unpack("<f", d)[0] if d else None

    def ptr(self, addr: int) -> int | None:
        d = self.read(addr, 8)
        return struct.unpack("<Q", d)[0] if d else None

    def vec3(self, addr: int) -> tuple[float, float, float] | None:
        d = self.read(addr, 12)
        return struct.unpack("<3f", d) if d else None

    def chain(self, base: int, offsets: list[int]) -> int | None:
        """Follow a pointer chain: [[base]+o0]+o1 ..."""
        cur = base
        for off in offsets:
            nxt = self.ptr(cur + off)
            if not nxt:
                return None
            cur = nxt
        return cur

    # -- modules / regions -------------------------------------------------
    def modules(self) -> list[dict]:
        snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE, self.pid)
        if snap == INVALID_HANDLE:
            return []
        me = MODULEENTRY32()
        me.dwSize = ctypes.sizeof(me)
        out = []
        try:
            ok = k32.Module32First(snap, ctypes.byref(me))
            while ok:
                out.append({
                    "name": me.szModule.decode("mbcs", "ignore"),
                    "base": ctypes.cast(me.modBaseAddr, ctypes.c_void_p).value or 0,
                    "size": int(me.modBaseSize),
                    "path": me.szExePath.decode("mbcs", "ignore"),
                })
                ok = k32.Module32Next(snap, ctypes.byref(me))
        finally:
            k32.CloseHandle(snap)
        return out

    def module(self, name: str) -> dict | None:
        low = name.lower()
        for m in self.modules():
            if m["name"].lower() == low:
                return m
        return None

    @property
    def base(self) -> int:
        mods = self.modules()
        return mods[0]["base"] if mods else 0

    def regions(self) -> list[tuple[int, int, int]]:
        """Committed readable regions as (base, size, protect)."""
        out = []
        mbi = MEMORY_BASIC_INFORMATION64()
        addr = 0
        k32.VirtualQueryEx.restype = ctypes.c_size_t
        while len(out) < 20000:
            got = k32.VirtualQueryEx(self.h, ctypes.c_void_p(addr), ctypes.byref(mbi),
                                     ctypes.sizeof(mbi))
            if not got or not mbi.RegionSize:
                break
            if mbi.State == MEM_COMMIT and (mbi.Protect & 0xFF) in PAGE_READABLE:
                out.append((int(mbi.BaseAddress), int(mbi.RegionSize), int(mbi.Protect)))
            addr = int(mbi.BaseAddress) + int(mbi.RegionSize)
            if addr > 0x7FFFFFFFFFFF:
                break
        return out

    # -- scanning ----------------------------------------------------------
    @staticmethod
    def parse_pattern(pattern: str) -> tuple[bytes, bytes]:
        """'48 8B ?? ?? 89' -> (bytes, mask) where mask marks wildcards."""
        parts = pattern.split()
        val, mask = bytearray(), bytearray()
        for p in parts:
            if p in ("?", "??"):
                val.append(0)
                mask.append(0)
            else:
                val.append(int(p, 16))
                mask.append(1)
        return bytes(val), bytes(mask)

    def scan(self, pattern: str, module: str | None = None, limit: int = 16) -> list[int]:
        """Wildcard signature scan inside one module (or the main image)."""
        val, mask = self.parse_pattern(pattern)
        mod = self.module(module) if module else (self.modules() or [None])[0]
        if not mod:
            return []
        base, size = mod["base"], min(mod["size"], 256 << 20)
        chunk = 4 << 20
        hits: list[int] = []
        overlap = len(val) - 1
        for off in range(0, size, chunk):
            data = self.read(base + off, min(chunk + overlap, size - off))
            if not data:
                continue
            i = data.find(val)
            while i != -1:
                ok = True
                for k, m in enumerate(mask):
                    if m and data[i + k] != val[k]:
                        ok = False
                        break
                if ok:
                    hits.append(base + off + i)
                    if len(hits) >= limit:
                        return hits
                i = data.find(val, i + 1)
        return hits
