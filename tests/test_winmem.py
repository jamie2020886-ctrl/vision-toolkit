"""winmem 的单元测试：对"自己这个进程"做真实读写。"""
import ctypes
import os

import pytest

from winmem import Process, find_pids


def test_find_self():
    pids = find_pids(os.path.basename(os.sys.executable))
    assert os.getpid() in pids


def test_read_own_buffer():
    buf = ctypes.create_string_buffer(b"vision-toolkit-winmem", 32)
    addr = ctypes.addressof(buf)
    with Process(os.getpid()) as p:
        data = p.read(addr, 21)
        assert data == b"vision-toolkit-winmem"
        assert p.u8(addr) == ord("v")


def test_module_lookup_self():
    with Process(os.getpid()) as p:
        mods = p.modules()
        assert mods, "should enumerate at least the main module"
        first = mods[0]["name"]
        assert p.module(first) is not None


def test_write_requires_flag():
    with Process(os.getpid()) as p:
        with pytest.raises(PermissionError):
            p.write(0, b"\x00")


def test_write_own_buffer_roundtrip():
    buf = ctypes.create_string_buffer(b"AAAA", 8)
    addr = ctypes.addressof(buf)
    with Process(os.getpid(), write=True) as p:
        assert p.write(addr, b"BBBB")
        assert p.read(addr, 4) == b"BBBB"


def test_pattern_parser():
    val, mask = Process.parse_pattern("48 8B ?? ?? 89")
    assert len(val) == 5 and mask == b"\x01\x01\x00\x00\x01"


def test_read_invalid_address_returns_none():
    with Process(os.getpid()) as p:
        assert p.read(0x10, 16) is None
