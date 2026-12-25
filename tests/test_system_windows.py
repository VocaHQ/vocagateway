"""What the host probe does on Windows, which only the desktop app runs on."""

from __future__ import annotations

import ctypes
from typing import Any

import pytest

from app import system


@pytest.mark.parametrize(("succeeds", "expected"), [(1, 16.0), (0, 0)])
def test_windows_memory_comes_from_the_system_call(
    monkeypatch: pytest.MonkeyPatch, succeeds: int, expected: float
) -> None:
    class Kernel:
        def GlobalMemoryStatusEx(self, reference: Any) -> int:  # noqa: N802
            status = reference._obj
            assert ctypes.sizeof(status) == status[0] == 64
            status[1] = 16 * 1024**3
            return succeeds

    monkeypatch.setattr(system.sys, "platform", "win32")
    monkeypatch.setattr(system, "_windows_kernel", Kernel)
    # Windows has no os.sysconf: the gateway must not reach for it.
    monkeypatch.delattr(system.os, "sysconf")

    assert system._SysProbe.ram_gb(is_mac=False) == expected
