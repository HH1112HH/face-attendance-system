"""Kiểm thử xử lý phím tắt của 2 giao diện (không mở cửa sổ Tk thật)."""
from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import attendance_gui as ag  # noqa: E402
from scripts import register_gui as rg  # noqa: E402


def ev(keysym: str):
    return types.SimpleNamespace(keysym=keysym)


class _FakeAttendanceApp:
    """Đối tượng giả thay `self` khi gọi `AttendanceApp._on_key` (không cần Tk)."""

    def __init__(self):
        self.calls = []
        self.root = types.SimpleNamespace(focus_set=lambda: self.calls.append("focus"))

    def _on_checkin(self):
        self.root.focus_set()                 # giống hàm thật: trả focus về cửa sổ chính
        self.calls.append("checkin")

    def _on_toggle_auto(self):
        self.root.focus_set()
        self.calls.append("auto")

    def _on_quit(self):
        self.calls.append("quit")


class _FakeFocusRoot:
    def __init__(self, focus):
        self._focus = focus

    def focus_get(self):
        return self._focus

    def focus_set(self):
        pass


class _FakeRegisterApp:
    """Đối tượng giả thay `self` khi gọi `RegisterApp._on_key`."""

    def __init__(self, focus=None):
        self.calls = []
        self.root = _FakeFocusRoot(focus)

    def _on_capture(self):
        self.calls.append("capture")


class TestAttendanceGuiKeys(unittest.TestCase):
    def test_space_calls_checkin_and_returns_break(self):
        fake = _FakeAttendanceApp()
        ret = ag.AttendanceApp._on_key(fake, ev("space"))
        self.assertEqual(fake.calls, ["focus", "checkin"])   # trả focus về cửa sổ chính rồi chấm công
        self.assertEqual(ret, "break")

    def test_return_and_kp_enter_call_checkin(self):
        for key in ("Return", "KP_Enter"):
            fake = _FakeAttendanceApp()
            self.assertEqual(ag.AttendanceApp._on_key(fake, ev(key)), "break")
            self.assertEqual(fake.calls[-1], "checkin")

    def test_a_and_q_shortcuts(self):
        fake = _FakeAttendanceApp()
        ag.AttendanceApp._on_key(fake, ev("a"))
        self.assertEqual(fake.calls, ["focus", "auto"])
        ag.AttendanceApp._on_key(fake, ev("Q"))
        self.assertEqual(fake.calls[-1], "quit")

    def test_unknown_key_ignored(self):
        fake = _FakeAttendanceApp()
        self.assertIsNone(ag.AttendanceApp._on_key(fake, ev("x")))
        self.assertEqual(fake.calls, [])

    def test_source_binds_space_on_root_and_buttons(self):
        # Lỗi cũ: chỉ bind a/A/q/Q nên SPACE không có tác dụng trong GUI nút bấm
        src = (PROJECT_ROOT / "scripts" / "attendance_gui.py").read_text(encoding="utf-8")
        self.assertIn('"space", "Return", "KP_Enter"', src)
        self.assertIn('"<KeyPress-space>"', src)
        self.assertIn("_bind_keys_widgets", src)


class TestRegisterGuiKeys(unittest.TestCase):
    def test_space_starts_capture_when_not_typing(self):
        fake = _FakeRegisterApp(focus=None)
        ret = rg.RegisterApp._on_key(fake, ev("space"))
        self.assertEqual(fake.calls, ["capture"])
        self.assertEqual(ret, "break")

    def test_space_ignored_while_typing_in_entry(self):
        class _FakeEntry:
            pass

        with mock.patch.object(rg.tk, "Entry", _FakeEntry), mock.patch.object(rg.ttk, "Entry", _FakeEntry):
            fake = _FakeRegisterApp(focus=_FakeEntry())
            ret = rg.RegisterApp._on_key(fake, ev("space"))
        self.assertIsNone(ret)
        self.assertEqual(fake.calls, [])

    def test_other_keys_ignored(self):
        fake = _FakeRegisterApp(focus=None)
        self.assertIsNone(rg.RegisterApp._on_key(fake, ev("a")))
        self.assertEqual(fake.calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
