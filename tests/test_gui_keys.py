"""Kiểm thử xử lý phím tắt của 2 giao diện (không mở cửa sổ Tk thật)."""
from __future__ import annotations

import argparse
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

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
        self._focus = None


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

    def test_click_outside_entries_leaves_typing_so_space_captures(self):
        class _FakeEntry:
            pass

        with mock.patch.object(rg.tk, "Entry", _FakeEntry), mock.patch.object(rg.ttk, "Entry", _FakeEntry):
            entry = _FakeEntry()
            fake = _FakeRegisterApp(focus=entry)
            # Bấm vào chính ô nhập -> vẫn đang nhập, SPACE chỉ gõ dấu cách
            rg.RegisterApp._on_global_click(fake, types.SimpleNamespace(widget=entry))
            self.assertIs(fake.root.focus_get(), entry)
            self.assertIsNone(rg.RegisterApp._on_key(fake, ev("space")))
            self.assertEqual(fake.calls, [])
            # Bấm ra ngoài (video / nhãn / nút / nền) -> thoát nhập liệu, SPACE = chụp ảnh
            rg.RegisterApp._on_global_click(fake, types.SimpleNamespace(widget=object()))
            self.assertIsNone(fake.root.focus_get())
            self.assertEqual(rg.RegisterApp._on_key(fake, ev("space")), "break")
            self.assertEqual(fake.calls, ["capture"])

    def test_register_gui_has_visible_capture_button_and_click_binding(self):
        src = (PROJECT_ROOT / "scripts" / "register_gui.py").read_text(encoding="utf-8")
        self.assertIn('self.root.bind("<ButtonPress-1>", self._on_global_click, add="+")', src)
        self.assertIn('text="📷  Chụp ảnh (SPACE)"', src)
        # ô ảnh mẫu cố định kích thước pixel (không phình to làm mất nút Chụp ảnh)
        self.assertIn("grid_propagate(False)", src)


class TestAttendanceGuiRegisterIntegration(unittest.TestCase):
    """Nút '🖊️ Đăng ký khuôn mặt' (mở register_gui.py) và '🔄 Nạp lại DB' trong GUI chấm công."""

    def _fake_app(self, db_path):
        calls = {"log": [], "announce": [], "labels": 0, "tables": 0, "focus": 0}
        fake = types.SimpleNamespace(
            db_path=Path(db_path),
            args=argparse.Namespace(camera=0, flip=False),
            _register_proc=None,
            root=types.SimpleNamespace(focus_set=lambda: calls.__setitem__("focus", calls["focus"] + 1)),
            _log=lambda text, print_too=False: calls["log"].append(text),
            _announce=lambda text, seconds=3.0: calls["announce"].append(text),
            _update_session_label=lambda: calls.__setitem__("labels", calls["labels"] + 1),
            _refresh_table=lambda: calls.__setitem__("tables", calls["tables"] + 1),
        )
        return fake, calls

    def test_open_register_launches_register_gui_process(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "face_db.npz"
            fake, calls = self._fake_app(db_path)
            with mock.patch.object(ag.subprocess, "Popen") as popen:
                ag.AttendanceApp._on_open_register(fake)
            self.assertEqual(popen.call_count, 1)
            cmd = popen.call_args[0][0]
            self.assertEqual(cmd[0], sys.executable)
            self.assertIn(str(PROJECT_ROOT / "scripts" / "register_gui.py"), cmd)
            self.assertEqual(cmd[cmd.index("--db") + 1], str(db_path))
            self.assertEqual(cmd[cmd.index("--camera") + 1], "0")
            self.assertNotIn("--flip", cmd)
            self.assertTrue(any("giao diện đăng ký" in t for t in calls["log"]))

    def test_open_register_does_not_spawn_twice_while_running(self):
        fake, calls = self._fake_app(Path("x.npz"))
        running = mock.MagicMock()
        running.poll.return_value = None          # process đăng ký vẫn đang mở
        fake._register_proc = running
        with mock.patch.object(ag.subprocess, "Popen") as popen:
            ag.AttendanceApp._on_open_register(fake)
        popen.assert_not_called()
        self.assertTrue(any("đang mở" in t for t in calls["log"]))
        # process đã đóng -> bấm lại thì mở cửa sổ mới bình thường
        running.poll.return_value = 0
        with mock.patch.object(ag.subprocess, "Popen") as popen:
            ag.AttendanceApp._on_open_register(fake)
        self.assertEqual(popen.call_count, 1)

    def test_open_register_passes_flip(self):
        fake, _calls = self._fake_app(Path("x.npz"))
        fake.args.flip = True
        with mock.patch.object(ag.subprocess, "Popen") as popen:
            ag.AttendanceApp._on_open_register(fake)
        self.assertIn("--flip", popen.call_args[0][0])

    def test_reload_db_updates_system_and_employees(self):
        from src.database import FaceDatabase
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "face_db.npz"
            db = FaceDatabase()
            db.add_person("P1", "An", [np.ones(512, dtype=np.float32)])
            db.save(db_path)
            old_db = FaceDatabase()
            fake, calls = self._fake_app(db_path)
            fake.realtime = types.SimpleNamespace(system=types.SimpleNamespace(db=old_db))
            fake.system = fake.realtime.system
            fake.session = types.SimpleNamespace(employees=[])
            ag.AttendanceApp._on_reload_db(fake)
            self.assertEqual(fake.realtime.system.db.person_ids, ["P1"])
            self.assertIs(fake.system.db, fake.realtime.system.db)
            self.assertEqual(fake.session.employees, [{"person_id": "P1", "name": "An"}])
            self.assertEqual((calls["labels"], calls["tables"]), (1, 1))
            self.assertTrue(any("Đã nạp lại DB: 1 người" in t for t in calls["log"]))

    def test_reload_db_missing_file_keeps_old(self):
        with tempfile.TemporaryDirectory() as td:
            fake, calls = self._fake_app(Path(td) / "missing.npz")
            old_db = object()
            fake.realtime = types.SimpleNamespace(system=types.SimpleNamespace(db=old_db))
            fake.system = fake.realtime.system
            fake.session = types.SimpleNamespace(employees=[])
            ag.AttendanceApp._on_reload_db(fake)
            self.assertIs(fake.realtime.system.db, old_db)
            self.assertEqual(fake.session.employees, [])
            self.assertTrue(any("Không tìm thấy DB" in t for t in calls["log"]))


class TestBuildRegisterCommand(unittest.TestCase):
    """Lệnh mở giao diện đăng ký: Python khi chạy mã nguồn, exe đi kèm khi đã đóng gói."""

    def test_source_mode_uses_python_script(self):
        cmd = ag.build_register_command(Path("db.npz"), 1, flip=True, frozen=False,
                                        project_root=PROJECT_ROOT)
        self.assertEqual(cmd[0], sys.executable)
        self.assertIn(str(PROJECT_ROOT / "scripts" / "register_gui.py"), cmd)
        self.assertEqual(cmd[cmd.index("--camera") + 1], "1")
        self.assertIn("--flip", cmd)

    def test_frozen_mode_uses_sibling_exe(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            fake_exe = base / "ChamCongKhuonMat.exe"
            fake_exe.write_bytes(b"")
            (base / "DangKyKhuonMat.exe").write_bytes(b"")
            db = base / "outputs" / "db" / "face_db.npz"
            cmd = ag.build_register_command(db, 0, frozen=True, exe_path=str(fake_exe))
            self.assertEqual(Path(cmd[0]).name, "DangKyKhuonMat.exe")
            self.assertEqual(Path(cmd[0]).resolve(), (base / "DangKyKhuonMat.exe").resolve())
            self.assertEqual(Path(cmd[cmd.index("--db") + 1]), db)
            self.assertNotIn("--flip", cmd)
            cmd2 = ag.build_register_command("x.npz", 2, flip=True, frozen=True, exe_path=str(fake_exe))
            self.assertIn("--flip", cmd2)

    def test_register_gets_explicit_mirror_flag(self):
        cmd = ag.build_register_command("db.npz", 0, flip=False, frozen=False,
                                        project_root=PROJECT_ROOT)
        self.assertIn("--no-flip", cmd)          # vẫn lật gương được kể cả khi app chính tắt gương
        self.assertNotIn("--flip", cmd)

    def test_frozen_mode_missing_exe_returns_empty(self):
        with tempfile.TemporaryDirectory() as td:
            cmd = ag.build_register_command("x.npz", 0, frozen=True,
                                            exe_path=str(Path(td) / "ChamCongKhuonMat.exe"))
            self.assertEqual(cmd, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
