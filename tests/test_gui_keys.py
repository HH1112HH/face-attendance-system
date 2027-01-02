"""Kiểm thử phím tắt + điều phối của ứng dụng hợp nhất (không mở cửa sổ Tk thật)."""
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

from scripts import app_gui as ug  # noqa: E402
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
        app_src = (PROJECT_ROOT / "scripts" / "app_gui.py").read_text(encoding="utf-8")
        # Bấm chuột ra ngoài ô nhập được điều phối ở cửa sổ dùng chung (app_gui)
        self.assertIn('self.root.bind("<ButtonPress-1>", self._on_global_click, add="+")', app_src)
        self.assertIn("def _on_global_click", src)
        self.assertIn('text="📷  Chụp ảnh (SPACE)"', src)
        # ô ảnh mẫu cố định kích thước pixel (không phình to làm mất nút Chụp ảnh)
        self.assertIn("grid_propagate(False)", src)


class TestAttendanceGuiRegisterIntegration(unittest.TestCase):
    """Nút '🖊️ Đăng ký khuôn mặt' (chuyển tab trong cùng app) và '🔄 Nạp lại DB'."""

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

    def test_open_register_switches_tab_in_same_app(self):
        """Nút Đăng ký chuyển sang tab Đăng ký trong CÙNG ứng dụng (không mở tiến trình/exe thứ 2)."""
        fake, calls = self._fake_app(Path("x.npz"))
        shown = []
        fake.app = types.SimpleNamespace(show_tab=lambda name: shown.append(name))
        ag.AttendanceApp._on_open_register(fake)
        self.assertEqual(shown, ["register"])
        self.assertEqual(calls["focus"], 1)
        # Không còn code mở tiến trình đăng ký riêng
        src = (PROJECT_ROOT / "scripts" / "attendance_gui.py").read_text(encoding="utf-8")
        app_src = (PROJECT_ROOT / "scripts" / "app_gui.py").read_text(encoding="utf-8")
        self.assertNotIn("subprocess", src)
        self.assertNotIn("build_register_command", src)
        self.assertNotIn("subprocess", app_src)
        self.assertNotIn("Popen", app_src)

    def test_reload_db_notifies_shared_app(self):
        from src.database import FaceDatabase
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "face_db.npz"
            db = FaceDatabase()
            db.add_person("P1", "An", [np.ones(512, dtype=np.float32)])
            db.save(db_path)
            fake, _calls = self._fake_app(db_path)
            fake.ready = True
            old_db = FaceDatabase()
            fake.realtime = types.SimpleNamespace(system=types.SimpleNamespace(db=old_db))
            fake.system = fake.realtime.system
            fake.session = types.SimpleNamespace(employees=[])
            changed = []
            fake.app = types.SimpleNamespace(on_db_changed=lambda p, d, source=None: changed.append(
                (Path(p), d, source)))
            ag.AttendanceApp._on_reload_db(fake)
            self.assertEqual(len(changed), 1)
            self.assertEqual(changed[0][1].person_ids, ["P1"])
            self.assertEqual(changed[0][2], "attendance")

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


class _FakeView:
    def __init__(self, name):
        self.name = name
        self.events = []

    def on_show(self):
        self.events.append("show")

    def on_hide(self):
        self.events.append("hide")


class _FakeFrame:
    def __init__(self, name):
        self.name = name
        self.packed = False

    def pack(self, **_kw):
        self.packed = True

    def pack_forget(self):
        self.packed = False


class TestUnifiedApp(unittest.TestCase):
    """Ứng dụng hợp nhất: 1 cửa sổ, 2 tab dùng chung model/camera/DB, không mở tiến trình thứ 2."""

    def _fake(self, current=None):
        app = object.__new__(ug.FaceAttendanceApp)
        app.current = current
        app._running = True
        app.attendance = _FakeView("attendance")
        app.register = _FakeView("register")
        app.att_frame = _FakeFrame("attendance")
        app.reg_frame = _FakeFrame("register")
        app.tab_btns = {}
        app.root = types.SimpleNamespace(focus_set=lambda: None)
        app._refresh_tab_styles = lambda: None
        return app

    def test_parser_has_combined_attendance_and_register_options(self):
        args = ug.build_parser().parse_args([])
        self.assertEqual(args.tab, "auto")
        self.assertIsNone(args.count)
        self.assertAlmostEqual(args.countdown, 2.0)
        self.assertIsNone(args.flip)
        self.assertEqual(args.camera, 0)
        args = ug.build_parser().parse_args(
            ["--tab", "register", "--count", "3", "--countdown", "1.5", "--no-flip", "--db", "x.npz"])
        self.assertEqual((args.tab, args.count, args.countdown, args.flip), ("register", 3, 1.5, False))
        self.assertEqual(args.db, "x.npz")

    def test_pick_start_tab(self):
        self.assertEqual(ug.pick_start_tab("auto", 0), "register")       # DB rỗng -> Đăng ký trước
        self.assertEqual(ug.pick_start_tab("attendance", 0), "register")
        self.assertEqual(ug.pick_start_tab("auto", 2), "attendance")
        self.assertEqual(ug.pick_start_tab("register", 2), "register")

    def test_show_tab_hides_previous_and_shows_new(self):
        app = self._fake(current="attendance")
        app.att_frame.packed = True
        app.show_tab("register")
        self.assertEqual(app.current, "register")
        self.assertEqual(app.attendance.events, ["hide"])
        self.assertEqual(app.register.events, ["show"])
        self.assertFalse(app.att_frame.packed)
        self.assertTrue(app.reg_frame.packed)
        # Bấm lại tab đang mở -> không hide/show lại
        app.show_tab("register")
        self.assertEqual(app.register.events, ["show"])
        app.show_tab("attendance")
        self.assertEqual(app.register.events, ["show", "hide"])
        self.assertEqual(app.attendance.events, ["hide", "show"])

    def test_key_dispatch_goes_to_active_tab_only(self):
        app = self._fake(current="attendance")
        calls = []
        app.attendance._on_key = lambda e: calls.append(("att", getattr(e, "keysym", "")))
        app.register._on_key = lambda e: calls.append(("reg", getattr(e, "keysym", "")))
        ug.FaceAttendanceApp._on_key(app, ev("space"))
        self.assertEqual(calls, [("att", "space")])
        app.current = "register"
        ug.FaceAttendanceApp._on_key(app, ev("space"))
        self.assertEqual(calls[-1], ("reg", "space"))

    def test_on_db_changed_syncs_both_tabs(self):
        app = self._fake(current="register")
        applied = []
        refreshed = []
        app.register.db = None
        app.register.db_path = Path("old.npz")
        app.register._refresh_people = lambda: refreshed.append(len(app.register.db))
        app.attendance.apply_db = lambda p, d: applied.append((Path(p), d))
        from src.database import FaceDatabase
        db = FaceDatabase()
        db.add_person("P1", "An", [np.ones(512, dtype=np.float32)])
        ug.FaceAttendanceApp.on_db_changed(app, "new.npz", db, source="register")
        self.assertIs(app.db, db)
        self.assertEqual(Path(app.db_path), Path("new.npz"))
        self.assertEqual(app.register.db_path, Path("new.npz"))
        self.assertEqual(len(applied), 1)
        self.assertEqual(refreshed, [])                 # tab Đăng ký tự làm mới sau khi lưu
        ug.FaceAttendanceApp.on_db_changed(app, "other.npz", db, source="attendance")
        self.assertEqual(refreshed, [1])

    def test_one_app_two_tabs_in_source(self):
        src = (PROJECT_ROOT / "scripts" / "app_gui.py").read_text(encoding="utf-8")
        self.assertIn("AttendanceApp(self, self.att_frame)", src)
        self.assertIn("RegisterApp(self, self.reg_frame)", src)
        self.assertIn('self.root.bind("<ButtonPress-1>", self._on_global_click, add="+")', src)
        build = (PROJECT_ROOT / "build_app.ps1").read_text(encoding="utf-8-sig")
        self.assertIn("scripts\\app_gui.py", build)
        self.assertNotIn("--name DangKyKhuonMat", build)
        self.assertNotIn("scripts\\attendance_gui.py", build)


if __name__ == "__main__":
    unittest.main(verbosity=2)
