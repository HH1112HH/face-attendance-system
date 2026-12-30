"""Kiểm thử âm báo 'ting' (src/notify.py) và phối hợp với GUI chấm công."""
from __future__ import annotations

import sys
import types
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import attendance_gui as ag  # noqa: E402
from src.attendance import AttendanceSession  # noqa: E402
from src.config import load_config  # noqa: E402
from src.database import MatchResult  # noqa: E402
from src.notify import (CHIME_STATUSES, chime_enabled, outcome_status,  # noqa: E402
                        play_chime, should_chime)


def _mr(pid: str = "E1", sim: float = 0.9) -> MatchResult:
    return MatchResult(pid, "An", sim, True, 0.1, pid)


class TestShouldChime(unittest.TestCase):
    def test_true_for_on_time_statuses(self):
        for st in ("CÓ MẶT", "VỀ ĐÚNG GIỜ"):
            self.assertTrue(should_chime(st), st)
        self.assertEqual(CHIME_STATUSES, {"CÓ MẶT", "VỀ ĐÚNG GIỜ"})

    def test_false_for_other_statuses(self):
        for st in ("ĐI TRỄ", "VỀ SỚM", "NGƯỜI LẠ", "VẮNG", "", None):
            self.assertFalse(should_chime(st), repr(st))


class TestChimeConfig(unittest.TestCase):
    def test_enabled_default_and_from_config(self):
        self.assertTrue(chime_enabled(None))
        self.assertTrue(chime_enabled({}))
        self.assertFalse(chime_enabled({"notify": {"chime_enabled": False}}))
        cfg = load_config()
        self.assertIs(cfg["notify"]["chime_enabled"], True)      # configs/default.yaml: bật
        self.assertTrue(chime_enabled(cfg))


class TestOutcomeStatus(unittest.TestCase):
    def test_fake_session(self):
        ev1 = types.SimpleNamespace(status="CÓ MẶT")
        ev2 = types.SimpleNamespace(status="VỀ SỚM")
        fake = types.SimpleNamespace(events=[ev1, ev2])
        self.assertEqual(outcome_status(fake, 0), "VỀ SỚM")
        self.assertEqual(outcome_status(fake, 1), "VỀ SỚM")
        self.assertIsNone(outcome_status(fake, 2))
        self.assertIsNone(outcome_status(types.SimpleNamespace(events=[]), 0))

    def test_after_real_records_and_cooldown(self):
        s = AttendanceSession("2026-12-29", [{"person_id": "E1", "name": "An"}], cooldown_seconds=30)
        n0 = len(s.events)
        s.record(_mr(), datetime(2026, 12, 29, 8, 30))
        self.assertEqual(outcome_status(s, n0), "CÓ MẶT")              # đúng giờ -> kêu
        self.assertTrue(should_chime(outcome_status(s, n0)))
        n1 = len(s.events)
        self.assertIsNone(s.record(_mr(), datetime(2026, 12, 29, 8, 30, 10)))  # trong cooldown
        self.assertIsNone(outcome_status(s, n1))                        # không có sự kiện mới -> im
        n2 = len(s.events)
        s.record(_mr(), datetime(2026, 12, 29, 16, 40))
        self.assertEqual(outcome_status(s, n2), "VỀ SỚM")               # về sớm -> im
        self.assertFalse(should_chime(outcome_status(s, n2)))
        n3 = len(s.events)
        s.record(_mr(), datetime(2026, 12, 29, 17, 1))
        self.assertEqual(outcome_status(s, n3), "VỀ ĐÚNG GIỜ")          # về đúng giờ -> kêu
        self.assertTrue(should_chime(outcome_status(s, n3)))
        s2 = AttendanceSession("2026-12-29", [{"person_id": "E1", "name": "An"}], cooldown_seconds=0)
        n4 = len(s2.events)
        s2.record(_mr(), datetime(2026, 12, 29, 9, 16))
        self.assertEqual(outcome_status(s2, n4), "ĐI TRỄ")              # đi trễ -> im
        self.assertFalse(should_chime(outcome_status(s2, n4)))


class _FakeWinsound:
    MB_ICONASTERISK = 64

    def __init__(self):
        self.calls = []

    def MessageBeep(self, kind):
        self.calls.append(kind)


class TestPlayChime(unittest.TestCase):
    def test_calls_windows_message_beep(self):
        fake = _FakeWinsound()
        with mock.patch.dict(sys.modules, {"winsound": fake}):
            self.assertTrue(play_chime())
        self.assertEqual(fake.calls, [64])

    def test_missing_winsound_is_safe(self):
        with mock.patch.dict(sys.modules, {"winsound": None}):
            self.assertFalse(play_chime())

    def test_message_beep_error_is_safe(self):
        class _Bad:
            MB_ICONASTERISK = 64

            def MessageBeep(self, kind):
                raise RuntimeError("no audio device")

        with mock.patch.dict(sys.modules, {"winsound": _Bad()}):
            self.assertFalse(play_chime())


class TestGuiMaybeChime(unittest.TestCase):
    def test_respects_status_and_flag(self):
        fake = types.SimpleNamespace(chime_on=True)
        with mock.patch.object(ag, "play_chime") as p:
            self.assertTrue(ag.AttendanceApp._maybe_chime(fake, "CÓ MẶT"))
            self.assertTrue(ag.AttendanceApp._maybe_chime(fake, "VỀ ĐÚNG GIỜ"))
            self.assertFalse(ag.AttendanceApp._maybe_chime(fake, "ĐI TRỄ"))
            self.assertFalse(ag.AttendanceApp._maybe_chime(fake, "VỀ SỚM"))
            self.assertFalse(ag.AttendanceApp._maybe_chime(fake, "NGƯỜI LẠ"))
            self.assertFalse(ag.AttendanceApp._maybe_chime(fake, None))
            self.assertEqual(p.call_count, 2)          # chỉ kêu cho CÓ MẶT + VỀ ĐÚNG GIỜ
        fake_off = types.SimpleNamespace(chime_on=False)
        with mock.patch.object(ag, "play_chime") as p:
            self.assertFalse(ag.AttendanceApp._maybe_chime(fake_off, "CÓ MẶT"))
            p.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
