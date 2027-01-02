"""Kiểm thử tài nguyên thương hiệu: logo giao diện + biểu tượng .exe."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import assets  # noqa: E402


class TestBrandAssets(unittest.TestCase):
    def test_logo_and_icon_exist_and_are_valid(self):
        self.assertTrue(assets.logo_path().exists())
        self.assertTrue(assets.icon_path().exists())
        with Image.open(assets.logo_path()) as im:
            self.assertEqual(im.size, (512, 512))
            self.assertEqual(im.mode, "RGBA")
            # góc bo tròn trong suốt, tâm logo đục
            self.assertEqual(im.getpixel((0, 0))[3], 0)
            self.assertEqual(im.getpixel((256, 256))[3], 255)
        with Image.open(assets.icon_path()) as ico:
            sizes = ico.info.get("sizes") or set()
            for size in ((16, 16), (32, 32), (48, 48), (256, 256)):
                self.assertIn(size, sizes)

    def test_asset_path_when_running_from_source(self):
        self.assertEqual(assets.asset_path("logo_app.png"),
                         PROJECT_ROOT / "assets" / "logo_app.png")
        self.assertEqual(assets.logo_path(), PROJECT_ROOT / "assets" / "logo_app.png")
        self.assertEqual(assets.icon_path(), PROJECT_ROOT / "assets" / "logo_app.ico")

    def test_load_logo_rgba_resizes_and_handles_missing_file(self):
        img = assets.load_logo_rgba(64)
        self.assertIsNotNone(img)
        self.assertEqual(img.size, (64, 64))
        self.assertEqual(img.mode, "RGBA")
        with mock.patch.object(assets, "logo_path", return_value=Path("khong_ton_tai.png")):
            self.assertIsNone(assets.load_logo_rgba(64))

    def test_frozen_prefers_assets_next_to_exe_then_bundle(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            exe_dir = tmp / "app"
            meipass = tmp / "bundle"
            (exe_dir / "assets").mkdir(parents=True)
            (meipass / "assets").mkdir(parents=True)
            exe_asset = exe_dir / "assets" / "logo_app.png"
            bundled_asset = meipass / "assets" / "logo_app.png"
            bundled_asset.write_bytes(b"bundle")
            with mock.patch.object(assets.sys, "frozen", True, create=True), \
                    mock.patch.object(assets.sys, "executable", str(exe_dir / "ChamCongKhuonMat.exe")), \
                    mock.patch.object(assets.sys, "_MEIPASS", str(meipass), create=True):
                # Chỉ có bản trong gói -> dùng bản trong gói
                self.assertEqual(assets.asset_path("logo_app.png").resolve(), bundled_asset.resolve())
                # Có bản cạnh .exe -> ưu tiên bản cạnh .exe (thay logo được không cần build lại)
                exe_asset.write_bytes(b"exe")
                self.assertEqual(assets.asset_path("logo_app.png").resolve(), exe_asset.resolve())
                # Thiếu cả hai -> trả về vị trí mong đợi cạnh .exe
                self.assertEqual(assets.asset_path("khac.png").resolve(),
                                 (exe_dir / "assets" / "khac.png").resolve())

    def test_guis_and_build_use_logo(self):
        # Ứng dụng hợp nhất: 1 logo trên thanh tiêu đề dùng chung + icon cửa sổ/taskbar + icon .exe
        app = (PROJECT_ROOT / "scripts" / "app_gui.py").read_text(encoding="utf-8")
        build = (PROJECT_ROOT / "build_app.ps1").read_text(encoding="utf-8-sig")
        self.assertIn("set_window_icon(self.root)", app)
        self.assertIn("load_logo_rgba(42)", app)
        self.assertIn("APP_TITLE", app)
        # 2 tab con không tự dựng header logo riêng để không tràn chiều cao cửa sổ
        att = (PROJECT_ROOT / "scripts" / "attendance_gui.py").read_text(encoding="utf-8")
        reg = (PROJECT_ROOT / "scripts" / "register_gui.py").read_text(encoding="utf-8")
        self.assertNotIn("load_logo_rgba", att)
        self.assertNotIn("load_logo_rgba", reg)
        self.assertIn('logo_app.ico', build)
        self.assertIn('"--icon", $Icon', build)
        self.assertIn('"--add-data", "$AssetsDir;assets"', build)
        self.assertIn('Copy-Item $AssetsDir (Join-Path $App "assets") -Recurse', build)


if __name__ == "__main__":
    unittest.main()
