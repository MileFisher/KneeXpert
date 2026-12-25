"""Unit tests for scripts/setup.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import setup as setup_cli


class SetupCliTests(unittest.TestCase):
    def test_resolve_install_dir_keeps_kneexpert_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "Downloads"
            parent.mkdir()
            self.assertEqual(
                setup_cli.resolve_install_dir(parent),
                (parent / "KneeXpert").resolve(),
            )
            already_named = parent / "KneeXpert"
            self.assertEqual(
                setup_cli.resolve_install_dir(already_named),
                already_named.resolve(),
            )

    def test_save_app_location_and_write_backend_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "KneeXpert"
            (root / "backend").mkdir(parents=True)
            (root / "backend" / ".env.example").write_text(
                "PORT=9000\nMODEL_SOURCE=auto\n", encoding="utf-8"
            )

            cfg = Path(tmp) / ".kneexpert" / "app_path"
            setup_cli.save_app_location(root, config_file=cfg)
            self.assertEqual(cfg.read_text(encoding="utf-8").strip(), str(root.resolve()))

            env_path = setup_cli.write_backend_env(root, "local")
            env_text = env_path.read_text(encoding="utf-8")
            self.assertIn("PORT=9000", env_text)
            self.assertIn("MODEL_SOURCE=local", env_text)
            self.assertNotIn("MODEL_SOURCE=auto", env_text)

    def test_install_to_directory_skips_ignored_and_rejects_nested(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src_repo"
            (src / "backend").mkdir(parents=True)
            (src / "backend" / "app.py").write_text("# app\n", encoding="utf-8")
            (src / "node_modules" / "pkg").mkdir(parents=True)
            (src / "node_modules" / "pkg" / "index.js").write_text("", encoding="utf-8")

            dst = Path(tmp) / "installed"
            setup_cli.install_to_directory(src, dst)
            self.assertTrue((dst / "backend" / "app.py").is_file())
            self.assertFalse((dst / "node_modules").exists())

            with self.assertRaises(ValueError):
                setup_cli.install_to_directory(src, src / "nested")

    def test_install_shortcut_macos_and_linux(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            app_dir = Path(tmp) / "KneeXpert"
            mac_bundle = app_dir / "application" / "macos" / "KneeXpert.app" / "Contents" / "MacOS"
            mac_bundle.mkdir(parents=True)
            (mac_bundle / "KneeXpert").write_text("#!/bin/sh\n", encoding="utf-8")
            (app_dir / "application" / "linux").mkdir(parents=True)
            (app_dir / "application" / "linux" / "KneeXpert.sh").write_text("#!/bin/sh\n", encoding="utf-8")

            mac_shortcut = setup_cli.install_shortcut(app_dir, "user_apps", system_name="Darwin", home_dir=home)
            self.assertIsNotNone(mac_shortcut)
            self.assertTrue((home / "Applications" / "KneeXpert.app" / "Contents" / "MacOS" / "KneeXpert").is_file())

            linux_shortcut = setup_cli.install_shortcut(app_dir, "linux_menu", system_name="Linux", home_dir=home)
            self.assertIsNotNone(linux_shortcut)
            desktop_text = linux_shortcut.read_text(encoding="utf-8")
            self.assertIn(str(app_dir / "application" / "linux" / "KneeXpert.sh"), desktop_text)


if __name__ == "__main__":
    unittest.main()
