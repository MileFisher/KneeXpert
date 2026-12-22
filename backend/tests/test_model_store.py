import tempfile
import unittest
from pathlib import Path
from unittest import mock

from shared import model_store


class ModelStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.local_dir = Path(self.tmp.name)
        self.filename = "best_macs_net.pth"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_local_mode_uses_existing_and_raises_when_missing(self) -> None:
        with mock.patch.dict("os.environ", {"MODEL_SOURCE": "local"}):
            self.assertFalse(model_store.model_is_available("mri", self.filename, self.local_dir))
            with self.assertRaises(FileNotFoundError):
                model_store.resolve_model_path("mri", self.filename, self.local_dir)

            target = self.local_dir / self.filename
            target.write_bytes(b"weights")
            self.assertTrue(model_store.model_is_available("mri", self.filename, self.local_dir))
            self.assertEqual(
                model_store.resolve_model_path("mri", self.filename, self.local_dir),
                target,
            )

    def test_auto_mode_prefers_local_then_falls_back_to_hf(self) -> None:
        fake_hf = mock.Mock(return_value="/cache/mri/best_macs_net.pth")
        with mock.patch.dict(
            "os.environ",
            {"MODEL_SOURCE": "auto", "HF_MODEL_REPO": "qchau/kneexpert-models"},
        ), mock.patch.dict("sys.modules", {"huggingface_hub": mock.Mock(hf_hub_download=fake_hf)}):
            # Missing locally -> falls back to HF
            self.assertTrue(model_store.model_is_available("mri", self.filename, self.local_dir))
            resolved = model_store.resolve_model_path("mri", self.filename, self.local_dir)
            self.assertEqual(resolved, Path("/cache/mri/best_macs_net.pth"))
            fake_hf.assert_called_once_with(
                repo_id="qchau/kneexpert-models",
                filename="mri/best_macs_net.pth",
                token=None,
            )

            # Present locally -> skips HF download
            fake_hf.reset_mock()
            target = self.local_dir / self.filename
            target.write_bytes(b"local")
            resolved = model_store.resolve_model_path("mri", self.filename, self.local_dir)
            self.assertEqual(resolved, target)
            fake_hf.assert_not_called()

    def test_huggingface_mode_always_fetches_from_hf(self) -> None:
        target = self.local_dir / self.filename
        target.write_bytes(b"local")
        fake_hf = mock.Mock(return_value="/cache/mri/best_macs_net.pth")
        with mock.patch.dict(
            "os.environ",
            {"MODEL_SOURCE": "huggingface", "HF_MODEL_REPO": "qchau/kneexpert-models"},
        ), mock.patch.dict("sys.modules", {"huggingface_hub": mock.Mock(hf_hub_download=fake_hf)}):
            self.assertEqual(model_store.model_origin("mri", self.filename, self.local_dir), "huggingface")
            resolved = model_store.resolve_model_path("mri", self.filename, self.local_dir)
            self.assertEqual(resolved, Path("/cache/mri/best_macs_net.pth"))
            fake_hf.assert_called_once()


if __name__ == "__main__":
    unittest.main()
