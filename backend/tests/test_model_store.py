import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from shared import local_db, model_store


class ModelStoreAndDbTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.local_dir = self.root / "mri"
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self.db_patch = mock.patch.object(local_db, "DB_PATH", self.root / "test.db")
        self.db_patch.start()
        self.filename = "best_macs_net.pth"

    def tearDown(self) -> None:
        self.db_patch.stop()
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
            self.assertTrue(model_store.model_is_available("mri", self.filename, self.local_dir))
            resolved = model_store.resolve_model_path("mri", self.filename, self.local_dir)
            self.assertEqual(resolved, Path("/cache/mri/best_macs_net.pth"))
            fake_hf.assert_called_once_with(
                repo_id="qchau/kneexpert-models",
                filename="mri/best_macs_net.pth",
                token=None,
            )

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

    def test_runtime_setting_and_local_download_worker(self) -> None:
        self.assertEqual(model_store.get_model_source(), "huggingface")
        model_store.set_model_source("local")
        self.assertEqual(model_store.get_model_source(), "local")

        cached_src = self.root / "cached.pth"
        cached_src.write_bytes(b"fake-ckpt")
        fake_hf = mock.Mock(return_value=str(cached_src))
        xray_dir = self.root / "xray"
        mri_dir = self.root / "mri_dl"

        with mock.patch.dict("sys.modules", {"huggingface_hub": mock.Mock(hf_hub_download=fake_hf)}):
            state = model_store.start_local_download(
                filenames=[self.filename],
                xray_dir=xray_dir,
                mri_dir=mri_dir,
            )
            self.assertEqual(state["total"], 1)
            for _ in range(50):
                if not model_store.get_download_status()["running"]:
                    break
                time.sleep(0.02)

        final_state = model_store.get_download_status()
        self.assertFalse(final_state["running"])
        self.assertEqual(final_state["completed"], 1)
        self.assertEqual(final_state["failed"], [])
        self.assertTrue((mri_dir / self.filename).is_file())

    def test_sqlite_patient_sync_and_upsert(self) -> None:
        seeded = local_db.sync_patients([{"id": "PT-1", "name": "Alice", "report": {"findings": ["A"]}}])
        self.assertEqual(len(seeded), 1)
        local_db.upsert_patient({"id": "PT-1", "name": "Alice", "report": {"findings": ["Confirmed"]}})
        # Subsequent sync must not overwrite confirmed findings
        after = local_db.sync_patients([{"id": "PT-1", "name": "Alice", "report": {"findings": ["A"]}}])
        self.assertEqual(after[0]["report"]["findings"], ["Confirmed"])

    def test_llm_huggingface_provider_chat(self) -> None:
        from rag import ollama_client

        ollama_client.set_llm_provider("huggingface")
        ollama_client.set_hf_llm_model("meta-llama/Llama-3.1-8B-Instruct")
        ollama_client.set_hf_token("hf_test_token")
        self.assertEqual(ollama_client.resolve_active_backend(), "huggingface")
        self.assertTrue(ollama_client.is_available())
        self.assertEqual(
            ollama_client.active_provider_label(),
            "meta-llama/Llama-3.1-8B-Instruct via Hugging Face",
        )

        fake_resp = mock.Mock(status_code=200)
        fake_resp.json.return_value = {"choices": [{"message": {"content": '{"synthesis":"ok","next_steps":[]}'}}]}
        fake_client = mock.MagicMock()
        fake_client.__enter__.return_value.post.return_value = fake_resp
        with mock.patch("httpx.Client", return_value=fake_client):
            out = ollama_client.chat([{"role": "user", "content": "hi"}], temperature=0.1)
        self.assertIn("synthesis", out)

    def test_find_installed_meditron_model_fallbacks(self) -> None:
        from rag import ollama_client

        self.assertEqual(
            ollama_client.find_installed_meditron_model(
                ["llama3:latest", "meditron3-8b:latest", "meditron:latest"]
            ),
            "meditron3-8b:latest",
        )
        self.assertEqual(
            ollama_client.find_installed_meditron_model(
                ["hf.co/mradermacher/Meditron3-8B-GGUF:Q4_K_M", "meditron:latest"]
            ),
            "hf.co/mradermacher/Meditron3-8B-GGUF:Q4_K_M",
        )
        self.assertEqual(
            ollama_client.find_installed_meditron_model(["meditron:7b"]),
            "meditron:7b",
        )
        self.assertIsNone(ollama_client.find_installed_meditron_model(["llama3.1:8b"]))


if __name__ == "__main__":
    unittest.main()
