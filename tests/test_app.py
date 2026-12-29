from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inference import (
    CheckpointUnavailable,
    ModelConfigError,
    _download_checkpoint,
    _huggingface_url,
    checkpoint_path,
    code_path,
    inference_device,
    model_config,
)
from app import create_app


class WebsiteRoutesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.client = create_app().test_client()

    def test_home_page_renders_indonesian_interface(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"SIBI Gesture Lab", response.data)
        self.assertIn(b"Unggah video", response.data)

    def test_model_catalog_shows_architectures_and_seeds(self) -> None:
        response = self.client.get("/api/models")
        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            [choice["id"] for choice in payload["choices"]], ["gru", "lstm"]
        )
        self.assertEqual(payload["choices"][0]["seeds"], [42, 45, 49])
        self.assertEqual(payload["default_model"], "gru")
        self.assertEqual(payload["default_seed"], 42)
        self.assertEqual(len(payload["models"]), 6)
        self.assertTrue(
            all(model["source"] == "huggingface" for model in payload["models"])
        )
        self.assertTrue(all(model["available"] for model in payload["models"]))
        self.assertTrue(
            all(isinstance(model["downloaded"], bool) for model in payload["models"])
        )
        self.assertEqual(payload["max_upload_mb"], 150)
        self.assertEqual(payload["device"], inference_device())

    def test_catalog_uses_external_config_and_relative_checkpoint_pattern(self) -> None:
        config = {
            "site_name": "Test Lab",
            "default_model": "compact",
            "default_seed": 9,
            "max_upload_mb": 12,
            "video_extensions": ["webm", ".mov"],
            "checkpoint_pattern": "weights/{model_id}-{seed}.pt",
            "models": [
                {
                    "id": "compact",
                    "name": "Compact Net",
                    "architecture": "gru",
                    "code_path": "model-code",
                    "seeds": [7, 9],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "settings.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with patch.dict("os.environ", {"GESTURE_CONFIG_PATH": str(config_path)}):
                app = create_app()
                client = app.test_client()
                payload = client.get("/api/models").get_json()
                self.assertIn("Test Lab", client.get("/").get_data(as_text=True))
                self.assertEqual(payload["default_model"], "compact")
                self.assertEqual(payload["default_seed"], 9)
                self.assertEqual(payload["max_upload_mb"], 12)
                self.assertEqual(payload["video_extensions"], ["mov", "webm"])
                self.assertEqual([item["seed"] for item in payload["models"]], [7, 9])
                self.assertEqual(
                    checkpoint_path("compact", 9),
                    Path(directory) / "weights/compact-9.pt",
                )
                self.assertEqual(code_path("compact"), Path(directory) / "model-code")

    def test_huggingface_checkpoint_downloads_to_cache(self) -> None:
        config = {
            "download_cache": "cache",
            "models": [
                {
                    "id": "hf",
                    "name": "HF Model",
                    "architecture": "gru",
                    "source": "huggingface",
                    "repo_id": "org/repo",
                    "revision": "main",
                    "checkpoint_pattern": "weights/{seed}.pt",
                    "seeds": [7],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "settings.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with patch.dict("os.environ", {"GESTURE_CONFIG_PATH": str(config_path)}):
                self.assertEqual(
                    _huggingface_url("hf", 7),
                    "https://huggingface.co/org/repo/resolve/main/weights/7.pt",
                )
                destination = checkpoint_path("hf", 7)
                self.assertEqual(
                    destination,
                    Path(directory) / "cache/org--repo/main/weights/7.pt",
                )
                with patch(
                    "inference.urllib.request.urlopen",
                    return_value=io.BytesIO(b"checkpoint"),
                ) as open_url:
                    downloaded = _download_checkpoint("hf", 7, destination)
                self.assertEqual(downloaded, destination)
                self.assertEqual(downloaded.read_bytes(), b"checkpoint")
                self.assertEqual(
                    open_url.call_args.args[0].full_url,
                    "https://huggingface.co/org/repo/resolve/main/weights/7.pt",
                )

    def test_huggingface_model_requires_repo_id(self) -> None:
        config = {
            "models": [
                {
                    "id": "hf",
                    "architecture": "gru",
                    "source": "huggingface",
                    "seeds": [1],
                }
            ]
        }
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "settings.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with patch.dict("os.environ", {"GESTURE_CONFIG_PATH": str(config_path)}):
                with self.assertRaisesRegex(ModelConfigError, "repo_id"):
                    model_config()

    def test_model_config_rejects_duplicate_ids(self) -> None:
        config = {
            "models": [
                {"id": "same", "architecture": "gru", "seeds": [1]},
                {"id": "same", "architecture": "lstm", "seeds": [2]},
            ]
        }
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "settings.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with patch.dict("os.environ", {"GESTURE_CONFIG_PATH": str(config_path)}):
                with self.assertRaisesRegex(ModelConfigError, "ID model duplikat"):
                    model_config()

    def test_model_config_rejects_invalid_upload_limit(self) -> None:
        config = {
            "max_upload_mb": 0,
            "models": [{"id": "one", "architecture": "gru", "seeds": [1]}],
        }
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "settings.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with patch.dict("os.environ", {"GESTURE_CONFIG_PATH": str(config_path)}):
                with self.assertRaisesRegex(ModelConfigError, "max_upload_mb"):
                    model_config()

    def test_camera_reports_missing_checkpoint_as_actionable_error(self) -> None:
        with patch(
            "app.start_live_session",
            side_effect=CheckpointUnavailable("checkpoint missing"),
        ):
            response = self.client.post(
                "/api/live/start",
                json={"architecture": "gru", "seed": 42},
            )
        self.assertEqual(response.status_code, 409)
        self.assertIn("checkpoint missing", response.get_json()["error"])

    def test_video_upload_returns_prediction(self) -> None:
        expected = {
            "architecture": "lstm",
            "seed": 45,
            "frames_processed": 60,
            "frames_with_hand": 55,
            "frames_without_hand": 5,
            "windows": 4,
            "label": "A",
            "confidence": 0.8,
            "top5": [{"label": "A", "probability": 0.8}],
            "sequence_length": 30,
        }
        with patch("app.analyze_video", return_value=expected) as analyze:
            response = self.client.post(
                "/api/predict/video",
                data={
                    "architecture": "lstm",
                    "seed": "45",
                    "video": (io.BytesIO(b"video"), "sample.mp4", "video/mp4"),
                },
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), expected)
        self.assertEqual(analyze.call_args.args[:2], ("lstm", 45))

    def test_video_upload_limit_uses_current_config(self) -> None:
        config = {
            "max_upload_mb": 1,
            "video_extensions": ["mp4"],
            "models": [{"id": "one", "architecture": "gru", "seeds": [1]}],
        }
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "settings.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with patch.dict("os.environ", {"GESTURE_CONFIG_PATH": str(config_path)}):
                client = create_app().test_client()
                response = client.post(
                    "/api/predict/video",
                    data={
                        "architecture": "one",
                        "seed": "1",
                        "video": (
                            io.BytesIO(b"x" * (1024 * 1024)),
                            "sample.mp4",
                            "video/mp4",
                        ),
                    },
                    content_type="multipart/form-data",
                )
        self.assertEqual(response.status_code, 413)
        self.assertIn("1 MB", response.get_json()["error"])

    def test_rejects_unsupported_upload_extension(self) -> None:
        response = self.client.post(
            "/api/predict/video",
            data={
                "architecture": "gru",
                "seed": "42",
                "video": (io.BytesIO(b"not video"), "sample.exe", "video/mp4"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("Format video tidak didukung", response.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
