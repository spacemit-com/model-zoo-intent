"""Catalog and cache tests. No native library, model, or network required."""
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

MODULE = Path(__file__).resolve().parents[1] / "python/spacemit_intent/models.py"
SPEC = importlib.util.spec_from_file_location("sdk.models", MODULE)
sdk = importlib.util.module_from_spec(SPEC)
native = mock.Mock()
native.IntentConfig.available_presets.return_value = ["laya"]
with mock.patch.dict(sys.modules, {"sdk._spacemit_intent": native}):
    SPEC.loader.exec_module(sdk)

PILOT = "laya-go2-pilot-q-v1"


class ModelsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_catalog_keeps_generic_default_and_filters_unbuilt_backends(self):
        models = sdk._catalog()["models"]
        self.assertEqual([m["id"] for m in models if m["default"]], ["laya-multilingual-v1"])
        self.assertEqual(sdk.available_models(), ["laya-multilingual-v1", PILOT])
        for m in models:
            if m["engine"]["backend"] == "laya":
                self.assertEqual(sorted(m["check"]), sorted(m["id"]+"/"+k for k in m["file_sha256"]))
                self.assertTrue({"base.data", "model.onnx", "spacemit_ep.json"} <= m["file_sha256"].keys())

    def test_no_fallback(self):
        with mock.patch.object(sdk, "_fetch_model") as fetch:
            with self.assertRaises(ValueError):
                sdk.ensure_model("../pilot", root=self.root)
            with self.assertRaises(FileNotFoundError):
                sdk.ensure_model(PILOT, root=self.root, offline=True)
            with mock.patch.dict(os.environ, SPACEMIT_INTENT_DOWNLOAD="0"):
                with self.assertRaises(FileNotFoundError):
                    sdk.ensure_model(PILOT, root=self.root)
            fetch.assert_not_called()

    def test_download_and_offline_cache_are_verified(self):
        m = sdk._release(PILOT)
        m["file_sha256"] = {"model.onnx": hashlib.sha256(b"real").hexdigest()}

        def download(name, url, sha, files, bare, target):
            self.assertEqual((name, sha, files, bare), (PILOT, m["files"][0]["sha256"], ["model.onnx"], False))
            self.assertTrue(url.endswith(PILOT + ".tar.gz"))
            Path(target).mkdir()
            (Path(target) / files[0]).write_bytes(b"real")

        with mock.patch.object(sdk, "_release", return_value=m), \
                mock.patch.dict(os.environ, SPACEMIT_INTENT_DOWNLOAD="1"), \
                mock.patch.object(sdk, "_fetch_model", side_effect=download) as fetch:
            path = sdk.ensure_model(PILOT, root=self.root)
            self.assertEqual(path, self.root / PILOT)
            self.assertEqual(sdk.ensure_model(PILOT, root=self.root, offline=True), path)
            (path / "model.onnx").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                sdk.ensure_model(PILOT, root=self.root)
            fetch.assert_called_once()
            self.assertEqual((path / "model.onnx").read_bytes(), b"wrong")

    def test_failed_import_keeps_destination_empty(self):
        source = self.root / "archive"
        source.touch()
        with mock.patch.object(sdk, "_fetch_model", side_effect=RuntimeError("checksum")) as fetch:
            with self.assertRaises(RuntimeError):
                sdk.ensure_model(PILOT, root=self.root, archive=source)
            self.assertEqual(fetch.call_args.args[1], source.resolve().as_uri())
            self.assertEqual(list(self.root.iterdir()), [source])


if __name__ == "__main__":
    unittest.main()
