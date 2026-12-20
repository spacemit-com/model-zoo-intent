# Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Offline checks for nightly artifact provenance and SDK response contracts."""

import copy
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import nightly_smoke as smoke
from test_integration import check_response as check_laya_response
from test_kev_integration import check_response as check_kev_response


class NightlySmokeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.artifacts = self.root / "artifacts"
        self.artifacts.mkdir()
        self.model_dir = self.root / "model"
        self.model_dir.mkdir()

    def artifact(self, name):
        path = self.artifacts / name
        path.write_bytes(name.encode())
        return path

    def test_laya_requires_exact_library_set(self):
        expected = {self.artifact(name) for name in ("libonnxruntime.so.1", "libspacemit_ep.so.2", "libspert.so.1")}
        with patch.object(smoke, "mappings", return_value=expected):
            self.assertEqual({Path(x["path"]) for x in smoke.check_laya(self.artifacts)}, expected)
        with patch.object(smoke, "mappings", return_value=expected - {self.artifacts / "libspert.so.1"}):
            with self.assertRaisesRegex(RuntimeError, "did not map the expected artifacts"):
                smoke.check_laya(self.artifacts)
        with patch.object(smoke, "mappings", return_value=expected | {Path("/usr/lib/libspacemit_ep.so.2")}):
            with self.assertRaisesRegex(RuntimeError, "outside the artifact bundle"):
                smoke.check_laya(self.artifacts)

    def test_laya_optional_library_must_come_from_bundle(self):
        """libspine_tcm is not required, but a board copy must not be accepted."""
        expected = {self.artifact(name) for name in ("libonnxruntime.so.1", "libspacemit_ep.so.2", "libspert.so.1")}
        bundled = self.artifact("libspine_tcm.so.3")
        with patch.object(smoke, "mappings", return_value=expected | {bundled}):
            paths = {Path(x["path"]) for x in smoke.check_laya(self.artifacts)}
        self.assertIn(bundled, paths)
        board_copy = self.root / "usr-libspine_tcm.so.3"
        board_copy.touch()
        with patch.object(smoke, "mappings", return_value=expected | {board_copy}):
            with self.assertRaisesRegex(RuntimeError, "outside the artifact bundle"):
                smoke.check_laya(self.artifacts)

    def test_laya_rejects_a_second_core_library_inside_the_bundle(self):
        """Two versions of a core library mean a different runtime is loaded."""
        expected = {self.artifact(name) for name in ("libonnxruntime.so.1", "libspacemit_ep.so.2", "libspert.so.1")}
        second = self.artifact("libspacemit_ep.so.1.0.0")
        with patch.object(smoke, "mappings", return_value=expected | {second}):
            with self.assertRaisesRegex(RuntimeError, "second copy of a core library"):
                smoke.check_laya(self.artifacts)

    def test_artifact_symlink_cannot_escape_bundle(self):
        external = self.root / "system-server"
        external.touch()
        (self.artifacts / "llama-server").symlink_to(external)
        with self.assertRaisesRegex(ValueError, "not a file inside"):
            smoke.artifact_file(self.artifacts, "llama-server")

    def test_pinned_gguf_required(self):
        name = next(iter(smoke.MODEL_HASHES["kev"]))
        model = self.model_dir / name
        model.write_bytes(b"different model")
        with self.assertRaisesRegex(ValueError, "model SHA256 mismatch"):
            smoke.model_identity("kev", self.model_dir)
        with patch.dict(smoke.MODEL_HASHES, {"kev": {name: smoke.identity(model)["sha256"]}}):
            self.assertEqual(smoke.model_identity("kev", self.model_dir), [smoke.identity(model)])
            (self.model_dir / "another.gguf").touch()
            with self.assertRaisesRegex(ValueError, "only the pinned GGUF"):
                smoke.model_identity("kev", self.model_dir)

    def test_missing_staged_sdk_does_not_import_any_sdk(self):
        with patch.dict(os.environ, {"PYTHONPATH": str(self.artifacts)}), patch.object(smoke, "import_module") as load:
            with self.assertRaisesRegex(ValueError, "no staged intent SDK"):
                smoke.load_sdk()
            load.assert_not_called()

    def test_system_site_packages_is_not_a_staged_sdk(self):
        """A board-installed SDK under /usr must never satisfy the staged-SDK check."""
        for system_parent in ("/usr/lib/python3/dist-packages", "/usr/local/lib/python3.12/site-packages", "/opt/sdk"):
            with patch.dict(os.environ, {"PYTHONPATH": system_parent}), \
                    patch.object(smoke, "import_module") as load:
                with self.assertRaisesRegex(ValueError, "system directory"):
                    smoke.load_sdk()
                load.assert_not_called()

    def test_symlink_into_system_directory_is_rejected(self):
        """A staging path that resolves into a system install must be rejected."""
        fake_root = self.root / "fake-system"
        package = fake_root / "sdk" / "spacemit_intent"
        package.mkdir(parents=True)
        (package / "__init__.py").touch()
        staging = self.root / "staging"
        staging.symlink_to(fake_root / "sdk")
        with patch.object(smoke, "SYSTEM_ROOTS", (str(fake_root),)), \
                patch.dict(os.environ, {"PYTHONPATH": str(staging)}), \
                patch.object(smoke, "import_module") as load:
            with self.assertRaisesRegex(ValueError, "resolves into a system directory"):
                smoke.load_sdk()
            load.assert_not_called()

    def test_system_location_uses_path_components(self):
        """Prefixes of unrelated names must not be treated as system roots."""
        for path in ("/opt-build/sdk", "/optimum/staging", "/users/staging", "/tmp/sdk"):
            self.assertFalse(smoke.system_location(Path(path)), path)
        for path in ("/opt/sdk", "/usr/lib/python3", "/usr/local/lib/x",
                     "/srv/venv/lib/python3.12/site-packages", "/etc/sdk"):
            self.assertTrue(smoke.system_location(Path(path)), path)

    def test_artifact_dir_must_not_be_a_system_directory(self):
        """The artifact directory is the trust root; it cannot be a board install."""
        sonames = ("libonnxruntime.so.1", "libspacemit_ep.so.2", "libspert.so.1")
        for name in sonames:
            (self.artifacts / name).write_bytes(name.encode())
        with patch.object(smoke, "SYSTEM_ROOTS", (str(self.artifacts),)), \
                patch.object(sys, "argv", ["nightly_smoke.py", "--backend", "laya",
                                           "--artifact-dir", str(self.artifacts),
                                           "--model-dir", str(self.model_dir),
                                           "--build-ref", "a" * 40]):
            with self.assertRaises(SystemExit):
                smoke.main()

    def test_native_binding_is_checked_before_import(self):
        """A staged wrapper without its extension must fail before any import."""
        package = self.artifacts / "spacemit_intent"
        package.mkdir()
        (package / "__init__.py").write_text("raise AssertionError('must not run')\n")
        with patch.dict(os.environ, {"PYTHONPATH": str(self.artifacts)}), \
                patch.object(smoke, "import_module") as load:
            with self.assertRaisesRegex(ValueError, "no native binding"):
                smoke.load_sdk()
            load.assert_not_called()

    def test_only_the_staged_intent_package_is_accepted(self):
        package = self.artifacts / "spacemit_unrelated"
        package.mkdir()
        (package / "__init__.py").write_text("raise AssertionError('must not run')\\n")
        with patch.dict(os.environ, {"PYTHONPATH": str(self.artifacts)}):
            with self.assertRaisesRegex(ValueError, "no staged intent SDK"):
                smoke.load_sdk()

    def test_build_ref_comes_from_the_artifact_manifest(self):
        """The reported commit must be the one the bundle was built from."""
        manifest = self.artifacts.parent / "llama-build-inputs.env"
        manifest.write_text("AISS_LLAMA_SHA=%s\n" % ("b" * 40))
        record, sha = smoke.artifact_build_ref(self.artifacts, "kev")
        self.assertEqual(sha, "b" * 40)
        self.assertEqual(record["sha256"], smoke.identity(manifest)["sha256"])
        with self.assertRaisesRegex(ValueError, "missing aiss-build-inputs.env"):
            smoke.artifact_build_ref(self.artifacts, "laya")
        manifest.write_text("AISS_LLAMA_SHA=not-a-sha\n")
        with self.assertRaisesRegex(ValueError, "invalid AISS_LLAMA_SHA"):
            smoke.artifact_build_ref(self.artifacts, "kev")
        manifest.unlink()
        with self.assertRaisesRegex(ValueError, "carries no build manifest"):
            smoke.artifact_build_ref(self.artifacts, "kev")

    def test_kev_checks_server_child_model_and_libraries(self):
        server = self.artifact("llama-server")
        model = self.model_dir / "test.gguf"
        model.touch()
        loaded = {self.artifact(name) for name in ("libllama.so.0", "libggml.so.0", "libggml-spacemit.so.0")}
        real_path = Path

        def proc_path(value):
            if str(value).endswith("/children"):
                return SimpleNamespace(read_text=lambda: "123")
            if str(value) == "/proc/123/exe":
                return SimpleNamespace(resolve=lambda **_: server)
            if str(value) == "/proc/123/cmdline":
                return SimpleNamespace(read_bytes=lambda: b"llama-server\0--model\0" + os.fsencode(model) + b"\0")
            return real_path(value)

        with patch.object(smoke, "Path", side_effect=proc_path), patch.object(smoke, "mappings", return_value=loaded):
            self.assertEqual(smoke.check_kev(self.artifacts, server, model)["server"], smoke.identity(server))
        system = self.root / "libggml-spacemit.so.0"
        system.touch()
        with patch.object(smoke, "Path", side_effect=proc_path), \
                patch.object(smoke, "mappings", return_value=loaded | {system}):
            with self.assertRaisesRegex(ValueError, "not a file inside"):
                smoke.check_kev(self.artifacts, server, model)

    def test_response_contract_not_business_accuracy(self):
        request = json.loads((smoke.ROOT / "examples/request.json").read_text())
        kev = {"answers": {"intent": {"type": "choice", "choice": "chat", "confidence": .5,
                                      "probabilities": {"fetch": .1, "chat": .8, "stop": .1}},
                           "is_request": {"type": "noul", "noul": .2, "confidence": .8}},
               "usage": {"input_tokens": 31, "output_tokens": 0}}
        check_kev_response(request, kev)
        laya = copy.deepcopy(kev)
        for answer in laya["answers"].values():
            answer.update(confidence=.5, action={"act_probability": .5})
        check_laya_response(request, laya)
        for checker, result in ((check_kev_response, kev), (check_laya_response, laya)):
            malformed = copy.deepcopy(result)
            malformed["answers"]["intent"]["probabilities"] = {"chat": .8, "fetch": .1, "stop": .1}
            with self.assertRaisesRegex(AssertionError, "order differs"):
                checker(request, malformed)


if __name__ == "__main__":
    unittest.main()
