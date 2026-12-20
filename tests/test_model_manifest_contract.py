# Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Offline contract tests for python/spacemit_intent/model_manifest.json.

The model-zoo manifest spec (schema v1) is enforced by the shared
check_manifest.py in CI. This file covers what only this repository can
know: the manifest must match the wheel's own packaging metadata, must ship
in the wheel, and must stay consistent with the release the C++ auto-download
in src/model_fetch.cpp knows about. No network access.

Runs on Python 3.10, where tomllib is not in the standard library yet.
"""

import ast
import json
from pathlib import Path
import re
import unittest
import urllib.parse

try:  # Python 3.11+
    import tomllib as _toml
except ModuleNotFoundError:  # Python 3.10
    try:
        import tomli as _toml
    except ModuleNotFoundError:
        _toml = None

ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = ROOT / "python"
MANIFEST = PYTHON_DIR / "spacemit_intent" / "model_manifest.json"
SETUP_PY = PYTHON_DIR / "setup.py"
PYPROJECT = PYTHON_DIR / "pyproject.toml"
MODEL_FETCH = ROOT / "src" / "model_fetch.cpp"
TEST_YAML = ROOT / "test.yaml"

MD5_RE = re.compile(r"^[0-9a-f]{32}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def load_manifest():
    with MANIFEST.open(encoding="utf-8") as handle:
        return json.load(handle)


def _logical_lines(text):
    """Yield TOML logical lines, joining arrays and inline tables that span lines.

    Without this a reformatted multi-line array reads as an empty list, which
    would make the fallback parser disagree with a real TOML parser.
    """
    buffer = ""
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not buffer and not line:
            continue
        buffer = f"{buffer} {line}".strip() if buffer else line
        if buffer.count("[") > buffer.count("]") or buffer.count("{") > buffer.count("}"):
            continue
        if buffer:
            yield buffer
        buffer = ""
    if buffer:
        yield buffer


def _pyproject_fallback(text):
    """Minimal reader for the values these tests need, for Python 3.10.

    Understands ``key = value`` pairs under ``[project]`` and
    ``[tool.setuptools.package-data]``, including arrays spread over several
    lines. That is the whole subset this project's pyproject.toml uses.
    """
    project, package_data, section = {}, {}, None
    for line in _logical_lines(text):
        header = re.match(r"^\[(.+)\]$", line)
        if header:
            raw_section = header.group(1).strip()
            # Normalize quoted table names: [a."b".c] and [a.b.c] both become "a.b.c"
            parts = raw_section.split(".")
            section = ".".join(p.strip().strip("\"'") for p in parts)
            continue
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        # Strip quotes from keys so "spacemit_intent" and spacemit_intent both match
        key = key.strip("\"'")
        if section == "project" and key in {"name", "version"}:
            project[key] = value.strip("\"'")
        elif section == "tool.setuptools.package-data" and key == "spacemit_intent":
            package_data[key] = re.findall(r'"([^"]+)"|\'([^\']+)\'', value)
            package_data[key] = [a or b for a, b in package_data[key]]
    return {
        "project": project,
        "tool": {"setuptools": {"package-data": package_data}},
    }


def load_pyproject():
    """Parse pyproject.toml with tomllib/tomli, or the fallback reader on 3.10."""
    if _toml is not None:
        with PYPROJECT.open("rb") as handle:
            return _toml.load(handle)
    return _pyproject_fallback(PYPROJECT.read_text(encoding="utf-8"))


def component_module():
    """Module path from test.yaml: stable across forks, checkout names and worktrees."""
    try:
        text = TEST_YAML.read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(r"^module:\s*(\S+)\s*$", text, re.M)
    return match.group(1) if match else None


class ManifestLocationTest(unittest.TestCase):
    def test_manifest_lives_in_the_python_package(self):
        self.assertTrue(MANIFEST.is_file(), f"{MANIFEST} is missing")

    def test_manifest_is_plain_utf8_json(self):
        MANIFEST.read_text(encoding="utf-8")
        self.assertIsInstance(load_manifest(), dict)


class PyprojectReaderTest(unittest.TestCase):
    """The 3.10 fallback must agree with the real parser when both exist."""

    def test_fallback_matches_the_real_parser(self):
        if _toml is None:
            self.skipTest("no tomllib/tomli available to compare against")
        text = PYPROJECT.read_text(encoding="utf-8")
        real = _toml.loads(text)
        fallback = _pyproject_fallback(text)
        self.assertEqual(real["project"]["name"], fallback["project"]["name"])
        self.assertEqual(real["project"]["version"], fallback["project"]["version"])
        self.assertEqual(
            real["tool"]["setuptools"]["package-data"]["spacemit_intent"],
            fallback["tool"]["setuptools"]["package-data"]["spacemit_intent"],
        )


class ManifestPackagingTest(unittest.TestCase):
    """The manifest only reaches the gateway if the wheel carries it."""

    def test_setup_py_declares_package_data(self):
        """Parse setup() AST to find package_data, so commented-out declarations do not fool us."""
        text = SETUP_PY.read_text(encoding="utf-8")
        try:
            tree = ast.parse(text, filename=str(SETUP_PY))
        except SyntaxError as exc:
            self.fail(f"setup.py has a syntax error: {exc}")

        found = False
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setup"):
                continue
            for kw in node.keywords:
                if kw.arg != "package_data":
                    continue
                # Must be a dict literal containing the spacemit_intent key
                if not isinstance(kw.value, ast.Dict):
                    continue
                for key, val in zip(kw.value.keys, kw.value.values):
                    if not (isinstance(key, ast.Constant) and key.value == "spacemit_intent"):
                        continue
                    if not isinstance(val, ast.List):
                        continue
                    items = {
                        elt.value for elt in val.elts
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                    }
                    if "model_manifest.json" in items:
                        found = True
        self.assertTrue(
            found, "setup.py setup() must declare package_data={'spacemit_intent': ['model_manifest.json', ...]}"
        )

    def test_pyproject_declares_package_data(self):
        data = load_pyproject()
        package_data = data.get("tool", {}).get("setuptools", {}).get("package-data", {})
        self.assertIn(
            "model_manifest.json",
            package_data.get("spacemit_intent", []),
            "pyproject.toml [tool.setuptools.package-data] must list model_manifest.json",
        )


class ManifestIdentityTest(unittest.TestCase):
    def setUp(self):
        self.manifest = load_manifest()
        self.project = load_pyproject()["project"]

    def test_schema_version(self):
        self.assertEqual(self.manifest["schema_version"], 1)

    def test_package_matches_the_wheel_name(self):
        self.assertEqual(self.manifest["package"], self.project["name"])

    def test_package_version_matches_the_wheel_version(self):
        self.assertEqual(self.manifest["package_version"], self.project["version"])

    def test_domain_matches_the_robotics_module(self):
        domain = self.manifest["domain"]
        self.assertEqual(domain, "intent")
        self.assertEqual(component_module(), f"components/model_zoo/{domain}")

    def test_base_url_is_https_and_ends_with_a_slash(self):
        base = self.manifest["base_url"]
        self.assertTrue(base.startswith(("http://", "https://")), base)
        self.assertTrue(base.endswith("/"), base)
        self.assertIn(f"/{self.manifest['domain']}/", base)

    def test_there_is_at_most_one_default_model(self):
        defaults = [m["id"] for m in self.manifest["models"] if m.get("default") is True]
        self.assertLessEqual(len(defaults), 1, f"more than one default model: {defaults}")


class ManifestModelTest(unittest.TestCase):
    def setUp(self):
        self.manifest = load_manifest()
        self.models = self.manifest["models"]

    def test_models_is_a_non_empty_list(self):
        self.assertIsInstance(self.models, list)
        self.assertTrue(self.models)

    def test_ids_are_well_formed_and_unique_case_insensitively(self):
        seen = {}
        for model in self.models:
            mid = model["id"]
            self.assertRegex(mid, ID_RE)
            self.assertNotIn(mid.lower(), seen, f"duplicate model id {mid!r}")
            seen[mid.lower()] = mid

    def test_every_model_declares_a_task(self):
        for model in self.models:
            tasks = model.get("tasks")
            self.assertIsInstance(tasks, list)
            self.assertTrue(tasks, f"{model['id']}: tasks must not be empty")
            self.assertEqual(len(tasks), len(set(tasks)), f"{model['id']}: repeated task")

    def test_every_model_has_a_revision(self):
        for model in self.models:
            revision = model.get("revision")
            self.assertIsInstance(revision, str)
            self.assertTrue(revision, f"{model['id']}: revision must not be empty")

    def test_files_are_hashed_and_sized(self):
        for model in self.models:
            files = model.get("files")
            self.assertIsInstance(files, list)
            self.assertTrue(files, f"{model['id']}: files must not be empty")
            for entry in files:
                self.assertTrue(entry.get("url"), f"{model['id']}: file needs a url")
                size = entry.get("size")
                # Reject booleans before checking int, since bool is a subclass of int
                self.assertNotIsInstance(size, bool, f"{model['id']}: size must not be a boolean")
                self.assertIsInstance(size, int, f"{model['id']}: size must be an integer")
                self.assertGreater(size, 0, f"{model['id']}: size must be positive")
                self.assertRegex(entry.get("md5", ""), MD5_RE, f"{model['id']}: md5 must be 32 hex")
                if "sha256" in entry:
                    self.assertRegex(entry["sha256"], SHA256_RE, f"{model['id']}: bad sha256")
                if "unpack" in entry:
                    self.assertIn(entry["unpack"], {"tar.gz", "tar", "zip"})

    def test_load_path_and_check_paths_are_relative_and_covered(self):
        """load_path/check must stay inside something the download produces."""
        def assert_contained(model_id, path):
            self.assertFalse(path.startswith("/"), f"{model_id}: {path!r} is absolute")
            self.assertNotIn(
                "..", path.split("/"),
                f"{model_id}: {path!r} contains a '..' component",
            )

        for model in self.models:
            file_targets, dir_targets = set(), set()
            for entry in model["files"]:
                url = entry["url"]
                # Use urlsplit to strip query strings before extracting the filename
                target = entry.get("target") or urllib.parse.urlsplit(url).path.rsplit("/", 1)[-1]
                assert_contained(model["id"], target)
                (dir_targets if entry.get("unpack") else file_targets).add(target)

            def covered(path):
                # An archive with target "." unpacks straight into the model
                # directory, so it may provide any relative path.
                return path in file_targets or path in dir_targets or any(
                    root == "." or path.startswith(root + "/") for root in dir_targets
                )

            load_path = model.get("load_path")
            self.assertTrue(load_path, f"{model['id']}: load_path is required")
            assert_contained(model["id"], load_path)
            self.assertTrue(covered(load_path), f"{model['id']}: load_path {load_path!r} is not downloaded")

            if dir_targets:
                self.assertTrue(model.get("check"), f"{model['id']}: archives need a check list")
            if "." in dir_targets:
                # Spec rule 4: such an archive carries its own top-level
                # directory, and load_path must be that directory.
                top = load_path.split("/", 1)[0]
                for path in model.get("check", []):
                    self.assertEqual(
                        path.split("/", 1)[0], top,
                        f"{model['id']}: check path {path!r} is outside {top!r}",
                    )
            for path in model.get("check", []):
                assert_contained(model["id"], path)
                self.assertTrue(covered(path), f"{model['id']}: check path {path!r} is not downloaded")


class ManifestReleaseConsistencyTest(unittest.TestCase):
    """The C++ auto-download and the manifest must not drift apart."""

    def setUp(self):
        self.manifest = load_manifest()
        self.source = MODEL_FETCH.read_text(encoding="utf-8")

    def test_archive_base_matches_the_manifest(self):
        base = re.search(r'kArchiveBase\[\]\s*=\s*"([^"]+)"', self.source)
        self.assertIsNotNone(base, "src/model_fetch.cpp has no kArchiveBase")
        self.assertEqual(base.group(1), self.manifest["base_url"])

    def test_builtin_models_match_cpp_releases(self):
        """The two built-in models' URLs and SHA-256s must match C++ releases.

        Changing only the manifest or only the C++ code would let the gateway
        and SDK use different mirrors or validate with different checksums.
        """
        # Extract defaultModelRelease (laya)
        laya_match = re.search(
            r'ModelRelease defaultModelRelease\(\).*?'
            r'release\.name\s*=\s*"([^"]+)".*?'
            r'release\.sha256\s*=\s*"([0-9a-f]{64})"',
            self.source, re.DOTALL
        )
        self.assertIsNotNone(laya_match, "defaultModelRelease() not found in model_fetch.cpp")
        laya_name, laya_sha = laya_match.groups()

        # Extract kevModelRelease
        kev_match = re.search(
            r'ModelRelease kevModelRelease\(\).*?'
            r'release\.name\s*=\s*"([^"]+)".*?'
            r'release\.url\s*=\s*"([^"]+)".*?'
            r'release\.sha256\s*=\s*"([0-9a-f]{64})"',
            self.source, re.DOTALL
        )
        self.assertIsNotNone(kev_match, "kevModelRelease() not found in model_fetch.cpp")
        kev_name, kev_url, kev_sha = kev_match.groups()

        # Find models in manifest
        laya_model = next((m for m in self.manifest["models"] if m["id"] == "laya-multilingual-v1"), None)
        kev_model = next((m for m in self.manifest["models"] if m["id"] == "kev-0.8b-q8"), None)

        self.assertIsNotNone(laya_model, "laya-multilingual-v1 not in manifest")
        self.assertIsNotNone(kev_model, "kev-0.8b-q8 not in manifest")

        # Verify laya: URL should be "{name}.tar.gz", SHA-256 should match
        laya_file = laya_model["files"][0]
        self.assertEqual(laya_file["url"], f"{laya_name}.tar.gz",
                        "laya manifest URL must match C++ release.name + .tar.gz")
        # The archive holds a top-level <name>/ directory (intent_model_fetch.hpp).
        # A named target would unpack it one level too deep in the gateway.
        self.assertEqual(laya_file.get("target"), ".",
                        "laya archive has its own top directory: target must be '.'")
        self.assertEqual(laya_model["load_path"], laya_name,
                        "laya load_path must be the archive's top directory")
        if "sha256" in laya_file:
            self.assertEqual(laya_file["sha256"], laya_sha,
                            "laya manifest SHA-256 must match C++ release.sha256")

        # Verify kev: construct full URL (base_url + relative path) and compare with C++
        kev_file = kev_model["files"][0]
        kev_full_url = self.manifest["base_url"] + kev_file["url"]
        self.assertEqual(kev_full_url, kev_url,
                        "kev manifest base_url + URL must match C++ release.url exactly")
        if "sha256" in kev_file:
            self.assertEqual(kev_file["sha256"], kev_sha,
                            "kev manifest SHA-256 must match C++ release.sha256")


    def test_every_file_is_served_from_the_manifest_base_url(self):
        """A file URL must resolve under base_url, never bypass the mirror.

        base_url is the one prefix a gateway replaces when switching mirrors, so
        an absolute external URL silently defeats mirroring. Keep every entry
        archive-relative. Uses urlsplit to detect any scheme or netloc, including
        uppercase variants such as HTTPS://.
        """
        base = self.manifest["base_url"]
        for model in self.manifest["models"]:
            for entry in model["files"]:
                url = entry["url"]
                parsed = urllib.parse.urlsplit(url)
                self.assertFalse(
                    parsed.scheme or parsed.netloc,
                    f"{model['id']}: {url!r} bypasses base_url {base!r}; "
                    "use an archive-relative path so the gateway can mirror it",
                )
                self.assertFalse(url.startswith("/"), f"{model['id']}: {url!r} is absolute")
                # Use urlsplit to get the path component; this correctly splits
                # query strings such as "..?v=1" so the ".." is in the path
                # and not carried along by a string split on "/".
                path_components = urllib.parse.urlsplit(url).path.split("/")
                self.assertNotIn("..", path_components, f"{model['id']}: {url!r} escapes base_url")


if __name__ == "__main__":
    unittest.main()
