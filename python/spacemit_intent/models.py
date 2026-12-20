# SPDX-License-Identifier: Apache-2.0
"""Install and verify a catalog release before starting inference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from ._spacemit_intent import IntentConfig, _fetch_model


def _catalog():
    return json.loads(Path(__file__).with_name("model_manifest.json").read_text(encoding="utf-8"))


def available_models():
    presets = IntentConfig.available_presets()
    return [m["id"] for m in _catalog()["models"] if m["engine"]["backend"] in presets]


def _release(model_id):
    if model_id not in available_models():
        raise ValueError(f"unknown or unavailable Intent model: {model_id!r}")
    return next(m for m in _catalog()["models"] if m["id"] == model_id)


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_model(model_id, directory):
    """Validate the actual payload against the installed package, never against the cache itself."""
    model = _release(model_id)
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise FileNotFoundError(f"missing model directory or symlink: {directory}")
    entry, = model["files"]
    hashes = model.get("file_sha256") or {entry["url"]: entry["sha256"]}
    for name, expected in hashes.items():
        path = directory / name
        if path.is_symlink() or not path.is_file() or _hash(path) != expected:
            raise ValueError(f"{model_id}: missing or incorrect SHA256 for {path}")
    return directory


def ensure_model(model_id, *, root=None, offline=False, archive=None):
    """Return a verified engine directory. Never overwrite an existing invalid model."""
    model = _release(model_id)
    root = Path(root) if root is not None else Path.home() / ".cache/models/intent"
    target = root / model_id
    if target.exists() or target.is_symlink():
        return verify_model(model_id, target)
    entry, = model["files"]
    if archive is not None:
        url = Path(archive).resolve(strict=True).as_uri()
    elif offline or os.getenv("SPACEMIT_INTENT_DOWNLOAD", "").lower() in ("0", "off", "false", "no"):
        raise FileNotFoundError(f"{target} is unavailable offline")
    else:
        url = _catalog()["base_url"] + entry["url"]
    bare = "unpack" not in entry
    names = [entry["url"]] if bare else list(model["file_sha256"])
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".intent-", dir=root) as staging:
        payload = Path(staging) / model_id
        _fetch_model(model_id, url, entry["sha256"], names, bare, str(payload))
        verify_model(model_id, payload)
        try:
            payload.rename(target)
        except OSError:
            # Another installer may have published a complete copy concurrently.
            if not target.is_dir():
                raise
            return verify_model(model_id, target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", choices=available_models(), help="omit to list releases")
    parser.add_argument("--root", type=Path, help="parent of the versioned model directory")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--offline", action="store_true", help="check cached files without downloading")
    options.add_argument("--archive", type=Path, help="import a local release instead of downloading")
    args = parser.parse_args()
    if args.model is None:
        print(*available_models(), sep="\n")
        return
    try:
        print(ensure_model(args.model, root=args.root, archive=args.archive, offline=args.offline))
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
