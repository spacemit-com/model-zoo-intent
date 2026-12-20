#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Verify the exact wheel to be released, without importing the source tree.
set -euo pipefail

if (( $# != 3 )); then
    printf 'Usage: %s WHEEL KEV_MODEL_DIR LLAMA_SERVER\n' "$0" >&2
    exit 2
fi

root=$(realpath -- "$(dirname -- "$0")/..")
wheel=$(realpath -e -- "$1")
model=$(realpath -e -- "$2")
server=$(realpath -e -- "$3")
if [[ ! -f $wheel || $wheel != *.whl || ! -d $model || ! -f $server || ! -x $server ]]; then
    printf 'Expected a wheel file, a model directory and an executable llama-server.\n' >&2
    exit 2
fi

work=$(mktemp -d "${TMPDIR:-/tmp}/intent-wheel-check.XXXXXXXX")
printf 'Wheel verification directory: %s\n' "$work"
cd -- "$work"
python3 -I -m venv --without-pip venv
python3 -I -m pip --isolated --python "$work/venv" install --no-index --no-deps "$wheel"
sha256sum -- "$wheel"

venv_python="$work/venv/bin/python"
"$venv_python" -I - "$model" <<'PY'
import hashlib
import importlib.metadata
import importlib.resources
import json
from pathlib import Path
import sys

from spacemit_intent import IntentConfig, _spacemit_intent

extension = Path(_spacemit_intent.__file__).resolve()
if not extension.is_relative_to(Path(sys.prefix).resolve()):
    raise SystemExit(f"Native extension was not loaded from the test venv: {extension}")
manifest = json.loads(importlib.resources.files("spacemit_intent")
                      .joinpath("model_manifest.json").read_text(encoding="utf-8"))
dist = importlib.metadata.distribution("spacemit-intent")
if (manifest["package"], manifest["package_version"]) != (dist.metadata["Name"], dist.version):
    raise SystemExit("Installed model manifest does not match wheel metadata")
presets = set(IntentConfig.available_presets())
backends = {model["engine"]["backend"] for model in manifest["models"]}
if not {"laya", "kev"} <= backends <= presets:
    raise SystemExit(f"Release wheel must support all advertised backends including Laya and Kev; "
                     f"manifest={sorted(backends)}, presets={sorted(presets)}")
kev = next((model for model in manifest["models"] if model["id"] == "kev-0.8b-q8"), None)
if kev is None or kev["engine"]["backend"] != "kev" or len(kev["files"]) != 1:
    raise SystemExit("Invalid Kev Q8 model entry in the installed manifest")
entry, = kev["files"]
name = kev["load_path"]
if name != entry["target"] or Path(name).name != name or not name.endswith(".gguf"):
    raise SystemExit("Invalid Kev load path in the installed manifest")
models = list(Path(sys.argv[1]).glob("*.gguf"))
if len(models) != 1 or models[0].name != name or not models[0].is_file():
    raise SystemExit(f"Expected exactly one GGUF named {name}")
if models[0].stat().st_size != entry["size"]:
    raise SystemExit(f"Model size does not match the installed manifest: {name}")
with models[0].open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest() if sys.version_info >= (3, 11) else None
    if digest is None:
        model_hash = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            model_hash.update(chunk)
        digest = model_hash.hexdigest()
if digest != entry["sha256"]:
    raise SystemExit(f"Model SHA-256 does not match the installed manifest: {name}")
print(f"Installed {dist.metadata['Name']} {dist.version}: {extension}")
print(f"Enabled presets: {', '.join(sorted(presets))}")
print(f"Verified {name} SHA-256: {digest}")
PY

export SPACEMIT_INTENT_DOWNLOAD=0 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
"$venv_python" -I "$root/tests/test_kev_integration.py" --model-dir "$model" --server-path "$server"
