<!-- SPDX-License-Identifier: Apache-2.0 -->

# SpacemiT Intent for Python

## Select and verify a release

```bash
python3 -m spacemit_intent.models
python3 -m spacemit_intent.models laya-go2-pilot-q-v1
python3 -m spacemit_intent.models laya-go2-pilot-q-v1 --offline
```

```python
from spacemit_intent import IntentConfig, IntentEngine
from spacemit_intent.models import ensure_model

cfg = IntentConfig.preset("laya")
cfg.model_dir = str(ensure_model("laya-go2-pilot-q-v1"))
engine = IntentEngine(cfg)
```

`IntentEngine()` still selects the generic multilingual release. The Go2 target pins the fine-tuned release in its own profile. The CLI reuses the native downloader and checks the extracted payload against the installed catalog. Use `--root DIR` to select the parent of the versioned directory. Use `--archive PATH` for a local release file. Missing or incorrect cached files cause an error. Preserve the failing directory for inspection and prepare a fresh copy under another root. Wheels built without Kev only advertise Laya models.

## Robotics SDK and standalone wheels

The Robotics Go2 Agent target uses CMake with `INTENT_WITH_KEV=OFF`.
Its device wheel exposes two Laya releases, `laya-multilingual-v1` and
`laya-go2-pilot-q-v1`. The Go2 profile selects the second one. The SDK build
prepares the weights separately from the wheel. Use the standalone procedure
below to build and verify a general distribution with both Laya and Kev.

## Build a standalone wheel

`spacemit-intent` packages the `spacemit_intent` Python API and its pybind11
extension. The single `spacemit_intent` package is included in the same
wheel.

The wheel is platform- and CPython-ABI-specific. Build it natively on the
installation target (for example, on K3 for `riscv64`) with the matching Python
development headers, CMake, a C++17 compiler, and pybind11. It intentionally
links to the target's installed ONNX Runtime and, when `USE_SPACEMIT_EP=ON`,
SpaceMiT EP. These shared libraries are not copied into the wheel; install a
compatible `spacemit-onnxruntime` package on the target first. The Kev backend
also requires `llama-server` at runtime.

From this directory, build a wheel with:

```bash
python3 -m pip wheel . --no-deps --wheel-dir dist
```

The build defaults to enabling the SpaceMiT EP and Kev backends. Set
`USE_SPACEMIT_EP=OFF` for an explicit CPU-only Laya build, or
`INTENT_WITH_KEV=OFF` to omit Kev. `CMAKE_BUILD_PARALLEL_LEVEL` controls build
parallelism. `ONNXRUNTIME_INCLUDE_DIR`, `ONNXRUNTIME_LIB`,
`SPACEMIT_ORT_INCLUDE_DIR`, `SPACEMIT_EP_LIB`, and `CMAKE_TOOLCHAIN_FILE` may
be set to select a non-default CMake toolchain or runtime installation.

## Standalone release verification

The standalone distribution wheel must support both Laya and Kev. Use `INTENT_WITH_KEV=ON`
and `USE_SPACEMIT_EP=ON` for the standard K3 wheel. A build with
`INTENT_WITH_KEV=OFF` is scoped to Laya deployments such as Go2. On the target architecture
and Python ABI, run from the repository root:

```bash
INTENT_WITH_KEV=ON USE_SPACEMIT_EP=ON \
  python3 -m pip wheel ./python --no-deps --no-build-isolation --wheel-dir dist
bash tools/verify_kev_wheel.sh "$WHEEL" "$KEV_MODEL_DIR" /usr/bin/llama-server
```

Set `WHEEL` to the exact artifact to publish. The check installs it in a fresh
venv without a package index, checks the installed manifest and backend presets,
verifies the Kev GGUF against the manifest, and runs real Kev inference.
Supply a model directory containing only `Kev-0.8B-Q8_0.gguf` and a
`llama-server` build that supports `/v1/systemone`. The wheel contains the Kev
SDK backend, not the server, model, or target runtime libraries.

## Model manifest

Every wheel carries `spacemit_intent/model_manifest.json`, following the
model-zoo manifest spec v1. It tells ai-gateway which models this wheel can
run, what each one does, where its files live, and how to verify them. The
gateway does the downloading, checksumming and resume; the SDK keeps its own
auto-download for callers that run outside the gateway.

`setup.py` `package_data` and the `[tool.setuptools.package-data]` section in
`pyproject.toml` ship the file. Confirm it is inside a freshly built wheel:

```bash
unzip -l dist/*.whl | grep model_manifest.json
```

Read it from an installed wheel:

```python
import json, importlib.resources
text = importlib.resources.files("spacemit_intent").joinpath("model_manifest.json").read_text()
manifest = json.loads(text)
```

Two rules matter when editing it:

- `package` and `package_version` must equal `[project] name` and `version` in
  `pyproject.toml`. `tests/test_model_manifest_contract.py` checks this, along
  with the package-data declarations, `load_path`/`check` coverage, and the
  `base_url` shared with `src/model_fetch.cpp`.
- Only list models this wheel version can actually run, and treat ids as
  permanent. Change a model's contents -> bump its `revision`, refresh `size`,
  `md5` and `sha256`, ship a new wheel version, and say in the release notes
  which models were added, removed or replaced.

`md5` is copied from the `.md5` sidecar published next to each archive file;
`sha256` is optional and verified when present. The manifest format, task
vocabulary and the checker script are defined by the model-zoo manifest spec.
