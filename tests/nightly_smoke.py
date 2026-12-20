#!/usr/bin/env python3
# Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Run the K3 SDK response checks against explicit nightly build artifacts."""

import argparse
import hashlib
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent.parent
# Libraries the Laya runtime may map, split by whether the bundle must contain
# them.  A core library may only ever be the bundled file; anything else with a
# core name is a second copy of the runtime and is rejected.
CORE_LIB_PREFIXES = ("libonnxruntime.so", "libspacemit_ep.so", "libspert.so")
OPTIONAL_LIB_PREFIXES = ("libspine_tcm.so",)
LAYA_LIBS = CORE_LIB_PREFIXES + OPTIONAL_LIB_PREFIXES
LAYA_CORE_LIBS = ("libonnxruntime.so.1", "libspacemit_ep.so.2", "libspert.so.1")
LLAMA_LIBS = ("libllama", "libggml", "libmtmd", "libspert", "libspine_tcm")
MODEL_HASHES = {
    "laya": {
        "model.onnx": "275285f76a6d81874d875a2b4be37497390750100a0a1a120a658a310e3bfe7f",
        "base.data": "94af9dce337414df53cdc2293402096cfd2d94420d9d950f617cefd69690c043",
        "config.json": "9a669a70961064c3c6cc76d2afb8bc5fb10dcd8349bb66e5f7b9b1afb74440d5",
        "tokenizer.json": "81e6ab19a7e54eb93072d53cdb01729ce118a88d7292b9e478bc8e9696dac7de",
        "tokenizer-chars.bin": "77cfb2ddc945674e3be155ba778c7b396cbc6290ec8526563e96ff2e8adbc45c",
        "tokenizer-merges.bin": "b3b1752af9fceb91bcbe7f946188c4b61b7ceffa24cd429921063bc4538f36f8",
        "spacemit_ep.json": "003dd40dd58f8883a802e03b854cdb241d064696fa37006afbeb6e38990e18ba",
    },
    "kev": {"Kev-0.8B-Q8_0.gguf": "27278f34eb3273bceea4c053dc50dd61a5161da21a718c4aacdf8fd5830771d0"},
}


def model_identity(backend, directory):
    expected = MODEL_HASHES[backend]
    if backend == "kev" and {p.name for p in directory.glob("*.gguf")} != set(expected):
        raise ValueError("Kev model directory must contain only the pinned GGUF")
    files = []
    for name, digest in expected.items():
        record = identity((directory / name).resolve(strict=True))
        if record["sha256"] != digest:
            raise ValueError(f"model SHA256 mismatch: {name}")
        files.append(record)
    return files


def identity(path):
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return {"path": str(path), "sha256": sha.hexdigest()}


def file_in(root, path):
    target = path.resolve(strict=True)
    if not target.is_file() or root not in target.parents:
        raise ValueError(f"not a file inside {root}: {path}")
    return target


def artifact_file(root, name):
    return file_in(root, root / name)


# Both pipelines unpack their build-inputs file next to the library directory, so
# the commit the bundle was built from can be read back from the artifact itself.
BUILD_INPUTS = {
    "laya": ("aiss-build-inputs.env", "AISS_EP_SHA"),
    "kev": ("llama-build-inputs.env", "AISS_LLAMA_SHA"),
}


def artifact_build_ref(artifact_dir, backend):
    """Commit the artifact bundle was built from, read from the bundle itself.

    Reporting the commit given on the command line would let an old bundle pass
    as the current pipeline's result, so the value comes from the manifest the
    build stage wrote next to the libraries.
    """
    name, key = BUILD_INPUTS[backend]
    path = artifact_dir.parent / name
    if not path.is_file():
        raise ValueError(
            f"missing {name} next to {artifact_dir}; the bundle carries no build manifest"
        )
    for line in path.read_text(encoding="utf-8").splitlines():
        field, _, value = line.partition("=")
        if field.strip() != key:
            continue
        value = value.strip()
        if len(value) != 40 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"{name} has an invalid {key}: {value!r}")
        return identity(path), value
    raise ValueError(f"{name} has no {key}")


def mappings(pid, prefixes):
    result = set()
    for line in Path(f"/proc/{pid}/maps").read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) != 6 or not parts[5].startswith("/"):
            continue
        path = Path(parts[5].removesuffix(" (deleted)"))
        if path.name.startswith(prefixes):
            if parts[5].endswith(" (deleted)"):
                raise RuntimeError(f"deleted mapped artifact: {path}")
            result.add(path.resolve(strict=True))
    return result


def check_laya(root):
    """Require exactly the bundled core libraries and reject every other copy.

    A second copy of a core library anywhere, including inside the bundle, means
    the process resolved a different runtime than the one this pipeline built, so
    it is rejected rather than merely required to sit inside the directory.
    Optional libraries such as libspine_tcm are not shipped by every EP build;
    when mapped, they must still resolve inside the artifact directory.
    """
    expected = {artifact_file(root, name) for name in LAYA_CORE_LIBS}
    active = mappings("self", LAYA_LIBS)
    for path in sorted(active - expected):
        # A path outside the bundle is always a board copy, whatever its name.
        try:
            resolved = file_in(root, path)
        except (ValueError, OSError):
            raise RuntimeError(
                f"Laya mapped a library outside the artifact bundle: {path}; "
                "refusing a board-installed copy"
            ) from None
        # A second copy of a core library inside the bundle is a different
        # runtime than the one this pipeline built.
        if resolved.name.startswith(CORE_LIB_PREFIXES):
            raise RuntimeError(
                f"Laya mapped a second copy of a core library: {resolved}; "
                f"only the bundled {', '.join(LAYA_CORE_LIBS)} may be in use"
            )
    missing = expected - active
    if missing:
        raise RuntimeError(f"Laya did not map the expected artifacts: {sorted(missing)}")
    return [identity(p) for p in sorted(active)]


def check_kev(root, server, model):
    # The SDK posix_spawn's the explicit server as a child of the calling thread.
    children = Path(f"/proc/self/task/{os.getpid()}/children")
    servers = []
    for pid in children.read_text().split():
        try:
            exe = Path(f"/proc/{pid}/exe").resolve(strict=True)
        except FileNotFoundError:
            continue
        if exe == server:
            servers.append(pid)
    if len(servers) != 1:
        raise RuntimeError("expected one live llama-server child from the nightly artifact")
    args = Path(f"/proc/{servers[0]}/cmdline").read_bytes().split(b"\0")
    if b"--model" not in args or Path(os.fsdecode(args[args.index(b"--model") + 1])).resolve(strict=True) != model:
        raise RuntimeError("llama-server did not start with the pinned GGUF")
    loaded = mappings(servers[0], LLAMA_LIBS)
    if not {"libggml", "libllama"}.issubset({p.name.split(".")[0] for p in loaded}):
        raise RuntimeError("expected dynamically linked llama and ggml from the nightly bundle")
    return {"server": identity(server), "libraries": [identity(file_in(root, p)) for p in sorted(loaded)]}


SYSTEM_ROOTS = ("/usr", "/opt", "/etc", "/lib", "/lib64", "/bin", "/sbin")
SYSTEM_MARKERS = frozenset({"site-packages", "dist-packages"})


def system_location(path):
    """True when path is a system install location.

    Compares whole path components, not string prefixes, so /opt-build/sdk is a
    normal directory while /opt/sdk is not.
    """
    parts = path.parts
    if SYSTEM_MARKERS.intersection(parts):
        return True
    for root in SYSTEM_ROOTS:
        root_parts = Path(root).parts
        if parts[:len(root_parts)] == root_parts:
            return True
    return False


def load_sdk():
    # Do not import a board-installed SDK when the isolated SDK is missing.
    entries = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if len(entries) != 1 or not entries[0] or not Path(entries[0]).is_absolute():
        raise ValueError("PYTHONPATH must be the absolute parent directory of the staged SDK package")
    # A board-installed SDK must never be mistaken for the staged one.  Check the
    # given path first for a clear message, then the resolved path so a symlink
    # pointing into a system directory cannot bypass the check.
    raw = Path(entries[0])
    if system_location(raw):
        raise ValueError(
            f"PYTHONPATH points to a system directory ({raw}); "
            "set it to the CI staging directory, not a system install path"
        )
    parent = raw.resolve(strict=True)
    if system_location(parent):
        raise ValueError(
            f"PYTHONPATH resolves into a system directory ({parent}); "
            "set it to the CI staging directory, not a system install path"
        )
    package = "spacemit_intent"
    if not (parent / package / "__init__.py").is_file():
        raise ValueError(f"no staged intent SDK in {parent}")
    # Validate the wrapper and the native binding before importing: the wrapper
    # loads the extension while it executes, so a check after the import would
    # run board code first.  Both files must already resolve inside the staged
    # tree, and the import must then use exactly those files.
    init = file_in(parent, parent / package / "__init__.py")
    extensions = sorted((parent / package).glob(f"_{package}*.so"))
    if not extensions:
        raise ValueError(f"staged SDK {package} has no native binding in {parent / package}")
    bindings = [file_in(parent, path) for path in extensions]
    # Load the validated file directly.  A plain import walks sys.path, so a
    # same-named package earlier on it would execute its wrapper (and its native
    # extension) before the mismatch is detected.
    spec = spec_from_file_location(package, init, submodule_search_locations=[str(init.parent)])
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot build an import spec for the staged SDK at {init}")
    sdk = module_from_spec(spec)
    sys.modules[package] = sdk
    spec.loader.exec_module(sdk)
    if Path(sdk.__file__).resolve() != init:
        raise ValueError(f"loaded {package} from {sdk.__file__}, not from the staged {init}")
    native = import_module(f"{package}._{package}")
    binding = file_in(parent, Path(native.__file__))
    if binding not in bindings:
        raise ValueError(f"native binding resolved outside the staged SDK: {binding}")
    return sdk, [identity(init), identity(binding)]


def run(args):
    build_inputs, build_ref = artifact_build_ref(args.artifact_dir, args.backend)
    if build_ref != args.build_ref:
        raise ValueError(
            f"artifact was built from {build_ref}, not the pipeline commit {args.build_ref}"
        )
    sdk, binding = load_sdk()
    config = sdk.IntentConfig.preset(args.backend)
    config.model_dir = str(args.model_dir)
    config.num_threads = 4
    request_path = ROOT / "examples/request.json"
    request = json.loads(request_path.read_text(encoding="utf-8"))
    model_files = model_identity(args.backend, args.model_dir)
    if args.backend == "laya":
        from test_integration import check_response

        config.provider = "spacemit"
        config.pad_multiple = 0
        check_laya(args.artifact_dir)
    else:
        from test_kev_integration import check_response

        server = artifact_file(args.artifact_dir, "llama-server")
        if not os.access(server, os.X_OK):
            raise ValueError(f"llama-server is not executable: {server}")
        config.server_path = str(server)
        config.provider = "cpu"
        model = Path(model_files[0]["path"])
    start = time.perf_counter_ns()
    engine = sdk.IntentEngine(config)
    load_ms = (time.perf_counter_ns() - start) / 1e6
    start = time.perf_counter_ns()
    response = engine.call(request)
    call_ms = (time.perf_counter_ns() - start) / 1e6
    check_response(request, response)
    usage = response["usage"]
    if any(type(usage[key]) is not int for key in ("input_tokens", "output_tokens")):
        raise ValueError("expected integer token counts")
    runtime = engine.get_runtime_version()
    if not runtime or "version unknown" in runtime:
        raise RuntimeError("runtime did not report its version")
    artifacts = (check_laya(args.artifact_dir) if args.backend == "laya"
                 else check_kev(args.artifact_dir, server, model))
    return {"status": "PASS", "backend": args.backend, "build_ref": build_ref,
            "build_inputs": build_inputs,
            "endpoint": "/v1/systemone" if args.backend == "kev" else None,
            "runtime": runtime, "provider": config.provider, "sdk_threads": config.num_threads,
            "server_threads": "default" if args.backend == "kev" else None,
            "load_ms": load_ms, "first_call_ms": call_ms, "artifacts": artifacts,
            "sdk": binding, "models": model_files, "request": identity(request_path), "response": response}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("laya", "kev"), required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--build-ref", required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.artifact_dir = args.artifact_dir.resolve(strict=True)
    args.model_dir = args.model_dir.resolve(strict=True)
    if not args.artifact_dir.is_dir() or not args.model_dir.is_dir():
        parser.error("artifact and model paths must be directories")
    # The artifact directory is this run's trust root for every mapped library.
    # Pointing it at a board install location would make that installation the
    # reference, so reject it outright instead of measuring system libraries.
    if system_location(args.artifact_dir):
        parser.error(
            f"--artifact-dir must be the unpacked CI bundle, not a system directory: {args.artifact_dir}"
        )
    if len(args.build_ref) != 40 or any(c not in "0123456789abcdef" for c in args.build_ref):
        parser.error("--build-ref must be a full commit SHA")
    if args.worker:
        # Native libraries can print diagnostics to fd 1; reserve stdout for the report.
        with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as report:
            sys.stdout.flush()
            os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
            json.dump(run(args), report, ensure_ascii=False, allow_nan=False, indent=2)
            report.write("\n")
        return 0
    # The dynamic loader reads these only at process start; do not inherit the
    # runner's preload or library search path. The worker verifies actual maps.
    env = dict(os.environ)
    for name in ("LD_PRELOAD", "LD_AUDIT", "LD_LIBRARY_PATH"):
        env.pop(name, None)
    env.update(SPACEMIT_INTENT_DOWNLOAD="0", PYTHONNOUSERSITE="1", NO_PROXY="127.0.0.1,localhost",
               no_proxy="127.0.0.1,localhost", LD_LIBRARY_PATH=str(args.artifact_dir))
    if args.backend == "laya":
        env["LD_PRELOAD"] = ":".join(str(artifact_file(args.artifact_dir, name)) for name in
                                      ("libonnxruntime.so.1", "libspacemit_ep.so.2"))
    return subprocess.run([sys.executable, "-s", __file__, *sys.argv[1:], "--worker"], env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
