# SPDX-License-Identifier: Apache-2.0
"""Build the model-zoo-intent pybind11 extension into a platform wheel."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist

HERE = Path(__file__).resolve().parent
# Locate the CMake project root.
# * Repository checkout: setup.py lives in python/, CMakeLists.txt is one level up.
# * sdist produced by this package: the C++ tree is copied into _native/ beside
#   this file so that `python -m build` from the sdist directory works without
#   the full repository checkout.
_candidates = [HERE.parent, HERE / "_native"]
ROOT = next((d for d in _candidates if (d / "CMakeLists.txt").is_file()), None)
if ROOT is None and not os.environ.get("SPACEMIT_INTENT_PREBUILT_DIR"):
    raise RuntimeError(
        "CMakeLists.txt not found next to python/ or in python/_native/. "
        "Either build from the repository root, unpack the sdist that bundles "
        "_native/, or set SPACEMIT_INTENT_PREBUILT_DIR to a directory that "
        "contains a pre-built _spacemit_intent extension."
    )


class CMakeExtension(Extension):
    def __init__(self, name):
        super().__init__(name, sources=[])


class NativeSdist(sdist):
    """Bundle the C++ tree into the sdist so a wheel can be built from it.

    ``python -m build`` produces a wheel from the sdist by default.  The CMake
    project lives one directory above ``python/``, so copy it under
    ``python/_native`` before the archive is written and remove it afterwards.
    """

    # Directories CMakeLists.txt reads relative to the project root.
    NATIVE_DIRS = ("src", "include", "cmake", "examples", "docs")
    NATIVE_FILES = ("CMakeLists.txt", "README.md", "API.md", "LICENSE", "NOTICE")
    # python/ is normally the directory that contains this file; inside the
    # sdist it must be recreated under _native/ because CMakeLists.txt refers
    # to python/intent_bindings.cpp and python/spacemit_intent/.
    PYTHON_INPUTS = ("intent_bindings.cpp", "spacemit_intent")

    def run(self):
        target = HERE / "_native"
        checkout_root = HERE.parent
        copied = False
        if (checkout_root / "CMakeLists.txt").is_file() and not target.exists():
            target.mkdir(parents=True, exist_ok=True)
            for name in self.NATIVE_FILES:
                source = checkout_root / name
                if source.is_file():
                    shutil.copy2(source, target / name)
            for name in self.NATIVE_DIRS:
                source = checkout_root / name
                if source.is_dir():
                    shutil.copytree(
                        source, target / name,
                        ignore=shutil.ignore_patterns("plans", "__pycache__", "build"),
                    )
            # CMake reads the binding source and the Python package files from
            # <project>/python/, so recreate that layout inside the bundle.
            bundle_python = target / "python"
            bundle_python.mkdir(parents=True, exist_ok=True)
            for name in self.PYTHON_INPUTS:
                source = HERE / name
                if source.is_file():
                    shutil.copy2(source, bundle_python / name)
                elif source.is_dir():
                    shutil.copytree(
                        source, bundle_python / name,
                        ignore=shutil.ignore_patterns("__pycache__"),
                    )
            copied = True
        try:
            super().run()
        finally:
            if copied:
                shutil.rmtree(target, ignore_errors=True)


class PackageLicense(build_py):
    def run(self):
        super().run()
        destination = Path(self.build_lib) / "spacemit_intent" / "LICENSE"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(HERE / "LICENSE", destination)


class CMakeBuild(build_ext):
    def build_extension(self, ext):
        extension_suffix = sysconfig.get_config_var("EXT_SUFFIX")
        prebuilt = os.environ.get("SPACEMIT_INTENT_PREBUILT_DIR")
        if prebuilt:
            source_dir = Path(prebuilt).resolve(strict=True)
            candidates = sorted(source_dir.glob(f"_spacemit_intent*{extension_suffix}"))
            if len(candidates) != 1 or candidates[0].name != f"_spacemit_intent{extension_suffix}":
                raise RuntimeError(
                    f"Expected one _spacemit_intent{extension_suffix!s} in {source_dir}; "
                    f"found {candidates}"
                )
            source = candidates[0]
        else:
            build = Path(self.build_temp).resolve() / ext.name.replace(".", "_")
            install = build / "wheel-install"
            build.mkdir(parents=True, exist_ok=True)
            python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
            python_install_dir = f"lib/python{python_version}/site-packages"
            args = [
                "cmake",
                "-S",
                str(ROOT),
                "-B",
                str(build),
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DCMAKE_INSTALL_PREFIX={install}",
                f"-DINTENT_PYTHON_INSTALL_DIR={python_install_dir}",
                f"-DPython3_EXECUTABLE={sys.executable}",
                f"-DUSE_SPACEMIT_EP={os.environ.get('USE_SPACEMIT_EP', 'ON')}",
                f"-DINTENT_WITH_KEV={os.environ.get('INTENT_WITH_KEV', 'ON')}",
                "-DBUILD_PYTHON_BINDINGS=ON",
                "-DBUILD_TESTING=OFF",
            ]
            if os.environ.get("pybind11_DIR"):
                args.append(f"-Dpybind11_DIR={os.environ['pybind11_DIR']}")
            else:
                try:
                    import pybind11
                except ImportError:
                    # pybind11-dev installs a CMake package without the Python module.
                    pass
                else:
                    args.append(f"-Dpybind11_DIR={pybind11.get_cmake_dir()}")

            for name in (
                "CMAKE_TOOLCHAIN_FILE",
                "ONNXRUNTIME_INCLUDE_DIR",
                "ONNXRUNTIME_LIB",
                "SPACEMIT_ORT_INCLUDE_DIR",
                "SPACEMIT_EP_LIB",
            ):
                if os.environ.get(name):
                    args.append(f"-D{name}={os.environ[name]}")

            subprocess.run(args, check=True)
            jobs = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", "2")
            subprocess.run(["cmake", "--build", str(build), "--parallel", jobs], check=True)
            subprocess.run(["cmake", "--install", str(build)], check=True)

            package_dir = install / python_install_dir / "spacemit_intent"
            candidates = sorted(package_dir.glob("_spacemit_intent*"))
            if len(candidates) != 1 or candidates[0].name != f"_spacemit_intent{extension_suffix}":
                raise RuntimeError(
                    f"CMake produced unexpected Python extension(s): {candidates}; "
                    f"expected EXT_SUFFIX={extension_suffix!r}"
                )
            source = candidates[0]

        destination = Path(self.get_ext_fullpath(ext.name)).resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        # CMake trims backends excluded from this particular native build.
        catalog = source.parent / "model_manifest.json"
        if catalog.is_file():
            shutil.copy2(catalog, destination.with_name(catalog.name))

setup(
    packages=["spacemit_intent"],
    package_data={"spacemit_intent": ["model_manifest.json"]},
    package_dir={"": "."},
    ext_modules=[CMakeExtension("spacemit_intent._spacemit_intent")],
    cmdclass={"build_ext": CMakeBuild, "build_py": PackageLicense, "sdist": NativeSdist},
    zip_safe=False,
)
