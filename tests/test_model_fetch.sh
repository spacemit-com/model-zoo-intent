#!/usr/bin/env bash
#
# Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
# SPDX-License-Identifier: Apache-2.0
#
# Runtime model download against a local fixture package (file://, no network), plus checks
# that the default releases in src/model_fetch.cpp carry real SHA256 values.

set -euo pipefail

module_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
artifact_dir="${SROBOTIS_TEST_ARTIFACT_DIR:-${module_dir}/build/test-artifacts}"
binary="${artifact_dir}/model_fetch_test"
work="$(mktemp -d "${TMPDIR:-/tmp}/intent-model-fetch.XXXXXX")"
trap 'rm -rf "${work}"' EXIT

# Guard: defaultModelRelease() must carry a real SHA256
if ! grep -Eq 'release\.sha256 = "[0-9a-f]{64}";' "${module_dir}/src/model_fetch.cpp"; then
  echo "defaultModelRelease() in src/model_fetch.cpp needs the SHA256 of the published archive" >&2
  exit 1
fi

# Guard: kevModelRelease() must also carry a real SHA256
# The sha256 assignment may appear several lines after the function name, so search the whole file.
if ! grep -Eq 'release\.sha256 = "[0-9a-f]{64}";' "${module_dir}/src/model_fetch.cpp" 2>/dev/null \
   || ! python3 -c "
import re, sys
src = open('${module_dir}/src/model_fetch.cpp').read()
# Find the kevModelRelease function body and check it has a 64-hex sha256 assignment
kev = re.search(r'kevModelRelease\(\)[^}]*release\.sha256\s*=\s*\"([0-9a-f]{64})\"', src, re.S)
sys.exit(0 if kev else 1)
" 2>/dev/null; then
  echo "kevModelRelease() in src/model_fetch.cpp needs the SHA256 of the published GGUF" >&2
  exit 1
fi

mkdir -p "${artifact_dir}"
"${CXX:-c++}" -std=c++17 -O1 -Wall -Wextra -Werror \
  -I"${module_dir}/src" \
  "${module_dir}/tests/model_fetch_test.cpp" \
  "${module_dir}/src/model_fetch.cpp" \
  -o "${binary}"

package="${work}/pkg/fixture-v1"
mkdir -p "${package}" "${work}/run"
printf 'graph\n' > "${package}/model.onnx"
printf 'weights\n' > "${package}/base.data"
printf '{}\n' > "${package}/spacemit_ep.json"
printf 'notice\n' > "${package}/NOTICE"
COPYFILE_DISABLE=1 tar -czf "${work}/fixture-v1.tar.gz" -C "${work}/pkg" fixture-v1
if command -v sha256sum >/dev/null 2>&1; then
  sha="$(sha256sum "${work}/fixture-v1.tar.gz" | cut -d' ' -f1)"
else
  sha="$(shasum -a 256 "${work}/fixture-v1.tar.gz" | cut -d' ' -f1)"
fi

"${binary}" "${work}/fixture-v1.tar.gz" "${sha}" "${work}/run"
