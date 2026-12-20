#!/usr/bin/env bash
# Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
component_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
test_dir="$(mktemp -d)"
trap 'rm -rf "${test_dir}"' EXIT
"${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror -O2 \
    -I"${component_dir}/src/backends/laya" \
    "${component_dir}/tests/intent_contract_test.cpp" \
    "${component_dir}/src/backends/laya/frontend.cpp" \
    -o "${test_dir}/intent_contract_test"
"${test_dir}/intent_contract_test" "$@"
