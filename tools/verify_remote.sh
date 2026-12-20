#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run on an idle K3. Supply existing, verified models; this script never downloads.
set -euo pipefail

if (( $# != 4 )); then
    echo "Usage: $0 LAYA_MODEL_DIR KEV_MODEL_DIR LLAMA_SERVER SOURCE_REF" >&2
    exit 2
fi
src=$(realpath -- "$(dirname -- "$0")/..")
laya=$(realpath -e -- "$1")
kev=$(realpath -e -- "$2")
server=$(realpath -e -- "$3")
source_ref=$4
if [[ ! -d $laya || ! -d $kev || ! -x $server || ! -f $server || -z $source_ref ]]; then
    echo 'Both model directories, an executable llama-server and the source revision are required.' >&2
    exit 2
fi

work=$(mktemp -d "${TMPDIR:-/var/tmp}/intent-bench.XXXXXXXX")
mkdir -p "$work/evidence"
printf 'Evidence: %s\n' "$work/evidence"
report_failure() {
    if (( $1 != 0 )); then
        printf 'Validation failed (%s); see %s/evidence\n' "$1" "$work" >&2
    fi
}
trap 'report_failure "$?"' EXIT
evidence=$work/evidence
python=$(command -v python3)
export SPACEMIT_INTENT_DOWNLOAD=0 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
{
    uname -mro
    printf 'Board: '
    tr -d '\000' </proc/device-tree/model
    printf '\n'
    "$python" -VV
    cmake --version
    "$server" --version
} >"$evidence/environment.log" 2>&1

cmake -S "$src" -B "$work/build" -DCMAKE_BUILD_TYPE=Release -DUSE_SPACEMIT_EP=ON \
    -DINTENT_WITH_KEV=ON -DBUILD_TESTING=ON "-DPython3_EXECUTABLE=$python" >"$evidence/configure.log" 2>&1
cmake --build "$work/build" --parallel 4 >"$evidence/build.log" 2>&1
export SROBOTIS_TEST_ARTIFACT_DIR="$work/test-artifacts"
ctest --test-dir "$work/build" --output-on-failure >"$evidence/ctest.log" 2>&1
export PYTHONPATH="$work/build/python"
cd "$src"
bash tests/test_kev_contract.sh >"$evidence/kev-contract.log" 2>&1
for suite in test_model_manifest_contract.py test_benchmark.py; do
    "$python" -m unittest discover -s tests -p "$suite" >"$evidence/${suite%.py}.log" 2>&1
done
"$python" tests/test_integration.py --model-dir "$laya" --request examples/request.json \
    --provider spacemit --threads 8 --pad-multiple 0 --runs 15 >"$evidence/laya-integration.log" 2>&1
"$python" tests/test_kev_integration.py --model-dir "$kev" --server-path "$server" \
    --runs 15 >"$evidence/kev-integration.log" 2>&1

for backend in laya kev; do
    if [[ $backend == laya ]]; then
        flags=(--model-dir "$laya" --provider spacemit --threads 8)
    else
        flags=(--model-dir "$kev" --server-path "$server")
    fi
    for round in smoke 1 2 3 verify; do
        runs=100
        if [[ $round == smoke ]]; then runs=5; fi
        prefix=$evidence/$backend-$round
        printf 'Running %s %s\n' "$backend" "$round"
        "$python" tools/benchmark.py --backend "$backend" "${flags[@]}" \
            --source-ref "$source_ref" --runs "$runs" --json "$prefix.json" \
            --output "$prefix.md" >"$prefix.log" 2>&1
    done
done
