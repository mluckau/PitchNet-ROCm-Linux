#!/usr/bin/env bash
#
# Builds tools/rocm-check and runs it against PitchNet's vocoder model: prints
# the available ONNX Runtime execution providers, runs the model on CPU and on
# the ROCm EP, compares the outputs and reports the timings.
#
# Usage:
#   scripts/rocm-check.sh [frames=512] [runs=4]
#
# Exit code 0 means the ROCm provider is present, executes the model and
# produces the same output as the CPU.

set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd "${script_dir}/.." && pwd)
ORT_PREFIX=${ORT_PREFIX:-${repo_dir}/third_party/onnxruntime-rocm}
BUILD_DIR=${BUILD_DIR:-${repo_dir}/build-rocm}
FRAMES=${1:-512}
RUNS=${2:-4}

model="${repo_dir}/Resources/models/pc_nsf_hifigan.onnx"
# When the app/plugin were built separately, the models also live here:
per_user_models="${HOME}/.local/share/Session Loops/PitchNet/models/pc_nsf_hifigan.onnx"

if [ ! -f "${model}" ] && [ -f "${per_user_models}" ]; then
    model="${per_user_models}"
fi

[ -f "${model}" ] || { echo "error: pc_nsf_hifigan.onnx not found (looked in Resources/models and ${per_user_models})" >&2; exit 1; }
[ -f "${ORT_PREFIX}/include/onnxruntime_cxx_api.h" ] || { echo "error: ONNX Runtime not found in ${ORT_PREFIX}; run scripts/build-onnxruntime-rocm.sh first" >&2; exit 1; }

mkdir -p "${BUILD_DIR}"
binary="${BUILD_DIR}/rocm-check"

if [ ! -x "${binary}" ] || [ "${repo_dir}/tools/rocm-check/rocm-check.cpp" -nt "${binary}" ]; then
    echo "==> compiling ${binary}"
    g++ -O2 -std=c++17 "${repo_dir}/tools/rocm-check/rocm-check.cpp" \
        -I "${ORT_PREFIX}/include" \
        -L "${ORT_PREFIX}/lib" -lonnxruntime \
        -Wl,-rpath,"${ORT_PREFIX}/lib" \
        -o "${binary}"
fi

exec "${binary}" "${model}" "${FRAMES}" "${RUNS}"
