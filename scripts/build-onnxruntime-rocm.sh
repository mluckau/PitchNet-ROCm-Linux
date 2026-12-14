#!/usr/bin/env bash
#
# Builds ONNX Runtime with the ROCm execution provider for PitchNet's
# -DUSE_ROCM=ON build.
#
# Why this exists:
#   * ONNX Runtime 1.23 dropped the ROCm execution provider, so 1.22.0 is the
#     last release that can run PitchNet's models on an AMD GPU through HIP.
#   * No public NuGet package ships that provider - PitchNet's other GPU
#     backends download their runtime - so it has to be built here.
#   * The Arch/Manjaro "onnxruntime-rocm" package does NOT contain this
#     provider (it is MIGraphX only, which asserts on RDNA4/gfx1201).
#
# The script also applies the small patches a 1.22.0 checkout needs to build
# against a current ROCm (see below), and restricts the HIP build to the GPUs
# actually installed, which cuts the build time down a lot.
#
# Usage:
#   scripts/build-onnxruntime-rocm.sh              # default prefix below
#   PREFIX=/opt/onnxruntime-rocm scripts/build-onnxruntime-rocm.sh
#   JOBS=20 ORT_VERSION=v1.22.0 scripts/build-onnxruntime-rocm.sh
#
# Environment:
#   PREFIX       install prefix (default: <repo>/third_party/onnxruntime-rocm)
#   SRC          source/build directory (default: <prefix>-src)
#   ROCM_HOME    ROCm installation (default: /opt/rocm)
#   ORT_VERSION  ONNX Runtime tag (default: v1.22.0)
#   HIP_ARCHS    HIP target architectures, ';' separated
#                (default: every GPU rocminfo reports)
#   JOBS         parallel compile jobs (default: nproc)
#   CMAKE_BIN    cmake to use (default: /usr/bin/cmake when present)

set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd "${script_dir}/.." && pwd)

ORT_VERSION=${ORT_VERSION:-v1.22.0}
ROCM_HOME=${ROCM_HOME:-/opt/rocm}
PREFIX=${PREFIX:-${repo_dir}/third_party/onnxruntime-rocm}
SRC=${SRC:-${PREFIX}-src}
JOBS=${JOBS:-$(nproc)}

if [ ! -d "${ROCM_HOME}" ]; then
    echo "error: ROCm not found at ${ROCM_HOME} (set ROCM_HOME)" >&2
    exit 1
fi

# cmake from a pyenv/conda environment sometimes ships a libcurl that cannot
# resolve hostnames, which makes every FetchContent download fail. Prefer the
# distribution's cmake.
if [ -z "${CMAKE_BIN:-}" ]; then
    if [ -x /usr/bin/cmake ]; then
        CMAKE_BIN=/usr/bin/cmake
    else
        CMAKE_BIN=$(command -v cmake)
    fi
fi

if [ -z "${HIP_ARCHS:-}" ]; then
    HIP_ARCHS=$(rocminfo 2>/dev/null | grep -o 'gfx[0-9a-z]*' | sort -u | paste -sd';' - || true)
    [ -n "${HIP_ARCHS}" ] || HIP_ARCHS=gfx1201
fi

python3 - <<'PY' || {
import sys
try:
    import numpy, packaging  # noqa: F401
except Exception:
    sys.exit(1)
PY
    echo "error: the ONNX Runtime build needs python3 with numpy and packaging" >&2
    echo "       pip install numpy packaging" >&2
    exit 1
}

if [ ! -d "${SRC}/.git" ]; then
    echo "==> cloning ONNX Runtime ${ORT_VERSION} into ${SRC}"
    git clone --depth 1 --branch "${ORT_VERSION}" \
        --recurse-submodules --shallow-submodules \
        https://github.com/microsoft/onnxruntime.git "${SRC}"
else
    echo "==> reusing existing checkout in ${SRC}"
fi

cd "${SRC}"

if ! grep -q -- "--use_rocm" tools/ci_build/build.py; then
    echo "error: this ONNX Runtime checkout has no ROCm execution provider." >&2
    echo "       Use ORT_VERSION=v1.22.0 (1.23 removed the provider)." >&2
    exit 1
fi

# --- patch 1: ROCm version string ------------------------------------------
# 1.22 expects ".info/version" to look like "6.2.41133-dd7f95766"; ROCm 7
# writes a plain "7.2.4\n", which no longer matches and aborts the configure.
if ! grep -q "Strip the newline and accept both spellings" cmake/CMakeLists.txt; then
    echo "==> patching cmake/CMakeLists.txt for the ROCm version format"
    python3 - <<'PY'
import pathlib, sys
p = pathlib.Path("cmake/CMakeLists.txt")
t = p.read_text()
old = ('    file(READ "${onnxruntime_ROCM_HOME}/.info/version" ROCM_VERSION_DEV_RAW)\n'
       '    string(REGEX MATCH "^([0-9]+)\\.([0-9]+)\\.([0-9]+)-.*$" ROCM_VERSION_MATCH ${ROCM_VERSION_DEV_RAW})')
new = ('    file(READ "${onnxruntime_ROCM_HOME}/.info/version" ROCM_VERSION_DEV_RAW)\n'
       '    # ROCm 7.x writes a plain "7.2.4\\n" into .info/version; older releases\n'
       '    # appended a build hash. Strip the newline and accept both spellings.\n'
       '    string(STRIP "${ROCM_VERSION_DEV_RAW}" ROCM_VERSION_DEV_RAW)\n'
       '    string(REGEX MATCH "^([0-9]+)\\.([0-9]+)\\.([0-9]+)(-.*)?$" ROCM_VERSION_MATCH "${ROCM_VERSION_DEV_RAW}")')
if old not in t:
    sys.exit("unexpected cmake/CMakeLists.txt layout")
p.write_text(t.replace(old, new))
PY
fi

# --- patch 2: Eigen archive ------------------------------------------------
# deps.txt pins a GitLab archive hash; GitLab re-packed its archives, so the
# pin no longer matches. Fetch the 3.4 release once, use it from disk and pin
# whatever hash the file actually has.
EIGEN_ZIP="${SRC}/../eigen-3.4.zip"
if [ ! -f "${EIGEN_ZIP}" ]; then
    echo "==> downloading Eigen 3.4"
    curl -LsfS -o "${EIGEN_ZIP}" \
        "https://gitlab.com/libeigen/eigen/-/archive/3.4/eigen-3.4.zip"
fi
EIGEN_SHA1=$(sha1sum "${EIGEN_ZIP}" | cut -d' ' -f1)
python3 - "${SRC}/cmake/deps.txt" "${EIGEN_ZIP}" "${EIGEN_SHA1}" <<'PY'
import pathlib, sys
deps, path, sha1 = sys.argv[1], sys.argv[2], sys.argv[3]
p = pathlib.Path(deps)
lines = p.read_text().splitlines(True)
for i, line in enumerate(lines):
    if line.startswith("eigen;"):
        lines[i] = f"eigen;{path};{sha1}\n"
p.write_text("".join(lines))
PY

# --- patch 3: warp size constant -------------------------------------------
# Newer clang/ROCm no longer treat warpSize as a constant expression, which
# breaks the ROCk kernels ("reference to __host__ variable 'GPU_WARP_SIZE'
# in __device__ function"). HIP compiles AMD wavefronts 64 lanes wide.
WARP_CUH=onnxruntime/core/providers/rocm/cu_inc/common.cuh
if grep -q "constexpr int GPU_WARP_SIZE = warpSize;" "${WARP_CUH}"; then
    echo "==> patching ${WARP_CUH}"
    python3 - "${WARP_CUH}" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
t = p.read_text()
old = "constexpr int GPU_WARP_SIZE = warpSize;"
new = ("// warpSize is no longer a constant expression with newer clang/ROCm;\n"
       "// HIP compiles AMD wavefronts 64 lanes wide.\n"
       "constexpr int GPU_WARP_SIZE = 64;")
p.write_text(t.replace(old, new))
PY
fi

# --- patch 4: missing <cstdint> --------------------------------------------
# Newer libstdc++ (GCC 13+) no longer pulls <cstdint> in transitively, so this
# header's uint8_t use fails to compile.
OPT_API=onnxruntime/core/optimizer/transpose_optimization/optimizer_api.h
if ! grep -q "#include <cstdint>" "${OPT_API}"; then
    echo "==> patching ${OPT_API}"
    python3 - "${OPT_API}" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
t = p.read_text()
t = t.replace("#include <functional>\n#include <memory>",
              "#include <cstdint>\n#include <functional>\n#include <memory>", 1)
p.write_text(t)
PY
fi

# --- patch 5: im2col + hipBLAS convolution / transposed convolution --------
# MIOpen's ROCm kernels are slow on RDNA GPUs for everything except undilated
# 3x3 (Winograd), and its transposed convolution also has a cliff at longer
# inputs. The patch routes 1D fp32 group-1 Conv and ConvTranspose through
# im2col/GEMM + hipBLAS instead (see docs/rocm-linux.md).
if ! grep -q "TryIm2ColGemm" "${SRC}/onnxruntime/core/providers/rocm/nn/conv.cc"; then
    echo "==> applying scripts/patches/onnxruntime-rocm-fast-conv.patch"
    git -C "${SRC}" apply "${repo_dir}/scripts/patches/onnxruntime-rocm-fast-conv.patch"
fi

# --- build -----------------------------------------------------------------
echo "==> configuring (${JOBS} jobs, HIP archs: ${HIP_ARCHS})"
./build.sh \
    --config Release \
    --build_shared_lib \
    --parallel "${JOBS}" \
    --use_rocm \
    --rocm_home "${ROCM_HOME}" \
    --skip_tests \
    --skip_submodule_sync \
    --compile_no_warning_as_error \
    --cmake_path "${CMAKE_BIN}" \
    --update \
    --cmake_extra_defines onnxruntime_BUILD_UNIT_TESTS=OFF \
    --cmake_extra_defines FETCHCONTENT_TRY_FIND_PACKAGE_MODE=NEVER \
    --cmake_extra_defines onnxruntime_USE_COMPOSABLE_KERNEL=OFF \
    --cmake_extra_defines onnxruntime_USE_COMPOSABLE_KERNEL_CK_TILE=OFF \
    --cmake_extra_defines CMAKE_HIP_ARCHITECTURES="${HIP_ARCHS}"

# hipify-perl rewrites cuBLAS calls in the hipified CUDA sources to hipBLAS
# "_v2" names, which ROCm 7 removed (the plain name now has that signature).
AMDGPU_DIR=build/Linux/Release/amdgpu
if [ -d "${AMDGPU_DIR}" ]; then
    while IFS= read -r hipified; do
        sed -i 's/hipblasGemmStridedBatchedEx_v2/hipblasGemmStridedBatchedEx/g' "${hipified}"
        echo "==> patched hipBLAS name in ${hipified}"
    done < <(grep -rl "hipblasGemmStridedBatchedEx_v2" "${AMDGPU_DIR}" || true)
fi

echo "==> building"
./build.sh \
    --config Release \
    --build_shared_lib \
    --parallel "${JOBS}" \
    --use_rocm \
    --rocm_home "${ROCM_HOME}" \
    --skip_tests \
    --skip_submodule_sync \
    --compile_no_warning_as_error \
    --build \
    --cmake_path "${CMAKE_BIN}"

echo "==> installing into ${PREFIX}"
mkdir -p "${PREFIX}/include" "${PREFIX}/lib"
cp -f include/onnxruntime/core/session/*.h "${PREFIX}/include/"
# libonnxruntime.so plus libonnxruntime_providers_shared.so, which the shared
# build loads at runtime.
cp -f build/Linux/Release/libonnxruntime*.so* "${PREFIX}/lib/"

cat <<EOF

Done.

  ONNX Runtime: ${PREFIX}
  Version:      ${ORT_VERSION} (ROCm EP, ${HIP_ARCHS})

Next:
  cmake -S "${repo_dir}" -B "${repo_dir}/build-rocm" -DCMAKE_BUILD_TYPE=RelWithDebInfo \\
        -DUSE_ROCM=ON -DONNXRUNTIME_ROOT="${PREFIX}"
  cmake --build "${repo_dir}/build-rocm" --parallel ${JOBS}
EOF
