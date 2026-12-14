#!/usr/bin/env bash
#
# Builds ONNX Runtime 1.22.0 with the ROCm execution provider and the
# im2col + hipBLAS convolution paths this fork uses, and installs it into
# third_party/onnxruntime-rocm for PitchNet's -DUSE_ROCM=ON build.
#
# Why this exists:
#   * ONNX Runtime 1.23 dropped the ROCm execution provider, so 1.22.0 is the
#     last release that can run PitchNet's models on an AMD GPU through HIP.
#   * No public NuGet package ships that provider - PitchNet's other GPU
#     backends download their runtime - so it has to be built here.
#   * The Arch/Manjaro "onnxruntime-rocm" package does NOT contain this
#     provider (it is MIGraphX only, which asserts on RDNA4/gfx1201).
#   * MIOpen on RDNA is slow for everything except undilated 3x3 convolutions,
#     so scripts/patches/onnxruntime-1.22.0-rocm.patch adds im2col + hipBLAS
#     paths for 1D fp32 Conv and ConvTranspose.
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
patch_file="${script_dir}/patches/onnxruntime-1.22.0-rocm.patch"

ORT_VERSION=${ORT_VERSION:-v1.22.0}
ROCM_HOME=${ROCM_HOME:-/opt/rocm}
PREFIX=${PREFIX:-${repo_dir}/third_party/onnxruntime-rocm}
SRC=${SRC:-${PREFIX}-src}
JOBS=${JOBS:-$(nproc)}

die() { echo "error: $*" >&2; exit 1; }

[ -d "${ROCM_HOME}" ] || die "ROCm not found at ${ROCM_HOME} (set ROCM_HOME); install rocm-hip-sdk"
[ -f "${patch_file}" ] || die "missing patch ${patch_file}"
command -v git >/dev/null || die "git is required"
command -v python3 >/dev/null || die "python3 is required"

# cmake from a pyenv/conda environment sometimes ships a libcurl that cannot
# resolve hostnames, which makes every FetchContent download fail. Prefer the
# distribution's cmake.
if [ -z "${CMAKE_BIN:-}" ]; then
    if [ -x /usr/bin/cmake ]; then
        CMAKE_BIN=/usr/bin/cmake
    else
        CMAKE_BIN=$(command -v cmake) || die "cmake is required (3.22+)"
    fi
fi

if [ -z "${HIP_ARCHS:-}" ]; then
    # Only the concrete architectures from the "Name: gfx..." lines; rocminfo
    # also prints ISA strings like "amdgcn-amd-amdhsa--gfx1201" and
    # "amdgcn-amd-amdhsa--gfx12-generic", and clang rejects "gfx12".
    HIP_ARCHS=$(rocminfo 2>/dev/null | sed -n 's/^[[:space:]]*Name:[[:space:]]*\(gfx[0-9a-z]*\)[[:space:]]*$/\1/p' | sort -u | paste -sd';' - || true)
    [ -n "${HIP_ARCHS}" ] || die "no AMD GPU reported by rocminfo (set HIP_ARCHS, e.g. gfx1100 or gfx1201)"
fi

python3 - <<'PY' || die "the ONNX Runtime build needs python3 with numpy and packaging (pip install numpy packaging)"
import sys
try:
    import numpy, packaging  # noqa: F401
except Exception:
    sys.exit(1)
PY

if [ ! -d "${SRC}/.git" ]; then
    echo "==> cloning ONNX Runtime ${ORT_VERSION} into ${SRC}"
    git clone --depth 1 --branch "${ORT_VERSION}" \
        --recurse-submodules --shallow-submodules \
        https://github.com/microsoft/onnxruntime.git "${SRC}"
else
    echo "==> reusing existing checkout in ${SRC}"
fi

cd "${SRC}"

if [ -x tools/ci_build/build.py ] && ! grep -q -- "--use_rocm" tools/ci_build/build.py 2>/dev/null; then
    die "this ONNX Runtime checkout has no ROCm execution provider (use ORT_VERSION=v1.22.0; 1.23 removed it)"
fi

# --- patch: build compatibility + fast convolution paths -------------------
# One patch carries everything applied to the ONNX Runtime sources; see
# docs/rocm-linux.md for what each hunk does and why.
if ! grep -q "TryIm2ColGemm" onnxruntime/core/providers/rocm/nn/conv.cc 2>/dev/null; then
    echo "==> applying $(basename "${patch_file}")"
    git apply "${patch_file}"
else
    echo "==> ONNX Runtime patch already applied"
fi

# --- Eigen archive ---------------------------------------------------------
# deps.txt pins a GitLab archive hash; GitLab re-packed its archives, so the
# pin no longer matches. Fetch the 3.4 release once, use it from disk and pin
# whatever hash the file actually has.
EIGEN_ZIP="${SRC}/../eigen-3.4.zip"
if [ ! -f "${EIGEN_ZIP}" ]; then
    echo "==> downloading Eigen 3.4"
    curl -LsfS -o "${EIGEN_ZIP}" \
        "https://gitlab.com/libeigen/eigen/-/archive/3.4/eigen-3.4.zip" \
        || die "could not download Eigen 3.4"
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

# --- configure -------------------------------------------------------------
# * onnxruntime_USE_COMPOSABLE_KERNEL=OFF: its kernel set targets gfx940,
#   which ROCm 7.2 no longer knows, and none of it is used by PitchNet.
# * FETCHCONTENT_TRY_FIND_PACKAGE_MODE=NEVER: never pick system protobuf/absl
#   (incompatible versions were the first configure failure on Manjaro).
# * CMAKE_HIP_ARCHITECTURES: only the GPUs actually installed; a full list
#   includes architectures ROCm 7.2 rejects and multiplies build time.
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

# --- build -----------------------------------------------------------------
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

# --- install ---------------------------------------------------------------
echo "==> installing into ${PREFIX}"
mkdir -p "${PREFIX}/include" "${PREFIX}/lib"
cp -f include/onnxruntime/core/session/*.h "${PREFIX}/include/"
# libonnxruntime.so plus libonnxruntime_providers_shared.so and
# libonnxruntime_providers_rocm.so, which the shared build loads at runtime.
cp -f build/Linux/Release/libonnxruntime*.so* "${PREFIX}/lib/"

cat <<EOF

Done.

  ONNX Runtime: ${PREFIX}
  Version:      ${ORT_VERSION} (ROCm EP, ${HIP_ARCHS})

Next:
  scripts/build-rocm.sh
EOF
