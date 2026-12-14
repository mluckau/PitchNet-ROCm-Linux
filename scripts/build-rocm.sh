#!/usr/bin/env bash
#
# One-command build of the ROCm (AMD GPU) Linux version of PitchNet.
#
#   1. builds ONNX Runtime with the ROCm execution provider if it is not there
#      yet (scripts/build-onnxruntime-rocm.sh; ~30-60 min, once)
#   2. configures and builds PitchNet with -DUSE_ROCM=ON
#
# Usage:
#   scripts/build-rocm.sh                  # RelWithDebInfo, keeps in-app logs
#   scripts/build-rocm.sh --release        # Release, smaller, no logs
#   scripts/build-rocm.sh --install-vst3   # also install the VST3 + models for
#                                          # the current user
#
# Environment:
#   BUILD_TYPE   RelWithDebInfo (default) or Release
#   BUILD_DIR    default: <repo>/build-rocm
#   ORT_PREFIX   default: <repo>/third_party/onnxruntime-rocm
#   JOBS         default: nproc
#
# Prerequisites (Manjaro/Arch):
#   rocm-hip-sdk python-numpy python-packaging cmake ninja git pkgconf
#   plus the usual JUCE deps: alsa-lib jack freetype2 fontconfig libx11 mesa
#   curl webkit2gtk-4.1 gtk3. The script does not install packages; if one is
#   missing it prints the pacman/apt command to install the set and exits.
#
# The GPU architecture is detected with rocminfo (override with HIP_ARCHS).

set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd "${script_dir}/.." && pwd)

BUILD_TYPE=${BUILD_TYPE:-RelWithDebInfo}
BUILD_DIR=${BUILD_DIR:-${repo_dir}/build-rocm}
ORT_PREFIX=${ORT_PREFIX:-${repo_dir}/third_party/onnxruntime-rocm}
JOBS=${JOBS:-$(nproc)}
INSTALL_VST3=0

# A pyenv/conda cmake may ship a libcurl that cannot resolve hostnames, which
# breaks the model downloads during configure. Prefer the system cmake.
if [ -z "${CMAKE_BIN:-}" ]; then
    if [ -x /usr/bin/cmake ]; then
        CMAKE_BIN=/usr/bin/cmake
    else
        CMAKE_BIN=$(command -v cmake) || { echo "error: cmake is required" >&2; exit 1; }
    fi
fi

for arg in "$@"; do
    case "${arg}" in
        --release) BUILD_TYPE=Release ;;
        --install-vst3) INSTALL_VST3=1 ;;
        -h|--help) sed -n '2,28p' "$0"; exit 0 ;;
        *) echo "unknown option: ${arg}" >&2; exit 2 ;;
    esac
done

# --- 0. prerequisites -------------------------------------------------------
need_ort=1
if [ -f "${ORT_PREFIX}/include/onnxruntime_cxx_api.h" ] && \
   [ -f "${ORT_PREFIX}/lib/libonnxruntime_providers_rocm.so" ]; then
    need_ort=0
fi

missing=()
command -v git >/dev/null 2>&1 || missing+=("git")
command -v "${CMAKE_BIN}" >/dev/null 2>&1 || missing+=("cmake (>= 3.22)")
command -v pkg-config >/dev/null 2>&1 || missing+=("pkg-config / pkgconf")
command -v c++ >/dev/null 2>&1 || missing+=("a C++17 compiler (g++)")
[ -d "${ROCM_HOME:-/opt/rocm}" ] || missing+=("ROCm (rocm-hip-sdk in ${ROCM_HOME:-/opt/rocm})")
if command -v pkg-config >/dev/null 2>&1; then
    # What JUCE's Linux CMake configuration looks up.
    for module in alsa freetype2 fontconfig egl gl libcurl glesv2 gtk+-x11-3.0 jack; do
        pkg-config --exists "${module}" || missing+=("pkg-config module: ${module}")
    done
    if ! pkg-config --exists webkit2gtk-4.1 && ! pkg-config --exists webkit2gtk-4.0; then
        missing+=("pkg-config module: webkit2gtk-4.1 (or 4.0)")
    fi
fi
if [ "${need_ort}" = "1" ]; then
    python3 -c "import numpy, packaging" >/dev/null 2>&1 || \
        missing+=("python3 with numpy and packaging (for the ONNX Runtime build)")
fi

if [ "${#missing[@]}" -gt 0 ]; then
    echo "error: missing build prerequisites:" >&2
    printf '  - %s\n' "${missing[@]}" >&2
    cat >&2 <<'EOF'

Manjaro/Arch:
  sudo pacman -S --needed base-devel cmake ninja git pkgconf rocm-hip-sdk \
      python-numpy python-packaging alsa-lib jack freetype2 fontconfig mesa curl \
      webkit2gtk-4.1 gtk3

Debian/Ubuntu:
  sudo apt install build-essential cmake ninja-build git pkg-config rocm-hip-sdk \
      python3-numpy python3-packaging libasound2-dev libjack-jackd2-dev \
      libfreetype-dev libfontconfig1-dev libx11-dev libgl1-mesa-dev libegl-dev \
      libgles2-mesa-dev libcurl4-openssl-dev libgtk-3-dev libwebkit2gtk-4.1-dev
EOF
    exit 1
fi

if [ "${need_ort}" = "1" ]; then
    free_kb=$(df -Pk "$(dirname "${ORT_PREFIX}")" 2>/dev/null | awk 'NR==2 {print $4}')
    if [ -n "${free_kb}" ] && [ "${free_kb}" -lt 15728640 ]; then
        echo "warning: less than 15 GB free on the filesystem of ${ORT_PREFIX};" >&2
        echo "         the ONNX Runtime build needs roughly that much." >&2
    fi
fi

# --- 1. ONNX Runtime with the ROCm provider --------------------------------
if [ "${need_ort}" = "1" ]; then
    echo "==> ONNX Runtime (ROCm) not installed yet, building it first"
    PREFIX="${ORT_PREFIX}" JOBS="${JOBS}" "${script_dir}/build-onnxruntime-rocm.sh"
else
    echo "==> using ONNX Runtime in ${ORT_PREFIX}"
fi

# --- 2. PitchNet ------------------------------------------------------------
GENERATOR_ARGS=()
if command -v ninja >/dev/null 2>&1; then
    GENERATOR_ARGS=(-G Ninja)
fi

echo "==> configuring PitchNet (${BUILD_TYPE})"
"${CMAKE_BIN}" -S "${repo_dir}" -B "${BUILD_DIR}" "${GENERATOR_ARGS[@]}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DUSE_ROCM=ON \
    -DONNXRUNTIME_ROOT="${ORT_PREFIX}"

echo "==> building PitchNet"
"${CMAKE_BIN}" --build "${BUILD_DIR}" --target PitchNet PitchNetPlugin_VST3 --parallel "${JOBS}"

APP="${BUILD_DIR}/PitchNet_artefacts/${BUILD_TYPE}/PitchNet"
VST3="${BUILD_DIR}/PitchNetPlugin_artefacts/${BUILD_TYPE}/VST3/PitchNet.vst3"

echo
echo "Built:"
echo "  app:  ${APP}"
echo "  VST3: ${VST3}"

if [ "${INSTALL_VST3}" = "1" ]; then
    # The plug-in loads its models and fonts from the per-user data directory
    # (see PlatformPaths in Source/Utils/PlatformPaths.h).
    data_dir="${HOME}/.local/share/Session Loops/PitchNet"
    vst_dir="${HOME}/.vst3/PitchNet.vst3"
    echo "==> installing VST3 into ${vst_dir}"
    rm -rf "${vst_dir}"
    mkdir -p "$(dirname "${vst_dir}")"
    cp -r "${VST3}" "${vst_dir}"
    echo "==> installing models and fonts into ${data_dir}"
    mkdir -p "${data_dir}"
    cp -r "${repo_dir}/Resources/models" "${data_dir}/"
    cp -r "${repo_dir}/Resources/fonts" "${data_dir}/"
    echo "Done. Rescan plug-ins in your DAW."
fi

cat <<EOF

Check that the GPU is actually used:
  scripts/rocm-check.sh

Or watch the live meter while rendering in the app:
  watch -n 0.5 cat /sys/class/drm/card*/device/gpu_busy_percent
EOF
