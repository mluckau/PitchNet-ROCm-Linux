# ROCm (AMD GPU) support on Linux

This fork adds a ROCm/HIP execution provider for ONNX Runtime, so PitchNet's
neural pitch detection and the AI Resynthesis vocoder can run on an AMD Radeon
GPU on Linux. It was built and tested on:

| Component | Version |
| --- | --- |
| GPU | AMD Radeon RX 9070 XT (RDNA4, `gfx1201`) |
| ROCm | 7.2.4 (`/opt/rocm`) |
| ONNX Runtime | 1.22.0 with `--use_rocm` |
| OS | Manjaro (Arch-based), GCC 16 |

## Why ONNX Runtime is built from source

* ONNX Runtime 1.23 removed the ROCm execution provider; **1.22.0 is the last
  release that has it**.
* No public NuGet package ships the ROCm provider, which is where PitchNet gets
  its ONNX Runtime for every other backend.
* The Arch/Manjaro package `onnxruntime-rocm` does **not** contain the ROCm
  provider. It contains the MIGraphX provider only, and MIGraphX 7.2.3 fails on
  RDNA4 (`compile_hip_code_object: options.global > 0` assertion), so the
  package cannot be used here.

`scripts/build-onnxruntime-rocm.sh` clones ONNX Runtime 1.22.0, builds it with
`--use_rocm`, and installs headers and `libonnxruntime.so` into
`third_party/onnxruntime-rocm`.

## Build

```bash
# 1. ONNX Runtime with the ROCm provider (once, ~30-60 min)
scripts/build-onnxruntime-rocm.sh

# 2. PitchNet
cmake -S . -B build-rocm -DCMAKE_BUILD_TYPE=RelWithDebInfo -DUSE_ROCM=ON
cmake --build build-rocm --parallel "$(nproc)"
```

The binaries land in `build-rocm/PitchNet_artefacts/RelWithDebInfo/`:

* `PitchNet` – standalone app
* `VST3/PitchNet.vst3` – plugin

Both get an RPATH to `third_party/onnxruntime-rocm/lib`, so no
`LD_LIBRARY_PATH` is needed.

`-DCMAKE_BUILD_TYPE=Release` also works; it turns the in-app logging off
(`PITCHNET_LOGGING_ENABLED`), which makes GPU problems much harder to diagnose.

## What the patch changes

| File | Change |
| --- | --- |
| `CMakeLists.txt` | new `-DUSE_ROCM=ON` option: forces `USE_GPU`, skips the ONNX Runtime download and uses `ONNXRUNTIME_ROOT` (default `third_party/onnxruntime-rocm`), defines `USE_ROCM`, adds the RPATH |
| `Source/Audio/GPUProvider.h` | new `GPUProvider::ROCM` |
| `Source/Audio/FCPEPitchDetector.cpp`<br>`Source/Audio/GAMEDetector.cpp`<br>`Source/Audio/RMVPEPitchDetector.cpp`<br>`Source/Audio/Vocoder.cpp` | `AppendExecutionProvider_ROCM()` branch, with the same CPU fallback the CUDA branch has |
| `Source/Audio/Vocoder.h` | default execution device `"ROCM"` in a ROCm build |
| `Source/Audio/EditorController.cpp` | maps the device name `"ROCM"` to the new provider |
| `Source/UI/GpuDeviceList.cpp` | enumerates Radeon devices through the HIP runtime (`hipGetDeviceCount`/`hipDeviceGetName`) and probes ROCm availability for the default device |
| `Source/UI/SettingsComponent.cpp` | lists `ROCm` as a device, shows the device picker and a description |
| `Source/UI/Main/SettingsManager.cpp` | ROCm becomes the default device when a usable HIP device exists |
| `Resources/lang/en.json` | `settings.rocm_desc` (other languages fall back to English) |

## Using it

Settings → Device → **ROCm**, then pick the GPU. If the provider cannot be
loaded (missing ROCm library, unsupported GPU), the app logs the error and
falls back to CPU for that model instead of failing.

### What runs where

| Stage | Provider | Why |
| --- | --- | --- |
| AI Resynthesis vocoder (PC-NSF-HiFiGAN) | GPU | numerically correct (max deviation 3e-6) and faster than the CPU |
| GAME note segmentation | CPU | the GPU result is *wrong* - see below |
| SwiftF0, YAMNet, Basic Pitch | CPU | small models, CPU is fine (as before) |

GAME's encoder diverges on the ROCm provider: cut after its first
spectrogram/log-mel chain, the outputs already differ from the CPU by up to
0.35 (mean 0.27), and the difference compounds to 6e6 by the first attention
block. In the app that shows up as a single sustained note becoming 41 or 44
segments instead of one - and it varied from run to run. The GPU is not faster
there either (82 ms vs 13 ms for that first chain; the whole encoder 148 ms vs
149 ms). `EditorController` therefore loads GAME and the pitch detectors with
`GPUProvider::CPU` whenever the selected device is ROCm.

## Performance tuning

MIOpen 3.5.1 ships no performance-database entries for `gfx1200`/`gfx1201`, so
its default solver search picks the `GemmFwdRest`/`GemmFwd1x1` fallbacks
(im2col + GEMM) for every convolution, while a Winograd solver that reaches
7,2 TFLOP/s on this GPU is available. `OnnxRuntime::prepareMiopenAutoTuning()`
sets `MIOPEN_FIND_MODE=2` before the first session, which makes MIOpen
benchmark the applicable solvers once per shape and keep the winner for the
session. An existing `MIOPEN_FIND_MODE` in the environment wins, so it can
still be overridden by hand.

The vocoder also pads its request to one of four frame counts
(`kGpuFrameBuckets`) on GPU providers, so a session only ever benchmarks those
four shapes - on DirectML for the same reason (shader compilation).

### Measured performance (RX 9070 XT, ROCm 7.2.4)

Vocoder, `RelWithDebInfo` build, MIOpen kernel cache warm, best of several runs:

| Request | CPU (Ryzen 9 5900X) | ROCm, default search | ROCm, `MIOPEN_FIND_MODE=2` |
| --- | --- | --- | --- |
| 512 frames (~6 s audio) | 671 ms | 936 ms (0.7x) | **226 ms (3.0x)** |
| 1024 frames | 1425 ms | - | 1191 ms (1.2x) |
| 2048 frames | 2914 ms | 5211 ms (0.6x) | 2364 ms (1.2x) |

Max deviation from the CPU output over the whole 512-frame render: 2.6e-6.

The first render after a cold `~/.cache/miopen` additionally compiles kernels
and benchmarks the solvers: ~1.5 s for the first vocoder bucket, more for
unseen shapes. That is a one-off per process and per shape, not per edit.

## Caveats

* The solver benchmark is per process - MIOpen does not persist the find
  results here - so a fresh launch pays it again on the first render.
* SwiftF0 (the default pitch detector) is a ~135 KB CPU model and stays on the
  CPU by design.
* GAME on the CPU means GPU-offloaded note segmentation is not available; see
  above for the numbers that made that decision.
* ROCm's HIP SDK is needed at runtime (`rocm-hip-sdk` on Arch/Manjaro).
* The Arch/Manjaro package `onnxruntime-rocm` must **not** be installed for the
  build; it has no ROCm provider. `USE_ROCM` uses
  `third_party/onnxruntime-rocm` instead.

## Patches applied to ONNX Runtime 1.22.0

`scripts/build-onnxruntime-rocm.sh` applies all of these, each only once:

| File | Patch | Why |
| --- | --- | --- |
| `cmake/CMakeLists.txt` | accept `7.2.4` (no build hash) in `.info/version`, strip the newline | ROCm 7 dropped the `-<hash>` suffix, the configure aborted |
| `cmake/deps.txt` | Eigen from a local 3.4 zip with its real SHA1 | GitLab re-packed the pinned archive; the hash no longer matches |
| `onnxruntime/core/providers/rocm/cu_inc/common.cuh` | `GPU_WARP_SIZE = 64` instead of `warpSize` | clang 22: `warpSize` is no longer a constant expression |
| `onnxruntime/core/optimizer/transpose_optimization/optimizer_api.h` | `#include <cstdint>` | GCC 13+ libstdc++ no longer includes it transitively |
| hipified `longformer_attention_*.cu` (build dir) | `hipblasGemmStridedBatchedEx_v2` → `hipblasGemmStridedBatchedEx` | ROCm 7 removed the `_v2` names; the plain name has that signature now |

Plus two build settings: `onnxruntime_USE_COMPOSABLE_KERNEL=OFF` (its kernel
set targets `gfx940`, which ROCm 7.2 no longer knows, and none of it is used by
these models) and `CMAKE_HIP_ARCHITECTURES` limited to the installed GPUs.
