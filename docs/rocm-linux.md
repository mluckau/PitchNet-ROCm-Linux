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

## Measured performance (RX 9070 XT, ROCm 7.2.4)

Numbers from a 3 s vocal file, `RelWithDebInfo` build, once the MIOpen kernel
cache is warm:

| Stage | CPU (Ryzen 9 5900X) | ROCm |
| --- | --- | --- |
| GAME encoder | 149 ms | 147 ms |
| GAME segmenter | 94 ms | 95 ms |
| GAME estimator | 85 ms | 80 ms |
| Vocoder, 512 frames | 656 ms | 921 ms |
| Vocoder, 2048 frames | 2812 ms | 5211 ms |

So the ROCm path is **numerically correct** (vocoder output differs from CPU by
≈3e-6 max) and note segmentation is at parity, but the vocoder is currently
about 1.9× *slower* than the CPU: MIOpen 3.5.1 has no tuned convolution kernels
for `gfx1200`/`gfx1201`, so it falls back to GEMM-based convolution solvers.
Exhaustive solver search and larger chunk sizes did not change that.

Two consequences worth knowing:

* On the first run after a cold `~/.cache/miopen`, the first inference of each
  model compiles kernels: that alone can take 10-60 s (GAME needed ~13 s, the
  vocoder ~33 s at 1024 frames). Later runs use the cache and are fast.
* If you mainly use AI Resynthesis, compare with **CPU** in Settings → Device.
  The GAME/pitch stages are indifferent, the vocoder is faster on the CPU for
  now. SwiftF0 always runs on the CPU by design (it is a 135 KB model).

## Caveats

* MIOpen has no tuned kernel database for `gfx1200`/`gfx1201` in ROCm 7.2, so
  the first inference of a convolution-heavy model compiles kernels at runtime
  (see the numbers above) and the steady state is slower than the CPU.
* SwiftF0 (the default pitch detector) is a ~135 KB CPU model and stays on the
  CPU by design; the GPU is used for GAME note segmentation, FCPE/RMVPE and the
  vocoder.
* ROCm's HIP SDK is needed at runtime (`rocm-hip-sdk` on Arch/Manjaro).
* The Arch/Manjaro package `onnxruntime-rocm` must **not** be installed for the
  build; it has no ROCm provider and conflicts with nothing here, but it is not
  what `USE_ROCM` uses (it points at `third_party/onnxruntime-rocm`).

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
