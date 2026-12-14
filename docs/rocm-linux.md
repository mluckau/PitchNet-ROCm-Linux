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

On ROCm the vocoder renders in 512-frame chunks (`kRocmMaxChunkFrames`), so the
shapes it ever benchmarks are only {128, 256, 512}. 1024-frame requests are
avoided: on this MIOpen/ORT build they are unreliable. Across runs, MIOpen's
per-shape solver benchmark either picked a fallback that made a single 11-tap
convolution take 800 ms - as long as a whole 512-frame render - or the process
died with a GPU memory fault and a driver reset. 512-frame requests reproduced
neither in dozens of runs.

### Measured performance (RX 9070 XT, ROCm 7.2.4)

Vocoder, `RelWithDebInfo` build, MIOpen kernel cache warm, best of several runs,
`MIOPEN_FIND_MODE=2`:

| Render | CPU (Ryzen 9 5900X) | ROCm |
| --- | --- | --- |
| 512 frames (~6 s audio), one request | 677 ms | **~130 ms (5x)** |
| 1024 frames - CPU one 1024-frame chunk, ROCm two 512-frame chunks | 1398 ms | ~260 ms |
| 2048 frames - CPU two chunks, ROCm four chunks | 2796 ms | ~520 ms |

The ROCm times for 1024/2048 frames are the measured 512-frame chunk time times
the number of chunks the app renders. One 1024-frame request in a single piece
measured 282 ms on a good run - no faster than two chunks - and was not
reproducible; see above.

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
* ROCm requests above 512 frames are avoided (see above): MIOpen either picks
  a path that is several times slower or the GPU faults. The cap lives in
  `Vocoder::inferOnnxLocked` as `kRocmMaxChunkFrames`.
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
