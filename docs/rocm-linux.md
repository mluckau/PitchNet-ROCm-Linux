# ROCm (AMD GPU) support on Linux

> **Status: very early experimental build.** Tested on one GPU (RX 9070 XT,
> Manjaro, ROCm 7.2.4) only; crashes, wrong output or build failures on other
> systems are possible. Please report bugs at
> <https://github.com/mluckau/PitchNet-ROCm-Linux/issues> with what you did,
> `rocminfo`, ROCm/distribution versions, the output of `scripts/rocm-check.sh`
> and the logs from `~/.config/PitchNet/logs/`.

This fork adds a ROCm/HIP execution provider for ONNX Runtime so PitchNet's
neural pitch detection and AI Resynthesis vocoder can run on an AMD Radeon GPU
on Linux. Built and tested on:

| Component | Version |
| --- | --- |
| GPU | AMD Radeon RX 9070 XT (RDNA4, `gfx1201`) |
| ROCm | 7.2.4 (`/opt/rocm`) |
| ONNX Runtime | 1.22.0 with `--use_rocm` + this fork's patch |
| OS | Manjaro (Arch-based), GCC 16 |

Other RDNA/CDNA GPUs should work the same way as long as ROCm supports them;
the fast convolution path is plain fp32 im2col + hipBLAS GEMM.

## Quick start (for anyone using this fork)

Prerequisites, Manjaro/Arch (`sudo pacman -S`):

```bash
rocm-hip-sdk python-numpy python-packaging cmake ninja git
# JUCE build dependencies, usually already installed:
alsa-lib jack freetype2 fontconfig libx11 mesa
```

Debian/Ubuntu equivalents: `rocm-hip-sdk`, `python3-numpy`, `python3-packaging`,
`cmake`, `ninja-build`, `git`, `libasound2-dev`, `libjack-jackd2-dev`,
`libfreetype-dev`, `libfontconfig1-dev`, `libx11-dev`, `libgl1-mesa-dev`.
The build expects ROCm in `/opt/rocm` (override with `ROCM_HOME=...`).

Then, from the repository root:

```bash
scripts/build-rocm.sh                 # first run builds ONNX Runtime too (~30-60 min)
scripts/build-rocm.sh --install-vst3  # optional: install VST3 + models for ~
```

`scripts/build-rocm.sh` does everything in one go:

1. `scripts/build-onnxruntime-rocm.sh` clones ONNX Runtime 1.22.0, applies
   `scripts/patches/onnxruntime-1.22.0-rocm.patch`, builds it with `--use_rocm`
   and installs headers + libraries into `third_party/onnxruntime-rocm/`
   (skipped when that directory is already there).
2. Configures PitchNet with `-DUSE_ROCM=ON` into `build-rocm/` and builds the
   standalone app and the VST3. Binaries:
   * `build-rocm/PitchNet_artefacts/RelWithDebInfo/PitchNet`
   * `build-rocm/PitchNetPlugin_artefacts/RelWithDebInfo/VST3/PitchNet.vst3`
   Both carry an RPATH to `third_party/onnxruntime-rocm/lib`, so no
   `LD_LIBRARY_PATH` is needed.

Use `--release` for a smaller binary without in-app logs, or set `BUILD_TYPE`,
`BUILD_DIR`, `JOBS`, `ORT_PREFIX`, `ROCM_HOME`, `HIP_ARCHS` in the environment.
The manual steps without the wrapper are just:

```bash
scripts/build-onnxruntime-rocm.sh
cmake -S . -B build-rocm -DCMAKE_BUILD_TYPE=RelWithDebInfo -DUSE_ROCM=ON
cmake --build build-rocm --parallel "$(nproc)"
```

Note: CMake downloads the GAME and optional models from GitHub during configure,
so the first configure needs network access.

### Verifying the GPU is really used

```bash
scripts/rocm-check.sh
```

compiles `tools/rocm-check/rocm-check.cpp`, prints the available ONNX Runtime
providers, runs `pc_nsf_hifigan.onnx` on CPU and on the ROCm provider, compares
the outputs and reports the timings (expected: `ROCMExecutionProvider` listed,
max difference ~3e-6, speedup > 1, exit code 0).

In the app, Settings → Device shows **ROCm**, and the session log confirms it:

```bash
grep -E "device|provider" ~/.config/PitchNet/logs/vocoder_*.txt
#   Creating session with device: ROCM
#   ROCm execution provider added (device 0)
```

Live meter (AMD GPUs): `watch -n 0.5 cat /sys/class/drm/card*/device/gpu_busy_percent`
or `rocm-smi --showuse`, `amdgpu_top`, `nvtop`. A vocoder render is short
(150-400 ms per chunk), so a 1 s poll can miss it - watch VRAM instead
(`/sys/class/drm/card*/device/mem_info_vram_used` rises by ~1.4 GB once the
session is loaded).

### Publishing this fork

The repository contains only source changes; build outputs, the built ONNX
Runtime and the downloaded models are git-ignored. To publish it under your
own GitHub account:

```bash
git remote rename origin upstream
git remote add origin git@github.com:<you>/PitchNet.git
git push -u origin master
```

## Supported GPUs

Tested on a Radeon RX 9070 XT (`gfx1201`) with ROCm 7.2.4. Other AMD cards should
work with any ROCm version that supports them:

* RDNA 4: `gfx1200`/`gfx1201` (RX 9060/9070 series)
* RDNA 3: `gfx1100`/`gfx1101`/`gfx1102` (RX 7600/7700/7800/7900 series)
* RDNA 2: `gfx1030` and siblings (RX 6600-6900)
* CDNA: `gfx90a`/`gfx942` (Instinct MI200/MI300) - MIOpen is already well
  tuned there, so the fast-conv patch helps less but stays correct.

Nothing in this fork is specific to `gfx1201`: the PitchNet changes and the
im2col + hipBLAS patch are generic HIP/hipBLAS code without per-architecture
branches. The only architecture-specific part is the local ONNX Runtime build,
and `scripts/build-onnxruntime-rocm.sh` takes the architecture(s) from
`rocminfo` automatically (`HIP_ARCHS=gfx1100` etc. overrides it).

Cards that do not appear in `rocminfo` (not supported by the installed ROCm,
for instance RDNA 1 / `gfx9` on ROCm 7) are not covered; the usual community
workaround is `HSA_OVERRIDE_GFX_VERSION` matching a supported architecture,
which is untested here.

The performance figures below are from the RX 9070 XT. On other cards run
`scripts/rocm-check.sh` - it prints the speedup and output agreement for the
card at hand and exits non-zero if the provider cannot run the model.

GAME note segmentation stays on the CPU on every GPU (see "What runs where").

## Why ONNX Runtime is built from source

* ONNX Runtime 1.23 removed the ROCm execution provider; **1.22.0 is the last
  release that has it**.
* No public NuGet package ships the ROCm provider, which is where PitchNet gets
  its ONNX Runtime for every other backend.
* The Arch/Manjaro package `onnxruntime-rocm` does **not** contain the ROCm
  provider. It contains the MIGraphX provider only, and MIGraphX 7.2.3 fails on
  RDNA4 (`compile_hip_code_object: options.global > 0` assertion), so the
  package cannot be used here.
* Even with the ROCm provider, MIOpen on RDNA only has a fast solver for
  undilated 3x3 convolutions, so `scripts/patches/onnxruntime-1.22.0-rocm.patch`
  adds im2col + hipBLAS paths for 1D fp32 Conv and ConvTranspose (see
  "Performance tuning").

## What the fork changes in PitchNet

| File | Change |
| --- | --- |
| `CMakeLists.txt` | new `-DUSE_ROCM=ON` option: forces `USE_GPU`, skips the ONNX Runtime download and uses `ONNXRUNTIME_ROOT` (default `third_party/onnxruntime-rocm`), defines `USE_ROCM`, adds the RPATH |
| `Source/Audio/GPUProvider.h` | new `GPUProvider::ROCM` |
| `Source/Audio/FCPEPitchDetector.cpp`<br>`Source/Audio/GAMEDetector.cpp`<br>`Source/Audio/RMVPEPitchDetector.cpp`<br>`Source/Audio/Vocoder.cpp` | `AppendExecutionProvider_ROCM()` branch, with the same CPU fallback the CUDA branch has |
| `Source/Audio/Vocoder.h`, `Source/Audio/Vocoder.cpp` | default execution device `"ROCM"`; GPU frame buckets gain 2048; ROCm renders in 2048-frame chunks |
| `Source/Audio/SynthesisEngineType.cpp` | ROCm builds default to AI Resynthesis (faster than the CPU on the GPU) |
| `Source/Audio/EditorController.cpp` | maps the device name `"ROCM"` to the provider; runs GAME and the pitch detectors on the CPU for ROCm (see below) |
| `Source/Utils/OnnxRuntime.cpp/.h` | `prepareMiopenAutoTuning()` (MIOpen immediate solver search; kept for the MIOpen-backed paths) |
| `Source/UI/GpuDeviceList.cpp` | enumerates Radeon devices through the HIP runtime (`hipGetDeviceCount`/`hipDeviceGetName`) and probes ROCm availability for the default device |
| `Source/UI/SettingsComponent.cpp` | lists `ROCm` as a device, shows the device picker and a description |
| `Source/UI/Main/SettingsManager.cpp` | ROCm becomes the default device when a usable HIP device exists |
| `Resources/lang/en.json` | `settings.rocm_desc` (other languages fall back to English) |
| `scripts/build-onnxruntime-rocm.sh`, `scripts/patches/onnxruntime-1.22.0-rocm.patch` | reproducible ONNX Runtime build with the ROCm provider and the fast convolution paths |
| `scripts/build-rocm.sh`, `scripts/rocm-check.sh`, `tools/rocm-check/` | one-command build and the verification tool |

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

### Why MIOpen is not enough on RDNA

MIOpen 3.5.1 on `gfx1201` only has a fast solver for undilated 3x3
convolutions (Winograd, 7-12 TFLOP/s). Everything else - PitchNet's vocoder
uses 7- and 11-tap convolutions, dilated up to factor 5 - and all transposed
convolutions fall back to im2col + GEMM solvers that run at a few percent of
what the GPU can do. The 7- and 11-tap kernels are 86% of the vocoder's FLOPs,
so that is where the time goes.

`scripts/patches/onnxruntime-1.22.0-rocm.patch` replaces those paths in the
ROCm execution provider for the 1D fp32 group-1 case:

* `Conv`: an `Im2Col1DFloat` kernel writes the im2col tile (with crop, stride,
  dilation) and `hipblasSgemm` multiplies it with the weights. Output length is
  tiled in blocks of 4096 so the im2col buffer stays small and cache-friendly.
  A tiny kernel adds the bias.
* `ConvTranspose`: one `hipblasSgemm` with the weights produces the per-tap
  contributions, `Col2Im1DGatherFloat` sums them into the output.

Everything else (fp16, NHWC, groups, auto_pad, fused inputs without bias) still
goes through MIOpen unchanged. MIOpen remains in use for GAME in non-ROCm
builds and for debugging; the vocoder does not touch it any more, so
`OnnxRuntime::prepareMiopenAutoTuning()` (`MIOPEN_FIND_MODE=2`) no longer has
any effect on vocoder timings either.

The vocoder pads its request to one of five frame counts (`kGpuFrameBuckets`
{128, 256, 512, 1024, 2048}) on GPU providers so only those shapes are ever
seen; on DirectML for the same reason (shader compilation), where the last two
are unreachable because chunks stop at 1024. ROCm uses 2048-frame chunks
(`kRocmMaxChunkFrames`), the request size with the best per-frame cost, so long
edits need fewer chunk joins.

### Measured performance (RX 9070 XT, ROCm 7.2.4)

![PitchNet vocoder: CPU vs ROCm GPU render times](rocm-performance.png)

Vocoder, `RelWithDebInfo` build, best of several runs after the first one
(regenerate the plot with `python3 tools/rocm-check/plot-benchmark.py`, needs
matplotlib):

| Render | CPU (Ryzen 9 5900X) | ROCm | Speedup |
| --- | --- | --- | --- |
| 512 frames (~6 s audio) | 637 ms | 155 ms | 4.1x |
| 1024 frames | 1348 ms | 288 ms | 4.7x |
| 2048 frames | 2815 ms | 412 ms | 6.8x |
| 4096 frames | 5778 ms | 742 ms | 7.8x |

Max deviation from the CPU output: 2.5e-6 (512 frames) to 6.7e-6 (4096
frames) over the whole render - floating-point summation order only.

Before the fast-conv patch the numbers were 936 ms (512 frames) and 1200 ms
(1024 frames) after MIOpen's immediate-mode solver search, and up to 2768 ms
without it (MIOpen picked its GemmFwd fallback). The transposed convolutions
alone took 4.8 s for the first upsampling layer at 1024 frames; they now take
about 1.7 ms each.

First-run cost in a fresh process: 0.2 s (512 frames) to 0.7 s (2048 frames),
used for hipBLAS kernel selection and the small MIOpen pieces; there is no
solver benchmark any more.

### Earlier experiments (kept for the record)

* fp16 model: 933 ms vs 921 ms at 512 frames before the fast-conv patch - no
  gain, not adopted.
* `miopen_conv_exhaustive_search` / larger chunks / Composable Kernel: no gain.
* The MIOpen benchmark runs are not persisted on disk; a fresh process pays
  them again.

## Troubleshooting

* **`scripts/rocm-check.sh` fails with "ROCMExecutionProvider is not in this
  ONNX Runtime build"** - PitchNet was configured without `-DUSE_ROCM=ON`, or
  `ONNXRUNTIME_ROOT` points at an ONNX Runtime without the provider (for
  example the Arch `onnxruntime-rocm` package, which is MIGraphX-only). Delete
  `build-rocm/CMakeCache.txt` and reconfigure through `scripts/build-rocm.sh`.
* **`rocminfo` shows no GPU / build script stops with "no AMD GPU reported"** -
  check `rocminfo` and permissions (`video`/`render` groups), or pass
  `HIP_ARCHS=gfx1100` (etc.) explicitly.
* **CMake configure cannot download models** - that step needs GitHub access;
  a `cmake` from pyenv/conda with a broken resolver is avoided by both
  scripts (they prefer `/usr/bin/cmake`), but a manual `cmake` invocation can
  still hit it.
* **The app falls back to the CPU** - the vocoder log says
  `Failed to add ROCm provider ... Falling back to CPU` or session creation
  failed with the model/provider error; check that `/opt/rocm/lib` libraries
  resolve (`rocminfo` works) and that the device in Settings is **ROCm**.
* **First render is slow** - one-off per process: hipBLAS kernel selection
  and small MIOpen pieces take 0.2-0.7 s for the first chunk, then later
  chunks render at full speed.
* **Long analysis (GAME) is on the CPU** - intentional, see "What runs where".

## Caveats

* SwiftF0 (the default pitch detector) is a ~135 KB CPU model and stays on the
  CPU by design.
* GAME on the CPU means GPU-offloaded note segmentation is not available; see
  above for the numbers that made that decision.
* ROCm's HIP SDK is needed at runtime (`rocm-hip-sdk` on Arch/Manjaro).
* The Arch/Manjaro package `onnxruntime-rocm` must **not** be installed for the
  build; it has no ROCm provider. `USE_ROCM` uses
  `third_party/onnxruntime-rocm` instead.

## Patches applied to ONNX Runtime 1.22.0

`scripts/patches/onnxruntime-1.22.0-rocm.patch` (applied by `scripts/build-onnxruntime-rocm.sh`)
carries all of these, plus a dynamic edit to `cmake/deps.txt` for the Eigen archive:

| File | Patch | Why |
| --- | --- | --- |
| `cmake/CMakeLists.txt` | accept `7.2.4` (no build hash) in `.info/version`, strip the newline | ROCm 7 dropped the `-<hash>` suffix, the configure aborted |
| `cmake/deps.txt` | Eigen from a local 3.4 zip with its real SHA1 | GitLab re-packed the pinned archive; the hash no longer matches |
| `onnxruntime/core/providers/rocm/cu_inc/common.cuh` | `GPU_WARP_SIZE = 64` instead of `warpSize` | clang 22: `warpSize` is no longer a constant expression |
| `onnxruntime/core/optimizer/transpose_optimization/optimizer_api.h` | `#include <cstdint>` | GCC 13+ libstdc++ no longer includes it transitively |
| hipified `longformer_attention_*.cu` (build dir) | `hipblasGemmStridedBatchedEx_v2` → `hipblasGemmStridedBatchedEx` | ROCm 7 removed the `_v2` names; the plain name has that signature now |
| `onnxruntime/core/providers/rocm/nn/conv.cc`, `conv.h`, `conv_impl.cu`, `conv_impl.h`, `conv_transpose.cc`, `conv_transpose.h` (same patch) | im2col + hipBLAS GEMM path for 1D fp32 group-1 Conv and ConvTranspose | MIOpen is slow for everything but undilated 3x3 on RDNA, and its ConvTranspose has a cliff at longer inputs |

Plus two build settings: `onnxruntime_USE_COMPOSABLE_KERNEL=OFF` (its kernel
set targets `gfx940`, which ROCm 7.2 no longer knows, and none of it is used by
these models) and `CMAKE_HIP_ARCHITECTURES` limited to the installed GPUs.
