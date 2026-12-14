<div align="center">
  <h1>PitchNet</h1>
  <p>A free, open-source pitch editor for vocals and polyphonic audio, with neural pitch detection and real-time resynthesis.</p>
</div>

![PitchNet editor screenshot](docs/manual/images/main-window.jpg)

## What this fork adds: ROCm / AMD GPU support on Linux

> **Status: very early experimental build.** The ROCm support is new, has only
> been tested on a single GPU (RX 9070 XT, Manjaro, ROCm 7.2.4) and may crash,
> produce wrong audio or fail to build on other systems. Do not rely on it for
> important work; keep backups of projects and audio. **Please report bugs and
> problems** at <https://github.com/mluckau/PitchNet-ROCm-Linux/issues> - a
> description of what you did, your GPU (`rocminfo`), your ROCm and distribution
> versions, the output of `scripts/rocm-check.sh` and the logs in
> `~/.config/PitchNet/logs/` help a lot.

This fork (`mluckau/PitchNet-ROCm-Linux`, forked from
[SessionLoops/PitchNet](https://github.com/SessionLoops/PitchNet)) runs the AI
Resynthesis vocoder on an AMD Radeon GPU through **ROCm/HIP** instead of the
CPU. Upstream PitchNet only accelerates inference through CUDA (Linux),
DirectML (Windows) or CoreML (macOS).

* **ROCm execution provider** wired into PitchNet (device picker, default
  device, CPU fallback when the provider is unavailable).
* **Built ONNX Runtime 1.22.0 with the ROCm provider** - the last release that
  has it, built locally by `scripts/build-onnxruntime-rocm.sh` (the Arch
  `onnxruntime-rocm` package is MIGraphX-only and crashes on RDNA4).
* **Fast convolution paths in the ROCm provider**: im2col + hipBLAS GEMM for
  1D fp32 Conv and ConvTranspose, because MIOpen on RDNA is slow for
  everything except undilated 3x3. Measured on a Radeon RX 9070 XT
  (ROCm 7.2.4): the vocoder is **4-8x faster than a Ryzen 9 5900X CPU**
  (512 frames: 155 ms vs 637 ms; 4096 frames: 742 ms vs 5778 ms) with a max
  deviation from the CPU output of ~3e-6.
* **GAME note segmentation and the pitch detectors stay on the CPU** when the
  device is ROCm: the GPU result was numerically wrong there and it was not
  faster anyway. Only the vocoder runs on the GPU.
* Defaults: device **ROCm**, engine **AI Resynthesis**; settings and the VST3
  installer are included.
* Tested on a Radeon RX 9070 XT; the build picks the architecture of the
  installed GPU from `rocminfo`, so other ROCm-supported AMD cards (RDNA 2/3/4,
  CDNA) should work as well - `scripts/rocm-check.sh` tells.
* `scripts/build-rocm.sh` builds everything in one go,
  `scripts/rocm-check.sh` verifies the GPU provider against the CPU, and
  [`docs/rocm-linux.md`](docs/rocm-linux.md) covers prerequisites, what runs
  where, performance and troubleshooting.

![PitchNet vocoder: CPU vs ROCm GPU render times](docs/rocm-performance.png)

Quick start (Manjaro/Arch: `rocm-hip-sdk python-numpy python-packaging cmake
ninja git alsa-lib jack freetype2 fontconfig libx11 mesa`):

```bash
scripts/build-rocm.sh                 # builds ONNX Runtime (ROCm) + PitchNet
scripts/build-rocm.sh --install-vst3  # optional: install VST3 + models + fonts
scripts/rocm-check.sh                 # verify the GPU really runs the model
```

The rest of this README is the upstream documentation. The ROCm changes are
the most recent commits on `master` on top of upstream; upstream updates are
merged with `git fetch upstream && git rebase upstream/master`.

## Origin, attribution, and license

PitchNet is a modified derivative of [HachiTune](https://github.com/KCKT0112/HachiTune), an open-source project developed by the HachiTune contributors. It includes substantial code derived from HachiTune, along with subsequent changes by Session Loops and other contributors. This repository does not claim sole authorship of the derived work.

PitchNet is distributed under the [GNU Affero General Public License, version 3](LICENSE) (AGPLv3). The complete license text is included in this repository. When conveying copies or modified versions, preserve all applicable copyright, license, and attribution notices, and make the corresponding source available as required by the AGPLv3.

## Overview

PitchNet is a standalone app and audio plugin for editing pitch in a piano roll. For vocals it detects pitch with a neural pitch detector (SwiftF0 by default), segments notes with the GAME model, and resynthesizes edits through a neural vocoder (PC-NSF-HiFiGAN) or a classic PSOLA engine. For polyphonic recordings (chords, strums, ensembles) it separates the audio into individual notes that can be edited one at a time. Edits are previewed instantly and exported as audio or MIDI. The plugin supports ARA hosts and a capture workflow for hosts without ARA.

The user manual is at **[sessionloops.github.io/PitchNet](https://sessionloops.github.io/PitchNet/)** (source in [`docs/manual`](docs/manual)); the **?** button in the app's toolbar opens it.

## Features

### Vocals

- Piano roll editing with Main, Note Separation, Pitch Drawing and Timing tools
- Neural pitch detection (SwiftF0 default; FCPE and RMVPE also supported)
- GAME-based note segmentation
- Per-note handles: fine pitch, pitch drift, pitch modulation (vibrato), left/right slope, amplitude, formant shift and Sibilant Balance
- Correct Pitch macro (pitch center and drift), scales, Fourier pitch filter, and per-note Restore Original
- Two render engines: AI Resynthesis (PC-NSF-HiFiGAN, incremental) and Classic (time-domain PSOLA, CPU-only)
- Breath and sibilance detection: consonants join the note they lead into,
  breaths stay out of notes, breaths and sibilants keep the original
  recording when notes are retuned, and both are hatched in the piano roll
  with no pitch curve over them ([details](docs/breath-sibilance-detection.md))
- Stretching a note holds its vowel: consonants keep their recorded length
  and the original recording ([details](docs/breath-sibilance-detection.md#stretching-notes))
- Breath notes: every breath is drawn as its own note - drag it to change its
  level ([details](docs/breath-sibilance-detection.md#breath-notes))
- Sibilant Balance per note, like Melodyne's: turn down a note's sibilants or
  the rest of it ([details](docs/breath-sibilance-detection.md#sibilant-balance))

### Polyphonic audio

- Multiple-F0 analysis with a learned note filter and a harmonic sound model, so single notes inside a mix can be re-pitched, re-timed, re-leveled or muted while unedited audio comes back untouched ([details](docs/polyphonic-editing.md))
- Harmonic and Guided detectors, and Note Assignment Mode for adding missed notes from the candidates
- Automatic tempo and downbeat detection; Cut, Copy and Paste of notes
- Automatic input-type detection (voice or polyphonic), with a manual override

### Everywhere

- Chord Track: detected chords above the notes; type a chord to re-voice them
- MIDI: export, drag notes into a DAW, and a MIDI reference melody to tune against
- High-quality, band-limited sample-rate conversion with
  [r8brain-free-src](https://github.com/avaneev/r8brain-free-src)
- Undo/redo for all editing operations; projects saved as `.pitchnet`
- Opens WAV, MP3, FLAC, AIFF, OGG and M4A; exports WAV, FLAC, AIFF and OGG, plus MIDI
- Standalone app plus VST3/AU plugins (AAX when the AAX SDK is available), with ARA
- GPU inference via CoreML on macOS and DirectML on Windows; CUDA on Linux
- Multi-language UI (English, Spanish, Japanese, Korean, Portuguese, Russian, Chinese Simplified, Chinese Traditional)

## Download

[Download PitchNet](https://sessionloops.com/pitchnet#downloads) for Windows, macOS and Linux.

## Requirements

- CMake 3.22+
- C++17 compiler
- Git (for submodules)

### Platform notes

| Platform | Requirements |
| --- | --- |
| Windows | Visual Studio 2019+ with C++ workload, Windows SDK |
| macOS | Xcode + command line tools; macOS 13 or later |
| Linux | GCC/Clang, ALSA development libraries |

## Models and Assets

The build expects these files in `Resources/models` and fails if any are missing:

- `swift_f0.onnx` (pitch detection)
- `pc_nsf_hifigan.onnx` (vocoder). On macOS the build uses `pc_nsf_hifigan.mlmodelc`, the CoreML build, instead; it is not in git, so CMake downloads `pc_nsf_hifigan.mlmodelc.zip` from this repository's `models` release when missing (pinned by SHA-256). To install it by hand, unzip that file into `Resources/models`.
- `GAME/` (note segmentation: `encoder.onnx`, `estimator.onnx`, `segmenter.onnx`, `dur2bd.onnx`, `bd2dur.onnx`, `config.json`); downloaded by CMake from the [GAME releases](https://github.com/openvpi/GAME/releases) when missing
- `cent_table.bin`
- `mel_filterbank.bin`

Optional models, downloaded by CMake from this repository's `models` release
when missing (pinned by SHA-256; the features that use them fall back without
them):

- `basic_pitch_nmp.onnx` (polyphonic note evidence)
- `yamnet.onnx` (input-type classifier: is the input a voice?)

`rmvpe.onnx` (the RMVPE pitch detector) is used when present but is not required.

Other runtime assets live in `Resources/lang`, `Resources/fonts` and `Resources/images`.

## Build

### Submodules

```bash
git submodule update --init --recursive
```

### Configure

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
```

### Build

```bash
cmake --build build --config Release
```

### ROCm / AMD GPU on Linux (this fork)

See [What this fork adds](#what-this-fork-adds-rocm--amd-gpu-support-on-linux)
at the top and [docs/rocm-linux.md](docs/rocm-linux.md). Build with
`scripts/build-rocm.sh` (or the manual steps above with `-DUSE_ROCM=ON`,
after building ONNX Runtime via `scripts/build-onnxruntime-rocm.sh`).

### Optional flags

- `-DUSE_ROCM=ON` ROCm execution provider (Linux/AMD; needs `third_party/onnxruntime-rocm`, see above)
- `-DUSE_DIRECTML=ON` DirectML execution provider (Windows; on by default there)
- `-DUSE_CUDA=ON` CUDA execution provider (Linux; uses ONNX Runtime 1.31.0 for CUDA 13)
- `-DUSE_ASIO=ON` ASIO support (Windows)
- `-DUSE_BUNDLED_DIRECTML_RUNTIME=ON` Bundle the DirectML runtime (Windows)
- `-DPITCHNET_BUILD_TESTS=ON` Build the unit tests in `tests/` and register them with CTest

Notes:
- CUDA and DirectML cannot be enabled at the same time. CUDA is not supported on Windows.
- ONNX Runtime (1.19.2 unless CUDA is enabled) is downloaded from NuGet during CMake configure.

## Plugin Formats

- VST3 and AU are built by default.
- AAX is built when the AAX SDK is found: `-DAAX_SDK_PATH`, the `AAX_SDK_PATH` environment variable, or `third_party/AAX_SDK`.
- ARA is enabled when the `third_party/ARA_SDK` submodule is present.

## Usage

1. Open an audio file or a `.pitchnet` project.
2. PitchNet analyzes it automatically: pitch, notes, and whether it is a voice or polyphonic.
3. Edit notes in the piano roll: pitch, timing, level and tone.
4. Hear the result straight away; edits are rendered in the background.
5. Export the edited audio or MIDI, or save the project.

See the [manual](https://sessionloops.github.io/PitchNet/) for every tool, shortcut and setting.

### Plugin modes

- **ARA mode**: direct audio access in supported hosts (e.g., Studio One, Cubase, Logic Pro).
- **Capture mode**: in hosts without ARA, PitchNet records the track as it plays, then analyzes it.

## Project Structure

```
PitchNet/
  Source/
    Audio/        # Audio engine, pitch detection, synthesis, vocoder
      Polyphonic/ # Polyphonic analysis and rendering engine
      Analysis/   # Input-type classification
    Models/       # Project, note, and audio data models
    UI/           # Piano roll, toolbar, panels, and dialogs
    Utils/        # Resampling, localization, mel spectrogram utilities
    Undo/         # Undo/redo action system
    Plugin/       # VST3/AU/AAX/ARA plugin integration
  Resources/
    models/       # ONNX/CoreML models and data files
    lang/         # Localization JSON (8 languages)
    fonts/        # UI fonts
    images/       # Toolbar and UI icons
  docs/
    manual/       # User manual (published to GitHub Pages)
  tests/          # Unit tests
  tools/          # Research, evaluation and export scripts
  third_party/
    JUCE/             # JUCE framework (submodule)
    ARA_SDK/          # ARA SDK (submodule, optional)
    r8brain-free-src/ # High-quality audio resampler (submodule)
  CMakeLists.txt
```

## Acknowledgements

PitchNet builds on [HachiTune](https://github.com/KCKT0112/HachiTune) by the HachiTune contributors.

### Models

- [SwiftF0](https://github.com/lars76/swift-f0) — default pitch detector, by Lars Nieradzik (MIT)
- [FCPE](https://github.com/CNChTu/FCPE) — pitch detector, by CN_ChiTu (MIT)
- [RMVPE](https://github.com/yxlllc/RMVPE) — optional pitch detector, by [yxlllc](https://github.com/yxlllc)
- [GAME](https://github.com/openvpi/GAME) — note segmentation, by [OpenVPI](https://github.com/openvpi) (MIT)
- [PC-NSF-HiFiGAN](https://github.com/openvpi/vocoders) — neural vocoder, by [OpenVPI](https://github.com/openvpi) (AGPLv3)
- [Basic Pitch](https://github.com/spotify/basic-pitch) — note evidence for polyphonic analysis, by Spotify (Apache-2.0)
- [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet) — audio event model used to tell voice from instruments, by Google (Apache-2.0)

### Libraries and SDKs

- [JUCE](https://juce.com) — application and plugin framework (AGPLv3)
- [ONNX Runtime](https://onnxruntime.ai) — model inference, by Microsoft (MIT)
- [ARA SDK](https://github.com/Celemony/ARA_SDK) — Audio Random Access, by Celemony (Apache-2.0)
- [r8brain-free-src](https://github.com/avaneev/r8brain-free-src) — sample-rate conversion, by Aleksey Vaneev (MIT)
- [AAX SDK](https://developer.avid.com/aax) — AAX plugin format, by Avid

### Data and research

- The polyphonic note filter was trained on features of recordings from Salamander Grand Piano V3 by Alexander Holm (CC BY 3.0) and VSCO 2 Community Edition by Versilian Studios and Ivy Audio (CC0 1.0). No audio from these libraries is distributed.
- The polyphonic engine follows published methods: multiple-F0 estimation by harmonic summation with iterative estimation and cancellation (Klapuri 2003, 2006), pitch-informed harmonic NMF (Ewert & Müller 2012), and phase-vocoder shifting of partials (Laroche & Dolson 1999). See [docs/polyphonic-editing.md](docs/polyphonic-editing.md).

The full notices and license texts are in [`THIRD_PARTY_NOTICES.txt`](THIRD_PARTY_NOTICES.txt).

## License

See `LICENSE`.
