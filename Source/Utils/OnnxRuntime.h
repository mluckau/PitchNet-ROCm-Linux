#pragma once

#include "../JuceHeader.h"

#include <mutex>

/**
 * Initialises the ONNX Runtime C++ API for this plug-in instance.
 *
 * On macOS a host may already have a different ONNX Runtime loaded. This
 * resolves the API entry point from PitchNet's bundled framework explicitly,
 * rather than allowing the host's exported OrtGetApiBase symbol to win.
 */
namespace OnnxRuntime
{
bool initialise(juce::String *errorMessage = nullptr);

/**
 * Turns on MIOpen's immediate solver search for this process (Linux/ROCm).
 *
 * MIOpen ships no performance database entries for gfx120x, so its default
 * heuristic search picks the GemmFwd fallback (im2col + GEMM) for every
 * convolution even though far faster solvers - Winograd, for one - are
 * available. In immediate mode MIOpen benchmarks the applicable solvers once
 * per shape and keeps the winner for the session, which takes the vocoder from
 * ~1.9x slower than the CPU to ~2.3x faster on an RX 9070 XT.
 *
 * A MIOPEN_FIND_MODE already present in the environment is left alone, so the
 * setting can still be overridden by hand. Harmless without ROCm: only the
 * ROCm execution provider reads it.
 */
void prepareMiopenAutoTuning();

// ONNX Runtime DirectML 1.18/1.19 can crash inside the GPU driver when
// sessions are created concurrently. Every DirectML session creation (pitch
// detectors and vocoder) must hold this lock.
inline std::mutex &getDirectMLSessionMutex()
{
  static std::mutex mutex;
  return mutex;
}
}
