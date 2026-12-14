// Checks that the ONNX Runtime ROCm execution provider works on this GPU with
// PitchNet's vocoder model: runs the model on the CPU and on the GPU, compares
// the outputs and reports the timings.
//
// Built and run by scripts/rocm-check.sh; can also be called directly:
//   rocm-check <pc_nsf_hifigan.onnx> [frames=512] [runs=4]
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace
{
using Clock = std::chrono::high_resolution_clock;

double msSince(Clock::time_point start)
{
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Result
{
  bool ok = false;
  std::string error;
  std::vector<float> output;
  double sessionMs = 0.0;
  double firstRunMs = 0.0;
  double bestRunMs = 0.0;
};

Result runModel(const char *modelPath, bool useGpu, size_t frames, int runs)
{
  Result result;

  try
  {
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "rocm-check");
    Ort::SessionOptions options;
    options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
    options.SetIntraOpNumThreads(useGpu ? 1 : 8);

    if (useGpu)
    {
      OrtROCMProviderOptions rocmOptions{};
      rocmOptions.device_id = 0;
      options.AppendExecutionProvider_ROCM(rocmOptions);
    }

    const auto startSession = Clock::now();
    Ort::Session session(env, modelPath, options);
    result.sessionMs = msSince(startSession);

    auto allocator = Ort::AllocatorWithDefaultOptions();

    std::vector<std::string> inputNamesStorage;
    for (size_t i = 0; i < session.GetInputCount(); ++i)
    {
      auto name = session.GetInputNameAllocated(i, allocator);
      inputNamesStorage.push_back(name.get());
    }

    std::vector<std::string> outputNamesStorage;
    for (size_t i = 0; i < session.GetOutputCount(); ++i)
    {
      auto name = session.GetOutputNameAllocated(i, allocator);
      outputNamesStorage.push_back(name.get());
    }

    if (inputNamesStorage.size() != 2 || outputNamesStorage.empty())
      throw std::runtime_error("unexpected model signature (expected mel + f0 -> audio)");

    // Deterministic input in the range the app feeds the vocoder.
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-11.0f, 2.0f);

    std::vector<float> mel(128 * frames);
    for (auto &value : mel)
      value = dist(rng);

    std::vector<float> f0(frames);
    for (size_t i = 0; i < frames; ++i)
      f0[i] = 220.0f + 20.0f * std::sin(static_cast<float>(i) * 0.05f);

    std::vector<int64_t> melShape{1, 128, static_cast<int64_t>(frames)};
    std::vector<int64_t> f0Shape{1, static_cast<int64_t>(frames)};

    auto memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    std::vector<Ort::Value> inputs;
    inputs.emplace_back(Ort::Value::CreateTensor<float>(
        memoryInfo, mel.data(), mel.size(), melShape.data(), melShape.size()));
    inputs.emplace_back(Ort::Value::CreateTensor<float>(
        memoryInfo, f0.data(), f0.size(), f0Shape.data(), f0Shape.size()));

    std::vector<const char *> inputNames;
    for (const auto &name : inputNamesStorage)
      inputNames.push_back(name.c_str());
    std::vector<const char *> outputNames;
    for (const auto &name : outputNamesStorage)
      outputNames.push_back(name.c_str());

    Ort::RunOptions runOptions;

    for (int run = 0; run < runs; ++run)
    {
      const auto startRun = Clock::now();
      auto outputs = session.Run(runOptions, inputNames.data(), inputs.data(),
                                 inputs.size(), outputNames.data(),
                                 outputNames.size());
      const double elapsed = msSince(startRun);

      if (run == 0)
      {
        result.firstRunMs = elapsed;
        result.bestRunMs = elapsed;
      }
      else
      {
        result.bestRunMs = std::min(result.bestRunMs, elapsed);
      }

      if (outputs.empty() || !outputs.front().IsTensor())
        throw std::runtime_error("no tensor output");

      const auto info = outputs.front().GetTensorTypeAndShapeInfo();
      const auto count = info.GetElementCount();
      const float *data = outputs.front().GetTensorData<float>();
      result.output.assign(data, data + count);
    }

    result.ok = true;
  }
  catch (const std::exception &e)
  {
    result.error = e.what();
  }

  return result;
}
} // namespace

int main(int argc, char **argv)
{
  if (argc < 2)
  {
    std::printf("usage: %s <pc_nsf_hifigan.onnx> [frames=512] [runs=4]\n", argv[0]);
    return 2;
  }

  const char *modelPath = argv[1];
  const size_t frames = argc > 2 ? static_cast<size_t>(std::atoi(argv[2])) : 512;
  const int runs = argc > 3 ? std::atoi(argv[3]) : 4;

  std::printf("ONNX Runtime %s\n", Ort::GetVersionString());
  std::printf("Available providers:");
  bool hasRocm = false;
  for (const auto &provider : Ort::GetAvailableProviders())
  {
    std::printf(" %s", provider.c_str());
    hasRocm |= provider == "ROCMExecutionProvider";
  }
  std::printf("\n\nModel: %s, frames: %zu, runs: %d\n", modelPath, frames, runs);

  if (!hasRocm)
  {
    std::printf("\nFAIL: ROCMExecutionProvider is not in this ONNX Runtime build.\n");
    return 1;
  }

  std::printf("\n[CPU]\n");
  const auto cpu = runModel(modelPath, false, frames, runs);
  if (!cpu.ok)
  {
    std::printf("  FAILED: %s\n", cpu.error.c_str());
    return 1;
  }
  std::printf("  session: %.1f ms, first run: %.1f ms, best run: %.1f ms\n",
              cpu.sessionMs, cpu.firstRunMs, cpu.bestRunMs);

  std::printf("\n[ROCm EP]\n");
  const auto gpu = runModel(modelPath, true, frames, runs);
  if (!gpu.ok)
  {
    std::printf("  FAILED: %s\n", gpu.error.c_str());
    return 1;
  }
  std::printf("  session: %.1f ms, first run: %.1f ms, best run: %.1f ms\n",
              gpu.sessionMs, gpu.firstRunMs, gpu.bestRunMs);

  if (gpu.output.size() != cpu.output.size())
  {
    std::printf("\nFAIL: output size mismatch (cpu %zu, gpu %zu)\n",
                cpu.output.size(), gpu.output.size());
    return 1;
  }

  double maxAbs = 0.0;
  double sumAbs = 0.0;
  for (size_t i = 0; i < cpu.output.size(); ++i)
  {
    const double diff = std::fabs(static_cast<double>(cpu.output[i]) - gpu.output[i]);
    maxAbs = std::max(maxAbs, diff);
    sumAbs += diff;
  }

  std::printf("\nComparison over %zu samples: max |diff| %.6g, mean |diff| %.6g\n",
              cpu.output.size(), maxAbs, sumAbs / static_cast<double>(cpu.output.size()));
  std::printf("Speedup (best run): %.2fx\n", cpu.bestRunMs / gpu.bestRunMs);

  if (maxAbs >= 1e-2)
  {
    std::printf("\nFAIL: GPU output deviates from the CPU by more than 1e-2.\n");
    return 1;
  }

  std::printf("\nOK: the ROCm execution provider runs this model correctly.\n");
  return 0;
}
