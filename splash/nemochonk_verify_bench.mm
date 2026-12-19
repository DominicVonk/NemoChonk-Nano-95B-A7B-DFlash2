#include "metal/MetalBackend.hpp"
#include "model/NemoChonk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using splash::metal::CommandTiming;
using splash::metal::MetalBackend;
using splash::model::NemoChonk;
using splash::model::NemoExpertStreaming;

namespace {

struct Stats {
  double medianGpuMs = 0.0;
  double meanGpuMs = 0.0;
  double minGpuMs = 0.0;
  double medianWallMs = 0.0;
};

Stats summarize(std::vector<double> gpuMs, std::vector<double> wallMs) {
  std::sort(gpuMs.begin(), gpuMs.end());
  std::sort(wallMs.begin(), wallMs.end());
  const size_t n = gpuMs.size();
  const double meanGpu = std::accumulate(gpuMs.begin(), gpuMs.end(), 0.0) / static_cast<double>(n);
  return {
      .medianGpuMs = gpuMs[n / 2],
      .meanGpuMs = meanGpu,
      .minGpuMs = gpuMs.front(),
      .medianWallMs = wallMs[n / 2],
  };
}

std::vector<uint32_t> makePromptTokens(uint32_t count) {
  // Varied Tekken-range token IDs (avoiding special tokens < 1000) for realistic MoE routing.
  std::vector<uint32_t> tokens;
  tokens.reserve(count);
  tokens.push_back(1u); // BOS
  uint32_t state = 0x12345678u;
  for (uint32_t i = 1; i < count; ++i) {
    state = state * 1664525u + 1013904223u;
    // Common English/code token IDs cluster in 1000..40000 in Tekken.
    tokens.push_back(1200u + ((state >> 16) % 28000u));
  }
  return tokens;
}

void prefillTo(NemoChonk &model, const std::vector<uint32_t> &prompt, const std::vector<uint32_t> &pages,
               uint32_t chunkSize, bool predict) {
  model.reset(predict, 0);
  uint32_t offset = 0;
  while (offset < prompt.size()) {
    const uint32_t n = std::min<uint32_t>(chunkSize, static_cast<uint32_t>(prompt.size()) - offset);
    const bool last = (offset + n == prompt.size());
    NemoChonk::DraftOptions opts{};
    opts.allowMask = TEXT_ALLOW_ALL;
    const NemoChonk::LaneSubmit item{0u, std::span(prompt).subspan(offset, n), last, pages, 0u, opts, 0u};
    static_cast<void>(model.submitBatch({&item, 1}, {}, NemoChonk::Phase::Prefill).wait());
    model.finishStep(0, false);
    offset += n;
  }
}

std::vector<uint32_t> generateCoherentContinuation(NemoChonk &model, const std::vector<uint32_t> &pages,
                                                 uint32_t firstToken, uint32_t count) {
  std::vector<uint32_t> out;
  out.reserve(count);
  uint32_t tok = firstToken;
  out.push_back(tok);
  for (uint32_t i = 1; i < count; ++i) {
    NemoChonk::DraftOptions opts{};
    opts.allowMask = TEXT_ALLOW_ALL;
    const NemoChonk::LaneSubmit item{0u, {&tok, 1}, true, pages, 0u, opts, 0u};
    static_cast<void>(model.submitBatch({&item, 1}, {}, NemoChonk::Phase::Decode).wait());
    tok = model.verifiedArgmax(0, 0);
    model.finishStep(0, false);
    out.push_back(tok);
  }
  return out;
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 3) {
      std::cerr << "usage: nemochonk-verify-bench METALLIB MODEL_DIR "
                   "[--weights auto|original] [--expert-memory-gb N] [--rounds N] [--warmup N]\n";
      return 1;
    }
    const std::string metallib = argv[1];
    const std::string modelDir = argv[2];
    bool quantizeTrunk = true;
    uint64_t expertMemBytes = 0;
    uint32_t rounds = 20;
    uint32_t warmup = 5;
    for (int i = 3; i < argc; i += 2) {
      if (i + 1 >= argc) throw std::invalid_argument(std::string(argv[i]) + " requires a value");
      const std::string opt = argv[i];
      const std::string val = argv[i + 1];
      if (opt == "--weights") {
        if (val == "auto") quantizeTrunk = true;
        else if (val == "original") quantizeTrunk = false;
        else throw std::invalid_argument("invalid --weights: " + val);
      } else if (opt == "--expert-memory-gb") {
        expertMemBytes = static_cast<uint64_t>(std::stoull(val)) << 30;
      } else if (opt == "--rounds") {
        rounds = static_cast<uint32_t>(std::stoul(val));
      } else if (opt == "--warmup") {
        warmup = static_cast<uint32_t>(std::stoul(val));
      } else {
        throw std::invalid_argument("unknown option: " + opt);
      }
    }

    constexpr uint32_t kMaxContext = 10240;
    constexpr uint32_t kChunk = 256;
    MetalBackend backend(metallib);
    NemoExpertStreaming streaming{};
    streaming.memoryBytes = expertMemBytes;

    std::printf("Loading NemoChonk (%s, expert_mem=%llu GiB, total_experts=%.2f GiB, non_expert=%.2f GiB)...\n",
                quantizeTrunk ? "weights=auto/Q8" : "weights=original",
                static_cast<unsigned long long>(expertMemBytes >> 30),
                static_cast<double>(NemoChonk::totalExpertMemoryBytes()) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(NemoChonk::nonExpertBytes(kMaxContext, 1, quantizeTrunk)) /
                    (1024.0 * 1024.0 * 1024.0));
    std::fflush(stdout);

    NemoChonk model(backend, modelDir, kMaxContext, kChunk, 0, 1, quantizeTrunk, streaming);
    const double allocGiB =
        static_cast<double>(backend.memoryStats().allocatedBytes) / (1024.0 * 1024.0 * 1024.0);
    std::printf("Loaded! Metal allocated: %.2f GiB (streamsExperts=%d)\n\n", allocGiB,
                model.streamsExperts() ? 1 : 0);

    const uint32_t pageCount = NemoChonk::pageCount(kMaxContext);
    std::vector<uint32_t> pages(pageCount);
    std::iota(pages.begin(), pages.end(), 0u);

    const std::array<uint32_t, 3> contexts{128u, 4096u, 8192u};
    for (const uint32_t ctx : contexts) {
      std::printf("=== Context %u tokens ===\n", ctx);
      const auto prompt = makePromptTokens(ctx);

      // Generate coherent continuation tokens from the model for realistic MoE expert overlap.
      prefillTo(model, prompt, pages, kChunk, false);
      const uint32_t firstNext = model.verifiedArgmax(0, 0);
      const uint32_t contNeeded = warmup + rounds + 16u;
      const auto cont = generateCoherentContinuation(model, pages, firstNext, contNeeded);

      // Helper to run 1-row, 4-row external, 8-row external (both greedy GPU-argmax and full logits/sampled).
      auto benchExternal = [&](uint32_t rows, bool greedy) {
        prefillTo(model, prompt, pages, kChunk, false);
        std::vector<double> gpuMs, wallMs;
        gpuMs.reserve(rounds);
        wallMs.reserve(rounds);
        NemoChonk::DraftOptions opts{};
        if (greedy) {
          opts.allowMask = TEXT_ALLOW_ALL;
          opts.invTemperature = 0.0f;
        } else {
          opts.allowMask = TEXT_ALLOW_ALL;
          opts.invTemperature = 1.0f;
          opts.gpuFilterLogits = true;
          opts.filterCutoffOffset = -18.5f;
        }
        const uint32_t extProps = rows - 1u;
        for (uint32_t r = 0; r < warmup + rounds; ++r) {
          const auto toks = std::span(cont).subspan(r, rows);
          const NemoChonk::LaneSubmit item{0u, toks, true, pages, 0u, opts, extProps};
          const CommandTiming t = model.submitBatch({&item, 1}, {}, NemoChonk::Phase::Decode).wait();
          if (extProps > 0) model.commit(0, 0, false);
          else model.finishStep(0, false);
          if (r >= warmup) {
            gpuMs.push_back(t.gpuSeconds * 1000.0);
            wallMs.push_back(t.wallSeconds * 1000.0);
          }
        }
        const Stats s = summarize(gpuMs, wallMs);
        std::printf("  %-26s | med_gpu=%6.2f ms | mean_gpu=%6.2f ms | min_gpu=%6.2f ms | med_wall=%6.2f ms\n",
                    (std::to_string(rows) + "-row verify (" + (greedy ? "greedy" : "sampled") + ")").c_str(),
                    s.medianGpuMs, s.meanGpuMs, s.minGpuMs, s.medianWallMs);
      };

      benchExternal(1, true);
      benchExternal(4, true);
      benchExternal(8, true);
      benchExternal(4, false);
      benchExternal(8, false);

      // Full MTP-3 cycle (predict=true, proposals=3): 3 MTP steps + 4-row target verify + MTP KV rebuild.
      {
        prefillTo(model, prompt, pages, kChunk, true);
        std::vector<double> gpuMs, wallMs;
        gpuMs.reserve(rounds);
        wallMs.reserve(rounds);
        uint32_t curTok = model.verifiedArgmax(0, 0);
        uint32_t totalAccepted = 0;
        NemoChonk::DraftOptions opts{};
        opts.allowMask = TEXT_ALLOW_ALL;
        opts.invTemperature = 0.0f;
        for (uint32_t r = 0; r < warmup + rounds; ++r) {
          const NemoChonk::LaneSubmit item{0u, {&curTok, 1}, true, pages, NemoChonk::predictionDepth, opts, 0u};
          const CommandTiming t = model.submitBatch({&item, 1}, {}, NemoChonk::Phase::Decode).wait();
          uint32_t acc = 0;
          for (uint32_t j = 0; j < NemoChonk::predictionDepth; ++j) {
            if (model.verifiedArgmax(j, 0) == model.proposal(j, 0)) ++acc;
            else break;
          }
          curTok = model.verifiedArgmax(acc, 0);
          model.commit(acc, 0, false);
          if (r >= warmup) {
            gpuMs.push_back(t.gpuSeconds * 1000.0);
            wallMs.push_back(t.wallSeconds * 1000.0);
            totalAccepted += (acc + 1u);
          }
        }
        const Stats s = summarize(gpuMs, wallMs);
        const double meanAcc = static_cast<double>(totalAccepted) / static_cast<double>(rounds);
        std::printf("  %-26s | med_gpu=%6.2f ms | mean_gpu=%6.2f ms | min_gpu=%6.2f ms | med_wall=%6.2f ms | acc=%.2f tok/cyc\n",
                    "4-row MTP-3 cycle (greedy)", s.medianGpuMs, s.meanGpuMs, s.minGpuMs, s.medianWallMs, meanAcc);
      }
      std::printf("\n");
      std::fflush(stdout);
    }

    return 0;
  } catch (const std::exception &error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
